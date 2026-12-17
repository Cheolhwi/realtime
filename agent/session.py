"""Full-duplex local voice session integrating FishSession, tools, context, and harness."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from agent.context import (
    ContextConfig,
    ContextManager,
    DEFAULT_PROFILE_NAME,
    PRESETS,
    SPOKEN_COMPACTION_INSTRUCTION,
)
from agent.harness import HarnessState, VoiceHarness
from agent.voice_tools import ToolReply, build_tool_instructions
from audio.runtime import PhraseCache, as_pcm, first_phrase


def _tts_accepts_instruct(fn) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    params = sig.parameters
    return "instruct" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _extract_schemas(spec) -> dict[str, dict]:
    out = {}
    for item in spec or ():
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if (
            isinstance(fn, dict)
            and isinstance(fn.get("name"), str)
            and fn["name"]
            and isinstance(fn.get("parameters"), dict)
        ):
            out[fn["name"]] = fn["parameters"]
    return out


def _load_atd_events() -> tuple[str, str, str, set[str]]:
    try:
        from mlx_audio.vad.models.fish_atd.decode import (
            BACKCHANNEL,
            EAGER,
            END,
            RESUMED,
            SPEAK,
            TAKEN,
        )

        return (
            RESUMED,
            SPEAK,
            TAKEN,
            {BACKCHANNEL, EAGER, END, RESUMED, SPEAK, TAKEN},
        )
    except Exception:
        return (
            "RESUMED",
            "SPEAK",
            "TAKEN",
            {"BACKCHANNEL", "EAGER", "END", "RESUMED", "SPEAK", "TAKEN"},
        )


def _resolve_context(args, root: Path) -> ContextManager:
    env_raw = os.environ.get("RV_CONTEXT_CONFIG", "").strip()
    profile_path = None
    if env_raw:
        try:
            cfg = ContextConfig.from_dict(json.loads(env_raw))
        except (ValueError, TypeError):
            cfg = ContextConfig.load(root.parent / DEFAULT_PROFILE_NAME)
    else:
        profile_path = (
            None
            if (
                getattr(args, "smoke", False)
                or getattr(args, "prepare", False)
                or not hasattr(args, "no_trace")
            )
            else (root.parent / DEFAULT_PROFILE_NAME)
        )
        cfg = ContextConfig.load(root.parent / DEFAULT_PROFILE_NAME)

    overrides = cfg.to_dict()
    preset_override = getattr(args, "preset", None)
    if preset_override is not None:
        if preset_override not in PRESETS:
            raise ValueError(f"未知人设预设：{preset_override}")
        overrides["preset"] = preset_override
    max_ctx_override = getattr(args, "max_context_tokens", None)
    if max_ctx_override is not None:
        overrides["max_context_tokens"] = max_ctx_override
    if getattr(args, "no_trace", False):
        overrides["trace_enabled"] = False
    cfg = ContextConfig.from_dict(overrides)
    return ContextManager(cfg, profile_path=profile_path)


def _resolve_harness(
    args, context: ContextManager, root: Path, emit: Callable[..., Any]
) -> VoiceHarness:
    has_cli_flags = hasattr(args, "no_trace")
    want_trace = (
        has_cli_flags
        and context.config.trace_enabled
        and not getattr(args, "no_trace", False)
        and not getattr(args, "smoke", False)
        and not getattr(args, "prepare", False)
    )
    trace_dir = (root.parent / "traces") if want_trace else None
    return VoiceHarness(context, trace_dir=trace_dir, emit=emit)


def _resolve_memory_store(args):
    raw_memory_path = os.environ.get("RV_MEMORY_PATH", "").strip()
    if (
        not raw_memory_path
        or getattr(args, "smoke", False)
        or getattr(args, "prepare", False)
    ):
        return None
    try:
        from agent.memory import MemoryStore

        return MemoryStore(raw_memory_path)
    except Exception:
        return None


def _resolve_delegate_meta() -> dict[str, Any]:
    delegate_meta: dict[str, Any] = {
        "routing_mode": "smart",
        "enable_tools": True,
        "filler_enabled": True,
        "filler_text": "我想一下。",
    }
    raw_delegate_meta = os.environ.get("RV_DELEGATE_META", "").strip()
    if raw_delegate_meta:
        try:
            parsed_meta = json.loads(raw_delegate_meta)
            if isinstance(parsed_meta, dict):
                delegate_meta.update(parsed_meta)
        except (ValueError, TypeError):
            pass
    return delegate_meta


@dataclass(frozen=True)
class _SessionDeps:
    context: ContextManager
    harness: VoiceHarness
    memory_store: Any
    tools_spec: list[dict] | None
    tool_schemas: dict[str, dict]
    delegate_meta: dict[str, Any]
    tool_instructions: str
    initial_voice: str
    static_prompt: str
    thinker_model: Any
    tts_model: Any
    use_ssd_prefix: bool
    atd_resumed: str
    atd_speak: str
    atd_taken: str
    atd_events: set[str]
    emit: Callable[..., Any]
    mx: Any
    root: Path
    cache: Path
    key_for: Callable[[Path], str]


class LocalSessionMixin:
    """Mixin extending FishSession with tools, context compaction, prefix cache, and harness."""

    def __init__(self, *a, session_deps: _SessionDeps, **kw):
        super().__init__(*a, **kw)
        self.controls = None
        self.last_atd_sec = None
        self.context = session_deps.context
        self.harness = session_deps.harness
        self.memory_store = session_deps.memory_store
        self.tools_spec = (
            list(session_deps.tools_spec) if session_deps.tools_spec is not None else None
        )
        self._tool_schemas = dict(session_deps.tool_schemas)
        self._delegate_meta = dict(session_deps.delegate_meta)
        self._filler_speech = None
        self._tool_instructions = session_deps.tool_instructions
        self._voice_name = session_deps.initial_voice
        self._voice_cache_args = (None, None)
        self._active_tts_instruct = self._tts_instruct() or ""
        self._static_prompt = session_deps.static_prompt
        self._thinker_model = session_deps.thinker_model
        self._tts_model = session_deps.tts_model
        self._use_ssd_prefix = session_deps.use_ssd_prefix
        self._atd_resumed = session_deps.atd_resumed
        self._atd_speak = session_deps.atd_speak
        self._atd_taken = session_deps.atd_taken
        self._atd_events = session_deps.atd_events
        self._emit = session_deps.emit
        self._mx = session_deps.mx
        self._root = session_deps.root
        self._cache = session_deps.cache
        self._key_for = session_deps.key_for
        self._turn_commit_mono = None
        self._last_atd_event = None
        self._pending_auto_compact = False
        self._wrap_atd_step()

    def _wrap_atd_step(self) -> None:
        raw_step = self.atd.step

        def timed_step(*step_args, **step_kwargs):
            # Fish marks every committed turn as playing, including a silent
            # tool wait. Detect ordinary speech here, not just loud barge-ins.
            has_inflight = (
                self.output.has_audio_in_flight
                if hasattr(self.output, "has_audio_in_flight")
                else (self.output.first is not None)
            )
            has_dac = bool(getattr(self.output, "has_dac_clock", False))
            last_audio_end = float(
                getattr(self.output, "last_audio_end_mono", 0.0) or 0.0
            )
            echo_tail_clear = (not has_dac) or (
                time.monotonic() - last_audio_end >= 0.35
            )
            no_pending_speech = (
                self._filler_speech is None
                and self.speech is None
                and not self.text.strip()
            )
            waiting = (
                step_kwargs.get("playing")
                and isinstance(self.reply, ToolReply)
                and self.reply.in_tool_turn
                and no_pending_speech
                and (
                    (self.output.first is None and not has_inflight)
                    or (
                        self.reply.waiting_for_result
                        and not has_inflight
                        and echo_tail_clear
                    )
                )
            )
            if waiting:
                step_kwargs["playing"] = False
            t0 = time.monotonic()
            res = raw_step(*step_args, **step_kwargs)
            self.last_atd_sec = time.monotonic() - t0
            if waiting and res.decoded_token in (self._atd_speak, self._atd_resumed):
                # Reuse FishSession's normal interruption and pre-roll path.
                res.decoded_token = self._atd_taken
            if res is not None:
                self._last_atd_event = getattr(res, "decoded_token", None)
            return res

        self.atd.step = timed_step

    def _tts_instruct(self) -> str | None:
        ctx = getattr(self, "context", None)
        getter = getattr(ctx, "tts_instruct", None)
        if callable(getter):
            val = getter()
        else:
            preset = getattr(getattr(ctx, "config", None), "preset", "")
            val = PRESETS.get(preset, {}).get("tts_instruct", "")
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned:
                return cleaned
        return None

    def _raw_synthesize(self, text: str):
        inst = self._tts_instruct()
        tts = getattr(self, "tts", None)
        gen = getattr(tts, "generate", None)
        if callable(gen):
            kw = dict(
                text=text,
                stream=True,
                streaming_interval=0.1,
                verbose=False,
                reference_prompt=getattr(self, "reference", None),
            )
            if inst and _tts_accepts_instruct(gen):
                kw["instruct"] = inst
            return gen(**kw)
        return super()._synthesize(text)

    def make_phrase_cache(self, voice_audio=None, voice_text=None, tts_instruct=None):
        if not self._use_ssd_prefix:
            return PhraseCache()
        tts_model = self._tts_model
        s2_key = getattr(tts_model, "_s2_cache_key", None)
        if s2_key is None:
            from engines import s2 as s2_engine

            s2_key = s2_engine.s2_cache_key(self._root / "s2", slow_bits=8, fast_bits=8)
        if voice_audio is None:
            ref_voice_key = "default"
        else:
            if isinstance(voice_audio, (str, Path)):
                from mlx_audio.utils import load_audio

                voice_audio = load_audio(str(voice_audio), sample_rate=tts_model.sample_rate)
            ref_voice_key = hashlib.sha256(
                as_pcm(voice_audio).tobytes() + b"\0" + (voice_text or "").encode("utf-8")
            ).hexdigest()
        inst = (
            self._tts_instruct() or ""
            if tts_instruct is None
            else str(tts_instruct).strip()
        )
        phrase_ns = hashlib.sha256(
            json.dumps(
                [s2_key, ref_voice_key, tts_model.sample_rate, inst, "f32v1"],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return PhraseCache(
            directory=self._cache / "phrases",
            disk_budget=64 * 1024**2,
            namespace=phrase_ns,
        )

    def update_delegate_meta(self, meta) -> bool:
        if not isinstance(meta, dict):
            return False
        meta_updates = {k: v for k, v in meta.items() if k != "tools"}
        self._delegate_meta.update(meta_updates)
        tools_changed = False
        if "tools" in meta and isinstance(meta["tools"], list):
            new_tools_spec = list(meta["tools"])
            new_schemas = _extract_schemas(new_tools_spec)
            if (
                new_tools_spec != (self.tools_spec or [])
                or new_schemas != self._tool_schemas
            ):
                tools_changed = True
            self.tools_spec = new_tools_spec
            self._tool_schemas = new_schemas
        new_inst = (
            build_tool_instructions(
                list(self._tool_schemas),
                routing_mode=str(self._delegate_meta.get("routing_mode") or "smart"),
                expert_has_tools=bool(self._delegate_meta.get("enable_tools", True)),
            )
            if self._tool_schemas
            else ""
        )
        changed = tools_changed or (new_inst != self._tool_instructions)
        self._tool_instructions = new_inst
        return changed

    def _start_filler(self, name, _args) -> None:
        if (
            name != "ask_expert"
            or not self._delegate_meta.get("filler_enabled", True)
            or self._filler_speech is not None
            or self.phrases
            or self.speech is not None
            or self.text.strip()
        ):
            return
        filler = str(self._delegate_meta.get("filler_text") or "").strip()
        if not filler:
            return
        if hasattr(self.output, "set_waiting_tool"):
            self.output.set_waiting_tool(True)
        lru = getattr(self, "phrases_lru", None)
        try:
            self._filler_speech = (
                lru.play(filler, self._raw_synthesize)
                if lru is not None
                else self._raw_synthesize(filler)
            )
        except Exception:
            self._filler_speech = None
            if hasattr(self.output, "set_waiting_tool"):
                self.output.set_waiting_tool(False)

    def context_snapshot(self):
        voice_name = (
            self.controls.name
            if self.controls is not None and getattr(self.controls, "name", None)
            else self._voice_name
        )
        mem_stats = None
        if self.memory_store is not None:
            try:
                mem_stats = self.memory_store.stats()
            except Exception:
                mem_stats = None
        return self.context.snapshot(
            tools=self.tools_spec,
            tool_instructions=self._tool_instructions,
            voice=voice_name or "",
            memory_stats=mem_stats,
        )

    def _emit_context(self) -> None:
        self._emit("context", snapshot=self.context_snapshot())

    def _prime_input(self, *, use_prefix_cache: bool = True) -> None:
        static_len = 0
        total_prefix = len(getattr(self.input, "prefix", ()) or ())
        model = getattr(self.input, "model", None) or self._thinker_model
        if model is not None:
            try:
                from engines.prefix_cache import static_prefix_len

                static_len = static_prefix_len(
                    model,
                    self._static_prompt,
                    tools=self.tools_spec,
                    enable_thinking=False,
                )
            except Exception:
                static_len = 0

        if total_prefix > 0:
            static_toks = static_len if 0 < static_len <= total_prefix else total_prefix
            dynamic_toks = max(0, total_prefix - static_toks)
            self.context.set_token_usage(
                total_prefix,
                static_tokens=static_toks,
                dynamic_tokens=dynamic_toks,
            )
        elif static_len > 0:
            self.context.set_token_usage(
                max(self.context.context_tokens, static_len),
                static_tokens=static_len,
            )

        if use_prefix_cache and self._use_ssd_prefix:
            try:
                from engines.prefix_cache import prime

                result = prime(
                    self.input,
                    self._cache / "prefix",
                    self._key_for(self._root / "thinker"),
                    static_len=static_len if static_len > 0 else None,
                )
                self.context.prefix_cache_status = result
                print("系统提示缓存", result)
            except Exception as exc:
                self.context.prefix_cache_status = "fallback"
                print("跳过系统提示缓存，使用原生预填充。", exc)
        else:
            self.context.prefix_cache_status = (
                "disabled" if not self._use_ssd_prefix else "pending"
            )

    def rebuild_input(
        self, *, use_prefix_cache: bool = True, preserve_repeat_history: bool = True
    ):
        voice_name = (
            self.controls.name
            if self.controls is not None and getattr(self.controls, "name", None)
            else self._voice_name
        )
        new_static, new_history = self.context.build_session_inputs(
            tools=self.tools_spec,
            tool_instructions=self._tool_instructions,
            voice=voice_name or "",
        )
        thinker = getattr(self.input, "model", None) or self._thinker_model
        old_input = self.input
        prev_history = (
            list(getattr(old_input, "_recent_spoken_history", ()) or ())[-4:]
            if preserve_repeat_history and old_input is not None
            else []
        )
        if old_input is not None and hasattr(old_input, "close"):
            try:
                old_input.close()
            except Exception:
                pass

        kw = dict(
            system_prompt=new_static,
            enable_thinking=False,
            max_tokens=192,
            temperature=0.0,
        )
        if self.tools_spec:
            kw["tools"] = self.tools_spec
        if new_history:
            kw["history"] = new_history
        self.input = thinker.create_streaming_session(**kw)
        if prev_history and hasattr(self.input, "_recent_spoken_history"):
            self.input._recent_spoken_history = prev_history
        self._static_prompt = new_static
        new_instruct = self._tts_instruct() or ""
        if new_instruct != self._active_tts_instruct:
            self._active_tts_instruct = new_instruct
            maker = getattr(self, "make_phrase_cache", None)
            if callable(maker):
                voice_audio, voice_text = self._voice_cache_args
                self.phrases_lru = maker(
                    voice_audio, voice_text, tts_instruct=new_instruct
                )
            elif getattr(self, "phrases_lru", None) is not None:
                self.phrases_lru = PhraseCache()
        self._prime_input(use_prefix_cache=use_prefix_cache)
        self._emit_context()
        return self.input

    def compact_context(self, *, force: bool = False):
        busy = self.listening or self.playing or self.reply is not None
        if busy and not force:
            return None
        before_tokens = int(self.context.context_tokens)
        self.harness.transition(HarnessState.COMPACTING, reason="compact")
        model_summary = None
        summarizer = getattr(self.input, "summarize_context", None)
        if callable(summarizer):
            try:
                try:
                    candidate = summarizer(instruction=SPOKEN_COMPACTION_INSTRUCTION)
                except TypeError:
                    candidate = summarizer()
                if isinstance(candidate, str) and candidate.strip():
                    model_summary = candidate.strip()
            except Exception as exc:
                self.harness.record_error("summarize_context", exc)
        try:
            summary = self.context.compact(
                model_summary=model_summary,
                memory_store=self.memory_store,
                session_id=self.harness.trace_id,
            )
        except Exception as exc:
            if self.memory_store is None:
                raise
            self.harness.record_error("memory_archive", exc)
            summary = self.context.compact(model_summary=model_summary)
        self.rebuild_input(use_prefix_cache=True)
        after_tokens = int(self.context.context_tokens)
        self.harness.record_compaction(before_tokens, after_tokens, summary)
        self.harness.transition(HarnessState.IDLE, reason="compacted")
        return summary

    def reset_context(self) -> bool:
        if self.listening or self.playing or self.reply is not None:
            return False
        self.context.reset_session()
        self.rebuild_input(use_prefix_cache=True, preserve_repeat_history=False)
        self.harness.transition(HarnessState.IDLE, reason="reset")
        self._emit_context()
        self._emit("harness", snapshot=self.harness.snapshot())
        return True

    def feed(self, pcm) -> None:
        was_playing = self.playing
        feed_start = time.monotonic()
        self._last_atd_event = None
        super().feed(pcm)
        if self._tool_schemas and self.reply is not None and not isinstance(self.reply, ToolReply):
            self.reply = ToolReply(
                self.reply,
                self._tool_schemas,
                self._emit,
                max_steps=self.context.config.max_tool_steps,
                harness=self.harness,
                on_tool_dispatch=self._start_filler,
            )

        if self.listening and self.harness.current_turn is None:
            self.harness.begin_turn()
        if self.playing and not was_playing:
            if self.harness.current_turn is None:
                self.harness.begin_turn()
            self._turn_commit_mono = feed_start

        if self._last_atd_event in self._atd_events:
            self.harness.on_atd_event(str(self._last_atd_event))

        if self.playing:
            if isinstance(self.reply, ToolReply) and self.reply.call is not None:
                self.harness.transition(HarnessState.WAITING_TOOL, reason="tool_wait")
            else:
                self.harness.transition(HarnessState.SPEAKING, reason="end")
        elif self.reply is not None:
            self.harness.transition(HarnessState.DRAFTING, reason="eager")
        elif self.listening:
            self.harness.transition(HarnessState.LISTENING, reason="voice")
        elif self.harness.state != HarnessState.IDLE:
            self.harness.transition(HarnessState.IDLE)

    def _synthesize(self, text: str):
        if getattr(self, "phrases_lru", None) is None:
            return self._raw_synthesize(text)
        stream = self.phrases_lru.play(text, self._raw_synthesize)
        if self.controls is None:
            return stream
        return self.controls.capture(text, stream)

    def _stop(self, interrupted: bool = False) -> None:
        if self._filler_speech is not None:
            try:
                self._filler_speech.close()
            except Exception:
                pass
            self._filler_speech = None
        if hasattr(self.output, "set_waiting_tool"):
            self.output.set_waiting_tool(False)
        was_playing = self.playing
        completed = self.playing and not interrupted
        phrases_snapshot = list(self.phrases)
        first_audio = getattr(self.output, "first", None)
        commit_mono = self._turn_commit_mono
        played_snapshot = 0
        if was_playing:
            if hasattr(self.output, "lock") and hasattr(self.output, "_dac_progress"):
                with self.output.lock:
                    self.output._dac_progress()
                    played_snapshot = getattr(self.output, "played", 0)
            else:
                played_snapshot = getattr(self.output, "played", 0)
        if completed and self.controls is not None and self.controls.console:
            self._emit("reply", text="".join(t for _, t in self.phrases).strip())
        super()._stop(interrupted=interrupted)
        if self.controls is not None:
            self.controls.finish(completed)
        if was_playing:
            self._turn_commit_mono = None
            spoken = (
                "".join(t for _, t in phrases_snapshot)
                if not interrupted
                else "".join(t for end, t in phrases_snapshot if end <= played_snapshot)
            )
            ttfa_ms = (
                max(0.0, (first_audio - commit_mono) * 1000.0)
                if (first_audio is not None and commit_mono is not None)
                else None
            )
            raw_ctx_tokens = getattr(self.input, "context_tokens", None)
            turn_tokens = (
                int(raw_ctx_tokens)
                if (raw_ctx_tokens is not None and int(raw_ctx_tokens) > 0)
                else None
            )
            span_dict = self.harness.finish_turn(
                spoken=spoken,
                interrupted=interrupted,
                ttfa_ms=ttfa_ms,
                context_tokens=turn_tokens,
            )
            turn_tool_calls = (
                span_dict.get("tool_calls")
                if isinstance(span_dict, dict)
                and isinstance(span_dict.get("tool_calls"), list)
                else []
            )
            if self.memory_store is not None and (spoken.strip() or turn_tool_calls):
                try:
                    turn_id = (
                        (
                            span_dict.get("turn_id")
                            if isinstance(span_dict, dict)
                            else None
                        )
                        or getattr(self.harness, "turns", 0)
                        or self.context.turn_counter
                    )
                    self.memory_store.record_turn(
                        spoken=spoken,
                        session_id=self.harness.trace_id,
                        turn_id=int(turn_id),
                        interrupted=interrupted,
                        tool_calls=turn_tool_calls,
                    )
                except Exception:
                    pass
            needs_compact = (
                self.context.needs_compaction()
                or self.context.needs_spoken_hygiene_compaction()
            )
            if needs_compact:
                if (
                    not interrupted
                    and not self.listening
                    and not self.playing
                    and self.reply is None
                ):
                    self.compact_context()
                else:
                    self._pending_auto_compact = True
        else:
            if self.listening:
                self.harness.transition(HarnessState.LISTENING, reason="rollback")
            else:
                self.harness.transition(HarnessState.IDLE, reason="rollback")

    def warmup(self) -> None:
        from engines.atd import warm_preroll

        mx = self._mx
        warm_preroll(self.atd.model)
        detector = self.atd.model.create_streaming_session()
        detector.step(np.zeros(detector.samples_needed, np.float32))
        session = self.input.model.create_streaming_session(enable_thinking=False)
        session.feed(np.zeros(16320, np.float32))
        reply = session.draft()
        reply.step(max_decode_tokens=2)
        reply.cancel()
        stream = self._synthesize("你好。")
        try:
            mx.eval(next(stream).audio)
        finally:
            stream.close()
        codec = getattr(getattr(self, "tts", None), "codec", None)
        if codec is not None and hasattr(codec, "streaming_step"):
            n_cb = (
                getattr(getattr(self.tts, "_s2_engine", None), "num_codebooks", None)
                or getattr(getattr(self.tts, "model", None), "num_codebooks", 10)
            )
            for t_len in (2, 4):
                codec.reset_streaming_state()
                mx.eval(
                    codec.streaming_step(mx.zeros((1, n_cb, t_len), dtype=mx.int32))
                )
            codec.reset_streaming_state()
        detector.step(np.zeros(detector.samples_needed, np.float32))
        if self.seed is not None:
            mx.random.seed(self.seed)

    def advance(self):
        waiting_tool = False
        if isinstance(self.reply, ToolReply) and self.reply.call is not None:
            self.reply.wait(self.playing)
            waiting_tool = self.reply.call is not None
            if waiting_tool and hasattr(self.output, "set_waiting_tool"):
                has_pending = (
                    self._filler_speech is not None
                    or self.speech is not None
                    or bool(self.text.strip())
                )
                self.output.set_waiting_tool(True, flush=not has_pending)
        if self._filler_speech is not None:
            if self.output.buffered:
                return False
            try:
                chunk = next(self._filler_speech)
                self.output.enqueue(chunk.audio)
                if chunk.is_final_chunk:
                    self._filler_speech.close()
                    self._filler_speech = None
                    if (
                        waiting_tool
                        and self.speech is None
                        and not self.text.strip()
                        and hasattr(self.output, "set_waiting_tool")
                    ):
                        self.output.set_waiting_tool(True, flush=True)
                return True
            except StopIteration:
                self._filler_speech.close()
                self._filler_speech = None
                if (
                    waiting_tool
                    and self.speech is None
                    and not self.text.strip()
                    and hasattr(self.output, "set_waiting_tool")
                ):
                    self.output.set_waiting_tool(True, flush=True)
                return True
        if waiting_tool:
            if self.speech is not None:
                if self.output.buffered:
                    return False
                try:
                    chunk = next(self.speech)
                    self.output.enqueue(chunk.audio)
                    if chunk.is_final_chunk:
                        self.speech.close()
                        self.speech = None
                        self.phrases.append(
                            (self.output.written, self.current_phrase)
                        )
                        if (
                            not self.text.strip()
                            and hasattr(self.output, "set_waiting_tool")
                        ):
                            self.output.set_waiting_tool(True, flush=True)
                except StopIteration:
                    self.speech.close()
                    self.speech = None
                    self.phrases.append(
                        (self.output.written, self.current_phrase)
                    )
                    if (
                        not self.text.strip()
                        and hasattr(self.output, "set_waiting_tool")
                    ):
                        self.output.set_waiting_tool(True, flush=True)
                return True
            if self.text.strip():
                phrase = first_phrase(self.text, True)
                if phrase:
                    self.text = self.text[len(phrase) :]
                    if phrase.strip():
                        self.current_phrase = phrase
                        self.speech = self._synthesize(phrase.strip())
                    return True
            elif self.text:
                self.text = ""
            if hasattr(self.output, "set_waiting_tool"):
                self.output.set_waiting_tool(True, flush=True)
            return False
        if hasattr(self.output, "set_waiting_tool"):
            self.output.set_waiting_tool(False)
        if self.reply is None:
            if (
                self._pending_auto_compact
                and not self.listening
                and not self.playing
                and (
                    self.context.needs_compaction()
                    or self.context.needs_spoken_hygiene_compaction()
                )
            ):
                self._pending_auto_compact = False
                self.compact_context()
                return True
            if (
                not self.listening
                and not self.playing
                and hasattr(self.input, "prefill_pending")
            ):
                return bool(self.input.prefill_pending())
            return False
        if (
            self.playing
            and self.harness.state == HarnessState.RESUMING_TOOL
            and (self.speech is not None or self.text)
        ):
            self.harness.transition(HarnessState.SPEAKING, reason="tool_resumed")
        if self.speech is not None and self.output.buffered:
            cap = 512 if self.playing else 192
            if not self.reply.done and len(self.text) < cap:
                self.text += "".join(self.reply.step(max_decode_tokens=2))
                return True
            return False
        if not self.output.sealed and self.speech is None and not self.phrases:
            phrase = first_phrase(self.text, self.reply.done)
            if phrase:
                self.text = self.text[len(phrase) :]
                if phrase.strip():
                    self.current_phrase = phrase
                    self.speech = self._synthesize(phrase.strip())
                return True
            if self.reply.done:
                self.output.seal()
                return True
            self.text += "".join(self.reply.step(max_decode_tokens=2))
            return True
        return super().advance()

    def close(self) -> None:
        if self._filler_speech is not None:
            try:
                self._filler_speech.close()
            except Exception:
                pass
            self._filler_speech = None
        try:
            parent_close = getattr(super(), "close", None)
            if callable(parent_close):
                parent_close()
        finally:
            if self.memory_store is not None:
                try:
                    self.memory_store.close()
                except Exception:
                    pass


def create_session(
    models,
    out,
    args,
    tools=None,
    *,
    context=None,
    harness=None,
    memory_store=None,
    root: Path,
    cache: Path,
    key_for: Callable[[Path], str],
):
    from agent.controls import console_event
    from mlx_audio.sts.fish_realtime import FishSession
    import mlx.core as mx

    schemas = _extract_schemas(tools)
    atd_resumed, atd_speak, atd_taken, atd_events = _load_atd_events()
    if context is None:
        context = _resolve_context(args, root)
    if harness is None:
        harness = _resolve_harness(args, context, root, console_event)
    if memory_store is None:
        memory_store = _resolve_memory_store(args)

    delegate_meta = _resolve_delegate_meta()
    tool_instructions = (
        build_tool_instructions(
            list(schemas),
            routing_mode=str(delegate_meta.get("routing_mode") or "smart"),
            expert_has_tools=bool(delegate_meta.get("enable_tools", True)),
        )
        if schemas
        else ""
    )
    initial_voice = getattr(args, "voice", None) or ""
    static_prompt, initial_history = context.build_session_inputs(
        tools=tools,
        tool_instructions=tool_instructions,
        voice=initial_voice,
    )

    class LocalSession(LocalSessionMixin, FishSession):
        pass

    deps = _SessionDeps(
        context=context,
        harness=harness,
        memory_store=memory_store,
        tools_spec=tools,
        tool_schemas=schemas,
        delegate_meta=delegate_meta,
        tool_instructions=tool_instructions,
        initial_voice=initial_voice,
        static_prompt=static_prompt,
        thinker_model=models[0],
        tts_model=models[2],
        use_ssd_prefix=not getattr(args, "no_ssd", False),
        atd_resumed=atd_resumed,
        atd_speak=atd_speak,
        atd_taken=atd_taken,
        atd_events=atd_events,
        emit=console_event,
        mx=mx,
        root=root,
        cache=cache,
        key_for=key_for,
    )

    ref_audio = args.ref_audio
    if isinstance(ref_audio, str):
        from mlx_audio.utils import load_audio

        ref_audio = load_audio(ref_audio, sample_rate=models[2].sample_rate)

    session_kw = dict(
        system_prompt=static_prompt,
        tools=tools,
        ref_audio=ref_audio,
        ref_text=args.ref_text,
        eager=not args.no_eager,
        max_tokens=192,
        temperature=0.0,
    )
    if initial_history:
        session_kw["history"] = initial_history

    session = LocalSession(*models, out, session_deps=deps, **session_kw)
    harness.set_snapshot_provider(session.context_snapshot)
    print("预热 ATD、Thinker、S2 Pro…")
    session.warmup()
    session.controls = None

    session._voice_cache_args = (ref_audio, args.ref_text)
    session._active_tts_instruct = session._tts_instruct() or ""
    session.phrases_lru = session.make_phrase_cache(ref_audio, args.ref_text)
    session._prime_input(use_prefix_cache=not args.no_ssd)
    harness.start_session(voice=initial_voice, has_tools=bool(schemas))
    return session
