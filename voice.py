"""Fish Realtime1-Mini local voice loop. Model calls stay on one MLX owner thread."""

from __future__ import annotations
import gc
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import voice_library

from assets import ROOT, GIB, read_json, write_json, stamp
from bootstrap import args_for

CACHE = ROOT.parent / "cache"
PROMPT = (
    "你是一个实时语音助手。默认使用普通话，用户使用英语时可以用英语回答。"
    "先直接回答问题，第一句尽量简短。用自然口语，数字写成读音，不用 Markdown。"
)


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


def check():
    try:
        import mlx.core as mx
    except ImportError as e:
        raise RuntimeError(
            "MLX 无法初始化，请在本机 arm64 终端检查 Metal 设备。"
        ) from e

    if not mx.metal.is_available():
        raise RuntimeError("未检测到可用的 Metal，请从 Mac 的本地终端启动。")
    from importlib import import_module

    for name in (
        "sounddevice",
        "mlx_audio.stt.models.fish_omni",
        "mlx_audio.vad.models.fish_atd",
        "mlx_audio.tts.models.fish_qwen3_omni",
    ):
        import_module(name)
    adapter = import_module("mlx_audio.sts.fish_realtime")
    if not all(hasattr(adapter, k) for k in ("FishSession", "load_components")):
        raise RuntimeError("当前 MLX-Audio 缺少 Fish 语音适配器。")

    mx.eval(mx.ones(32).sum())
    print(f"Metal 就绪 · MLX {version('mlx')} · MLX-Audio {version('mlx-audio')}")


def key_for(src):
    identity = (
        read_json(src.parent / "ready.json")["revisions"]["thinker"],
        version("mlx-audio"),
        version("mlx"),
        version("mlx-lm"),
        "affine:4:g64:v1",
    )
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def usable(path, key):
    try:
        receipt = read_json(path / "complete.json")
        if not receipt or receipt["key"] != key or not receipt["files"]:
            return False
        return all(
            Path(f).name == f and stamp(path / f) == v
            for f, v in receipt["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_packed(model, src, target, key):
    from mlx_audio.lm.convert import save_model, save_config

    if target.exists() or shutil.disk_usage(CACHE).free < 40 * GIB:
        print("跳过 SSD 副本，保留系统空余空间或已有缓存。")
        return
    print("正在分片保存 4 位权重，后续可省去重复量化。")
    # A single committed generation. Temporary partial shards cannot be opened as a model.
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=".building-") as tmp:
        path = Path(tmp) / "packed"
        path.mkdir()
        for f in src.iterdir():
            if (
                f.is_file()
                and (
                    f.name in ("LICENSE", "NOTICE", "README.md")
                    or f.suffix in (".jinja", ".model", ".txt", ".json")
                )
                and f.name not in ("model.safetensors.index.json", "config.json")
            ):
                shutil.copyfile(f, path / f.name)
        config = read_json(src / "config.json")
        config["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}
        for name, layer in model.named_modules():
            if hasattr(layer, "scales") and hasattr(layer, "bits"):
                if layer.bits != 4 or layer.group_size != 64:
                    config["quantization"][name] = {
                        "bits": layer.bits,
                        "group_size": layer.group_size,
                        "mode": getattr(layer, "mode", "affine"),
                    }
        save_model(path, model)
        save_config(config, path / "config.json")
        receipt = dict(key=key, files={f.name: stamp(f) for f in path.iterdir()})
        write_json(path / "complete.json", receipt)
        path.rename(target)


def compact_model(src):
    info = read_json(src.parent / "revisions.json").get("thinker", {})
    if not info.get("local_conversion"):
        return False
    q = read_json(src / "config.json").get("quantization", {})
    if (
        info["local_conversion"] != "mlx-affine-4-g64"
        or q.get("bits") != 4
        or q.get("group_size") != 64
    ):
        raise RuntimeError("量化格式校验失败")
    return True


def _load_thinker(src, args, key):
    from mlx_audio import stt
    import mlx.core as mx

    path = CACHE / "thinker-q4"
    thinker = None
    if compact_model(src):
        print("正在直接加载已量化的本地 Thinker…")
        thinker = stt.load(str(src), strict=True)
    elif (
        not args.no_ssd and usable(path, key) and not (CACHE / ("skip-" + key)).exists()
    ):
        print("命中本地量化缓存，严格加载 Thinker…")
        try:
            thinker = stt.load(str(path), strict=True)
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            AttributeError,
        ) as exc:
            print(f"缓存加载失败，改用原始权重。{exc}")
            (CACHE / ("skip-" + key)).touch()
    if thinker is None:
        from mlx import nn
        from mlx_audio.convert import build_quant_predicate

        gc.collect()
        mx.clear_cache()
        print("开始逐层量化 Thinker 4 位…")
        thinker = stt.load(str(src), strict=True, lazy=True)
        nn.quantize(
            thinker,
            group_size=64,
            bits=4,
            class_predicate=build_quant_predicate(thinker),
        )
        for layer in thinker.language_model.model.layers:
            mx.eval(layer.parameters())
            mx.clear_cache()
        mx.eval(thinker.parameters())
        mx.clear_cache()
        if not args.no_ssd:
            try:
                CACHE.mkdir(mode=0o700, exist_ok=True)
                save_packed(thinker, src, path, key)
            except Exception as exc:
                print(f"未保存可选量化缓存，已加载的模型仍可使用。{exc}")
    return thinker


def load_all(args):
    import mlx.core as mx
    import atd_engine
    import s2_engine
    import thinker_engine

    wired = mx.device_info().get("max_recommended_working_set_size", 0)
    if wired:
        mx.set_wired_limit(wired)
    mx.set_cache_limit(2 * GIB)
    src, atd_dir, s2_dir = (ROOT / k for k in ("thinker", "atd", "s2"))
    revs = read_json(ROOT / "ready.json").get("revisions", {})
    key = key_for(src)
    cache_dir = None if args.no_ssd else CACHE
    if cache_dir is not None:
        cache_dir.mkdir(mode=0o700, exist_ok=True)

    started = time.monotonic()
    thinker = thinker_engine.optimize_thinker(
        _load_thinker(src, args, key),
        audio_encoder_bits=4,
        mtp_cache_dir=ROOT if (ROOT / "thinker-mtp/complete.json").is_file() else cache_dir,
    )
    atd = atd_engine.load_and_optimize_atd(
        atd_dir,
        cache_dir=cache_dir,
        use_ssd=not args.no_ssd,
        revision=revs.get("atd", ""),
    )
    s2 = s2_engine.load_s2_optimized(
        s2_dir,
        cache_dir=cache_dir,
        slow_bits=8,
        fast_bits=8,
    )
    mx.synchronize()
    mx.clear_cache()
    print(
        f"加载耗时 {time.monotonic() - started:.1f} 秒，MLX 活跃内存 {mx.get_active_memory() / GIB:.1f} GiB"
    )
    return (thinker, atd, s2)


def session_for(models, out, args, tools=None, *, context=None, harness=None):
    from context_manager import (
        ContextConfig,
        ContextManager,
        DEFAULT_PROFILE_NAME,
        PRESETS,
    )
    from voice_harness import HarnessState, VoiceHarness
    from voice_tools import INSTRUCTIONS, ToolReply, build_tool_instructions
    from voice_controls import console_event

    from mlx_audio.sts.fish_realtime import FishSession
    from runtime import PhraseCache, as_pcm, first_phrase
    import mlx.core as mx
    import numpy as np

    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in tools or ()}
    try:
        from mlx_audio.vad.models.fish_atd.decode import (
            BACKCHANNEL,
            EAGER,
            END,
            RESUMED,
            SPEAK,
            TAKEN,
        )

        atd_events = {BACKCHANNEL, EAGER, END, RESUMED, SPEAK, TAKEN}
    except Exception:
        RESUMED = "RESUMED"
        SPEAK = "SPEAK"
        TAKEN = "TAKEN"
        atd_events = {"BACKCHANNEL", "EAGER", "END", "RESUMED", "SPEAK", "TAKEN"}

    if context is None:
        env_raw = os.environ.get("RV_CONTEXT_CONFIG", "").strip()
        profile_path = None
        if env_raw:
            try:
                cfg = ContextConfig.from_dict(json.loads(env_raw))
            except (ValueError, TypeError):
                cfg = ContextConfig.load(ROOT.parent / DEFAULT_PROFILE_NAME)
        else:
            profile_path = (
                None
                if (
                    getattr(args, "smoke", False)
                    or getattr(args, "prepare", False)
                    or not hasattr(args, "no_trace")
                )
                else (ROOT.parent / DEFAULT_PROFILE_NAME)
            )
            cfg = ContextConfig.load(ROOT.parent / DEFAULT_PROFILE_NAME)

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
        context = ContextManager(cfg, profile_path=profile_path)

    if harness is None:
        has_cli_flags = hasattr(args, "no_trace")
        want_trace = (
            has_cli_flags
            and context.config.trace_enabled
            and not getattr(args, "no_trace", False)
            and not getattr(args, "smoke", False)
            and not getattr(args, "prepare", False)
        )
        trace_dir = (ROOT.parent / "traces") if want_trace else None
        harness = VoiceHarness(context, trace_dir=trace_dir, emit=console_event)

    delegate_meta = {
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

    class LocalSession(FishSession):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.controls = None
            self.last_atd_sec = None
            self.context = context
            self.harness = harness
            self.tools_spec = tools
            self._delegate_meta = dict(delegate_meta)
            self._filler_speech = None
            self._tool_instructions = tool_instructions
            self._voice_name = initial_voice
            self._voice_cache_args = (None, None)
            self._active_tts_instruct = self._tts_instruct() or ""
            self._static_prompt = static_prompt
            self._thinker_model = models[0]
            self._use_ssd_prefix = not getattr(args, "no_ssd", False)
            self._turn_commit_mono = None
            self._last_atd_event = None
            self._pending_auto_compact = False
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
                if waiting and res.decoded_token in (SPEAK, RESUMED):
                    # Reuse FishSession's normal interruption and pre-roll path.
                    res.decoded_token = TAKEN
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

        def update_delegate_meta(self, meta):
            if not isinstance(meta, dict):
                return False
            self._delegate_meta.update(meta)
            new_inst = (
                build_tool_instructions(
                    list(schemas),
                    routing_mode=str(self._delegate_meta.get("routing_mode") or "smart"),
                    expert_has_tools=bool(self._delegate_meta.get("enable_tools", True)),
                )
                if schemas
                else ""
            )
            changed = new_inst != self._tool_instructions
            self._tool_instructions = new_inst
            return changed

        def _start_filler(self, name, _args):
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
            return self.context.snapshot(
                tools=self.tools_spec,
                tool_instructions=self._tool_instructions,
                voice=voice_name or "",
            )

        def _emit_context(self):
            console_event("context", snapshot=self.context_snapshot())

        def _prime_input(self, *, use_prefix_cache=True):
            static_len = 0
            total_prefix = len(getattr(self.input, "prefix", ()) or ())
            model = getattr(self.input, "model", None) or self._thinker_model
            if model is not None:
                try:
                    from prefix import static_prefix_len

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
                    from prefix import prime

                    result = prime(
                        self.input,
                        CACHE / "prefix",
                        key_for(ROOT / "thinker"),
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

        def rebuild_input(self, *, use_prefix_cache=True):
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
            if self.tools_spec is not None:
                kw["tools"] = self.tools_spec
            if new_history:
                kw["history"] = new_history
            self.input = thinker.create_streaming_session(**kw)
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

        def compact_context(self, *, force=False):
            busy = self.listening or self.playing or self.reply is not None
            if busy and not force:
                return None
            before_tokens = int(self.context.context_tokens)
            self.harness.transition(HarnessState.COMPACTING, reason="compact")
            model_summary = None
            summarizer = getattr(self.input, "summarize_context", None)
            if callable(summarizer):
                try:
                    candidate = summarizer()
                    if isinstance(candidate, str) and candidate.strip():
                        model_summary = candidate.strip()
                except Exception as exc:
                    self.harness.record_error("summarize_context", exc)
            summary = self.context.compact(model_summary=model_summary)
            self.rebuild_input(use_prefix_cache=True)
            after_tokens = int(self.context.context_tokens)
            self.harness.record_compaction(before_tokens, after_tokens, summary)
            self.harness.transition(HarnessState.IDLE, reason="compacted")
            return summary

        def reset_context(self):
            if self.listening or self.playing or self.reply is not None:
                return False
            self.context.reset_session()
            self.rebuild_input(use_prefix_cache=True)
            self.harness.transition(HarnessState.IDLE, reason="reset")
            self._emit_context()
            console_event("harness", snapshot=self.harness.snapshot())
            return True

        def feed(self, pcm):
            was_playing = self.playing
            feed_start = time.monotonic()
            self._last_atd_event = None
            super().feed(pcm)
            if schemas and self.reply is not None and not isinstance(self.reply, ToolReply):
                self.reply = ToolReply(
                    self.reply,
                    schemas,
                    console_event,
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

            if self._last_atd_event in atd_events:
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

        def _synthesize(self, text):
            if getattr(self, "phrases_lru", None) is None:
                return self._raw_synthesize(text)
            stream = self.phrases_lru.play(text, self._raw_synthesize)
            if self.controls is None:
                return stream
            return self.controls.capture(text, stream)

        def _stop(self, interrupted=False):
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
                console_event("reply", text="".join(t for _, t in self.phrases).strip())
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
                self.harness.finish_turn(
                    spoken=spoken,
                    interrupted=interrupted,
                    ttfa_ms=ttfa_ms,
                    context_tokens=turn_tokens,
                )
                if self.context.needs_compaction():
                    if not interrupted and not self.listening and not self.playing and self.reply is None:
                        self.compact_context()
                    else:
                        self._pending_auto_compact = True
            else:
                if self.listening:
                    self.harness.transition(HarnessState.LISTENING, reason="rollback")
                else:
                    self.harness.transition(HarnessState.IDLE, reason="rollback")

        def warmup(self):
            import atd_engine

            atd_engine.warm_preroll(self.atd.model)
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
                    and self.context.needs_compaction()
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

    session = LocalSession(*models, out, **session_kw)
    harness.set_snapshot_provider(session.context_snapshot)
    print("预热 ATD、Thinker、S2 Pro…")
    session.warmup()
    session.controls = None

    def _make_phrase_cache(voice_audio=None, voice_text=None, tts_instruct=None):
        if args.no_ssd:
            return PhraseCache()
        s2_key = getattr(models[2], "_s2_cache_key", None)
        if s2_key is None:
            import s2_engine

            s2_key = s2_engine.s2_cache_key(ROOT / "s2", slow_bits=8, fast_bits=8)
        if voice_audio is None:
            ref_voice_key = "default"
        else:
            if isinstance(voice_audio, (str, Path)):
                from mlx_audio.utils import load_audio

                voice_audio = load_audio(str(voice_audio), sample_rate=models[2].sample_rate)
            ref_voice_key = hashlib.sha256(
                as_pcm(voice_audio).tobytes() + b"\0" + (voice_text or "").encode("utf-8")
            ).hexdigest()
        inst = (
            session._tts_instruct() or ""
            if tts_instruct is None
            else str(tts_instruct).strip()
        )
        phrase_ns = hashlib.sha256(
            json.dumps(
                [s2_key, ref_voice_key, models[2].sample_rate, inst, "f32v1"],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return PhraseCache(
            directory=CACHE / "phrases",
            disk_budget=64 * 1024**2,
            namespace=phrase_ns,
        )

    session._voice_cache_args = (ref_audio, args.ref_text)
    session._active_tts_instruct = session._tts_instruct() or ""
    session.make_phrase_cache = _make_phrase_cache
    session.phrases_lru = _make_phrase_cache(ref_audio, args.ref_text)
    session._prime_input(use_prefix_cache=not args.no_ssd)
    harness.start_session(voice=initial_voice, has_tools=bool(schemas))
    return session


def native(args):
    if read_json(ROOT / "ready.json").get("bundle"):
        raise SystemExit("量化版 ATD 需要项目内置引擎，请去掉 --native。")
    opts = [
        sys.executable,
        "-m",
        "mlx_audio.sts.live",
        "--model",
        str(ROOT / "thinker"),
        *([] if compact_model(ROOT / "thinker") else ["--thinker-bits", "4"]),
        "--vad-model",
        str(ROOT / "atd"),
        "--tts-model",
        str(ROOT / "s2"),
        "--system-prompt",
        PROMPT,
        "--playback-buffer",
        str(args.buffer),
    ]
    if args.no_eager:
        opts += ["--no-eager"]
    for k in ("ref_audio", "ref_text", "input_device", "output_device"):
        if getattr(args, k) is not None:
            opts += ["--" + k.replace("_", "-"), str(getattr(args, k))]
    os.execv(sys.executable, opts)


def test_question(session):
    """Use macOS speech, falling back to an in-memory independent S2 prompt."""
    import numpy as np
    import wave
    from runtime import IN_RATE, OUT_RATE, as_pcm

    try:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "question.aiff"
            wav = Path(tmp) / "question.wav"
            subprocess.run(
                ["/usr/bin/say", "-o", str(clip), "What is two plus two?"],
                check=True,
                timeout=20,
            )
            subprocess.run(
                [
                    "/usr/bin/afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(clip),
                    str(wav),
                ],
                check=True,
                timeout=15,
            )
            with wave.open(str(wav)) as f:
                if (f.getsampwidth(), f.getnchannels(), f.getframerate()) == (
                    2,
                    1,
                    IN_RATE,
                ):
                    data = (
                        np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
                            np.float32
                        )
                        / 32768
                    )
                    if data.size and np.max(abs(data)) > 1e-5:
                        return data
    except (OSError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
        print(f"系统测试语音不可用。{exc}")
    from scipy.signal import resample_poly

    print("系统测试语音为空或不可用，改用本地 S2 Pro 合成提问。")
    parts = [
        as_pcm(item.audio)
        for item in session.tts.generate(
            text="请告诉我，二加二等于几？", stream=False, verbose=False
        )
    ]
    if not parts:
        raise RuntimeError("S2 Pro 没有生成测试语音")
    data = resample_poly(np.concatenate(parts), IN_RATE, OUT_RATE).astype(np.float32)
    if not data.size or not np.isfinite(data).all() or np.max(abs(data)) < 1e-5:
        raise RuntimeError("S2 Pro 生成的测试语音无效")
    return data


def smoke(session, out, policy, *, samples=None, timeout=45):
    """Exercise real endpoints and capture output in RAM only, without opening any device."""
    import numpy as np
    from runtime import IN_RATE, OUT_RATE

    pcm = test_question(session) if samples is None else samples
    pcm = np.pad(pcm, (IN_RATE, IN_RATE * 8))
    dest = np.empty(OUT_RATE // 100, np.float32)
    peak = 0
    count = 0
    i = 0
    start = time.monotonic()
    tick = 0
    while time.monotonic() - start < timeout:
        elapsed = time.monotonic() - start
        n = session.atd.samples_needed
        if i + n <= pcm.size and (i + n) / IN_RATE <= elapsed:
            policy.feed(session, pcm[i : i + n])
            i += n
        elif tick <= elapsed:
            count += out.pull(dest)
            peak = max(peak, float(np.max(np.abs(dest))))
            tick += 0.01
            policy.sample(out)
        elif not session.advance():
            time.sleep(0.002)
        if policy.commits and not session.playing and session.reply is None:
            break
        if i + n > pcm.size and not policy.commits:
            break
    if (
        not policy.commits
        or not policy.ttfa
        or count < OUT_RATE // 10
        or peak < 1e-5
        or session.playing
        or session.reply is not None
    ):
        raise RuntimeError("实测未取得有效语音，检查 ATD 识别、语言和模型版本。")
    print(f"整链路自测产生 {count / OUT_RATE:.2f} 秒非静音回复，未保存或播放。")


def live(session, out, policy, args):
    if not args.no_aec:
        from fish_aec import live as live_with_aec

        return live_with_aec(session, out, policy, args)

    from audio_devices import live as live_without_aec

    return live_without_aec(session, out, policy, args)


def main():
    if sys.argv[1:] == ["--check"]:
        check()
        return
    args = args_for(sys.argv[1:])
    if getattr(args, "harness", None) is not None:
        import harness_eval

        raise SystemExit(harness_eval.main(["--suite", args.harness]))
    if voice_library.manage(args):
        return
    try:
        selected = voice_library.select_voice(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"无法加载音色 · {exc}") from exc
    print(f"当前音色 · {selected or '临时参考'}")
    if args.native:
        native(args)
    import mlx.core as mx
    from runtime import AudioOut, Policy, OUT_RATE

    if args.preview_voice is not None:
        from s2_engine import load_s2_optimized
        from voice_controls import preview

        tts = load_s2_optimized(
            ROOT / "s2",
            cache_dir=None if args.no_ssd else CACHE,
            slow_bits=8,
            fast_bits=8,
        )
        preview(tts, args)
        return
    models = load_all(args)
    if models[2].sample_rate != OUT_RATE:
        raise RuntimeError("S2 Pro 采样率与预期 44100 Hz 不一致")
    policy = Policy(not args.no_eager)
    out = AudioOut(args.buffer)
    tools = None
    if os.environ.get("REALTIME_CONSOLE") == "1" and not (args.prepare or args.smoke):
        tools = json.loads(os.environ.pop("RV_TOOL_SCHEMAS", "[]"))
    session = session_for(models, out, args, tools)
    try:
        if args.prepare:
            print("三模型加载、预热成功。下次可用 --offline。")
        elif args.smoke:
            smoke(session, out, policy)
        else:
            from voice_controls import VoiceControls

            if args.voice is not None:
                voice_library.remember(selected)
            if sys.stdin and (sys.stdin.isatty() or os.environ.get("REALTIME_CONSOLE") == "1"):
                session.controls = VoiceControls(selected)
                print(
                    "终端命令 · /voices 列表 · /voice 名称 切换 · /save-voice 名称 · "
                    "/context 上下文 · /compact 压缩 · /reset 重置 · /preset · /memory"
                )
            live(session, out, policy, args)
    except KeyboardInterrupt:
        print("\n停止聆听。")
    finally:
        session.close()
        mx.synchronize()
        mx.set_wired_limit(0)
        cache = session.phrases_lru
        summary = {
            "turns": policy.commits,
            "drafts": policy.proposed,
            "accepted": policy.accepted,
            "discarded": policy.discarded,
            "interruptions": policy.interrupts,
            "cache_hits": cache.hits,
            "ssd_cache_hits": cache.ssd_hits,
            "cache_misses": cache.misses,
            "underflows": out.underflows,
            "peak_gib": round(mx.get_peak_memory() / GIB, 2),
            "confirmed_to_output_ms": list(policy.ttfa),
        }
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
