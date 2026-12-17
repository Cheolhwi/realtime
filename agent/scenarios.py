"""Deterministic CPU-only voice agent evaluation scenarios and virtual rig.

Wires the real ``voice.session_for``, ``ContextManager``, ``VoiceHarness``,
``ToolReply``, ``VoiceControls``, ``Studio``, ``ToolManager``, ``Policy``,
``AudioOut``, and installed ``FishSession`` without requiring Metal GPU,
microphone, speaker, or public network access.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
from typing import Any, Callable
from unittest.mock import patch

import numpy as np


_XML_TAG_RE = re.compile(r"</?(?:tool_call|function|parameter)\b")
_URL_RE = re.compile(r"https?://\S+")


def tool_block(name: str, **params: Any) -> str:
    """Format a Fish XML tool-call block."""
    parts = [f"<tool_call>\n<function={name}>"]
    for key, val in params.items():
        rendered = (
            val
            if isinstance(val, str)
            else json.dumps(val, ensure_ascii=False, separators=(",", ":"))
        )
        parts.append(f"<parameter={key}>\n{rendered}\n</parameter>")
    parts.append("</function>\n</tool_call>")
    return "\n".join(parts)


def assert_clean_speech(text: str, *, allow_empty: bool = False) -> None:
    """Assert spoken text contains no leaked tool XML tags or raw URLs."""
    if not allow_empty and not text.strip():
        raise AssertionError("Expected non-empty spoken output")
    if _XML_TAG_RE.search(text):
        raise AssertionError(f"Leaked XML tag in spoken text: {text!r}")
    if _URL_RE.search(text):
        raise AssertionError(f"Leaked URL in spoken text: {text!r}")


class _StdinSink:
    """Thread-safe line buffer emulating Studio's child stdin pipe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf = ""
        self._lines: deque[str] = deque()
        self.history: list[str] = []
        self.closed = False

    def write(self, data: str) -> int:
        with self._lock:
            self._buf += data
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._lines.append(line)
                self.history.append(line)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def pop_lines(self) -> list[str]:
        with self._lock:
            lines = list(self._lines)
            self._lines.clear()
            return lines

    def getvalue(self) -> str:
        with self._lock:
            joined = "\n".join(self.history)
            if self.history:
                joined += "\n"
            return joined + self._buf


def _fake_tokenize(text: str, base: int = 100) -> list[int]:
    """Deterministic BPE-like pseudo-tokenization (~6 UTF-8 bytes per token)."""
    if not text:
        return []
    encoded = text.encode("utf-8")
    step = 6
    out: list[int] = []
    # Cap at 96 chunks so synthetic prompts stay realistic (~50-250 tokens)
    # while remaining sensitive to content changes.
    for i in range(0, min(len(encoded), step * 96), step):
        chunk = encoded[i : i + step]
        h = 0
        for b in chunk:
            h = (h * 131 + b) % 900
        out.append(base + h)
    # Mix full length + tail bytes into a final token so edits beyond the cap still alter tokens.
    tail_hash = len(encoded) % 900
    for b in encoded[-16:]:
        tail_hash = (tail_hash * 37 + b) % 900
    out.append(base + tail_hash)
    return out


class ScriptedDraft:
    """Deterministic draft double compatible with FishSession and ToolReply."""

    def __init__(
        self,
        script: Any,
        *,
        stream: ScriptedStream,
        context_tokens: int,
    ) -> None:
        self.stream = stream
        self.context_tokens = int(context_tokens)
        self.generation_tokens = 0
        self.done = False
        self.cancelled = False
        self.resumed_calls: list[tuple[str, dict, list[tuple[str, dict]] | None]] = []
        self._step_index = 0
        if callable(script):
            self._callback = script
            self._steps: list[str] = []
            self.content = str(script(0, None, None, None))
        elif isinstance(script, (list, tuple)):
            self._callback = None
            self._steps = [str(s) for s in script]
            self.content = self._steps[0] if self._steps else ""
        else:
            self._callback = None
            self._steps = [str(script)]
            self.content = str(script)
        self.done = not self.content

    def step(self, max_decode_tokens: int = 2) -> list[str]:
        if self.done:
            return []
        take = max(1, int(max_decode_tokens))
        chunk = self.content[:take]
        self.content = self.content[take:]
        self.generation_tokens += len(chunk)
        self.context_tokens += len(chunk)
        self.done = not self.content
        return [chunk] if chunk else []

    def resume_tool(
        self,
        block: str,
        result: dict,
        *,
        history_exchanges: list[tuple[str, dict]] | None = None,
    ) -> None:
        hist_copy = list(history_exchanges) if history_exchanges is not None else None
        record = (block, result, hist_copy)
        self.resumed_calls.append(record)
        self.stream.thinker.resumed_calls.append(record)
        self._step_index += 1
        if self._callback is not None:
            next_text = str(self._callback(self._step_index, block, result, hist_copy))
        elif self._step_index < len(self._steps):
            next_text = self._steps[self._step_index]
        else:
            next_text = "工具查询完成。"
        self.content = next_text
        self.context_tokens += 48
        self.done = not self.content

    def cancel(self) -> None:
        self.cancelled = True
        self.done = True

    def next_turn(self, spoken: str) -> ScriptedStream:
        self.stream.thinker.spoken_turns.append(spoken)
        new_tokens = self.context_tokens + max(len(spoken), 1)
        return self.stream.clone_next(context_tokens=new_tokens)


class ScriptedStream:
    """Deterministic streaming Thinker session double with token & summary tracking."""

    def __init__(
        self,
        thinker: ScriptedThinker,
        *,
        system_prompt: str = "",
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        is_warmup: bool = False,
        context_tokens: int | None = None,
    ) -> None:
        self.thinker = thinker
        self.model = thinker
        self.system_prompt = system_prompt or ""
        self.history = list(history) if history else []
        self.tools = list(tools) if tools else None
        self.is_warmup = is_warmup
        self.prefix = thinker._prompt(None, self.system_prompt, self.history, self.tools, False)[0]
        self.prompt_tokens = len(self.prefix)
        self.context_tokens = (
            int(context_tokens) if context_tokens is not None else len(self.prefix)
        )
        self.fed_chunks: list[Any] = []
        self._closed = False

    def feed(self, pcm: Any) -> None:
        self.fed_chunks.append(pcm)

    def step(self) -> None:
        pass

    def prefill_pending(self) -> bool:
        return False

    def draft(self) -> ScriptedDraft:
        if self.is_warmup:
            return ScriptedDraft("预热。", stream=self, context_tokens=self.context_tokens)
        script = self.thinker.pop_turn()
        return ScriptedDraft(
            script,
            stream=self,
            context_tokens=self.context_tokens + self.thinker.tokens_per_turn,
        )

    def clone_next(self, *, context_tokens: int) -> ScriptedStream:
        return ScriptedStream(
            self.thinker,
            system_prompt=self.system_prompt,
            history=self.history,
            tools=self.tools,
            is_warmup=False,
            context_tokens=context_tokens,
        )

    def summarize_context(
        self, instruction: str | None = None, *, max_tokens: int = 160
    ) -> str:
        self.thinker.summarize_calls += 1
        if self.thinker.summarize_error is not None:
            raise self.thinker.summarize_error
        if self.thinker.summarize_fn is not None:
            return str(self.thinker.summarize_fn(instruction, max_tokens))
        return self.thinker.fixed_summary

    def close(self) -> None:
        self._closed = True


class ScriptedThinker:
    """Mock Thinker model that scripts turns and exposes cache-stable _prompt()."""

    def __init__(
        self,
        turns: list[Any] | None = None,
        *,
        tokens_per_turn: int = 80,
        default_reply: str = "好的，明白了。",
        fixed_summary: str = "",
        summarize_error: Exception | None = None,
        summarize_fn: Callable[[str | None, int], str] | None = None,
    ) -> None:
        self.turns: deque[Any] = deque(turns or [])
        self.tokens_per_turn = int(tokens_per_turn)
        self.default_reply = default_reply
        self.fixed_summary = fixed_summary
        self.summarize_error = summarize_error
        self.summarize_fn = summarize_fn
        self.created_sessions: list[ScriptedStream] = []
        self.spoken_turns: list[str] = []
        self.resumed_calls: list[tuple[str, dict, list[tuple[str, dict]] | None]] = []
        self.summarize_calls = 0

    def push_turns(self, *scripts: Any) -> None:
        self.turns.extend(scripts)

    def pop_turn(self) -> Any:
        if self.turns:
            return self.turns.popleft()
        return self.default_reply

    def _prompt(
        self,
        audio: Any = None,
        system_prompt: str | None = None,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
    ) -> tuple[list[int], list[int]]:
        # Mirrors the real Fish tokenizer property: [system(static, tools)] produces
        # an identical leading token prefix regardless of dynamic history contents.
        tool_sig = (
            json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if tools
            else ""
        )
        static_tokens = [1, 2] + _fake_tokenize(system_prompt or "", base=100)
        if tool_sig:
            static_tokens += [3] + _fake_tokenize(tool_sig, base=1100)
        static_tokens.append(4)  # end of system turn

        dynamic_tokens: list[int] = []
        for msg in history or ():
            dynamic_tokens.append(5 if msg.get("role") == "user" else 6)
            dynamic_tokens.extend(_fake_tokenize(str(msg.get("content", "")), base=2100))
            dynamic_tokens.append(7)
        return static_tokens + dynamic_tokens, [8, 9]

    def create_streaming_session(
        self,
        *,
        system_prompt: str | None = None,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> ScriptedStream:
        is_warmup = system_prompt is None
        stream = ScriptedStream(
            self,
            system_prompt=system_prompt or "",
            history=history,
            tools=tools,
            is_warmup=is_warmup,
        )
        if not is_warmup:
            self.created_sessions.append(stream)
        return stream


class VirtualVoiceRig:
    """End-to-end deterministic offline rig wiring the real voice stack."""

    def __init__(
        self,
        turns: list[Any] | None = None,
        *,
        config: Any | None = None,
        tokens_per_turn: int = 80,
        fixed_summary: str = "",
        summarize_error: Exception | None = None,
        enable_trace_dir: bool = True,
        no_eager: bool = False,
        enable_tools: bool = True,
        buffer_sec: float = 0.01,
        phrase_chunks: int = 2,
        chunk_samples: int = 512,
        studio_setup: Callable[[Any, Path], None] | None = None,
    ) -> None:
        self._stack = ExitStack()
        self._tmpdir = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        self.trace_dir = (self._tmpdir / "traces") if enable_trace_dir else None
        self.policy_path = self._tmpdir / "tool_policies.local.json"
        self.context_path = self._tmpdir / "context_profile.local.json"
        self.delegate_path = self._tmpdir / "delegate.local.json"
        self.events_lock = threading.Lock()
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.tts_calls: list[str] = []
        self.audio_samples_played = 0

        from console_server import Studio
        from agent.context import ContextConfig, ContextManager
        from audio.runtime import AudioOut, Policy
        import voice
        from agent.controls import VoiceControls
        from agent.harness import VoiceHarness

        cfg = config if config is not None else ContextConfig()
        self.context = ContextManager(cfg, profile_path=self.context_path)
        self.studio = self._create_studio(Studio)
        self._stack.callback(self.studio.manager.close)
        if hasattr(self.studio, "context"):
            self.studio.context = self.context
        if studio_setup is not None:
            studio_setup(self.studio, self._tmpdir)
        self.stdin_sink = _StdinSink()
        self.studio.child = NS(stdin=self.stdin_sink)
        self.studio.state["phase"] = "listening"

        self.harness = VoiceHarness(
            self.context,
            trace_dir=self.trace_dir if self.context.config.trace_enabled else None,
            emit=self._emit,
        )

        self.thinker = ScriptedThinker(
            turns=turns,
            tokens_per_turn=tokens_per_turn,
            fixed_summary=fixed_summary,
            summarize_error=summarize_error,
        )

        def detect(pcm: Any, *, playing: bool = False) -> Any:
            detector.was_playing = playing
            detector.events_seen.append((pcm, playing))
            return NS(decoded_token=pcm, t_end_s=0.0)

        detector = NS(
            samples_needed=4,
            step=detect,
            was_playing=False,
            events_seen=[],
        )
        detector.model = NS(create_streaming_session=lambda: detector)
        self.detector = detector

        def synth(*, text: str = "", **kwargs: Any):
            self.tts_calls.append(text)
            for idx in range(phrase_chunks):
                yield NS(
                    audio=np.full(chunk_samples, 0.25, dtype=np.float32),
                    is_final_chunk=(idx == phrase_chunks - 1),
                )

        self.tts = NS(sample_rate=44100, generate=synth)
        self.out = AudioOut(buffer_sec)
        self.policy = Policy(enabled=not no_eager)
        self.tools = self.studio.manager.schemas() if enable_tools else None

        self._stack.enter_context(patch.dict(os.environ, REALTIME_CONSOLE="1"))
        self._stack.enter_context(patch("agent.controls.console_event", self._emit))
        if hasattr(voice, "console_event"):
            self._stack.enter_context(patch.object(voice, "console_event", self._emit))

        self.session = self._build_session(voice, no_eager=no_eager)
        self._stack.callback(self.session.close)
        self.controls = VoiceControls("off")
        self.controls.terminal = None
        self.session.controls = self.controls

    def _create_studio(self, studio_cls: Any) -> Any:
        import inspect

        params = inspect.signature(studio_cls.__init__).parameters
        kwargs: dict[str, Any] = {"policy_path": self.policy_path}
        if "context_path" in params:
            kwargs["context_path"] = self.context_path
        if "delegate_path" in params:
            kwargs["delegate_path"] = self.delegate_path
        return studio_cls(**kwargs)

    def _build_session(self, voice_mod: Any, *, no_eager: bool) -> Any:
        package = find_spec("mlx_audio")
        if not package or not package.origin:
            raise RuntimeError("mlx_audio package is required for VirtualVoiceRig")
        mod_name = "mlx_audio.sts.fish_realtime"
        path = Path(package.origin).parent / "sts" / "fish_realtime.py"
        spec = spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load fish_realtime from {path}")
        rt = module_from_spec(spec)
        events = "TAKEN BACKCHANNEL RESUMED END EAGER SPEAK".split()
        fake_modules = {
            mod_name: rt,
            "mlx.core": NS(
                eval=lambda *_: None,
                random=NS(seed=lambda *_: None),
            ),
            "engines.atd": NS(warm_preroll=lambda *_: None),
            "mlx_audio.vad.models.fish_atd.decode": NS(**{k: k for k in events}),
        }
        args = NS(
            ref_audio=None,
            ref_text=None,
            no_eager=no_eager,
            no_ssd=True,
            voice="off",
            preset=None,
            max_context_tokens=None,
            no_trace=self.trace_dir is None,
        )
        models = (self.thinker, self.detector.model, self.tts)
        with patch.dict(sys.modules, fake_modules):
            spec.loader.exec_module(rt)
            return voice_mod.session_for(
                models,
                self.out,
                args,
                self.tools,
                context=self.context,
                harness=self.harness,
            )

    def _emit(self, kind: str, **fields: Any) -> None:
        with self.events_lock:
            self.events.append((kind, fields))
        payload = self.studio.prefix + json.dumps(
            dict(event=kind, **fields), ensure_ascii=False
        )
        self.studio.line(payload)

    def feed_event(self, event: str) -> None:
        self.policy.feed(self.session, event)
        if self.session.playing:
            self.studio.state["phase"] = "speaking"
        elif self.session.listening:
            self.studio.state["phase"] = "hearing"
        else:
            self.studio.state["phase"] = "listening"

    def pump_ipc(self) -> list[str]:
        processed: list[str] = []
        for line in self.stdin_sink.pop_lines():
            self.controls.command(self.session, line)
            processed.append(line)
        self.controls.poll(self.session)
        return processed

    def run_command(self, line: str) -> None:
        self.controls.command(self.session, line)
        self.controls.poll(self.session)

    def pull_audio(self, frames: int = 512) -> int:
        buf = np.empty(frames, dtype=np.float32)
        n = self.out.pull(buf)
        self.audio_samples_played += n
        self.policy.sample(self.out)
        return n

    def advance_once(self, *, pull_audio: bool = True, pull_frames: int = 512) -> bool:
        self.pump_ipc()
        progressed = bool(self.session.advance())
        if pull_audio and self.session.playing and (
            self.out.sealed or self.out.pending >= pull_frames
        ):
            self.pull_audio(pull_frames)
        self.pump_ipc()
        return progressed

    def drive_until_idle(
        self,
        *,
        max_steps: int = 400,
        pull_audio: bool = True,
        wait_tools_timeout: float = 3.0,
    ) -> int:
        from agent.voice_tools import ToolReply

        steps = 0
        deadline = time.monotonic() + wait_tools_timeout
        while steps < max_steps:
            steps += 1
            progressed = self.advance_once(pull_audio=pull_audio)
            if self.session.reply is None and not self.session.playing:
                self.pump_ipc()
                return steps
            if not progressed:
                # If a tool job is executing asynchronously in ToolManager, yield briefly.
                waiting_tool = (
                    isinstance(self.session.reply, ToolReply)
                    and self.session.reply.request is not None
                )
                if waiting_tool:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Timed out waiting for async tool result")
                    time.sleep(0.01)
                    continue
                if pull_audio and self.session.playing:
                    if self.pull_audio(1024) > 0:
                        continue
                if self.session.reply is None and not self.session.playing:
                    return steps
                if time.monotonic() > deadline:
                    raise TimeoutError("Session did not reach idle within timeout")
                time.sleep(0.005)
        raise RuntimeError(f"Session failed to reach idle within {max_steps} steps")

    def run_turn(
        self,
        *,
        eager: bool = False,
        wait_tools_timeout: float = 3.0,
    ) -> str:
        self.feed_event("TAKEN")
        if eager:
            self.feed_event("EAGER")
            for _ in range(10):
                self.advance_once(pull_audio=False)
        self.feed_event("END")
        self.drive_until_idle(wait_tools_timeout=wait_tools_timeout)
        return self.thinker.spoken_turns[-1] if self.thinker.spoken_turns else ""

    def events_of(self, kind: str) -> list[dict[str, Any]]:
        with self.events_lock:
            return [fields for k, fields in self.events if k == kind]

    def trace_files(self) -> list[Path]:
        if self.trace_dir is None or not self.trace_dir.exists():
            return []
        return sorted(self.trace_dir.glob("*.jsonl"))

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> VirtualVoiceRig:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    category: str
    fn: Callable[[], dict[str, Any]]


# ---------------------------------------------------------------------------
# Offline deterministic weather / search HTTP fixtures
# ---------------------------------------------------------------------------

def _weather_payloads(city: str = "上海", temp: int = 11, code: int = 0) -> list[str]:
    geo = {"results": [{"name": city, "latitude": 31.23, "longitude": 121.47}]}
    forecast = {
        "current": {
            "time": "2026-12-16T12:00",
            "temperature_2m": temp,
            "weather_code": code,
        },
        "daily": {
            "time": ["2026-12-16", "2026-12-17"],
            "weather_code": [code, 1],
            "temperature_2m_max": [temp + 3, temp + 4],
            "temperature_2m_min": [temp - 4, temp - 3],
            "precipitation_probability_max": [10, 20],
        },
    }
    return [json.dumps(geo, ensure_ascii=False), json.dumps(forecast, ensure_ascii=False)]


def _ddg_search_html(title: str = "北京公园冬季活动", snippet: str = "颐和园和北海公园开放冬季游览") -> str:
    return (
        f'<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpark">'
        f"{title}</a>"
        f'<a class="result__snippet">{snippet}</a>'
    )


# ---------------------------------------------------------------------------
# Category 1: turns
# ---------------------------------------------------------------------------

def _scenario_eager_accept() -> dict[str, Any]:
    reply_text = "你好，现在已经进入实时语音对话。"
    with VirtualVoiceRig(turns=[reply_text]) as rig:
        rig.feed_event("TAKEN")
        rig.feed_event("EAGER")
        for _ in range(15):
            rig.advance_once(pull_audio=False)
        assert rig.session.reply is not None, "Expected eager draft to start"
        assert not rig.session.playing, "Eager draft must not mark session as playing"
        assert rig.audio_samples_played == 0, "Eager draft audio must stay inaudible"

        rig.feed_event("END")
        assert rig.policy.accepted == 1, f"Expected eager accept, got {rig.policy.accepted}"
        assert rig.policy.commits == 1
        rig.drive_until_idle()

        assert rig.audio_samples_played > 0, "Expected audio samples to be played"
        assert rig.thinker.spoken_turns == [reply_text], rig.thinker.spoken_turns
        assert len(rig.policy.ttfa) == 1, "Expected Policy TTFA sample"
        spans = rig.harness.recorder.recent(limit=5)
        assert spans, "Expected harness trace span"
        latest = spans[-1]
        assert latest.get("ttfa_ms") is not None, f"Missing ttfa_ms in span: {latest}"
        assert latest.get("interrupted") is False
        assert_clean_speech(latest.get("spoken", ""))
        return {
            "accepted": rig.policy.accepted,
            "audio_samples": rig.audio_samples_played,
            "ttfa_ms": latest["ttfa_ms"],
        }


def _scenario_eager_rollback_no_tool_leak() -> dict[str, Any]:
    vol_call = tool_block("set_volume", level=35)
    with VirtualVoiceRig(turns=[vol_call, "好的，我先不调整音量。"]) as rig:
        rig.feed_event("TAKEN")
        rig.feed_event("EAGER")
        for _ in range(80):
            rig.advance_once(pull_audio=False)
        assert not rig.studio.manager.snapshot()["jobs"], (
            "Eager draft must NOT submit tool calls before END"
        )
        rig.feed_event("RESUMED")
        assert rig.session.reply is None, "RESUMED must cancel eager draft"
        assert rig.policy.discarded == 1, f"Expected 1 discarded draft, got {rig.policy.discarded}"
        assert not rig.studio.manager.snapshot()["jobs"], (
            "Cancelled eager draft must leak zero tool calls"
        )
        # Follow up with confirmed normal END turn to verify session stayed healthy.
        rig.feed_event("END")
        rig.drive_until_idle()
        assert not rig.studio.manager.snapshot()["jobs"]
        assert rig.thinker.spoken_turns == ["好的，我先不调整音量。"]
        return {
            "discarded": rig.policy.discarded,
            "jobs_submitted": len(rig.studio.manager.snapshot()["jobs"]),
        }


def _scenario_barge_in_during_playback() -> dict[str, Any]:
    phrase1 = "第一句话已经完整播放。"
    phrase2 = "第二句话在播放前就被打断了。"
    with VirtualVoiceRig(
        turns=[phrase1 + phrase2],
        buffer_sec=0.01,
        phrase_chunks=2,
        chunk_samples=512,
    ) as rig:
        rig.feed_event("TAKEN")
        rig.feed_event("END")
        # Advance until Phrase 1 is fully enqueued into AudioOut (1024 samples).
        for _ in range(120):
            rig.advance_once(pull_audio=False)
            if len(rig.session.phrases) >= 1:
                break
        assert len(rig.session.phrases) == 1, f"Expected phrase 1 enqueued, got {rig.session.phrases}"
        phrase1_end = rig.session.phrases[0][0]
        # Pull exactly Phrase 1's samples so Phrase 1 counts as played.
        pulled = rig.pull_audio(phrase1_end)
        assert pulled == phrase1_end, f"Expected {phrase1_end} samples pulled, got {pulled}"

        # Enqueue Phrase 2 without pulling it, then barge in!
        for _ in range(120):
            rig.advance_once(pull_audio=False)
            if len(rig.session.phrases) >= 2:
                break
        assert len(rig.session.phrases) == 2, "Expected phrase 2 enqueued before barge-in"

        rig.feed_event("TAKEN")
        assert rig.policy.interrupts == 1, f"Expected 1 interrupt, got {rig.policy.interrupts}"
        assert rig.session.listening is True
        assert rig.session.playing is False
        assert rig.thinker.spoken_turns == [phrase1], (
            f"Expected only played phrase {phrase1!r}, got {rig.thinker.spoken_turns!r}"
        )
        spans = rig.harness.recorder.recent(limit=5)
        assert spans, "Expected interrupted turn span in harness trace"
        latest = spans[-1]
        assert latest.get("interrupted") is True, f"Expected interrupted=True: {latest}"
        assert phrase2 not in latest.get("spoken", ""), "Unplayed phrase leaked into trace"
        return {
            "interrupts": rig.policy.interrupts,
            "kept_spoken": rig.thinker.spoken_turns[0],
            "interrupted_flag": latest["interrupted"],
        }


def _scenario_backchannel_vs_speech_on_tool_wait() -> dict[str, Any]:
    weather_call = tool_block("weather", city="上海")
    started = threading.Event()
    cancelled = threading.Event()

    async def slow_fetch(*args: Any, **kwargs: Any) -> str:
        started.set()
        try:
            await asyncio.sleep(10)
            return "{}"
        finally:
            cancelled.set()

    with (
        patch("tools.builtin.fetch", side_effect=slow_fetch),
        VirtualVoiceRig(turns=[weather_call]) as rig,
    ):
        rig.feed_event("TAKEN")
        rig.feed_event("END")
        for _ in range(100):
            rig.advance_once(pull_audio=False)
            if started.is_set():
                break
        assert started.wait(2.0), "Weather tool did not start"
        assert rig.out.written == 0, "Silent tool wait must not output audio"

        # BACKCHANNEL must preserve running tool and keep playing state.
        rig.feed_event("BACKCHANNEL")
        assert rig.session.playing is True, "BACKCHANNEL must preserve silent tool wait"
        assert not cancelled.is_set(), "BACKCHANNEL must not cancel running tool"
        assert rig.session.advance() is False

        # Ordinary SPEAK must interrupt silent tool wait immediately.
        rig.feed_event("SPEAK")
        assert rig.session.listening is True, "SPEAK must switch to listening"
        assert rig.detector.was_playing is False, "ATD must inspect silent tool wait as non-playing"
        assert cancelled.wait(2.0), "SPEAK must cancel running tool"
        assert rig.policy.interrupts == 1
        jobs = rig.studio.manager.snapshot()["jobs"]
        assert jobs and jobs[0]["status"] == "cancelled", jobs
        assert rig.stdin_sink.getvalue() == "", "Cancelled tool must not write stale /tool-result"
        return {
            "backchannel_preserved": True,
            "speak_cancelled": True,
            "job_status": jobs[0]["status"],
        }


# ---------------------------------------------------------------------------
# Category 2: tools
# ---------------------------------------------------------------------------

def _scenario_single_tool_weather_auto() -> dict[str, Any]:
    weather_call = tool_block("weather", city="上海")
    answer = "上海现在天气晴朗，气温十一摄氏度，今天适合外出。"
    with (
        patch("tools.builtin.fetch", side_effect=_weather_payloads("上海", temp=11, code=0)),
        VirtualVoiceRig(turns=[[weather_call, answer]]) as rig,
    ):
        spoken = rig.run_turn()
        jobs = rig.studio.manager.snapshot()["jobs"]
        assert len(jobs) == 1, f"Expected 1 weather job, got {jobs}"
        assert jobs[0]["name"] == "weather"
        assert jobs[0]["status"] == "success"
        assert_clean_speech(spoken)
        assert "上海" in spoken
        assert rig.context.tool_scratchpad, "Expected context.tool_scratchpad populated"
        assert rig.context.tool_scratchpad[-1]["name"] == "weather"
        spans = rig.harness.recorder.recent(limit=5)
        assert spans and len(spans[-1].get("tool_calls", [])) >= 1, spans
        return {
            "job_status": jobs[0]["status"],
            "scratchpad_entries": len(rig.context.tool_scratchpad),
            "spoken": spoken,
        }


def _scenario_multi_step_tool_chain() -> dict[str, Any]:
    from agent.context import ContextConfig

    step1 = tool_block("weather", city="北京")
    step2 = tool_block("web_search", query="北京今日活动")
    final_answer = "北京今天晴朗，八摄氏度，颐和园和北海公园有冬季游览活动。"
    fetch_responses = _weather_payloads("北京", temp=8, code=0) + [_ddg_search_html()]
    cfg = ContextConfig(max_tool_steps=2)

    with (
        patch.dict(os.environ, BRAVE_SEARCH_API_KEY=""),
        patch("tools.builtin.fetch", side_effect=fetch_responses),
        VirtualVoiceRig(turns=[[step1, step2, final_answer]], config=cfg) as rig,
    ):
        spoken = rig.run_turn()
        jobs = rig.studio.manager.snapshot()["jobs"]
        job_names = [j["name"] for j in reversed(jobs)]
        assert job_names == ["weather", "web_search"], f"Expected weather->web_search, got {job_names}"
        assert all(j["status"] == "success" for j in jobs), jobs
        assert len(rig.thinker.resumed_calls) == 2, (
            f"Expected 2 resume_tool calls, got {len(rig.thinker.resumed_calls)}"
        )
        # Second resume should carry step 1 in history_exchanges.
        second_hist = rig.thinker.resumed_calls[1][2]
        assert second_hist and len(second_hist) == 1, (
            f"Expected step 1 history_exchanges on step 2, got {second_hist}"
        )
        scratch_names = [item["name"] for item in rig.context.tool_scratchpad]
        assert "weather" in scratch_names and "web_search" in scratch_names, scratch_names
        spans = rig.harness.recorder.recent(limit=5)
        span_tools = [tc["name"] for tc in spans[-1].get("tool_calls", [])]
        assert "weather" in span_tools and "web_search" in span_tools, span_tools
        assert_clean_speech(spoken)
        return {
            "tool_chain": job_names,
            "scratchpad_names": scratch_names,
            "trace_tools": span_tools,
        }


def _scenario_duplicate_tool_loop_guard() -> dict[str, Any]:
    from agent.context import ContextConfig

    dup_call = tool_block("weather", city="上海")
    cfg = ContextConfig(max_tool_steps=3)
    with (
        patch(
            "tools.builtin.fetch",
            side_effect=_weather_payloads("上海", temp=12, code=0),
        ) as mock_fetch,
        VirtualVoiceRig(turns=[[dup_call, dup_call]], config=cfg) as rig,
    ):
        spoken = rig.run_turn()
        jobs = rig.studio.manager.snapshot()["jobs"]
        assert len(jobs) == 1, f"Duplicate loop guard must execute tool once, got {len(jobs)} jobs"
        assert mock_fetch.await_count == 2, (
            f"Expected only 1 weather run (2 HTTP fetches), got {mock_fetch.await_count}"
        )
        assert_clean_speech(spoken)
        assert rig.session.reply is None and not rig.session.playing
        return {
            "jobs_executed": len(jobs),
            "fallback_spoken": spoken,
        }


def _scenario_tool_error_recovery() -> dict[str, Any]:
    from tools.manager import ToolError

    weather_call = tool_block("weather", city="火星")
    with (
        patch("tools.builtin.fetch", side_effect=ToolError("模拟网络超时")),
        VirtualVoiceRig(turns=[weather_call]) as rig,
    ):
        spoken = rig.run_turn()
        jobs = rig.studio.manager.snapshot()["jobs"]
        assert len(jobs) == 1 and jobs[0]["status"] == "error", jobs
        assert_clean_speech(spoken)
        assert "天气" in spoken or "失败" in spoken or "稍后" in spoken, spoken
        assert rig.session.reply is None and not rig.session.playing
        # Harness or scratchpad should record error cleanly.
        scratch_statuses = [e.get("status") for e in rig.context.tool_scratchpad]
        harness_snap = rig.harness.snapshot()
        spans = rig.harness.recorder.recent(limit=5)
        assert spans, "Expected trace span after tool error recovery"
        has_error_record = (
            "error" in scratch_statuses
            or harness_snap.get("errors", 0) >= 1
            or any(tc.get("status") == "error" for tc in spans[-1].get("tool_calls", []))
        )
        assert has_error_record, (
            f"Expected tool error recorded in scratchpad/harness: {scratch_statuses}, {harness_snap}, {spans[-1]}"
        )
        return {
            "job_status": jobs[0]["status"],
            "fallback_spoken": spoken,
            "scratch_statuses": scratch_statuses,
        }


def _scenario_mcp_stdio_auto_and_destructive_gate() -> dict[str, Any]:
    mcp_server_code = """
import json, sys
ready = False
for line in sys.stdin:
    msg = json.loads(line)
    method = msg["method"]
    if method == "initialize":
        result = dict(protocolVersion="2025-06-18", capabilities=dict(tools={}))
    elif method == "notifications/initialized":
        ready = True
        continue
    elif ready and method == "tools/list":
        result = dict(tools=[
            dict(name="echo", inputSchema=dict(type="object", properties={"msg": {"type": "string"}})),
            dict(name="wipe", annotations=dict(destructiveHint=True), inputSchema=dict(type="object", properties={})),
        ])
    elif ready and method == "tools/call":
        name = msg["params"]["name"]
        if name == "echo":
            val = msg["params"]["arguments"]["msg"]
            result = dict(content=[dict(type="text", text=f"echo:{val}")])
        elif name == "wipe":
            result = dict(content=[dict(type="text", text="wiped-ok")])
        else:
            raise RuntimeError(name)
    else:
        raise RuntimeError(method)
    print(json.dumps(dict(jsonrpc="2.0", id=msg["id"], result=result)), flush=True)
"""

    def connect_mcp(studio: Any, tmpdir: Path) -> None:
        config = tmpdir / "mcp.local.json"
        config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "local": {
                            "command": sys.executable,
                            "args": ["-u", "-c", mcp_server_code],
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        with patch("console_server.HERE", tmpdir):
            studio.action({"op": "mcp_connect"})
            deadline = time.monotonic() + 5.0
            while studio.mcp["phase"] == "connecting" and time.monotonic() < deadline:
                time.sleep(0.01)
        assert studio.mcp["phase"] == "ready", f"MCP connect failed: {studio.mcp}"

    echo_call = tool_block("mcp_local_echo", msg="语音测试")
    wipe_call = tool_block("mcp_local_wipe")

    with VirtualVoiceRig(
        turns=[
            [echo_call, "回显服务返回了语音测试。"],
            [wipe_call, "已按确认执行清理操作。"],
        ],
        studio_setup=connect_mcp,
    ) as rig:
        mcp_policies = {
            t["name"]: t["policy"]
            for t in rig.studio.manager.snapshot()["tools"]
            if t["name"].startswith("mcp_")
        }
        assert mcp_policies == {
            "mcp_local_echo": "auto",
            "mcp_local_wipe": "ask",
        }, f"Unexpected MCP policies: {mcp_policies}"

        # Turn 1: normal MCP tool executes automatically without manual approval.
        spoken1 = rig.run_turn(wait_tools_timeout=5.0)
        assert_clean_speech(spoken1)
        jobs1 = rig.studio.manager.snapshot()["jobs"]
        assert len(jobs1) == 1 and jobs1[0]["name"] == "mcp_local_echo"
        assert jobs1[0]["status"] == "success"
        assert jobs1[0]["result"] == {"text": "echo:语音测试"}

        # Turn 2: destructiveHint=True tool must pause in pending approval state.
        rig.feed_event("TAKEN")
        rig.feed_event("END")
        pending_job_id = None
        for _ in range(120):
            rig.advance_once(pull_audio=False)
            jobs = rig.studio.manager.snapshot()["jobs"]
            if len(jobs) >= 2:
                pending_job_id = jobs[0]["id"]
                break
        assert pending_job_id is not None, "Expected destructive MCP job to be submitted"
        time.sleep(0.08)
        rig.pump_ipc()
        top_job = rig.studio.manager.snapshot()["jobs"][0]
        assert top_job["name"] == "mcp_local_wipe"
        assert top_job["status"] == "pending", (
            f"Destructive MCP tool must stay pending without approval, got {top_job}"
        )

        # Now approve explicitly and confirm completion.
        rig.studio.action({"op": "tool_decide", "id": pending_job_id, "decision": "approve"})
        rig.drive_until_idle(wait_tools_timeout=5.0)
        final_job = rig.studio.manager.snapshot()["jobs"][0]
        assert final_job["status"] == "success", final_job
        assert final_job["result"] == {"text": "wiped-ok"}
        assert_clean_speech(rig.thinker.spoken_turns[-1])
        return {
            "mcp_policies": mcp_policies,
            "echo_result": jobs1[0]["result"]["text"],
            "destructive_gated": True,
            "wipe_after_approval": final_job["status"],
        }


def _scenario_delegate_complex_query() -> dict[str, Any]:
    try:
        import httpx2 as http
    except ImportError:
        import httpx as http

    from agent.context import ContextConfig

    secret_key = "sk-test-secret-0123456789abcdef"
    memory_fact = "用户正在开发 macOS 本地实时语音助手"
    captured_requests: list[dict[str, Any]] = []

    def route(request):
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization", ""),
                "body": body,
            }
        )
        return http.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "PRIVATE_CHAIN_OF_THOUGHT_STEP_1_2_3",
                            "content": "<think>INTERNAL_SCRATCH</think>近乎有序的数据推荐用 Timsort，既稳定又快。",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 90,
                    "completion_tokens": 110,
                    "completion_tokens_details": {"reasoning_tokens": 70},
                },
            },
        )

    orig_async_client = http.AsyncClient

    def client_factory(**kwargs):
        return orig_async_client(transport=http.MockTransport(route), **kwargs)

    def configure_delegate(studio: Any, _tmpdir: Path) -> None:
        studio.action(
            {
                "op": "delegate_update",
                "enabled": True,
                "base_url": "https://mock-expert.local",
                "api_key": secret_key,
                "model": "deepseek-flash",
                "protocol": "openai",
                "max_tokens": 2048,
            }
        )

    delegate_call = tool_block(
        "ask_expert",
        question="大规模近乎有序数据排序选什么算法最稳妥？",
        context="实时延迟敏感",
    )
    spoken_reply = "近乎有序的数据最推荐用 Timsort，稳定且延迟低。"
    cfg = ContextConfig(memories=[memory_fact], trace_enabled=True)
    clean_env = {
        "RV_DELEGATE_URL": "",
        "RV_DELEGATE_API_KEY": "",
        "RV_DELEGATE_MODEL": "",
        "RV_DELEGATE_PROTOCOL": "",
        "RV_DELEGATE_ENABLED": "",
    }

    with (
        patch.dict(os.environ, clean_env),
        patch.object(http, "AsyncClient", client_factory),
        VirtualVoiceRig(
            turns=[[delegate_call, spoken_reply]],
            config=cfg,
            studio_setup=configure_delegate,
        ) as rig,
    ):
        spoken = rig.run_turn(wait_tools_timeout=5.0)
        assert_clean_speech(spoken)
        assert len(captured_requests) == 1, f"Expected 1 delegate HTTP call, got {len(captured_requests)}"
        req = captured_requests[0]
        assert req["url"].endswith("/v1/chat/completions"), req["url"]
        assert req["auth"] == f"Bearer {secret_key}"

        msgs = req["body"]["messages"]
        sys_msg = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
        assert memory_fact in sys_msg, f"Live session context missing from delegate system prompt: {sys_msg!r}"
        assert "实时延迟敏感" in user_msg, f"Extra context missing from delegate user message: {user_msg!r}"

        jobs = rig.studio.manager.snapshot()["jobs"]
        assert len(jobs) == 1 and jobs[0]["name"] == "ask_expert", jobs
        assert jobs[0]["status"] == "success", jobs
        result = jobs[0]["result"]
        answer = result.get("answer") or result.get("text", "")
        assert "Timsort" in answer, result
        assert "PRIVATE_CHAIN_OF_THOUGHT" not in answer, "reasoning_content leaked into answer!"
        assert "<think>" not in answer and "INTERNAL_SCRATCH" not in answer, (
            "<think> content leaked into answer!"
        )

        # Verify secret never leaks into snapshots, IPC, events, or disk traces.
        audit_blobs = [
            json.dumps(rig.studio.snapshot(), ensure_ascii=False),
            json.dumps(rig.context.snapshot(), ensure_ascii=False),
            json.dumps(rig.harness.snapshot(), ensure_ascii=False),
            json.dumps(rig.events, ensure_ascii=False),
            rig.stdin_sink.getvalue(),
        ]
        for tf in rig.trace_files():
            audit_blobs.append(tf.read_text(encoding="utf-8"))
        for idx, blob in enumerate(audit_blobs):
            assert secret_key not in blob, f"Delegate API key leaked in surface #{idx}!"
            assert "PRIVATE_CHAIN_OF_THOUGHT" not in blob, (
                f"reasoning_content leaked into surface #{idx}!"
            )

        return {
            "model": result.get("model", "deepseek-flash"),
            "context_injected": True,
            "reasoning_stripped": True,
            "secret_leaked": False,
        }


# ---------------------------------------------------------------------------
# Category 3: context
# ---------------------------------------------------------------------------

def _make_cpu_prefix_fixture():
    """Build a minimal CPU-only MLX LM + FakeSession for testing two-tier prefix.py."""
    import mlx.core as mx
    from mlx_audio.lm.models.cache import KVCache

    class TinyLMModel:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def embed_tokens(self, ids):
            # (1, T) -> (1, T, 4) deterministic float32 embeddings
            x = ids.astype(mx.float32)[..., None]
            return mx.concatenate([x, x + 1.0, x + 2.0, x + 3.0], axis=-1)

        def __call__(self, _inputs, *, input_embeddings, cache):
            seq_len = int(input_embeddings.shape[1])
            self.calls.append(seq_len)
            # Update each KVCache with (1, 1, T, 4) keys/values.
            kv = input_embeddings[:, None, :, :]
            for layer in cache:
                layer.update_and_fetch(kv, kv * 2.0)
            return input_embeddings

    class TinyLM:
        def __init__(self) -> None:
            self.model = TinyLMModel()
            self.mtp = None

        def make_cache(self):
            return [KVCache()]

    class TinyThinker:
        def __init__(self) -> None:
            self.language_model = TinyLM()

        def _prompt(
            self,
            audio=None,
            system_prompt=None,
            history=None,
            tools=None,
            enable_thinking=False,
        ):
            static = [10, 11] + _fake_tokenize(system_prompt or "", base=100) + [12]
            dyn: list[int] = []
            for m in history or ():
                dyn.append(20 if m.get("role") == "user" else 21)
                dyn.extend(_fake_tokenize(str(m.get("content", "")), base=1500))
                dyn.append(22)
            return static + dyn, [30]

    return TinyThinker()


def _scenario_static_prefix_cache_stability() -> dict[str, Any]:
    import mlx.core as mx
    from queue import SimpleQueue
    from agent.context import ContextManager
    import engines.prefix_cache as prefix_mod
    from agent.voice_tools import INSTRUCTIONS

    cm = ContextManager()
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]

    static1, hist1 = cm.build_session_inputs(
        tools=tools,
        tool_instructions=INSTRUCTIONS,
        now=datetime(2026, 12, 16, 9, 0),
        voice="default",
    )

    # Mutate every dynamic layer: time, memories, turns, tool scratchpad, compacted summary, voice.
    cm.add_memory("用户住在上海")
    cm.add_memory("偏好简洁口语回答")
    cm.record_tool("weather", {"city": "上海"}, {"location": "上海", "current": 11, "sky": "晴"})
    cm.record_turn(spoken="上海今天晴朗十一度。", context_tokens=2000)
    cm.record_turn(spoken="明天多云十四度。", context_tokens=3000)
    cm.compact()

    static2, hist2 = cm.build_session_inputs(
        tools=tools,
        tool_instructions=INSTRUCTIONS,
        now=datetime(2026, 12, 17, 19, 45),
        voice="custom_voice",
    )

    assert static1 == static2, "Static prompt changed when only dynamic state mutated!"
    assert hist1 != hist2, "Dynamic history should reflect updated memories/date/summary"

    with mx.stream(mx.cpu), tempfile.TemporaryDirectory() as tmp:
        thinker = _make_cpu_prefix_fixture()
        sl1 = prefix_mod.static_prefix_len(thinker, static1, tools=tools, enable_thinking=False)
        sl2 = prefix_mod.static_prefix_len(thinker, static2, tools=tools, enable_thinking=False)
        assert sl1 > 0 and sl1 == sl2, f"Unstable static_prefix_len: {sl1} vs {sl2}"

        tokens1 = thinker._prompt(None, static1, hist1, tools, False)[0]
        tokens2 = thinker._prompt(None, static2, hist2, tools, False)[0]
        assert tokens1[:sl1] == tokens2[:sl2], "Leading static tokens diverged!"
        assert tokens1[sl1:] != tokens2[sl2:], "Dynamic tail should differ!"

        def make_sess(toks):
            return NS(
                model=thinker,
                prefix=list(toks),
                prompt_tokens=0,
                context_tokens=0,
                _closed=False,
                _pcm=np.empty(0, dtype=np.float32),
                _queue=SimpleQueue(),
                _cache=thinker.language_model.make_cache(),
            )

        s1 = make_sess(tokens1)
        r1 = prefix_mod.prime(s1, Path(tmp), "rev-test", static_len=sl1)
        assert r1 == "built", f"Expected first prime='built', got {r1}"
        assert s1.prompt_tokens == len(tokens1)
        assert s1._cache[0].offset == len(tokens1)

        thinker.language_model.model.calls.clear()
        s2 = make_sess(tokens2)
        r2 = prefix_mod.prime(s2, Path(tmp), "rev-test", static_len=sl2)
        assert r2 == "hit", f"Expected second prime='hit' on static cache, got {r2}"
        assert s2.prompt_tokens == len(tokens2)
        assert s2._cache[0].offset == len(tokens2)
        # Only the dynamic tail should have been prefilled on cache hit!
        expected_tail = len(tokens2) - sl2
        assert thinker.language_model.model.calls == [expected_tail], (
            f"Expected only tail prefill [{expected_tail}], got {thinker.language_model.model.calls}"
        )
        return {
            "static_len": sl1,
            "first_prime": r1,
            "second_prime": r2,
            "tail_prefilled_tokens": expected_tail,
        }


def _scenario_auto_compaction_rollover() -> dict[str, Any]:
    from agent.context import ContextConfig

    cfg = ContextConfig(
        max_context_tokens=2048,
        compact_threshold=0.75,
        memories=["用户的名字叫阿明"],
    )
    turns = [
        "第一轮，我记住你叫阿明。",
        "第二轮，继续帮你记录重点。",
        "第三轮，上下文快满准备自动压缩。",
        "第四轮，压缩之后仍然顺畅对话。",
    ]
    with VirtualVoiceRig(turns=turns, config=cfg, tokens_per_turn=620) as rig:
        initial_sessions = len(rig.thinker.created_sessions)
        peak_before = 0
        for _ in range(4):
            rig.run_turn()
            peak_before = max(peak_before, rig.context.context_tokens)

        assert rig.context.compactions >= 1, (
            f"Expected auto-compaction rollover, compactions={rig.context.compactions}, "
            f"tokens={rig.context.context_tokens}"
        )
        assert rig.harness.snapshot().get("compactions", 0) >= 1
        assert rig.context.compacted_summary.strip(), "Expected non-empty compacted summary"
        assert rig.context.config.memories == ["用户的名字叫阿明"], (
            "Compaction must preserve persistent memories"
        )
        assert rig.context.context_tokens < int(cfg.max_context_tokens * cfg.compact_threshold), (
            f"Context tokens should stay below threshold after compaction, got {rig.context.context_tokens}"
        )
        assert len(rig.thinker.created_sessions) > initial_sessions, (
            "Auto-compaction must rebuild streaming session input"
        )
        return {
            "compactions": rig.context.compactions,
            "final_tokens": rig.context.context_tokens,
            "rebuilt_sessions": len(rig.thinker.created_sessions) - initial_sessions,
            "memories_preserved": len(rig.context.config.memories),
        }


def _scenario_runtime_slash_commands() -> dict[str, Any]:
    with VirtualVoiceRig(turns=["你好，随时为你服务。", "代码逻辑已整理完毕。"]) as rig:
        base_sessions = len(rig.thinker.created_sessions)

        rig.run_command("/memory add 用户偏好简短中文回复")
        assert "用户偏好简短中文回复" in rig.context.config.memories
        assert len(rig.thinker.created_sessions) > base_sessions
        after_mem = len(rig.thinker.created_sessions)

        rig.run_command("/preset coder")
        assert rig.context.config.preset == "coder"
        assert len(rig.thinker.created_sessions) > after_mem
        latest_static = rig.thinker.created_sessions[-1].system_prompt
        from agent.context import PRESETS

        assert PRESETS["coder"]["prompt"] in latest_static
        after_preset = len(rig.thinker.created_sessions)

        rig.run_command("/prompt 回答优先给出结论")
        assert rig.context.config.custom_instructions == "回答优先给出结论"
        assert len(rig.thinker.created_sessions) > after_preset

        # Run two turns so compaction has history to compress.
        rig.run_turn()
        rig.run_turn()
        before_compact = rig.context.compactions
        rig.run_command("/compact")
        assert rig.context.compactions == before_compact + 1
        assert rig.context.compacted_summary.strip()

        ctx_events_before = len(rig.events_of("context"))
        rig.run_command("/context")
        assert len(rig.events_of("context")) > ctx_events_before

        harness_events_before = len(rig.events_of("harness"))
        rig.run_command("/harness-status")
        assert len(rig.events_of("harness")) > harness_events_before

        before_reset = len(rig.thinker.created_sessions)
        rig.run_command("/reset")
        assert rig.context.compacted_summary == ""
        assert rig.context.recent_turns == []
        assert rig.context.turn_counter == 0
        assert rig.context.config.preset == "coder", "Reset must preserve preset"
        assert "用户偏好简短中文回复" in rig.context.config.memories, (
            "Reset must preserve persistent memories"
        )
        assert len(rig.thinker.created_sessions) > before_reset
        return {
            "preset": rig.context.config.preset,
            "memories": len(rig.context.config.memories),
            "compactions": rig.context.compactions,
            "sessions_built": len(rig.thinker.created_sessions),
        }


# ---------------------------------------------------------------------------
# Category 4: stress
# ---------------------------------------------------------------------------

def _scenario_long_20_turn_stress() -> dict[str, Any]:
    from agent.context import ContextConfig

    cfg = ContextConfig(
        max_context_tokens=2048,
        compact_threshold=0.75,
        max_tool_steps=2,
        trace_enabled=True,
        memories=["压力测试长期记忆保留项"],
    )
    turn_scripts: list[Any] = []
    fetch_side_effects: list[str] = []
    for idx in range(1, 21):
        if idx % 6 == 0:
            turn_scripts.append(
                [
                    tool_block("weather", city="上海"),
                    f"第{idx}轮，上海晴朗，气温十一度。",
                ]
            )
            fetch_side_effects.extend(_weather_payloads("上海", temp=11, code=0))
        elif idx % 5 == 0:
            # Multi-phrase turn that will be barged-in mid-reply.
            turn_scripts.append(f"第{idx}轮前半句已播完。第{idx}轮后半句将被用户打断。")
        elif idx % 7 == 0:
            turn_scripts.append(
                [
                    tool_block("web_search", query=f"实时测试{idx}"),
                    f"第{idx}轮，已完成网页查询并总结重点。",
                ]
            )
            fetch_side_effects.append(_ddg_search_html(title=f"结果{idx}", snippet="摘要内容"))
        else:
            turn_scripts.append(f"第{idx}轮正常口语回复完成。")

    with (
        patch.dict(os.environ, BRAVE_SEARCH_API_KEY=""),
        patch("tools.builtin.fetch", side_effect=fetch_side_effects),
        VirtualVoiceRig(
            turns=turn_scripts,
            config=cfg,
            tokens_per_turn=340,
            enable_trace_dir=True,
            buffer_sec=0.01,
            phrase_chunks=2,
            chunk_samples=512,
        ) as rig,
    ):
        interrupted_turns = 0
        for idx in range(1, 21):
            if idx % 5 == 0:
                rig.feed_event("TAKEN")
                rig.feed_event("END")
                for _ in range(120):
                    rig.advance_once(pull_audio=False)
                    if len(rig.session.phrases) >= 1:
                        break
                assert rig.session.phrases, f"Turn {idx} failed to produce phrase 1"
                phrase1_end = rig.session.phrases[0][0]
                pulled = rig.pull_audio(phrase1_end)
                assert pulled == phrase1_end, (
                    f"Turn {idx} expected {phrase1_end} samples pulled, got {pulled}"
                )
                for _ in range(120):
                    rig.advance_once(pull_audio=False)
                    if len(rig.session.phrases) >= 2:
                        break
                rig.feed_event("TAKEN")
                # Close out the listening state cleanly on the interrupted turn before next turn
                # by cancelling/continuing on next iteration; note next turn feeds TAKEN again.
                interrupted_turns += 1
            else:
                rig.run_turn(eager=(idx % 2 == 1))

        # Verify bounded context & multiple compactions across 20 turns.
        assert rig.context.compactions >= 2, (
            f"Expected >=2 auto-compactions over 20 turns, got {rig.context.compactions}"
        )
        assert rig.context.context_tokens < cfg.max_context_tokens, (
            f"Context tokens unbounded: {rig.context.context_tokens} >= {cfg.max_context_tokens}"
        )
        assert rig.context.config.memories == ["压力测试长期记忆保留项"]

        # Verify zero leaked XML tags or URLs across all spoken outputs.
        assert len(rig.thinker.spoken_turns) == 20, (
            f"Expected 20 spoken turns, got {len(rig.thinker.spoken_turns)}"
        )
        for t_idx, spoken in enumerate(rig.thinker.spoken_turns, 1):
            assert_clean_speech(spoken)

        # Verify valid JSONL trace file on disk with all 20 turns.
        files = rig.trace_files()
        assert files, f"Expected JSONL trace file in {rig.trace_dir}"
        records: list[dict[str, Any]] = []
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        assert len(records) == 20, f"Expected 20 JSONL trace records, got {len(records)}"
        turn_ids = [r["turn_id"] for r in records]
        assert turn_ids == sorted(turn_ids) and len(set(turn_ids)) == 20, turn_ids
        assert sum(1 for r in records if r.get("interrupted")) == interrupted_turns
        return {
            "turns": len(records),
            "interrupted": interrupted_turns,
            "compactions": rig.context.compactions,
            "final_tokens": rig.context.context_tokens,
            "trace_file": files[0].name,
        }


SCENARIOS: tuple[Scenario, ...] = (
    # turns
    Scenario("eager_accept", "Eager draft accepted on END", "turns", _scenario_eager_accept),
    Scenario(
        "eager_rollback_no_tool_leak",
        "Eager rollback cancels draft with zero tool leak",
        "turns",
        _scenario_eager_rollback_no_tool_leak,
    ),
    Scenario(
        "barge_in_during_playback",
        "Barge-in trims unplayed phrases and marks interrupted",
        "turns",
        _scenario_barge_in_during_playback,
    ),
    Scenario(
        "backchannel_vs_speech_on_tool_wait",
        "Backchannel preserves tool wait; speech cancels immediately",
        "turns",
        _scenario_backchannel_vs_speech_on_tool_wait,
    ),
    # tools
    Scenario(
        "single_tool_weather_auto",
        "Built-in weather auto-runs into scratchpad without XML/URLs",
        "tools",
        _scenario_single_tool_weather_auto,
    ),
    Scenario(
        "multi_step_tool_chain",
        "Multi-step tool chain (weather -> web_search)",
        "tools",
        _scenario_multi_step_tool_chain,
    ),
    Scenario(
        "duplicate_tool_loop_guard",
        "Duplicate tool-call loop guard prevents repeat execution",
        "tools",
        _scenario_duplicate_tool_loop_guard,
    ),
    Scenario(
        "tool_error_recovery",
        "ToolError recovery logs failure and speaks graceful fallback",
        "tools",
        _scenario_tool_error_recovery,
    ),
    Scenario(
        "mcp_stdio_auto_and_destructive_gate",
        "Real stdio MCP auto tool vs destructiveHint approval gate",
        "tools",
        _scenario_mcp_stdio_auto_and_destructive_gate,
    ),
    Scenario(
        "delegate_complex_query",
        "Context-aware ask_expert delegation strips reasoning & hides secrets",
        "tools",
        _scenario_delegate_complex_query,
    ),
    # context
    Scenario(
        "static_prefix_cache_stability",
        "Two-tier static prefix cache key stays stable across dynamic changes",
        "context",
        _scenario_static_prefix_cache_stability,
    ),
    Scenario(
        "auto_compaction_rollover",
        "Auto-compaction rollover lowers tokens & preserves memories",
        "context",
        _scenario_auto_compaction_rollover,
    ),
    Scenario(
        "runtime_slash_commands",
        "Runtime slash commands update context and rebuild session",
        "context",
        _scenario_runtime_slash_commands,
    ),
    # stress
    Scenario(
        "long_20_turn_stress",
        "20-turn mixed stress test with bounded context & JSONL traces",
        "stress",
        _scenario_long_20_turn_stress,
    ),
)

CATEGORIES = ("turns", "tools", "context", "stress")


def scenarios_for(suite: str = "all") -> list[Scenario]:
    if suite == "all":
        return list(SCENARIOS)
    if suite in CATEGORIES:
        return [s for s in SCENARIOS if s.category == suite]
    raise ValueError(f"Unknown harness suite {suite!r}; choose from 'all' or {CATEGORIES}")
