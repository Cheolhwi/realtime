"""Runtime voice agent harness: state machine, lifecycle hooks, and JSONL trace recorder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
from pathlib import Path
import secrets
import time
from typing import Any, Callable

from context_manager import ContextManager


HOOK_EVENTS: tuple[str, ...] = (
    "session_start",
    "turn_start",
    "tool_call",
    "tool_result",
    "turn_end",
    "interrupt",
    "compact",
    "error",
)


class HarnessState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    DRAFTING = "drafting"
    WAITING_TOOL = "waiting_tool"
    RESUMING_TOOL = "resuming_tool"
    SPEAKING = "speaking"
    COMPACTING = "compacting"
    ERROR = "error"

    def __str__(self) -> str:
        return self.value


@dataclass
class TurnSpan:
    turn_id: int
    trace_id: str
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    at: str = field(default_factory=lambda: time.strftime("%H:%M:%S"))
    atd_events: list[str] = field(default_factory=list)
    ttfa_ms: float | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    spoken: str = ""
    interrupted: bool = False
    context_tokens: int = 0
    compacted: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        duration_ms: float | None = None
        if self.ended_at is not None:
            duration_ms = round(max(0.0, (self.ended_at - self.started_at) * 1000.0), 1)
        return {
            "turn_id": self.turn_id,
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": duration_ms,
            "at": self.at,
            "atd_events": list(self.atd_events),
            "ttfa_ms": self.ttfa_ms,
            "tool_calls": [dict(c) for c in self.tool_calls],
            "spoken": self.spoken,
            "interrupted": self.interrupted,
            "context_tokens": self.context_tokens,
            "compacted": self.compacted,
            "error": self.error,
        }


class TraceRecorder:
    """In-memory ring + optional per-session JSONL trace writer with auto-pruning."""

    def __init__(
        self,
        directory: Path | str | None = None,
        *,
        trace_id: str | None = None,
        max_files: int = 30,
        max_memory: int = 40,
    ) -> None:
        self.trace_id = trace_id or secrets.token_hex(8)
        self.max_files = max(1, int(max_files))
        self.max_memory = max(1, int(max_memory))
        self._ring: deque[dict[str, Any]] = deque(maxlen=self.max_memory)
        self.directory: Path | None = None
        self.path: Path | None = None
        self._wrote_file = False

        if directory is not None:
            try:
                root = Path(directory)
                if not root.is_symlink():
                    root.mkdir(mode=0o700, parents=True, exist_ok=True)
                    if root.is_dir():
                        self.directory = root
                        stamp = time.strftime("%Y%m%d-%H%M%S")
                        self.path = root / f"session-{stamp}-{self.trace_id[:8]}.jsonl"
                        self._prune()
            except OSError:
                self.directory = None
                self.path = None

    def _prune(self) -> None:
        if self.directory is None:
            return
        try:
            entries: list[tuple[int, str, Path]] = []
            for entry in self.directory.iterdir():
                if not (
                    entry.name.startswith("session-") and entry.name.endswith(".jsonl")
                ):
                    continue
                if entry.is_symlink() or not entry.is_file():
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                entries.append((st.st_mtime_ns, entry.name, entry))
            if len(entries) <= self.max_files:
                return
            entries.sort(key=lambda item: (item[0], item[1]))
            excess = len(entries) - self.max_files
            removed = 0
            for _, _, path in entries:
                if removed >= excess:
                    break
                if self.path is not None and path == self.path:
                    continue
                try:
                    path.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        except OSError:
            pass

    def record(self, span_dict: dict[str, Any], *, write_disk: bool = True) -> dict[str, Any]:
        entry = dict(span_dict)
        self._ring.append(entry)
        if write_disk and self.path is not None:
            try:
                line = json.dumps(entry, ensure_ascii=False) + "\n"
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                if not self._wrote_file:
                    self._wrote_file = True
                    self._prune()
            except (OSError, TypeError, ValueError):
                pass
        return entry

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return list(self._ring)[-int(limit) :]


class VoiceHarness:
    """Lifecycle observer, hook runner, and telemetry facade for a live voice session."""

    def __init__(
        self,
        context: ContextManager,
        *,
        trace_dir: Path | str | None = None,
        emit: Callable[..., Any] | None = None,
    ) -> None:
        self.context = context
        self.emit = emit
        self.trace_id: str = secrets.token_hex(8)
        self.state: HarnessState = HarnessState.IDLE
        self.last_reason: str = ""
        self.trace_dir: Path | None = Path(trace_dir) if trace_dir is not None else None
        self.recorder = TraceRecorder(self.trace_dir, trace_id=self.trace_id)

        self.turns: int = 0
        self.tool_calls_total: int = 0
        self.interruptions: int = 0
        self.compactions: int = 0
        self.errors: int = 0
        self.error_log: deque[dict[str, Any]] = deque(maxlen=40)

        self.current_turn: TurnSpan | None = None
        self._turn_seq: int = 0
        self._turn_tool_events: list[dict[str, Any]] = []
        self._pending_atd_events: list[str] = []
        self._hooks: dict[str, list[Callable[..., Any]]] = {
            event: [] for event in HOOK_EVENTS
        }
        self._snapshot_provider: Callable[[], dict[str, Any]] | None = None

    @property
    def trace_path(self) -> Path | None:
        return self.recorder.path

    def set_snapshot_provider(
        self, provider: Callable[[], dict[str, Any]] | None
    ) -> None:
        self._snapshot_provider = provider

    def _context_snapshot(self) -> dict[str, Any]:
        if self._snapshot_provider is not None:
            try:
                return self._snapshot_provider()
            except Exception:
                pass
        return self.context.snapshot()

    def _emit_event(self, kind: str, **fields: Any) -> None:
        if self.emit is None:
            return
        try:
            self.emit(kind, **fields)
        except Exception:
            pass

    def add_hook(self, event: str, fn: Callable[..., Any]) -> None:
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event!r}")
        if not callable(fn):
            raise TypeError("Hook callback must be callable")
        self._hooks[event].append(fn)

    def _invoke_hook(
        self, fn: Callable[..., Any], event: str, payload: dict[str, Any]
    ) -> None:
        try:
            sig = inspect.signature(fn)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            if not has_varargs and len(params) == 0:
                fn()
            elif not has_varargs and len(params) >= 2:
                required = [p for p in params if p.default is inspect.Parameter.empty]
                if len(required) >= 2:
                    fn(event, payload)
                else:
                    fn(payload)
            else:
                fn(payload)
        except (ValueError, TypeError):
            fn(payload)

    def _fire(self, event: str, payload: dict[str, Any]) -> None:
        callbacks = list(self._hooks.get(event, ()))
        if not callbacks:
            return
        body = {"event": event, **payload}
        for fn in callbacks:
            try:
                self._invoke_hook(fn, event, body)
            except Exception as exc:
                if event == "error":
                    # Avoid infinite recursion when an error hook itself fails.
                    self.errors += 1
                    self.error_log.append(
                        {
                            "at": time.strftime("%H:%M:%S"),
                            "stage": "hook:error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "turn_id": self.current_turn.turn_id
                            if self.current_turn is not None
                            else None,
                        }
                    )
                else:
                    self.record_error(f"hook:{event}", exc)

    def start_session(self, **meta: Any) -> None:
        self._fire("session_start", {"trace_id": self.trace_id, **meta})
        self._emit_event("context", snapshot=self._context_snapshot())
        self._emit_event("harness", snapshot=self.snapshot())

    def transition(
        self, state: HarnessState | str, *, reason: str = ""
    ) -> HarnessState:
        if isinstance(state, HarnessState):
            target = state
        elif isinstance(state, Enum):
            target = HarnessState(state.value)
        else:
            target = HarnessState(str(state))
        changed = target != self.state or (reason and reason != self.last_reason)
        self.state = target
        if reason:
            self.last_reason = reason
        if changed:
            self._emit_event("harness", snapshot=self.snapshot())
        return self.state

    def on_atd_event(self, event: str) -> None:
        ev = str(event)
        if not ev:
            return
        if self.current_turn is not None:
            if len(self.current_turn.atd_events) < 64:
                self.current_turn.atd_events.append(ev)
        else:
            self._pending_atd_events.append(ev)
            if len(self._pending_atd_events) > 8:
                self._pending_atd_events = self._pending_atd_events[-8:]

    def begin_turn(self) -> TurnSpan:
        self._turn_seq += 1
        span = TurnSpan(
            turn_id=self._turn_seq,
            trace_id=self.trace_id,
            started_at=time.time(),
            at=time.strftime("%H:%M:%S"),
            atd_events=list(self._pending_atd_events),
        )
        self._pending_atd_events.clear()
        self._turn_tool_events = []
        self.current_turn = span
        self._fire("turn_start", span.to_dict())
        return span

    def record_tool_call(
        self, name: str, args: dict[str, Any], *, step: int = 1
    ) -> dict[str, Any]:
        self.tool_calls_total += 1
        entry: dict[str, Any] = {
            "step": int(step),
            "name": str(name),
            "args": dict(args) if isinstance(args, dict) else {},
            "status": "running",
            "elapsed_ms": None,
        }
        if self.current_turn is not None:
            self.current_turn.tool_calls.append(entry)
        self.transition(HarnessState.WAITING_TOOL, reason=f"tool:{name}")
        self._fire(
            "tool_call",
            {
                "turn_id": self.current_turn.turn_id if self.current_turn else None,
                "step": entry["step"],
                "name": entry["name"],
                "args": dict(entry["args"]),
            },
        )
        return dict(entry)

    def record_tool_result(
        self,
        name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        status: str = "success",
        elapsed_ms: int | float | None = None,
    ) -> dict[str, Any]:
        clean_args = dict(args) if isinstance(args, dict) else {}
        elapsed_int = int(round(elapsed_ms)) if elapsed_ms is not None else None
        digest = self.context.record_tool(
            str(name),
            clean_args,
            result if isinstance(result, dict) else {"text": str(result)},
            status=str(status),
            elapsed_ms=elapsed_int,
        )
        self._turn_tool_events.append(
            {"name": str(name), "status": str(status), "elapsed_ms": elapsed_int}
        )

        if self.current_turn is not None:
            updated = False
            for item in reversed(self.current_turn.tool_calls):
                if item.get("name") == str(name) and item.get("status") == "running":
                    item["status"] = str(status)
                    item["elapsed_ms"] = elapsed_int
                    item["digest"] = digest.get("digest", "")
                    updated = True
                    break
            if not updated:
                self.current_turn.tool_calls.append(
                    {
                        "step": len(self.current_turn.tool_calls) + 1,
                        "name": str(name),
                        "args": clean_args,
                        "status": str(status),
                        "elapsed_ms": elapsed_int,
                        "digest": digest.get("digest", ""),
                    }
                )

        if status in ("error", "timeout"):
            err_detail = (
                result.get("error")
                if isinstance(result, dict) and isinstance(result.get("error"), str)
                else str(status)
            )
            self.record_error(f"tool:{name}", err_detail)

        self._fire(
            "tool_result",
            {
                "turn_id": self.current_turn.turn_id if self.current_turn else None,
                "name": str(name),
                "args": clean_args,
                "result": result,
                "status": str(status),
                "elapsed_ms": elapsed_int,
                "digest": digest,
            },
        )
        self._emit_event("context", snapshot=self._context_snapshot())
        return digest

    def finish_turn(
        self,
        *,
        spoken: str,
        interrupted: bool = False,
        ttfa_ms: float | None = None,
        context_tokens: int | None = None,
    ) -> dict[str, Any]:
        if self.current_turn is None:
            self.begin_turn()
        span = self.current_turn
        assert span is not None
        span.ended_at = time.time()
        span.spoken = (spoken or "").strip()
        span.interrupted = bool(interrupted)
        if ttfa_ms is not None:
            span.ttfa_ms = round(float(ttfa_ms), 1)

        self.turns += 1
        if span.interrupted:
            self.interruptions += 1

        self.context.record_turn(
            spoken=span.spoken,
            interrupted=span.interrupted,
            tool_events=list(self._turn_tool_events) if self._turn_tool_events else None,
            context_tokens=context_tokens,
        )
        span.context_tokens = int(
            context_tokens if context_tokens is not None else self.context.context_tokens
        )

        span_dict = span.to_dict()
        self.current_turn = None
        self._turn_tool_events = []

        write_disk = bool(
            getattr(getattr(self.context, "config", None), "trace_enabled", True)
        )
        self.recorder.record(span_dict, write_disk=write_disk)

        if span.interrupted:
            self._fire("interrupt", span_dict)
        self._fire("turn_end", span_dict)

        self.state = HarnessState.IDLE
        self.last_reason = "interrupted" if span.interrupted else "turn_end"

        self._emit_event("trace", span=span_dict)
        self._emit_event("context", snapshot=self._context_snapshot())
        self._emit_event("harness", snapshot=self.snapshot())
        return span_dict

    def record_compaction(
        self, before_tokens: int, after_tokens: int, summary: str
    ) -> dict[str, Any]:
        self.compactions += 1
        if self.current_turn is not None:
            self.current_turn.compacted = True
        elif self.recorder._ring:
            self.recorder._ring[-1]["compacted"] = True

        payload = {
            "before_tokens": int(before_tokens),
            "after_tokens": int(after_tokens),
            "summary": str(summary or ""),
            "compactions": self.compactions,
        }
        self._fire("compact", payload)
        self._emit_event("context", snapshot=self._context_snapshot())
        self._emit_event("harness", snapshot=self.snapshot())
        return payload

    def record_error(self, stage: str, exc: BaseException | str) -> dict[str, Any]:
        self.errors += 1
        detail = (
            f"{type(exc).__name__}: {exc}"
            if isinstance(exc, BaseException)
            else str(exc)
        )
        entry = {
            "at": time.strftime("%H:%M:%S"),
            "stage": str(stage),
            "error": detail,
            "turn_id": self.current_turn.turn_id if self.current_turn else None,
        }
        self.error_log.append(entry)
        if self.current_turn is not None and not self.current_turn.error:
            self.current_turn.error = f"{stage}: {detail}"
        self._fire("error", entry)
        self._emit_event("harness", snapshot=self.snapshot())
        return dict(entry)

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "reason": self.last_reason,
            "trace_id": self.trace_id,
            "trace_path": str(self.recorder.path) if self.recorder.path else "",
            "turns": self.turns,
            "tool_calls_total": self.tool_calls_total,
            "interruptions": self.interruptions,
            "compactions": self.compactions,
            "errors": self.errors,
            "active_turn_id": self.current_turn.turn_id if self.current_turn else None,
            "recent_errors": list(self.error_log)[-5:],
        }
