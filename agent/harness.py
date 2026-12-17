"""Runtime voice agent harness: state machine, lifecycle hooks, and JSONL trace recorder."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
import math
from pathlib import Path
import secrets
import time
from typing import Any, Callable

from agent.context import ContextManager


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
            "tool_calls": [copy.deepcopy(c) for c in self.tool_calls],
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


def _compact_delegate_args(raw_args: Any) -> dict[str, Any]:
    if not isinstance(raw_args, dict):
        return {}
    out: dict[str, Any] = {}
    for idx, (key, val) in enumerate(raw_args.items()):
        if idx >= 8:
            break
        k = str(key)[:64]
        if isinstance(val, str):
            out[k] = " ".join(val.split()).strip()[:200]
        elif isinstance(val, (int, float, bool)) or val is None:
            out[k] = val
        else:
            try:
                text = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
            except (TypeError, ValueError):
                text = str(val)
            out[k] = text[:200]
    return out


def _as_optional_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        if not math.isfinite(val):
            return None
        return int(round(val))
    return None


def _extract_delegate_trace(
    args: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Build a compact, JSON-safe trace payload for an `ask_expert` invocation."""
    raw_sent = result.get("sent_question")
    if not isinstance(raw_sent, str) or not raw_sent.strip():
        raw_sent = args.get("question") if isinstance(args.get("question"), str) else ""
    sent_question = " ".join(str(raw_sent or "").split()).strip()[:400]

    model = str(result.get("model") or "").strip()[:120]
    steps_val = _as_optional_int(result.get("steps"))
    reasoning_val = _as_optional_int(result.get("reasoning_tokens"))
    needs_ctx = bool(result.get("needs_context_resolution", False))

    compact_queries: list[dict[str, Any]] = []
    raw_queries = result.get("search_queries")
    if isinstance(raw_queries, list):
        for sq in raw_queries[:12]:
            if not isinstance(sq, dict):
                continue
            tool_name = str(sq.get("tool") or "").strip()[:80]
            if not tool_name:
                continue
            sq_entry: dict[str, Any] = {
                "tool": tool_name,
                "query": " ".join(str(sq.get("query") or "").split()).strip()[:200],
                "status": str(sq.get("status") or "success").strip()[:32] or "success",
            }
            raw_q = sq.get("raw_query")
            if isinstance(raw_q, str) and raw_q.strip():
                sq_entry["raw_query"] = " ".join(raw_q.split()).strip()[:200]
            sq_elapsed = _as_optional_int(sq.get("elapsed_ms"))
            if sq_elapsed is not None:
                sq_entry["elapsed_ms"] = sq_elapsed
            sq_digest = sq.get("digest")
            if isinstance(sq_digest, str) and sq_digest.strip():
                sq_entry["digest"] = " ".join(sq_digest.split()).strip()[:160]
            compact_queries.append(sq_entry)

    # Prefer enriched `action_details` when available, otherwise read `actions`.
    raw_actions = result.get("action_details")
    if not isinstance(raw_actions, list) or not raw_actions:
        raw_actions = result.get("actions")

    # Index search_queries for fallback enrichment when caller passed bare `actions`.
    sq_buckets: dict[str, list[dict[str, Any]]] = {}
    for sq in compact_queries:
        sq_buckets.setdefault(sq["tool"], []).append(sq)
    sq_cursors: dict[str, int] = {}

    compact_actions: list[dict[str, Any]] = []
    if isinstance(raw_actions, list):
        for act in raw_actions[:12]:
            if not isinstance(act, dict):
                continue
            act_name = str(act.get("name") or "").strip()[:80]
            if not act_name:
                continue
            act_entry: dict[str, Any] = {
                "name": act_name,
                "args": _compact_delegate_args(act.get("args")),
                "status": str(act.get("status") or "success").strip()[:32] or "success",
            }
            act_elapsed = _as_optional_int(act.get("elapsed_ms"))
            if act_elapsed is not None:
                act_entry["elapsed_ms"] = act_elapsed
            act_digest = act.get("digest")
            if isinstance(act_digest, str) and act_digest.strip():
                act_entry["digest"] = " ".join(act_digest.split()).strip()[:160]
            act_raw_q = act.get("raw_query")
            if isinstance(act_raw_q, str) and act_raw_q.strip():
                act_entry["raw_query"] = " ".join(act_raw_q.split()).strip()[:200]

            if ("digest" not in act_entry or "elapsed_ms" not in act_entry) and act_name in sq_buckets:
                idx = sq_cursors.get(act_name, 0)
                bucket = sq_buckets[act_name]
                if idx < len(bucket):
                    matched = bucket[idx]
                    sq_cursors[act_name] = idx + 1
                    if "elapsed_ms" not in act_entry and "elapsed_ms" in matched:
                        act_entry["elapsed_ms"] = matched["elapsed_ms"]
                    if "digest" not in act_entry and "digest" in matched:
                        act_entry["digest"] = matched["digest"]
                    if "raw_query" not in act_entry and "raw_query" in matched:
                        act_entry["raw_query"] = matched["raw_query"]
            compact_actions.append(act_entry)

    return {
        "model": model,
        "steps": steps_val if steps_val is not None else 0,
        "reasoning_tokens": reasoning_val if reasoning_val is not None else 0,
        "sent_question": sent_question,
        "needs_context_resolution": needs_ctx,
        "actions": compact_actions,
        "search_queries": compact_queries,
    }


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

    def _record_delegate_sub_facts(self, delegate_info: dict[str, Any]) -> None:
        sub_entries: list[tuple[str, dict[str, Any], str, int | None]] = []
        for act in delegate_info.get("actions") or ():
            if not isinstance(act, dict):
                continue
            if act.get("status") != "success":
                continue
            act_name = str(act.get("name") or "").strip()
            act_digest = str(act.get("digest") or "").strip()
            if not act_name or not act_digest:
                continue
            act_args = dict(act.get("args")) if isinstance(act.get("args"), dict) else {}
            act_elapsed = _as_optional_int(act.get("elapsed_ms"))
            sub_entries.append((act_name, act_args, act_digest, act_elapsed))

        if not sub_entries:
            for sq in delegate_info.get("search_queries") or ():
                if not isinstance(sq, dict):
                    continue
                if sq.get("status") != "success":
                    continue
                sq_tool = str(sq.get("tool") or "").strip()
                sq_digest = str(sq.get("digest") or "").strip()
                if not sq_tool or not sq_digest:
                    continue
                sq_query = str(sq.get("query") or "").strip()
                sq_args = {"query": sq_query} if sq_query else {}
                sq_elapsed = _as_optional_int(sq.get("elapsed_ms"))
                sub_entries.append((sq_tool, sq_args, sq_digest, sq_elapsed))

        if not sub_entries:
            return

        # Keep at most 4 sub-tool facts so the outer `ask_expert` entry stays in the 5-item scratchpad.
        fact_recorder = getattr(self.context, "record_tool_fact", None)
        for act_name, act_args, act_digest, act_elapsed in sub_entries[-4:]:
            fact_name = f"expert:{act_name}"
            payload = {"summary": act_digest}
            if callable(fact_recorder):
                try:
                    fact_recorder(
                        fact_name,
                        act_args,
                        payload,
                        status="success",
                        elapsed_ms=act_elapsed,
                    )
                except TypeError:
                    fact_recorder(fact_name, act_args, payload)
            else:
                self.context.record_tool(
                    fact_name,
                    act_args,
                    payload,
                    status="success",
                    elapsed_ms=act_elapsed,
                )

    def record_tool_result(
        self,
        name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        status: str = "success",
        elapsed_ms: int | float | None = None,
    ) -> dict[str, Any]:
        tool_name = str(name)
        clean_args = dict(args) if isinstance(args, dict) else {}
        elapsed_int = int(round(elapsed_ms)) if elapsed_ms is not None else None

        delegate_info: dict[str, Any] | None = None
        if tool_name == "ask_expert" and isinstance(result, dict):
            delegate_info = _extract_delegate_trace(clean_args, result)
            self._record_delegate_sub_facts(delegate_info)

        digest = self.context.record_tool(
            tool_name,
            clean_args,
            result if isinstance(result, dict) else {"text": str(result)},
            status=str(status),
            elapsed_ms=elapsed_int,
        )
        self._turn_tool_events.append(
            {"name": tool_name, "status": str(status), "elapsed_ms": elapsed_int}
        )

        if self.current_turn is not None:
            updated = False
            for item in reversed(self.current_turn.tool_calls):
                if item.get("name") == tool_name and item.get("status") == "running":
                    item["status"] = str(status)
                    item["elapsed_ms"] = elapsed_int
                    item["digest"] = digest.get("digest", "")
                    if delegate_info is not None:
                        item["delegate"] = copy.deepcopy(delegate_info)
                    updated = True
                    break
            if not updated:
                entry: dict[str, Any] = {
                    "step": len(self.current_turn.tool_calls) + 1,
                    "name": tool_name,
                    "args": clean_args,
                    "status": str(status),
                    "elapsed_ms": elapsed_int,
                    "digest": digest.get("digest", ""),
                }
                if delegate_info is not None:
                    entry["delegate"] = copy.deepcopy(delegate_info)
                self.current_turn.tool_calls.append(entry)

        if status in ("error", "timeout"):
            err_detail = (
                result.get("error")
                if isinstance(result, dict) and isinstance(result.get("error"), str)
                else str(status)
            )
            self.record_error(f"tool:{tool_name}", err_detail)

        hook_payload: dict[str, Any] = {
            "turn_id": self.current_turn.turn_id if self.current_turn else None,
            "name": tool_name,
            "args": clean_args,
            "result": result,
            "status": str(status),
            "elapsed_ms": elapsed_int,
            "digest": digest,
        }
        if delegate_info is not None:
            hook_payload["delegate"] = copy.deepcopy(delegate_info)
        self._fire("tool_result", hook_payload)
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
