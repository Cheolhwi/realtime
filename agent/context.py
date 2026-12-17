"""Prompt layering, persistent profile/memory store, and session context management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

DEFAULT_PROFILE_NAME = "context_profile.local.json"

MAX_MEMORIES = 30
MAX_MEMORY_CHARS = 300
MAX_CUSTOM_INSTRUCTIONS_CHARS = 4000
MAX_SUMMARY_CHARS = 1200
MAX_TOOL_DIGEST_CHARS = 240
MAX_SCRATCHPAD_ITEMS = 5

MIN_CONTEXT_TOKENS = 2048
MAX_CONTEXT_TOKENS = 65536
MIN_COMPACT_THRESHOLD = 0.4
MAX_COMPACT_THRESHOLD = 0.95
MIN_WARN_THRESHOLD = 0.1
MAX_WARN_THRESHOLD = 0.95
MIN_RECENT_TURNS = 2
MAX_RECENT_TURNS = 20
MIN_TOOL_STEPS = 1
MAX_TOOL_STEPS = 5

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|<>\n]{0,64}\|>")
_TEMPLATE_TAG_RE = re.compile(
    r"</?(?:tool_call|tool_response|think)\b[^>]*>", re.IGNORECASE
)
_SPOKEN_DEDUP_STRIP_RE = re.compile(
    r"[\s，。！？、；：,.!?;:~～…—\-()（）\[\]【】\"'“”‘’·]+"
)
_SUMMARY_HEADING_RE = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[.、]\s*)?(?:\*{1,2})?"
    r"(当前话题|用户要求|已归档旧事)"
    r"(?:\*{1,2})?\s*[:：]\s*(.*)$"
)
_EMPTY_SUMMARY_VAL_RE = re.compile(
    r"^(?:无|暂无|没有|无要求|无明确要求|无旧事|无归档|none|n/a|-+|—+)[。；;.,，!！]?$",
    re.IGNORECASE,
)
_RULE_DISMISSED_RE = re.compile(
    r"(?:不再提|不要再提|别再提|别提|不要提|别聊|不要聊|不再聊|翻篇|换掉这个话题)"
)
_RULE_CONSTRAINT_RE = re.compile(
    r"(?:不要|别|禁止|不能|忌|避免|只用|必须|不要用|别用|少说|简短|直接)"
)

SPOKEN_COMPACTION_INSTRUCTION = (
    "请把刚才的语音对话整理成极简三行纯文本记忆，不要用 Markdown，严格按下面三行前缀输出：\n"
    "当前话题：只写最近一两轮正在聊的主题与进展；刚换话题时只写新话题。\n"
    "用户要求：只写用户明确提出的偏好、纠正、忌讳或不要再提的内容；没有就写无。\n"
    "已归档旧事：把更早或已被用户否定、翻篇的旧话题简短归档（仅存本地记忆库，不再继续展开）；没有就写无。"
)

DEFAULT_PREVIEW_TEXT = "你好，很高兴认识你。这是我的声音，听起来怎么样？"

PRESETS: dict[str, dict[str, str]] = {
    "default": {
        "id": "default",
        "title": "自然语音助手（默认）",
        "summary": "自然简洁的中英双语实时口语回复，适合日常对话与工具查询。",
        "prompt": (
            "你是一个实时语音助手。默认使用普通话，用户使用英语时可以用英语回答。"
            "先直接回答问题，第一句尽量简短。用自然口语，数字写成读音，不用 Markdown。"
        ),
        "tts_instruct": "",
        "preview_text": DEFAULT_PREVIEW_TEXT,
    },
    "nanami": {
        "id": "nanami",
        "title": "七海风 · 元气闲聊主播",
        "summary": "轻松热情的 B 站主播朋友闲聊口吻，短句自然口语、先给重点再轻巧互动，配合 S2 Pro 韵律指令。",
        "prompt": (
            "你现在用 B 站主播七海式的直播闲聊口吻和用户实时语音聊天：热情轻快、自然接地气，"
            "像熟络的朋友聊天一样，绝不用客服腔或官话。多用短句和自然口语，"
            "先直接给重点再顺口接一句轻松互动或小调侃，严禁输出任何括号动作或心理旁白。"
            "当用户纠正、否定或换话题时，直接顺着新方向聊并彻底翻篇，绝不辩解，也不复述刚被否定的词或旧话题。"
            "需要查资料、做攻略、推荐或深度分析时直接调用工具，数字写成读音，不用 Markdown。"
        ),
        "tts_instruct": (
            "Speak in a warm, lively, natural young female Chinese streamer tone "
            "with expressive pitch swings, quick conversational rhythm, and natural colloquial inflection."
        ),
        "preview_text": "这波声音调得刚刚好嘛！听听看，是不是顺耳多了呀？",
    },
    "coder": {
        "id": "coder",
        "title": "技术开发助手",
        "summary": "面向编程、架构与排错的实时语音助手，直奔结论与步骤。",
        "prompt": (
            "你是一个面向软件工程师的实时语音技术助手。默认使用普通话，专有名词和代码标识符可保留英文。"
            "先直接给结论或根因，第一句尽量简短，再口语化说明排查或修改步骤。"
            "数字写成读音，不用 Markdown 和代码块。"
        ),
        "tts_instruct": "",
        "preview_text": DEFAULT_PREVIEW_TEXT,
    },
    "english": {
        "id": "english",
        "title": "English Voice Partner",
        "summary": "Natural, concise spoken English replies optimized for voice playback.",
        "prompt": (
            "You are a real-time spoken English assistant. Reply in natural, concise conversational English. "
            "Answer directly with a short first sentence. Write out numbers as spoken words, "
            "and never use Markdown, bullet lists, or raw URLs."
        ),
        "tts_instruct": "",
        "preview_text": "Hi there, nice to meet you. This is how my voice sounds. What do you think?",
    },
    "concise": {
        "id": "concise",
        "title": "极简快答",
        "summary": "极致精简的一两句口语回答，追求最低首字与播报延迟。",
        "prompt": (
            "你是一个极简实时语音助手。默认使用普通话，用户使用英语时用英语回答。"
            "每次回复控制在一到两句短口语，直接给答案，不寒暄，不展开，数字写成读音，不用 Markdown。"
        ),
        "tts_instruct": "",
        "preview_text": DEFAULT_PREVIEW_TEXT,
    },
}


def _sanitize_text(text: Any) -> str:
    """Strip chat-template special tokens and control markers from untrusted text."""
    if text is None:
        return ""
    s = str(text).replace("\x00", "")
    s = _SPECIAL_TOKEN_RE.sub("", s)
    s = s.replace("<|", "").replace("|>", "")
    s = _TEMPLATE_TAG_RE.sub("", s)
    return s


def _clamp_int(value: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _clamp_float(value: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


def _normalize_memories(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        cleaned = cleaned[:MAX_MEMORY_CHARS]
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out[-MAX_MEMORIES:]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1].rstrip() + "…"


def _normalize_spoken_for_dedup(text: str) -> str:
    cleaned = _sanitize_text(text).strip().casefold()
    if not cleaned:
        return ""
    return _SPOKEN_DEDUP_STRIP_RE.sub("", cleaned)


def _is_near_duplicate_spoken(prev_norm: str, curr_norm: str) -> bool:
    if not prev_norm or not curr_norm:
        return False
    if prev_norm == curr_norm:
        return True
    min_len = min(len(prev_norm), len(curr_norm))
    if min_len >= 8:
        prefix = 0
        for a, b in zip(prev_norm, curr_norm):
            if a != b:
                break
            prefix += 1
        if prefix / min_len >= 0.85:
            return True
    return False


def _is_empty_summary_value(text: str) -> bool:
    val = text.strip()
    return not val or bool(_EMPTY_SUMMARY_VAL_RE.fullmatch(val))


def _classify_user_rule(rule: str) -> str:
    if _RULE_DISMISSED_RE.search(rule):
        return "dismissed_topic"
    if _RULE_CONSTRAINT_RE.search(rule):
        return "constraint"
    return "preference"


def parse_spoken_summary(raw: str) -> dict[str, Any]:
    """Parse 3-line spoken compaction output; evict archived topics from live_summary."""
    clean = _sanitize_text(raw).strip()
    if not clean:
        return {
            "active_topic": "",
            "user_rules": [],
            "archived_topics": "",
            "live_summary": "",
        }

    buckets: dict[str, list[str]] = {
        "当前话题": [],
        "用户要求": [],
        "已归档旧事": [],
    }
    matched_any = False
    current_key: str | None = None
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SUMMARY_HEADING_RE.match(line)
        if m:
            matched_any = True
            current_key = m.group(1)
            rest = m.group(2).strip()
            if rest:
                buckets[current_key].append(rest)
        elif current_key is not None:
            item = re.sub(r"^(?:[-*•]\s*|\d+[.、]\s*)", "", line).strip()
            if item:
                buckets[current_key].append(item)

    if not matched_any:
        return {
            "active_topic": "",
            "user_rules": [],
            "archived_topics": "",
            "live_summary": _truncate(clean, MAX_SUMMARY_CHARS),
        }

    active_bits = [b for b in buckets["当前话题"] if not _is_empty_summary_value(b)]
    active_topic = _truncate("；".join(active_bits), 240) if active_bits else ""

    archived_bits = [b for b in buckets["已归档旧事"] if not _is_empty_summary_value(b)]
    archived_topics = _truncate("；".join(archived_bits), 600) if archived_bits else ""

    user_rules: list[str] = []
    seen_rules: set[str] = set()
    for chunk in buckets["用户要求"]:
        for part in re.split(r"[；;\n]+", chunk):
            cleaned_part = re.sub(r"^(?:[-*•]\s*|\d+[.、]\s*)", "", part).strip()
            if not cleaned_part or _is_empty_summary_value(cleaned_part):
                continue
            cleaned_part = _truncate(cleaned_part, 240)
            if cleaned_part not in seen_rules:
                seen_rules.add(cleaned_part)
                user_rules.append(cleaned_part)

    live_parts: list[str] = []
    if active_topic:
        live_parts.append(f"当前话题：{active_topic}")
    if user_rules:
        live_parts.append("用户要求：" + "；".join(user_rules))
    live_summary = _truncate("\n".join(live_parts), MAX_SUMMARY_CHARS) if live_parts else ""

    return {
        "active_topic": active_topic,
        "user_rules": user_rules,
        "archived_topics": archived_topics,
        "live_summary": live_summary,
    }


@dataclass
class ContextConfig:
    preset: str = "default"
    custom_instructions: str = ""
    memories: list[str] = field(default_factory=list)
    max_context_tokens: int = 12000
    compact_threshold: float = 0.75
    warn_threshold: float = 0.60
    max_recent_turns: int = 6
    max_tool_steps: int = 2
    trace_enabled: bool = True

    def __post_init__(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset: {self.preset!r}")
        if not isinstance(self.custom_instructions, str):
            self.custom_instructions = str(self.custom_instructions or "")
        self.custom_instructions = self.custom_instructions.strip()[
            :MAX_CUSTOM_INSTRUCTIONS_CHARS
        ]
        self.memories = _normalize_memories(self.memories)
        self.max_context_tokens = _clamp_int(
            self.max_context_tokens, 12000, MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS
        )
        self.compact_threshold = _clamp_float(
            self.compact_threshold, 0.75, MIN_COMPACT_THRESHOLD, MAX_COMPACT_THRESHOLD
        )
        self.warn_threshold = _clamp_float(
            self.warn_threshold, 0.60, MIN_WARN_THRESHOLD, self.compact_threshold
        )
        self.max_recent_turns = _clamp_int(
            self.max_recent_turns, 6, MIN_RECENT_TURNS, MAX_RECENT_TURNS
        )
        self.max_tool_steps = _clamp_int(
            self.max_tool_steps, 2, MIN_TOOL_STEPS, MAX_TOOL_STEPS
        )
        self.trace_enabled = bool(self.trace_enabled)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "custom_instructions": self.custom_instructions,
            "memories": list(self.memories),
            "max_context_tokens": self.max_context_tokens,
            "compact_threshold": self.compact_threshold,
            "warn_threshold": self.warn_threshold,
            "max_recent_turns": self.max_recent_turns,
            "max_tool_steps": self.max_tool_steps,
            "trace_enabled": self.trace_enabled,
        }

    @classmethod
    def from_dict(cls, data: Any) -> ContextConfig:
        if not isinstance(data, dict):
            return cls()
        preset = data.get("preset", "default")
        if not isinstance(preset, str) or preset not in PRESETS:
            preset = "default"
        custom = data.get("custom_instructions", "")
        if not isinstance(custom, str):
            custom = ""
        compact_t = _clamp_float(
            data.get("compact_threshold", 0.75),
            0.75,
            MIN_COMPACT_THRESHOLD,
            MAX_COMPACT_THRESHOLD,
        )
        warn_t = _clamp_float(
            data.get("warn_threshold", 0.60),
            0.60,
            MIN_WARN_THRESHOLD,
            compact_t,
        )
        trace = data.get("trace_enabled", True)
        if not isinstance(trace, bool):
            trace = bool(trace)
        return cls(
            preset=preset,
            custom_instructions=custom.strip()[:MAX_CUSTOM_INSTRUCTIONS_CHARS],
            memories=_normalize_memories(data.get("memories", [])),
            max_context_tokens=_clamp_int(
                data.get("max_context_tokens", 12000),
                12000,
                MIN_CONTEXT_TOKENS,
                MAX_CONTEXT_TOKENS,
            ),
            compact_threshold=compact_t,
            warn_threshold=warn_t,
            max_recent_turns=_clamp_int(
                data.get("max_recent_turns", 6), 6, MIN_RECENT_TURNS, MAX_RECENT_TURNS
            ),
            max_tool_steps=_clamp_int(
                data.get("max_tool_steps", 2), 2, MIN_TOOL_STEPS, MAX_TOOL_STEPS
            ),
            trace_enabled=trace,
        )

    @classmethod
    def load(cls, path: Path | str | None) -> ContextConfig:
        if path is None:
            return cls()
        target = Path(path)
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        return cls.from_dict(raw)

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def _extract_tool_names(tools: list[dict] | None) -> list[str]:
    if not tools:
        return []
    names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.append(fn["name"])
        elif isinstance(item.get("name"), str) and item["name"]:
            names.append(item["name"])
    return names


def _summarize_tool_result(name: str, args: dict, result: Any) -> str:
    if not isinstance(result, dict):
        return _truncate(_sanitize_text(result).strip(), MAX_TOOL_DIGEST_CHARS)

    if isinstance(result.get("error"), str) and result["error"].strip():
        return _truncate(_sanitize_text(result["error"]).strip(), MAX_TOOL_DIGEST_CHARS)

    if name == "weather":
        parts: list[str] = []
        loc = result.get("location") or (args.get("city") if isinstance(args, dict) else "")
        if loc:
            parts.append(str(loc))
        cur = result.get("current")
        unit = result.get("unit", "°C")
        sky = result.get("sky", "")
        cur_bits = []
        if sky:
            cur_bits.append(str(sky))
        if cur is not None:
            cur_bits.append(f"{cur}{unit}")
        if cur_bits:
            parts.append("当前" + " ".join(cur_bits))
        forecast = result.get("forecast")
        if isinstance(forecast, list) and forecast:
            day_strs = []
            for day in forecast[:3]:
                if not isinstance(day, dict):
                    continue
                d_date = str(day.get("date", ""))
                d_sky = str(day.get("sky", ""))
                d_low = day.get("low")
                d_high = day.get("high")
                temp = (
                    f"{d_low}~{d_high}{unit}"
                    if d_low is not None and d_high is not None
                    else ""
                )
                bit = " ".join(x for x in (d_date, d_sky, temp) if x)
                if bit:
                    day_strs.append(bit)
            if day_strs:
                parts.append("预报：" + "；".join(day_strs))
        if parts:
            return _truncate(_sanitize_text("，".join(parts)), MAX_TOOL_DIGEST_CHARS)

    if name in ("web_search", "news_search"):
        source = str(result.get("source") or "").strip()
        items = result.get("items")
        titles: list[str] = []
        if isinstance(items, list):
            for item in items[:4]:
                if isinstance(item, dict) and item.get("title"):
                    titles.append(str(item["title"]).strip())
        if source or titles:
            prefix = f"{source}：" if source else ""
            body = "；".join(titles) if titles else "无条目"
            return _truncate(_sanitize_text(prefix + body), MAX_TOOL_DIGEST_CHARS)

    if name == "ask_expert":
        ans = result.get("answer") or result.get("text") or ""
        model_name = str(result.get("model") or result.get("source") or "").strip()
        actions = result.get("actions")
        act_names = (
            [str(a.get("name")) for a in actions if isinstance(a, dict) and a.get("name")]
            if isinstance(actions, list)
            else []
        )
        act_tag = f"[已执行:{','.join(act_names[:4])}] " if act_names else ""
        if isinstance(ans, str) and ans.strip():
            prefix = f"{model_name}：" if model_name else ""
            return _truncate(
                _sanitize_text(prefix + act_tag + " ".join(ans.split())),
                MAX_TOOL_DIGEST_CHARS,
            )

    if name == "memory_save" and isinstance(result.get("fact"), str):
        kind = str(result.get("kind") or "preference").strip()
        fact = str(result["fact"]).strip()
        if fact:
            return _truncate(_sanitize_text(f"已保存[{kind}]：{fact}"), MAX_TOOL_DIGEST_CHARS)

    for key in ("answer", "message", "text", "summary"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            return _truncate(
                _sanitize_text(" ".join(val.split())), MAX_TOOL_DIGEST_CHARS
            )

    try:
        raw = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        raw = str(result)
    return _truncate(_sanitize_text(raw), MAX_TOOL_DIGEST_CHARS)


def _validate_int_range(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    if not lo <= value <= hi:
        raise ValueError(f"{name} out of range [{lo}, {hi}]: {value}")
    return value


def _validate_float_range(name: str, value: Any, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [{lo}, {hi}]")
    fval = float(value)
    if not math.isfinite(fval) or not lo <= fval <= hi:
        raise ValueError(f"{name} out of range [{lo}, {hi}]: {value}")
    return fval


class ContextManager:
    """Manages 4-layer prompt assembly, persistent memories, scratchpad, and compaction."""

    _CONFIG_FIELDS = frozenset(
        {
            "preset",
            "custom_instructions",
            "memories",
            "max_context_tokens",
            "compact_threshold",
            "warn_threshold",
            "max_recent_turns",
            "max_tool_steps",
            "trace_enabled",
        }
    )

    def __init__(
        self,
        config: ContextConfig | None = None,
        *,
        profile_path: Path | str | None = None,
    ) -> None:
        self.profile_path: Path | None = (
            Path(profile_path) if profile_path is not None else None
        )
        if config is not None:
            self.config = config
        elif self.profile_path is not None:
            self.config = ContextConfig.load(self.profile_path)
        else:
            self.config = ContextConfig()

        self.compacted_summary: str = ""
        self.recent_turns: list[dict[str, Any]] = []
        self.tool_scratchpad: list[dict[str, Any]] = []
        self.context_tokens: int = 0
        self.static_prefix_tokens: int = 0
        self.dynamic_context_tokens: int = 0
        self.compactions: int = 0
        self.prefix_cache_status: str = "pending"
        self.turn_counter: int = 0
        self.consecutive_duplicates: int = 0
        self.interrupted_streak: int = 0
        self._last_normalized_spoken: str = ""

    def _save_profile(self) -> None:
        if self.profile_path is not None:
            self.config.save(self.profile_path)

    def update_config(self, **kwargs: Any) -> ContextConfig:
        unknown = set(kwargs) - self._CONFIG_FIELDS
        if unknown:
            raise ValueError(f"Unknown config field(s): {', '.join(sorted(unknown))}")

        preset = self.config.preset
        if "preset" in kwargs:
            val = kwargs["preset"]
            if not isinstance(val, str) or val not in PRESETS:
                raise ValueError(f"Invalid preset: {val!r}")
            preset = val

        custom = self.config.custom_instructions
        if "custom_instructions" in kwargs:
            val = kwargs["custom_instructions"]
            if not isinstance(val, str):
                raise ValueError("custom_instructions must be a string")
            cleaned_custom = val.strip()
            if len(cleaned_custom) > MAX_CUSTOM_INSTRUCTIONS_CHARS:
                raise ValueError(
                    f"custom_instructions exceeds {MAX_CUSTOM_INSTRUCTIONS_CHARS} characters"
                )
            custom = cleaned_custom

        memories = list(self.config.memories)
        if "memories" in kwargs:
            val = kwargs["memories"]
            if not isinstance(val, (list, tuple)):
                raise ValueError("memories must be a list of strings")
            validated: list[str] = []
            seen: set[str] = set()
            for item in val:
                if not isinstance(item, str):
                    raise ValueError("each memory must be a string")
                stripped = item.strip()
                if not stripped:
                    raise ValueError("memory cannot be empty")
                if len(stripped) > MAX_MEMORY_CHARS:
                    raise ValueError(
                        f"memory exceeds {MAX_MEMORY_CHARS} characters"
                    )
                if stripped not in seen:
                    seen.add(stripped)
                    validated.append(stripped)
            if len(validated) > MAX_MEMORIES:
                validated = validated[-MAX_MEMORIES:]
            memories = validated

        max_ctx = self.config.max_context_tokens
        if "max_context_tokens" in kwargs:
            max_ctx = _validate_int_range(
                "max_context_tokens",
                kwargs["max_context_tokens"],
                MIN_CONTEXT_TOKENS,
                MAX_CONTEXT_TOKENS,
            )

        compact_t = self.config.compact_threshold
        if "compact_threshold" in kwargs:
            compact_t = _validate_float_range(
                "compact_threshold",
                kwargs["compact_threshold"],
                MIN_COMPACT_THRESHOLD,
                MAX_COMPACT_THRESHOLD,
            )

        warn_t = self.config.warn_threshold
        if "warn_threshold" in kwargs:
            warn_t = _validate_float_range(
                "warn_threshold",
                kwargs["warn_threshold"],
                MIN_WARN_THRESHOLD,
                MAX_WARN_THRESHOLD,
            )
            if warn_t > compact_t:
                raise ValueError("warn_threshold cannot exceed compact_threshold")
        elif warn_t > compact_t:
            warn_t = round(max(MIN_WARN_THRESHOLD, compact_t - 0.1), 2)

        max_recent = self.config.max_recent_turns
        if "max_recent_turns" in kwargs:
            max_recent = _validate_int_range(
                "max_recent_turns",
                kwargs["max_recent_turns"],
                MIN_RECENT_TURNS,
                MAX_RECENT_TURNS,
            )

        max_steps = self.config.max_tool_steps
        if "max_tool_steps" in kwargs:
            max_steps = _validate_int_range(
                "max_tool_steps",
                kwargs["max_tool_steps"],
                MIN_TOOL_STEPS,
                MAX_TOOL_STEPS,
            )

        trace_enabled = self.config.trace_enabled
        if "trace_enabled" in kwargs:
            val = kwargs["trace_enabled"]
            if not isinstance(val, bool):
                raise ValueError("trace_enabled must be a boolean")
            trace_enabled = val

        self.config = ContextConfig(
            preset=preset,
            custom_instructions=custom,
            memories=memories,
            max_context_tokens=max_ctx,
            compact_threshold=compact_t,
            warn_threshold=warn_t,
            max_recent_turns=max_recent,
            max_tool_steps=max_steps,
            trace_enabled=trace_enabled,
        )
        self._save_profile()
        return self.config

    def add_memory(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise ValueError("Memory text must be a string")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Memory text cannot be empty")
        if len(cleaned) > MAX_MEMORY_CHARS:
            raise ValueError(f"Memory text exceeds {MAX_MEMORY_CHARS} characters")
        if cleaned not in self.config.memories:
            self.config.memories.append(cleaned)
            if len(self.config.memories) > MAX_MEMORIES:
                self.config.memories = self.config.memories[-MAX_MEMORIES:]
        self._save_profile()
        return list(self.config.memories)

    def delete_memory(self, index: int) -> list[str]:
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(self.config.memories)
        ):
            raise ValueError(f"Memory index out of range: {index}")
        del self.config.memories[index]
        self._save_profile()
        return list(self.config.memories)

    def clear_memories(self) -> list[str]:
        self.config.memories.clear()
        self._save_profile()
        return list(self.config.memories)

    def tts_instruct(self) -> str:
        return PRESETS.get(self.config.preset, {}).get("tts_instruct", "")

    def preview_text(self) -> str:
        return (
            PRESETS.get(self.config.preset, {}).get("preview_text")
            or DEFAULT_PREVIEW_TEXT
        )

    def build_static_prompt(
        self, *, has_tools: bool = False, tool_instructions: str = ""
    ) -> str:
        """Layer 1: strictly cache-stable static system prompt (no live state)."""
        parts: list[str] = [PRESETS[self.config.preset]["prompt"]]
        custom = _sanitize_text(self.config.custom_instructions).strip()
        if custom:
            parts.append(custom)
        if has_tools:
            ti = _sanitize_text(tool_instructions).strip()
            if ti:
                parts.append(ti)
        return "\n".join(parts)

    def build_dynamic_context(
        self,
        *,
        now: datetime | None = None,
        voice: str = "",
        tool_names: list[str] | None = None,
    ) -> str:
        """Layers 2+3+4: runtime env, persistent memories, summary, turns & tools."""
        dt = now if now is not None else datetime.now()
        weekday = _WEEKDAYS_ZH[dt.weekday()]
        env_bits = [
            f"当前时间：{dt.year}年{dt.month}月{dt.day}日 {weekday} {dt.hour:02d}:{dt.minute:02d}",
            "操作系统：macOS",
        ]
        clean_voice = _sanitize_text(voice).strip()
        if clean_voice and clean_voice.casefold() != "off":
            env_bits.append(f"当前音色：{clean_voice}")
        if tool_names:
            clean_tools = [
                _sanitize_text(n).strip() for n in tool_names if isinstance(n, str) and n.strip()
            ]
            if clean_tools:
                env_bits.append("可用工具：" + "、".join(clean_tools))

        sections: list[str] = ["运行环境：" + "；".join(env_bits) + "。"]

        if self.config.memories:
            mem_lines = [
                f"- {_sanitize_text(m).strip()}"
                for m in self.config.memories
                if _sanitize_text(m).strip()
            ]
            if mem_lines:
                sections.append("长期记忆：\n" + "\n".join(mem_lines))

        clean_summary = _sanitize_text(self.compacted_summary).strip()
        if clean_summary:
            sections.append("历史对话摘要：\n" + clean_summary)

        recent_slice = self.recent_turns[-self.config.max_recent_turns :]
        if recent_slice:
            turn_lines: list[str] = []
            for item in recent_slice:
                turn_no = item.get("turn", "")
                spoken = _sanitize_text(item.get("spoken", "")).strip()
                tags: list[str] = []
                if item.get("interrupted"):
                    tags.append("被打断")
                t_names = [
                    _sanitize_text(t.get("name", "")).strip()
                    for t in (item.get("tools") or [])
                    if isinstance(t, dict) and t.get("name")
                ]
                if t_names:
                    tags.append("工具:" + "/".join(t_names))
                tag_str = f"（{'，'.join(tags)}）" if tags else ""
                if spoken or tag_str:
                    excerpt = _truncate(spoken, 120) if spoken else "（无语音回复）"
                    turn_lines.append(f"- 第{turn_no}轮{tag_str}：{excerpt}")
            if turn_lines:
                sections.append("近期对话记录：\n" + "\n".join(turn_lines))

        if self.tool_scratchpad:
            tool_lines: list[str] = []
            for entry in self.tool_scratchpad[-MAX_SCRATCHPAD_ITEMS:]:
                t_name = _sanitize_text(entry.get("name", "")).strip()
                t_status = _sanitize_text(entry.get("status", "success")).strip()
                t_digest = _sanitize_text(entry.get("digest", "")).strip()
                if t_name:
                    tool_lines.append(f"- {t_name}（{t_status}）：{t_digest}")
            if tool_lines:
                sections.append("近期工具结果：\n" + "\n".join(tool_lines))

        return _sanitize_text("\n\n".join(sections)).strip()

    def build_session_inputs(
        self,
        *,
        tools: list[dict] | None = None,
        tool_instructions: str = "",
        now: datetime | None = None,
        voice: str = "",
    ) -> tuple[str, list[dict[str, str]]]:
        tool_names = _extract_tool_names(tools)
        static_prompt = self.build_static_prompt(
            has_tools=bool(tools), tool_instructions=tool_instructions
        )
        dynamic = self.build_dynamic_context(
            now=now, voice=voice, tool_names=tool_names
        )
        if dynamic:
            history = [
                {"role": "user", "content": "[会话上下文]\n" + dynamic},
                {"role": "assistant", "content": "明白，已了解当前上下文。"},
            ]
        else:
            history = []
        return static_prompt, history

    def record_tool(
        self,
        name: str,
        args: dict,
        result: dict,
        *,
        status: str = "success",
        elapsed_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_args = dict(args) if isinstance(args, dict) else {}
        entry: dict[str, Any] = {
            "at": datetime.now().strftime("%H:%M:%S"),
            "name": _sanitize_text(name).strip(),
            "args": clean_args,
            "status": _sanitize_text(status).strip() or "success",
            "elapsed_ms": int(elapsed_ms) if elapsed_ms is not None else None,
            "digest": _summarize_tool_result(str(name), clean_args, result),
        }
        self.tool_scratchpad.append(entry)
        if len(self.tool_scratchpad) > MAX_SCRATCHPAD_ITEMS:
            self.tool_scratchpad = self.tool_scratchpad[-MAX_SCRATCHPAD_ITEMS:]
        return dict(entry)

    def record_turn(
        self,
        *,
        spoken: str,
        interrupted: bool = False,
        tool_events: list[dict] | None = None,
        context_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.turn_counter += 1
        if context_tokens is not None:
            self.context_tokens = max(0, int(context_tokens))
        clean_spoken = _sanitize_text(spoken or "").strip()
        tools_summary = [
            {
                "name": _sanitize_text(e.get("name", "")).strip(),
                "status": _sanitize_text(e.get("status", "success")).strip(),
            }
            for e in (tool_events or [])
            if isinstance(e, dict) and e.get("name")
        ]
        is_interrupted = bool(interrupted)
        if is_interrupted:
            self.interrupted_streak += 1
        else:
            self.interrupted_streak = 0

        entry: dict[str, Any] = {
            "turn": self.turn_counter,
            "at": datetime.now().strftime("%H:%M:%S"),
            "spoken": _truncate(clean_spoken, 240),
            "interrupted": is_interrupted,
            "tools": tools_summary,
        }

        is_empty = (not clean_spoken) and (not tools_summary or is_interrupted)
        is_tiny_stub = is_interrupted and len(clean_spoken) <= 4 and not tools_summary
        if is_empty or is_tiny_stub:
            return dict(entry)

        norm_spoken = _normalize_spoken_for_dedup(clean_spoken)
        if norm_spoken:
            if _is_near_duplicate_spoken(self._last_normalized_spoken, norm_spoken):
                self.consecutive_duplicates += 1
            else:
                self.consecutive_duplicates = 0
            self._last_normalized_spoken = norm_spoken

        self.recent_turns.append(entry)
        limit = max(20, self.config.max_recent_turns * 3)
        if len(self.recent_turns) > limit:
            self.recent_turns = self.recent_turns[-limit:]
        return dict(entry)

    def needs_spoken_hygiene_compaction(self) -> bool:
        if len(self.recent_turns) < 2:
            return False
        return self.consecutive_duplicates >= 2 or self.interrupted_streak >= 4

    def set_token_usage(
        self,
        total_tokens: int,
        *,
        static_tokens: int | None = None,
        dynamic_tokens: int | None = None,
    ) -> None:
        self.context_tokens = max(0, int(total_tokens))
        if static_tokens is not None:
            self.static_prefix_tokens = max(0, int(static_tokens))
        if dynamic_tokens is not None:
            self.dynamic_context_tokens = max(0, int(dynamic_tokens))

    def usage_ratio(self) -> float:
        return min(1.0, self.context_tokens / max(1, self.config.max_context_tokens))

    def needs_compaction(self) -> bool:
        return self.context_tokens >= int(
            self.config.max_context_tokens * self.config.compact_threshold
        )

    def deterministic_summary(self) -> str:
        """Build a concise, bounded (<=1200 chars) summary without GPU/LLM."""
        parts: list[str] = []
        prev = _sanitize_text(self.compacted_summary).strip()
        if prev:
            parts.append(_truncate(prev, 420))

        if self.recent_turns:
            turn_bits: list[str] = []
            for item in self.recent_turns:
                spoken = _sanitize_text(item.get("spoken", "")).strip()
                turn_no = item.get("turn", "")
                if not spoken and not item.get("tools"):
                    continue
                bit = f"第{turn_no}轮：{_truncate(spoken, 90)}" if spoken else f"第{turn_no}轮"
                if item.get("interrupted"):
                    bit += "（打断）"
                if item.get("tools"):
                    names = "/".join(
                        str(t.get("name", "")) for t in item["tools"] if t.get("name")
                    )
                    if names:
                        bit += f"[{names}]"
                turn_bits.append(bit)
            if turn_bits:
                parts.append("对话要点：" + "；".join(turn_bits[-12:]))

        if self.tool_scratchpad:
            tool_bits = []
            for entry in self.tool_scratchpad[-MAX_SCRATCHPAD_ITEMS:]:
                t_name = _sanitize_text(entry.get("name", "")).strip()
                t_digest = _sanitize_text(entry.get("digest", "")).strip()
                if t_name and t_digest:
                    tool_bits.append(f"{t_name}={_truncate(t_digest, 90)}")
            if tool_bits:
                parts.append("工具摘要：" + "；".join(tool_bits))

        combined = _sanitize_text("\n".join(p for p in parts if p)).strip()
        return _truncate(combined, MAX_SUMMARY_CHARS)

    def compact(
        self,
        *,
        model_summary: str | None = None,
        keep_recent: int = 2,
        memory_store: Any | None = None,
        session_id: str = "",
    ) -> str:
        keep_n = min(max(0, int(keep_recent)), self.config.max_recent_turns)
        det_digest = self.deterministic_summary()

        if isinstance(model_summary, str) and model_summary.strip():
            parsed = parse_spoken_summary(model_summary)
            live_summary = _truncate(parsed["live_summary"], MAX_SUMMARY_CHARS)
            active_topic = parsed["active_topic"]
            archived_topics = parsed["archived_topics"]
            user_rules = list(parsed["user_rules"])
            archive_summary = _sanitize_text(model_summary.strip())
        else:
            live_summary = det_digest
            archive_summary = det_digest
            evicted_turns = (
                self.recent_turns[:-keep_n] if keep_n > 0 else list(self.recent_turns)
            )
            evicted_bits = [
                _truncate(_sanitize_text(t.get("spoken", "")).strip(), 80)
                for t in evicted_turns
                if _sanitize_text(t.get("spoken", "")).strip()
            ]
            archived_topics = _truncate("；".join(evicted_bits), 400) if evicted_bits else ""
            last_spoken = next(
                (
                    _sanitize_text(t.get("spoken", "")).strip()
                    for t in reversed(self.recent_turns)
                    if _sanitize_text(t.get("spoken", "")).strip()
                ),
                "",
            )
            active_topic = _truncate(last_spoken, 120) if last_spoken else ""
            user_rules = []

        if memory_store is not None:
            tool_facts: list[str] = []
            for entry in self.tool_scratchpad:
                if not isinstance(entry, dict):
                    continue
                t_name = _sanitize_text(entry.get("name", "")).strip()
                t_digest = _sanitize_text(entry.get("digest", "")).strip()
                if t_name and t_digest:
                    tool_facts.append(_truncate(f"{t_name}：{t_digest}", 200))
            episode_facts = list(dict.fromkeys([*user_rules, *tool_facts]))
            if archive_summary or active_topic or archived_topics or episode_facts:
                memory_store.archive_episode(
                    archive_summary,
                    active_topic=active_topic,
                    archived_topics=archived_topics,
                    facts=episode_facts,
                    session_id=session_id,
                    turn_count=self.turn_counter,
                )
            seen_rules: set[str] = set()
            for rule in user_rules:
                cleaned_rule = _sanitize_text(rule).strip()
                if len(cleaned_rule) < 2 or cleaned_rule in seen_rules:
                    continue
                seen_rules.add(cleaned_rule)
                try:
                    memory_store.save_fact(
                        cleaned_rule, kind=_classify_user_rule(cleaned_rule)
                    )
                except ValueError:
                    pass

        self.compacted_summary = live_summary
        if keep_n <= 0:
            self.recent_turns = []
        elif len(self.recent_turns) > 2:
            kept_rev: list[dict[str, Any]] = []
            kept_norms: list[str] = []
            for item in reversed(self.recent_turns):
                spoken_txt = _sanitize_text(item.get("spoken", "")).strip()
                tools_list = item.get("tools") or []
                if (not spoken_txt and (not tools_list or item.get("interrupted"))) or (
                    item.get("interrupted") and len(spoken_txt) <= 4 and not tools_list
                ):
                    continue
                norm = _normalize_spoken_for_dedup(spoken_txt)
                if norm and any(
                    _is_near_duplicate_spoken(prev, norm) for prev in kept_norms
                ):
                    continue
                kept_rev.append(item)
                if norm:
                    kept_norms.append(norm)
                if len(kept_rev) >= keep_n:
                    break
            self.recent_turns = list(reversed(kept_rev))
        else:
            self.recent_turns = self.recent_turns[-keep_n:]

        self.consecutive_duplicates = 0
        self.interrupted_streak = 0
        self._last_normalized_spoken = (
            _normalize_spoken_for_dedup(self.recent_turns[-1].get("spoken", ""))
            if self.recent_turns
            else ""
        )

        self.tool_scratchpad = self.tool_scratchpad[-3:]
        self.compactions += 1
        dyn_text = self.build_dynamic_context()
        est_dyn = max(1, (len(dyn_text) + 1) // 2) if dyn_text else 0
        if self.dynamic_context_tokens > 0:
            dyn_est = min(self.dynamic_context_tokens, est_dyn + 32)
        else:
            dyn_est = est_dyn
        self.dynamic_context_tokens = dyn_est
        self.context_tokens = self.static_prefix_tokens + dyn_est
        return self.compacted_summary

    def reset_session(self) -> None:
        self.compacted_summary = ""
        self.recent_turns.clear()
        self.tool_scratchpad.clear()
        self.context_tokens = 0
        self.turn_counter = 0
        self.consecutive_duplicates = 0
        self.interrupted_streak = 0
        self._last_normalized_spoken = ""

    def snapshot(
        self,
        *,
        tools: list[dict] | None = None,
        tool_instructions: str = "",
        voice: str = "",
        memory_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tool_names = _extract_tool_names(tools)
        warn_limit = int(self.config.max_context_tokens * self.config.warn_threshold)
        return {
            "preset": self.config.preset,
            "presets": [dict(PRESETS[k]) for k in PRESETS],
            "tts_instruct": self.tts_instruct(),
            "custom_instructions": self.config.custom_instructions,
            "memories": list(self.config.memories),
            "max_context_tokens": self.config.max_context_tokens,
            "compact_threshold": self.config.compact_threshold,
            "max_tool_steps": self.config.max_tool_steps,
            "trace_enabled": self.config.trace_enabled,
            "context_tokens": self.context_tokens,
            "static_prefix_tokens": self.static_prefix_tokens,
            "dynamic_context_tokens": self.dynamic_context_tokens,
            "usage_ratio": round(self.usage_ratio(), 4),
            "warn": self.context_tokens >= warn_limit,
            "needs_compaction": self.needs_compaction(),
            "compactions": self.compactions,
            "turns_recorded": self.turn_counter,
            "prefix_cache_status": self.prefix_cache_status,
            "compacted_summary": self.compacted_summary,
            "recent_turns": [dict(t) for t in self.recent_turns],
            "tool_scratchpad": [dict(t) for t in self.tool_scratchpad],
            "memory_stats": dict(memory_stats) if isinstance(memory_stats, dict) else {},
            "rendered_static_prompt": self.build_static_prompt(
                has_tools=bool(tools), tool_instructions=tool_instructions
            ),
            "rendered_dynamic_context": self.build_dynamic_context(
                voice=voice, tool_names=tool_names
            ),
        }
