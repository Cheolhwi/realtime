"""External/local OpenAI & Anthropic LLM delegation tool (`ask_expert`)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from tools.manager import Tool, ToolError

DEFAULT_DELEGATE_NAME = "delegate.local.json"
DEFAULT_FILLER_TEXT = "我想一下。"
DEFAULT_SYSTEM_PROMPT = (
    "你是本地语音助手背后的深度推理与任务执行专家，你的回答会直接送给语音合成（S2 Pro）播报给用户听。\n"
    "【口语播报规范】\n"
    "1. 默认使用自然流畅的口语中文回答（若用户用英文提问则用英文），控制在两到四句、约六十到一百五十字；"
    "先直接说出核心结论和一到两个具体事实。若问题涉及长攻略、复杂对比或代码，先口头提炼最关键的重点，再询问用户要不要展开细节。\n"
    "2. 本地语音助手已经播报过等待垫音，绝对不要以“好的，我帮你查一下”“我这就去搜”等过渡语开头，直接进入答案正题。\n"
    "3. 数字、时间、温度、百分比一律写成口语读音（例如“十五度”“早上九点半”“百分之四十”）；"
    "严禁输出 Markdown 标题、项目符号列表、编号列表、代码块、表格、原始网址链接，也严禁输出括号舞台动作或旁白（如（笑）（清清嗓子））。\n"
    "【工具与检索纪律】\n"
    "4. 调用 web_search 或 news / news_search 前，必须先提炼具体实体名称与核心意图为干净关键词，"
    "严禁把“哎哟喂、行行行、专家工具、专家模式、刚才提到”等闲聊废话或元话术放进搜索词。\n"
    "5. 拿到搜索结果后先核验相关性；若结果跑题或信息不足，改写更精准的关键词重新搜索一次再回答。\n"
    "6. 需要回忆前面聊过的话题、实体或用户偏好时，主动调用 memory_search；"
    "当用户表达长期偏好、习惯或要求避开某类话题或口癖时，主动调用 memory_save 记住。"
)

VALID_PROTOCOLS = ("openai", "anthropic")
VALID_ROUTING_MODES = ("smart", "prefer_expert", "explicit")
ANTHROPIC_VERSION = "2023-06-01"
MAX_ANSWER_CHARS = 6000
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_URL_CHARS = 512
MAX_SYSTEM_PROMPT_CHARS = 4000
MAX_TOOL_RESULT_CHARS = 4000
MAX_FILLER_CHARS = 30

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_SEARCH_TOOL_NAMES = frozenset({"web_search", "news", "news_search"})
_TRACKED_QUERY_TOOLS = frozenset({"web_search", "news", "news_search", "weather", "memory_search"})

_AUTO_ESCALATION_WRAPPER_RE = re.compile(
    r"请直接完成刚才向用户承诺的[^。！？\n]*[。！？]?|刚才已向用户口头提到[：:]?"
)
_REQUEST_META_FILLER_RE = re.compile(
    r"我这就用专家工具给你查|我这就用专家模式给你查|我这就用专家模式给你整|"
    r"我这就用专家工具|我这就用专家模式|用专家工具给你查|用专家模式给你查|"
    r"用专家模式|用专家工具|专家模式|专家工具|深度推理工具|"
    r"不哎哟喂了|哎哟喂|哎哟|行行行|行吧|好嘞|"
    r"我现在就给你查|我现在就帮你查|我现在就给你搜|我现在就帮你搜|"
    r"我现在就查|我现在就搜|我这就去搜|我这就去查|我这就给你查|我这就给你搜|"
    r"我这就帮你查|我这就帮你搜|这就给你补上|刚手滑没点下去|等我两秒|"
    r"马上给你报菜名|这就给你整明白|先搜一下|先查一下"
)
_QUERY_META_FILLER_RE = re.compile(
    r"请直接完成刚才向用户承诺的[^。！？\n]*[。！？]?|"
    r"刚才已向用户口头提到[：:]?|"
    r"我这就用专家工具给你查|我这就用专家模式给你查|我这就用专家模式给你整|"
    r"用专家工具给你查|用专家模式给你查|用专家模式|用专家工具|"
    r"专家模式|专家工具|不哎哟喂了|哎哟喂|哎哟|行行行|好嘞|刚才提到"
)
_VAGUE_ZH_TRIGGER_RE = re.compile(
    r"查一下|查一查|查下|搜一下|搜一搜|搜下|帮我看看|帮我查|帮我搜|给我查|给我搜|"
    r"这个|那个|这儿|那儿|这里|那里|刚才|刚刚|前面|上面|它|他们|它们|那家|这家|"
    r"那个地方|这个地方|这件事|那件事"
)
_VAGUE_EN_TRIGGER_RE = re.compile(
    r"\b(?:check it|look (?:it|that|this) up|search (?:it|that|this)|"
    r"about (?:it|that|this)|that one|this one)\b",
    re.IGNORECASE,
)
_VAGUE_SCAFFOLD_RE = re.compile(
    r"请帮我|帮我看看|帮我查一下|帮我搜一下|帮我查|帮我搜|给我查一下|给我搜一下|给我查|给我搜|"
    r"查一下|查一查|查下|搜一下|搜一搜|搜下|看看|问问|说说|聊聊|告诉我|"
    r"请问|麻烦|帮我|给我|顺便|再|先|直接|快|马上|现在|到底|具体|详细|相关|有关|"
    r"那个地方|这个地方|这件事|那件事|刚才说的|前面提到的|刚才提到的|"
    r"这个|那个|这儿|那儿|这里|那里|刚才|刚刚|前面|之前|上面|那家|这家|他们|它们|它|"
    r"营业时间|开放时间|怎么预约|怎么去|预约方式|预约|门票|地址|价格|电话|路线|交通|"
    r"攻略|介绍|评价|情况|信息|内容|细节|详情|方法|步骤|原因|结果|东西|事情|地方|问题|消息|后续|进展|更新|状态|"
    r"今天|明天|最近|目前|最新|怎么回事|怎么样|怎么|如何|什么|啥|哪里|哪儿|哪些|哪个|哪|"
    r"是不是|有没有|能不能|可以吗|吗|呢|吧|啊|呀|哦|了|的|地|得|和|与|及|跟|都|也|就|很|个|说|提到|"
    r"\b(?:please|can you|could you|help me|check|look|up|search|find|tell|me|more|about|"
    r"it|that|this|one|thing|place|the|a|an|for|of|to|is|are|what|how|where|when)\b",
    re.IGNORECASE,
)
_COMPACT_PUNCT_RE = re.compile(r"[\s，,。！？!?.；;：:、（）()【】\[\]\"'“”‘’\-—~～]+")
_TRIM_QUERY_PUNCT = " \t\r\n,，。！？!?.：:；;、（）()【】[]\"'“”‘’"
_WORD_OR_CJK_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

_FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?(.*?)```", re.DOTALL)
_MD_LINK_RE = re.compile(r"!?\[([^\]]+)\]\((https?://[^)\s]+)\)")
_RAW_URL_RE = re.compile(
    r"https?://[^\s<>\"'()（）\[\]【】《》“”‘’，。！？；：、\u4e00-\u9fff]+"
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|<>\n]{0,64}\|>")
_TEMPLATE_TAG_RE = re.compile(
    r"</?(?:tool_call|function|parameter|tool_response|think)\b[^>]*>", re.IGNORECASE
)
_EMPTY_PARENS_RE = re.compile(r"[（(]\s*[)）]")
_STAGE_DIRECTION_ZH_RE = re.compile(
    r"[（(]([^）()\n]{1,16})[)）]"
)
_STAGE_DIRECTION_CUES_RE = re.compile(
    r"笑|轻笑|偷笑|大笑|微笑|苦笑|干笑|咯咯|嘻嘻|哈哈|噗|"
    r"清清嗓子|清嗓|咳嗽|轻咳|叹气|叹了口气|深吸一口气|呼气|吸气|"
    r"停顿|稍作停顿|稍微停顿|略微停顿|顿了顿|沉默|思考|思索|"
    r"小声|低声|压低声音|语气|语速|眨眼|摊手|耸肩|摆手|点头|摇头|"
    r"拍手|鼓掌|打哈欠|憋笑|撇嘴|挠头|敲黑板|划重点|内心|旁白|画外音|动作|表情"
)
_STAGE_DIRECTION_EN_RE = re.compile(
    r"\(\s*(?:laughs?|chuckles?|giggles?|sighs?|pauses?|clears?\s+throat|"
    r"coughs?|whispers?|thinking|smiles?|grins?|shrugs?|nods?)\s*\)",
    re.IGNORECASE,
)
_SPOKEN_TRUNCATE_SUFFIX = "详细内容我放到控制台了，要展开说说吗？"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])|(?<=\.)(?=\s|$|[\u4e00-\u9fff\"'”’）)])")


def _http_module():
    try:
        import httpx2 as http
    except ImportError:
        import httpx as http
    return http


def _validate_base_url(value: str) -> str:
    if not isinstance(value, str):
        raise ToolError("Base URL 必须是字符串。")
    url = value.strip().rstrip("/")
    if not url:
        return ""
    if len(url) > MAX_URL_CHARS or _CTRL_CHARS_RE.search(url) or any(ch.isspace() for ch in url):
        raise ToolError("Base URL 格式无效。")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ToolError("Base URL 格式无效。") from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError("Base URL 仅支持 http:// 或 https:// 地址。")
    return url


def _validate_protocol(value: str) -> str:
    if not isinstance(value, str):
        raise ToolError("协议参数必须是字符串。")
    proto = value.strip().lower() or "openai"
    if proto not in VALID_PROTOCOLS:
        raise ToolError("协议仅支持 openai 或 anthropic。")
    return proto


def _validate_routing_mode(value: str) -> str:
    if not isinstance(value, str):
        raise ToolError("委派路由模式必须是字符串。")
    mode = value.strip().lower() or "smart"
    if mode not in VALID_ROUTING_MODES:
        raise ToolError("委派路由模式仅支持 smart、prefer_expert 或 explicit。")
    return mode


def _validate_single_line(value: str, label: str, max_len: int = 512) -> str:
    if not isinstance(value, str):
        raise ToolError(f"{label}必须是字符串。")
    cleaned = value.strip()
    if len(cleaned) > max_len or _CTRL_CHARS_RE.search(cleaned):
        raise ToolError(f"{label}包含无效字符或长度超限。")
    return cleaned


def _parse_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return bool(value)


def _clamp_float(value, default: float, low: float, high: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ToolError("数值参数不能为布尔值。")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ToolError("数值参数格式无效。") from None
    if not math.isfinite(num):
        raise ToolError("数值参数无效。")
    return max(low, min(high, num))


def _clamp_int(value, default: int, low: int, high: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ToolError("整数参数不能为布尔值。")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ToolError("整数参数格式无效。") from None
    if not math.isfinite(num):
        raise ToolError("整数参数无效。")
    return max(low, min(high, int(round(num))))


def _scrub_secret(text: str, secret: str) -> str:
    if not text:
        return ""
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def _strip_thinking(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def _cap_answer(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_ANSWER_CHARS:
        return text[: MAX_ANSWER_CHARS - 1].rstrip() + "…"
    return text


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 1].rstrip() + "…"


def _inspect_and_enrich_request(
    question: str, extra_context: str = ""
) -> tuple[str, bool, str]:
    """Inspect outgoing question + context and add grounding guidance when underspecified.

    Returns ``(user_prompt, needs_context_resolution, substantive_q)``.
    """
    q = question.strip() if isinstance(question, str) else ""
    ectx = extra_context.strip() if isinstance(extra_context, str) else ""

    stripped = _AUTO_ESCALATION_WRAPPER_RE.sub(" ", q)
    stripped = _REQUEST_META_FILLER_RE.sub(" ", stripped)
    substantive_q = " ".join(stripped.split()).strip(_TRIM_QUERY_PUNCT)
    compact_substantive = _COMPACT_PUNCT_RE.sub("", substantive_q)

    auto_escalated = ectx.lower().startswith("auto_escalated")
    vague_hit = bool(
        _VAGUE_ZH_TRIGGER_RE.search(substantive_q)
        or _VAGUE_EN_TRIGGER_RE.search(substantive_q)
    )
    residual = ""
    if vague_hit:
        residual = _COMPACT_PUNCT_RE.sub("", _VAGUE_SCAFFOLD_RE.sub(" ", substantive_q))

    needs_context_resolution = bool(
        auto_escalated
        or len(compact_substantive) < 8
        or (vague_hit and len(residual) < 4)
    )

    user_prompt = q
    if ectx:
        user_prompt = f"{user_prompt}\n\n补充信息：{ectx}"
    if needs_context_resolution:
        hint_core = (
            f"（仅提取到有限片段：{substantive_q}）"
            if substantive_q
            else "（几乎不包含具体实体或查询对象）"
        )
        grounding = (
            f"【请求核查提示】上述原始语音提问信息不完整、包含指代词或过多口语客套{hint_core}。"
            "在调用 web_search 或 news / news_search 之前，请务必先根据系统提示中的「当前对话背景与用户记忆」"
            "推断用户真正想查的具体实体与意图；若上下文仍不明确，请先调用 memory_search 检索历史话题与偏好。"
            "严禁把“哎哟喂、行行行、专家工具、专家模式、刚才提到”等口语废话或元话术直接拿去搜索。"
        )
        user_prompt = f"{user_prompt}\n\n{grounding}"
    return user_prompt, needs_context_resolution, substantive_q


def _sanitize_search_query(raw_query: str) -> tuple[str, str]:
    """Strip conversational meta-filler from search/news queries while keeping entities."""
    raw = " ".join(raw_query.split()).strip()
    if not raw:
        return "", ""
    cleaned = _QUERY_META_FILLER_RE.sub(" ", raw)
    cleaned = " ".join(cleaned.split()).strip(_TRIM_QUERY_PUNCT)
    if not cleaned or not _WORD_OR_CJK_RE.search(cleaned):
        return raw, raw
    return raw, cleaned


def _extract_sub_tool_digest(
    fn_name: str, args: dict[str, Any], result: dict[str, Any], *, max_chars: int = 160
) -> str:
    """Build a compact human-readable digest (<= max_chars) of a sub-tool result."""
    if not isinstance(result, dict):
        return _truncate_text(str(result), max_chars)
    err = result.get("error")
    if isinstance(err, str) and err.strip():
        return _truncate_text(err, max_chars)

    if fn_name == "weather":
        parts: list[str] = []
        loc = result.get("location") or (args.get("city") if isinstance(args, dict) else "")
        if loc:
            parts.append(str(loc))
        sky = result.get("sky")
        cur = result.get("current")
        unit = result.get("unit", "°C")
        if sky:
            parts.append(str(sky))
        if cur is not None:
            parts.append(f"{cur}{unit}")
        if parts:
            return _truncate_text(" ".join(parts), max_chars)

    for key in ("answer", "summary", "text", "message"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            return _truncate_text(val, max_chars)

    for list_key in ("results", "items", "matches", "memories"):
        rows = result.get(list_key)
        if isinstance(rows, list) and rows:
            titles: list[str] = []
            for row in rows[:4]:
                if isinstance(row, dict):
                    label = (
                        row.get("title")
                        or row.get("summary")
                        or row.get("text")
                        or row.get("content")
                    )
                    if isinstance(label, str) and label.strip():
                        titles.append(" ".join(label.split()))
                elif isinstance(row, str) and row.strip():
                    titles.append(" ".join(row.split()))
            if titles:
                src = result.get("source")
                prefix = f"{str(src).strip()}：" if isinstance(src, str) and src.strip() else ""
                return _truncate_text(prefix + "；".join(titles), max_chars)

    try:
        raw = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        raw = str(result)
    return _truncate_text(raw, max_chars)


def _strip_stage_directions(text: str) -> str:
    def _replace_zh(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if _STAGE_DIRECTION_CUES_RE.search(inner):
            return ""
        return match.group(0)

    out = _STAGE_DIRECTION_ZH_RE.sub(_replace_zh, text)
    out = _STAGE_DIRECTION_EN_RE.sub("", out)
    return out


def _strip_control_markers(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.replace("\x00", "")
    s = _SPECIAL_TOKEN_RE.sub("", s)
    s = s.replace("<|", "").replace("|>", "")
    s = _TEMPLATE_TAG_RE.sub("", s)
    return s.strip()


def _to_spoken_voice_text(text: str, *, max_chars: int = 260) -> str:
    """Convert an expert reply into clean, concise spoken text for S2 Pro TTS."""
    if not isinstance(text, str):
        return ""
    s = _strip_control_markers(_strip_thinking(text))
    if not s:
        return ""

    # Preserve Markdown link labels before stripping raw URLs.
    s = _MD_LINK_RE.sub(r"\1", s)

    # Remove fenced code blocks; if the whole reply was a code block, keep inner text without fences.
    without_fences = _FENCED_CODE_RE.sub(" ", s)
    if without_fences.strip():
        s = without_fences
    else:
        s = _FENCED_CODE_RE.sub(r"\1", s)

    # Strip inline code ticks, raw URLs, and stage directions.
    s = re.sub(r"`([^`\n]*)`", r"\1", s).replace("`", "")
    s = _RAW_URL_RE.sub("", s)
    s = _EMPTY_PARENS_RE.sub("", s)
    s = _strip_stage_directions(s)

    # Strip Markdown structural syntax line-by-line and join smoothly.
    cleaned_lines: list[str] = []
    for raw_line in s.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Drop horizontal rules and Markdown table alignment dividers.
        if re.fullmatch(r"[-*_]{3,}", line):
            continue
        if re.fullmatch(r"\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?", line):
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"^[-*•+]\s+", "", line)
        line = re.sub(r"^\d+[.)、]\s+", "", line)
        # Convert Markdown table row separators to spoken pauses.
        if "|" in line and line.count("|") >= 2:
            cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
            line = "，".join(cells)
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"__(.+?)__", r"\1", line)
        line = re.sub(r"~~(.+?)~~", r"\1", line)
        line = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)", r"\1", line)
        line = line.replace("**", "")
        line = " ".join(line.split()).strip()
        if line:
            cleaned_lines.append(line)

    if not cleaned_lines:
        return ""

    parts: list[str] = []
    for idx, line in enumerate(cleaned_lines):
        if idx == 0:
            parts.append(line)
            continue
        prev = parts[-1]
        if prev[-1] in "。！？.!?；;，,：:":
            sep = " " if (prev[-1] in ".!?;,:" and line[0].isascii()) else ""
        else:
            sep = " " if (prev[-1].isascii() and line[0].isascii()) else "，"
        parts.append(sep + line)

    spoken = "".join(parts)
    spoken = re.sub(r"\s+([，。！？；：、])", r"\1", spoken)
    spoken = re.sub(r"([，。！？；：、])\s+", r"\1", spoken)
    spoken = " ".join(spoken.split()).strip()

    limit = max(20, int(max_chars))
    if len(spoken) <= limit:
        return spoken

    sentences = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(spoken) if seg.strip()]
    kept: list[str] = []
    total = 0
    for sent in sentences:
        sep_len = 1 if (kept and kept[-1][-1].isascii() and sent[0].isascii()) else 0
        if not kept:
            if len(sent) <= limit + 80:
                kept.append(sent)
                total = len(sent)
            else:
                # Overlong single run-on sentence without punctuation: cut cleanly at clause or limit.
                head = sent[:limit]
                cut = max(head.rfind("；"), head.rfind(";"), head.rfind("，"), head.rfind(","))
                piece = head[:cut].rstrip() if cut >= limit // 2 else head.rstrip()
                kept.append(piece)
                total = len(piece)
                break
        elif total + sep_len + len(sent) <= limit:
            kept.append((" " if sep_len else "") + sent)
            total += sep_len + len(sent)
        else:
            break

    trimmed = "".join(kept).strip()
    if not trimmed:
        trimmed = spoken[:limit].rstrip()
    if trimmed[-1] not in "。！？.!?…":
        trimmed += "。"
    return trimmed + _SPOKEN_TRUNCATE_SUFFIX


def _host_label(base_url: str) -> str:
    try:
        parsed = urlsplit(base_url)
    except ValueError:
        return ""
    host = parsed.hostname or ""
    if not host:
        return ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port and not (
        (parsed.scheme == "https" and port == 443)
        or (parsed.scheme == "http" and port == 80)
    ):
        return f"{host}:{port}"
    return host


def _extract_reasoning_tokens(usage: dict) -> int:
    if not isinstance(usage, dict):
        return 0
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        val = details.get("reasoning_tokens")
        if type(val) is int and val >= 0:
            return val
    for key in ("reasoning_tokens", "thinking_tokens"):
        val = usage.get(key)
        if type(val) is int and val >= 0:
            return val
    return 0


def _extract_upstream_error(body: bytes, secret: str) -> str:
    if not body:
        return ""
    try:
        parsed = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return ""
    msg = ""
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            msg = err["message"]
        elif isinstance(err, str):
            msg = err
        elif isinstance(parsed.get("message"), str):
            msg = parsed["message"]
    msg = " ".join(_scrub_secret(msg, secret).split())
    return msg[:120]


@dataclass
class DelegateConfig:
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    protocol: str = "openai"
    timeout: float = 45.0
    max_tokens: int = 2048
    temperature: float = 0.2
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    enable_tools: bool = True
    max_agent_steps: int = 5
    routing_mode: str = "smart"
    filler_enabled: bool = True
    filler_text: str = DEFAULT_FILLER_TEXT

    def configured(self) -> bool:
        return bool(
            self.enabled
            and self.base_url.strip()
            and self.api_key.strip()
            and self.model.strip()
        )

    def masked_key(self) -> str:
        k = (self.api_key or "").strip()
        if len(k) >= 15:
            return f"{k[:7]}...{k[-4:]}"
        if len(k) >= 10:
            return f"{k[:3]}...{k[-2:]}"
        if k:
            return "***"
        return ""

    def to_dict(self, *, include_secret: bool = False) -> dict:
        data = {
            "enabled": bool(self.enabled),
            "base_url": self.base_url,
            "model": self.model,
            "protocol": self.protocol,
            "timeout": float(self.timeout),
            "max_tokens": int(self.max_tokens),
            "temperature": float(self.temperature),
            "system_prompt": self.system_prompt,
            "enable_tools": bool(self.enable_tools),
            "max_agent_steps": int(self.max_agent_steps),
            "routing_mode": self.routing_mode,
            "filler_enabled": bool(self.filler_enabled),
            "filler_text": self.filler_text,
        }
        if include_secret:
            data["api_key"] = self.api_key
        return data

    def public(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "base_url": self.base_url,
            "model": self.model,
            "protocol": self.protocol,
            "timeout": float(self.timeout),
            "max_tokens": int(self.max_tokens),
            "temperature": float(self.temperature),
            "system_prompt": self.system_prompt,
            "enable_tools": bool(self.enable_tools),
            "max_agent_steps": int(self.max_agent_steps),
            "routing_mode": self.routing_mode,
            "filler_enabled": bool(self.filler_enabled),
            "filler_text": self.filler_text,
            "has_api_key": bool((self.api_key or "").strip()),
            "api_key_masked": self.masked_key(),
            "configured": self.configured(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> DelegateConfig:
        if not isinstance(data, dict):
            raise ToolError("深度推理配置格式无效。")
        enabled = _parse_bool(data.get("enabled"), default=False)
        raw_url = data.get("base_url")
        base_url = _validate_base_url("" if raw_url is None else raw_url)
        raw_key = data.get("api_key")
        api_key = _validate_single_line("" if raw_key is None else raw_key, "API Key", max_len=1024)
        raw_model = data.get("model")
        model = _validate_single_line("" if raw_model is None else raw_model, "模型名称", max_len=200)
        raw_proto = data.get("protocol")
        protocol = _validate_protocol("openai" if raw_proto is None else raw_proto)
        timeout = _clamp_float(data.get("timeout"), 45.0, 5.0, 120.0)
        max_tokens = _clamp_int(data.get("max_tokens"), 2048, 256, 16384)
        temperature = _clamp_float(data.get("temperature"), 0.2, 0.0, 2.0)
        raw_prompt = data.get("system_prompt")
        if raw_prompt is None:
            system_prompt = DEFAULT_SYSTEM_PROMPT
        else:
            if not isinstance(raw_prompt, str):
                raise ToolError("系统提示词必须是字符串。")
            cleaned_prompt = raw_prompt.strip()[:MAX_SYSTEM_PROMPT_CHARS]
            system_prompt = cleaned_prompt or DEFAULT_SYSTEM_PROMPT
        enable_tools = _parse_bool(data.get("enable_tools"), default=True)
        max_agent_steps = _clamp_int(data.get("max_agent_steps"), 5, 1, 10)
        raw_mode = data.get("routing_mode")
        routing_mode = _validate_routing_mode("smart" if raw_mode is None else raw_mode)
        filler_enabled = _parse_bool(data.get("filler_enabled"), default=True)
        raw_filler = data.get("filler_text")
        if raw_filler is None:
            filler_text = DEFAULT_FILLER_TEXT
        else:
            filler_text = _validate_single_line(raw_filler, "等待垫音", max_len=MAX_FILLER_CHARS)
            if not filler_text:
                filler_text = DEFAULT_FILLER_TEXT
        return cls(
            enabled=enabled,
            base_url=base_url,
            api_key=api_key,
            model=model,
            protocol=protocol,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
            enable_tools=enable_tools,
            max_agent_steps=max_agent_steps,
            routing_mode=routing_mode,
            filler_enabled=filler_enabled,
            filler_text=filler_text,
        )

    @classmethod
    def load(cls, path: Path | None = None) -> DelegateConfig:
        cfg = cls()
        if path is not None:
            file_path = Path(path)
            if file_path.is_file():
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                    cfg = cls.from_dict(raw)
                except (OSError, ValueError, TypeError):
                    cfg = cls()

        env_url = os.environ.get("RV_DELEGATE_URL")
        if env_url is not None and env_url.strip():
            try:
                cfg.base_url = _validate_base_url(env_url)
            except ToolError:
                pass
        env_key = os.environ.get("RV_DELEGATE_API_KEY")
        if env_key is not None and env_key.strip():
            try:
                cfg.api_key = _validate_single_line(env_key, "API Key", max_len=1024)
            except ToolError:
                pass
        env_model = os.environ.get("RV_DELEGATE_MODEL")
        if env_model is not None and env_model.strip():
            try:
                cfg.model = _validate_single_line(env_model, "模型名称", max_len=200)
            except ToolError:
                pass
        env_proto = os.environ.get("RV_DELEGATE_PROTOCOL")
        if env_proto is not None and env_proto.strip():
            try:
                cfg.protocol = _validate_protocol(env_proto)
            except ToolError:
                pass
        env_enabled = os.environ.get("RV_DELEGATE_ENABLED")
        if env_enabled is not None and env_enabled.strip():
            low = env_enabled.strip().lower()
            if low in ("1", "true", "yes", "on"):
                cfg.enabled = True
            elif low in ("0", "false", "no", "off"):
                cfg.enabled = False
        return cfg

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            json.dumps(self.to_dict(include_secret=True), ensure_ascii=False, indent=2)
            + "\n"
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                os.chmod(tmp_path, 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_path, 0o600)
            tmp_path.replace(target)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


class DelegateClient:
    """Async OpenAI/Anthropic-compatible client for complex-query delegation."""

    _ALLOWED_UPDATE_KEYS = frozenset(
        {
            "enabled",
            "base_url",
            "api_key",
            "clear_api_key",
            "model",
            "protocol",
            "timeout",
            "max_tokens",
            "temperature",
            "system_prompt",
            "enable_tools",
            "max_agent_steps",
            "routing_mode",
            "filler_enabled",
            "filler_text",
        }
    )

    def __init__(
        self,
        config: DelegateConfig | None = None,
        *,
        config_path: Path | None = None,
        transport=None,
    ):
        self._lock = threading.RLock()
        self.config_path = Path(config_path) if config_path is not None else None
        self.config = (
            config if config is not None else DelegateConfig.load(self.config_path)
        )
        self._transport = transport

    def public(self) -> dict:
        with self._lock:
            return self.config.public()

    def update(self, **kwargs) -> DelegateConfig:
        unknown = set(kwargs) - self._ALLOWED_UPDATE_KEYS
        if unknown:
            raise ToolError(f"包含未知配置项：{', '.join(sorted(unknown))}。")

        with self._lock:
            cur = self.config

            enabled = cur.enabled
            if "enabled" in kwargs and kwargs["enabled"] is not None:
                if type(kwargs["enabled"]) is not bool:
                    raise ToolError("启用开关必须是布尔值。")
                enabled = kwargs["enabled"]

            base_url = cur.base_url
            if "base_url" in kwargs and kwargs["base_url"] is not None:
                base_url = _validate_base_url(kwargs["base_url"])

            clear_key = kwargs.get("clear_api_key", False)
            if type(clear_key) is not bool:
                raise ToolError("clear_api_key 必须是布尔值。")

            api_key = cur.api_key
            if clear_key:
                api_key = ""
            elif "api_key" in kwargs and kwargs["api_key"] is not None:
                candidate = _validate_single_line(
                    kwargs["api_key"], "API Key", max_len=1024
                )
                if candidate:
                    api_key = candidate

            model = cur.model
            if "model" in kwargs and kwargs["model"] is not None:
                model = _validate_single_line(kwargs["model"], "模型名称", max_len=200)

            protocol = cur.protocol
            if "protocol" in kwargs and kwargs["protocol"] is not None:
                protocol = _validate_protocol(kwargs["protocol"])

            timeout = cur.timeout
            if "timeout" in kwargs and kwargs["timeout"] is not None:
                val = kwargs["timeout"]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ToolError("超时时间必须是数值。")
                fval = float(val)
                if not math.isfinite(fval) or not 5.0 <= fval <= 120.0:
                    raise ToolError("超时时间需在 5 到 120 秒之间。")
                timeout = fval

            max_tokens = cur.max_tokens
            if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
                val = kwargs["max_tokens"]
                if type(val) is not int or not 256 <= val <= 16384:
                    raise ToolError("最大输出 token 需在 256 到 16384 之间。")
                max_tokens = val

            temperature = cur.temperature
            if "temperature" in kwargs and kwargs["temperature"] is not None:
                val = kwargs["temperature"]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ToolError("温度参数必须是数值。")
                fval = float(val)
                if not math.isfinite(fval) or not 0.0 <= fval <= 2.0:
                    raise ToolError("温度参数需在 0.0 到 2.0 之间。")
                temperature = fval

            system_prompt = cur.system_prompt
            if "system_prompt" in kwargs and kwargs["system_prompt"] is not None:
                val = kwargs["system_prompt"]
                if not isinstance(val, str):
                    raise ToolError("系统提示词必须是字符串。")
                cleaned = val.strip()[:MAX_SYSTEM_PROMPT_CHARS]
                system_prompt = cleaned or DEFAULT_SYSTEM_PROMPT

            enable_tools = cur.enable_tools
            if "enable_tools" in kwargs and kwargs["enable_tools"] is not None:
                if type(kwargs["enable_tools"]) is not bool:
                    raise ToolError("强模型调用工具开关必须是布尔值。")
                enable_tools = kwargs["enable_tools"]

            max_agent_steps = cur.max_agent_steps
            if "max_agent_steps" in kwargs and kwargs["max_agent_steps"] is not None:
                val = kwargs["max_agent_steps"]
                if type(val) is not int or not 1 <= val <= 10:
                    raise ToolError("强模型最大执行步数需在 1 到 10 之间。")
                max_agent_steps = val

            routing_mode = cur.routing_mode
            if "routing_mode" in kwargs and kwargs["routing_mode"] is not None:
                routing_mode = _validate_routing_mode(kwargs["routing_mode"])

            filler_enabled = cur.filler_enabled
            if "filler_enabled" in kwargs and kwargs["filler_enabled"] is not None:
                if type(kwargs["filler_enabled"]) is not bool:
                    raise ToolError("等待垫音开关必须是布尔值。")
                filler_enabled = kwargs["filler_enabled"]

            filler_text = cur.filler_text
            if "filler_text" in kwargs and kwargs["filler_text"] is not None:
                cleaned_filler = _validate_single_line(
                    kwargs["filler_text"], "等待垫音", max_len=MAX_FILLER_CHARS
                )
                filler_text = cleaned_filler or DEFAULT_FILLER_TEXT

            updated = DelegateConfig(
                enabled=enabled,
                base_url=base_url,
                api_key=api_key,
                model=model,
                protocol=protocol,
                timeout=timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
                enable_tools=enable_tools,
                max_agent_steps=max_agent_steps,
                routing_mode=routing_mode,
                filler_enabled=filler_enabled,
                filler_text=filler_text,
            )
            if self.config_path is not None:
                updated.save(self.config_path)
            self.config = updated
            return updated

    def endpoint(self, path_suffix: str, *, base_url: str | None = None) -> str:
        if base_url is None:
            with self._lock:
                raw_base = self.config.base_url
        else:
            raw_base = base_url
        base = _validate_base_url(raw_base)
        if not base:
            raise ToolError("尚未配置深度推理服务地址（Base URL）。")
        suffix = "/" + path_suffix.lstrip("/")
        if (suffix == "/v1" or suffix.startswith("/v1/")) and base.endswith("/v1"):
            base = base[:-3].rstrip("/")
        return base + suffix

    def _headers(
        self, protocol: str, api_key: str, *, include_content_type: bool
    ) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if include_content_type:
            headers["Content-Type"] = "application/json"
        if protocol == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = ANTHROPIC_VERSION
        else:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        secret: str,
        payload: dict | None = None,
        action_label: str = "深度推理请求",
    ) -> dict | list:
        http = _http_module()
        client_kwargs = dict(
            follow_redirects=True, max_redirects=5, timeout=timeout
        )
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            async with http.AsyncClient(**client_kwargs) as client:
                req_kwargs: dict = {"headers": headers}
                if payload is not None:
                    req_kwargs["json"] = payload
                async with client.stream(method, url, **req_kwargs) as response:
                    data = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=16384):
                        data.extend(chunk)
                        if len(data) > MAX_RESPONSE_BYTES:
                            raise ToolError(f"{action_label}返回内容过大。")
                    if response.status_code >= 400:
                        code = response.status_code
                        detail = _extract_upstream_error(bytes(data), secret)
                        if code in (401, 403):
                            raise ToolError(
                                f"{action_label}鉴权失败（HTTP {code}），请检查 API Key。"
                            )
                        if code == 404:
                            raise ToolError(
                                f"{action_label}失败（HTTP 404），请检查 Base URL 或模型名称。"
                            )
                        if code == 429:
                            raise ToolError(
                                f"{action_label}触发限流（HTTP 429），请稍后重试。"
                            )
                        if code >= 500:
                            raise ToolError(f"{action_label}服务暂时异常（HTTP {code}）。")
                        suffix = f"：{detail}" if detail else ""
                        raise ToolError(
                            f"{action_label}被拒绝（HTTP {code}）{suffix}"
                        )
                    raw_bytes = bytes(data)
        except ToolError:
            raise
        except http.TimeoutException:
            raise ToolError(f"{action_label}超时，请稍后重试或检查网络。") from None
        except http.ConnectError:
            raise ToolError(
                "无法连接深度推理服务，请检查 Base URL、网络和代理。"
            ) from None
        except http.ProxyError:
            raise ToolError("深度推理代理连接失败，请检查代理配置。") from None
        except (http.TransportError, http.DecodingError) as exc:
            raise ToolError(
                f"{action_label}连接中断或响应异常（{type(exc).__name__}）。"
            ) from None
        except http.HTTPError as exc:
            raise ToolError(
                f"{action_label}失败（{type(exc).__name__}）。"
            ) from None

        try:
            parsed = json.loads(raw_bytes.decode("utf-8", "replace"))
        except ValueError:
            raise ToolError(f"{action_label}返回的不是有效的 JSON。") from None
        if not isinstance(parsed, (dict, list)):
            raise ToolError(f"{action_label}返回格式无效。")
        return parsed

    async def list_models(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        protocol: str | None = None,
    ) -> list[str]:
        with self._lock:
            cfg = self.config
        use_url = cfg.base_url if base_url is None else _validate_base_url(base_url)
        if api_key is None or (isinstance(api_key, str) and not api_key.strip()):
            use_key = cfg.api_key
        else:
            use_key = _validate_single_line(api_key, "API Key", max_len=1024)
        use_proto = cfg.protocol if protocol is None else _validate_protocol(protocol)
        if not use_url:
            raise ToolError("请先填写深度推理服务的 Base URL。")
        if not use_key:
            raise ToolError("请先填写深度推理服务的 API Key。")

        url = self.endpoint("/v1/models", base_url=use_url)
        headers = self._headers(use_proto, use_key, include_content_type=False)
        data = await self._request_json(
            "GET",
            url,
            headers=headers,
            timeout=12.0,
            secret=use_key,
            action_label="拉取模型列表",
        )
        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ToolError("模型列表返回格式无效，缺少 data 字段。")
        seen: set[str] = set()
        models: list[str] = []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                mid = item["id"].strip()
                if mid and mid not in seen:
                    seen.add(mid)
                    models.append(mid)
        models.sort()
        return models

    @staticmethod
    def _sanitize_openai_tools(schemas: list[dict] | None) -> tuple[list[dict], set[str]]:
        if not schemas:
            return [], set()
        out: list[dict] = []
        names: set[str] = set()
        for item in schemas:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not isinstance(name, str) or not name or name == "ask_expert" or name in names:
                continue
            params = fn.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(fn.get("description") or name),
                        "parameters": params,
                    },
                }
            )
            names.add(name)
        return out, names

    @staticmethod
    def _to_anthropic_tools(openai_tools: list[dict]) -> list[dict]:
        return [
            {
                "name": item["function"]["name"],
                "description": item["function"]["description"],
                "input_schema": item["function"]["parameters"],
            }
            for item in openai_tools
        ]

    @staticmethod
    def _merge_usage(acc: dict[str, int], usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"):
            val = usage.get(key)
            if type(val) is int and val >= 0:
                acc[key] = acc.get(key, 0) + val
        rt = _extract_reasoning_tokens(usage)
        if rt:
            acc["reasoning_tokens"] = acc.get("reasoning_tokens", 0) + rt

    @staticmethod
    def _compact_tool_payload(result: Any) -> str:
        try:
            text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            text = json.dumps({"text": str(result)}, ensure_ascii=False)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            return text[: MAX_TOOL_RESULT_CHARS - 1] + "…"
        return text

    async def _run_sub_tool(
        self,
        tool_executor: Callable[[str, dict], Awaitable[dict]],
        allowed_names: set[str],
        seen_calls: set[str],
        actions: list[dict],
        fn_name: str,
        raw_args: Any,
        *,
        action_details: list[dict] | None = None,
        search_queries: list[dict] | None = None,
    ) -> dict:
        def _record_action(
            name_str: str,
            recorded_args: dict,
            status: str,
            elapsed_ms: int,
            digest: str,
            raw_query: str | None = None,
        ) -> None:
            actions.append({"name": name_str, "args": recorded_args, "status": status})
            if action_details is not None:
                detail_entry: dict[str, Any] = {
                    "name": name_str,
                    "args": recorded_args,
                    "status": status,
                    "elapsed_ms": elapsed_ms,
                    "digest": digest,
                }
                if raw_query is not None:
                    detail_entry["raw_query"] = raw_query
                action_details.append(detail_entry)
            if search_queries is not None and name_str in _TRACKED_QUERY_TOOLS:
                if name_str == "weather":
                    q_val = (
                        recorded_args.get("city")
                        or recorded_args.get("location")
                        or recorded_args.get("query")
                        or ""
                    )
                else:
                    q_val = (
                        recorded_args.get("query")
                        or recorded_args.get("q")
                        or recorded_args.get("keyword")
                        or ""
                    )
                sq_entry: dict[str, Any] = {
                    "tool": name_str,
                    "query": str(q_val),
                    "status": status,
                    "elapsed_ms": elapsed_ms,
                    "digest": digest,
                }
                if raw_query is not None:
                    sq_entry["raw_query"] = raw_query
                search_queries.append(sq_entry)

        if not isinstance(fn_name, str) or fn_name not in allowed_names:
            err = {"error": f"工具 {fn_name!r} 不可用或未启用。"}
            _record_action(str(fn_name), {}, "error", 0, _extract_sub_tool_digest(str(fn_name), {}, err))
            return err
        if isinstance(raw_args, dict):
            args = dict(raw_args)
        elif isinstance(raw_args, str):
            text = raw_args.strip()
            if not text:
                args = {}
            else:
                try:
                    parsed = json.loads(text)
                except ValueError:
                    err = {"error": "工具参数不是有效的 JSON 对象。"}
                    _record_action(fn_name, {}, "error", 0, _extract_sub_tool_digest(fn_name, {}, err))
                    return err
                if not isinstance(parsed, dict):
                    err = {"error": "工具参数必须是 JSON 对象。"}
                    _record_action(fn_name, {}, "error", 0, _extract_sub_tool_digest(fn_name, {}, err))
                    return err
                args = parsed
        else:
            err = {"error": "工具参数格式无效。"}
            _record_action(fn_name, {}, "error", 0, _extract_sub_tool_digest(fn_name, {}, err))
            return err

        raw_query: str | None = None
        if fn_name in _SEARCH_TOOL_NAMES and isinstance(args.get("query"), str):
            raw_query, cleaned_query = _sanitize_search_query(args["query"])
            args["query"] = cleaned_query

        call_key = json.dumps([fn_name, args], ensure_ascii=False, sort_keys=True)
        if call_key in seen_calls:
            return {
                "error": "相同参数的该工具本轮已执行过，请直接基于之前的结果回答或更换参数。"
            }
        seen_calls.add(call_key)

        started = time.monotonic()
        try:
            result = await tool_executor(fn_name, args)
        except asyncio.CancelledError:
            raise
        except ToolError as exc:
            result = {"error": str(exc)[:200]}
        except Exception as exc:
            detail = " ".join(str(exc).split())
            msg = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            result = {"error": msg[:200]}
        elapsed_ms = int(round(max(0.0, (time.monotonic() - started) * 1000.0)))

        if not isinstance(result, dict):
            result = {"text": str(result)[:1000]}
        status = "error" if isinstance(result.get("error"), str) else "success"
        digest = _extract_sub_tool_digest(fn_name, args, result, max_chars=160)
        _record_action(fn_name, args, status, elapsed_ms, digest, raw_query=raw_query)
        return result

    async def ask(
        self,
        question: str,
        *,
        extra_context: str = "",
        session_context: str = "",
        available_tools: list[dict] | None = None,
        tool_executor: Callable[[str, dict], Awaitable[dict]] | None = None,
    ) -> dict:
        with self._lock:
            cfg = self.config
        if not cfg.enabled:
            raise ToolError("深度推理模型未启用，请在控制台开启并完成配置。")
        if not cfg.configured():
            raise ToolError("深度推理模型配置不完整，请检查 Base URL、API Key 和模型名。")

        q = question.strip() if isinstance(question, str) else ""
        if not q:
            raise ToolError("请提供需要深度推理的问题。")

        sys_prompt = cfg.system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
        sctx = session_context.strip() if isinstance(session_context, str) else ""
        if sctx:
            sys_prompt = f"{sys_prompt}\n\n当前对话背景与用户记忆：\n{sctx}"

        user_prompt, needs_ctx, _ = _inspect_and_enrich_request(q, extra_context)

        openai_tools: list[dict] = []
        allowed_names: set[str] = set()
        if cfg.enable_tools and available_tools and tool_executor is not None:
            openai_tools, allowed_names = self._sanitize_openai_tools(available_tools)

        headers = self._headers(cfg.protocol, cfg.api_key, include_content_type=True)
        deadline = time.monotonic() + max(10.0, float(cfg.timeout))
        max_steps = max(1, int(cfg.max_agent_steps)) if openai_tools else 1
        seen_calls: set[str] = set()
        actions: list[dict] = []
        action_details: list[dict] = []
        search_queries: list[dict] = []
        merged_usage: dict[str, int] = {}
        steps_run = 0
        answer = ""

        if cfg.protocol == "anthropic":
            url = self.endpoint("/v1/messages", base_url=cfg.base_url)
            anth_tools = self._to_anthropic_tools(openai_tools)
            messages: list[dict] = [{"role": "user", "content": user_prompt}]
            for step in range(max_steps):
                remaining = deadline - time.monotonic()
                if remaining <= 1.0:
                    raise ToolError("深度推理执行超时，请稍后重试。")
                steps_run += 1
                payload: dict[str, Any] = {
                    "model": cfg.model,
                    "system": sys_prompt,
                    "messages": messages,
                    "max_tokens": cfg.max_tokens,
                    "temperature": cfg.temperature,
                }
                if anth_tools:
                    payload["tools"] = anth_tools
                data = await self._request_json(
                    "POST",
                    url,
                    headers=headers,
                    timeout=min(cfg.timeout, max(5.0, remaining)),
                    secret=cfg.api_key,
                    payload=payload,
                    action_label="深度推理",
                )
                text, tool_uses, usage = self._parse_anthropic_turn(data)
                self._merge_usage(merged_usage, usage)
                if tool_uses and tool_executor is not None and step + 1 < max_steps:
                    assistant_blocks = []
                    for blk in data.get("content", []):
                        if isinstance(blk, dict) and blk.get("type") in ("text", "tool_use"):
                            assistant_blocks.append(blk)
                    messages.append({"role": "assistant", "content": assistant_blocks})
                    tool_results = []
                    for tu in tool_uses:
                        res = await self._run_sub_tool(
                            tool_executor,
                            allowed_names,
                            seen_calls,
                            actions,
                            tu["name"],
                            tu["input"],
                            action_details=action_details,
                            search_queries=search_queries,
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tu["id"],
                                "content": self._compact_tool_payload(res),
                            }
                        )
                    messages.append({"role": "user", "content": tool_results})
                    continue
                if tool_uses and not text:
                    wrap_msg = "工具调用步数已达上限，请直接基于已获取的结果用简明口语回答用户。"
                    if messages and messages[-1].get("role") == "user":
                        prev = messages[-1].get("content")
                        if isinstance(prev, list):
                            prev.append({"type": "text", "text": wrap_msg})
                        else:
                            messages[-1]["content"] = f"{prev}\n\n{wrap_msg}"
                    else:
                        messages.append({"role": "user", "content": wrap_msg})
                    final_remaining = max(5.0, deadline - time.monotonic())
                    steps_run += 1
                    final_data = await self._request_json(
                        "POST",
                        url,
                        headers=headers,
                        timeout=min(cfg.timeout, final_remaining),
                        secret=cfg.api_key,
                        payload={
                            "model": cfg.model,
                            "system": sys_prompt,
                            "messages": messages,
                            "max_tokens": cfg.max_tokens,
                            "temperature": cfg.temperature,
                        },
                        action_label="深度推理",
                    )
                    answer, _, final_usage = self._parse_anthropic_turn(final_data)
                    self._merge_usage(merged_usage, final_usage)
                    break
                answer = text
                break
        else:
            url = self.endpoint("/v1/chat/completions", base_url=cfg.base_url)
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            for step in range(max_steps):
                remaining = deadline - time.monotonic()
                if remaining <= 1.0:
                    raise ToolError("深度推理执行超时，请稍后重试。")
                steps_run += 1
                payload = {
                    "model": cfg.model,
                    "messages": messages,
                    "max_tokens": cfg.max_tokens,
                    "temperature": cfg.temperature,
                }
                if openai_tools:
                    payload["tools"] = openai_tools
                    payload["tool_choice"] = "auto"
                data = await self._request_json(
                    "POST",
                    url,
                    headers=headers,
                    timeout=min(cfg.timeout, max(5.0, remaining)),
                    secret=cfg.api_key,
                    payload=payload,
                    action_label="深度推理",
                )
                text, tool_calls, usage = self._parse_openai_turn(data)
                self._merge_usage(merged_usage, usage)
                if tool_calls and tool_executor is not None and step + 1 < max_steps:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": text,
                            "tool_calls": tool_calls,
                        }
                    )
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        res = await self._run_sub_tool(
                            tool_executor,
                            allowed_names,
                            seen_calls,
                            actions,
                            fn.get("name", ""),
                            fn.get("arguments", "{}"),
                            action_details=action_details,
                            search_queries=search_queries,
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": self._compact_tool_payload(res),
                            }
                        )
                    continue
                if tool_calls and not text:
                    messages.append(
                        {
                            "role": "user",
                            "content": "工具调用步数已达上限，请直接基于已获取的结果用简明口语回答用户。",
                        }
                    )
                    final_remaining = max(5.0, deadline - time.monotonic())
                    steps_run += 1
                    final_data = await self._request_json(
                        "POST",
                        url,
                        headers=headers,
                        timeout=min(cfg.timeout, final_remaining),
                        secret=cfg.api_key,
                        payload={
                            "model": cfg.model,
                            "messages": messages,
                            "max_tokens": cfg.max_tokens,
                            "temperature": cfg.temperature,
                        },
                        action_label="深度推理",
                    )
                    answer, _, final_usage = self._parse_openai_turn(final_data)
                    self._merge_usage(merged_usage, final_usage)
                    break
                answer = text
                break

        if not answer:
            raise ToolError("深度推理模型未返回有效回答。")

        answer = _cap_answer(answer)
        spoken_answer = _to_spoken_voice_text(answer) or _strip_control_markers(answer)
        host = _host_label(cfg.base_url)
        source = f"{cfg.model} · {host}" if host else cfg.model
        reasoning_tokens = merged_usage.get("reasoning_tokens", 0)
        result_payload: dict[str, Any] = {
            "source": source,
            "model": cfg.model,
            "answer": answer,
            "text": answer,
            "spoken_answer": spoken_answer,
            "direct_speech": True,
            "sent_question": q,
            "needs_context_resolution": bool(needs_ctx),
            "search_queries": search_queries,
            "reasoning_tokens": reasoning_tokens,
            "usage": merged_usage,
            "steps": steps_run,
        }
        if actions:
            result_payload["actions"] = actions
        if action_details:
            result_payload["action_details"] = action_details
        return result_payload

    @staticmethod
    def _parse_openai_turn(data) -> tuple[str, list[dict], dict]:
        if not isinstance(data, dict):
            raise ToolError("深度推理返回格式异常。")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ToolError("深度推理服务未返回有效候选结果。")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ToolError("深度推理返回缺少 message 字段。")
        raw_content = message.get("content")
        text = ""
        if isinstance(raw_content, str):
            text = raw_content
        elif isinstance(raw_content, list):
            text = "\n".join(
                item["text"]
                for item in raw_content
                if isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            )
        answer = _strip_thinking(text)
        raw_calls = message.get("tool_calls")
        tool_calls: list[dict] = []
        if isinstance(raw_calls, list):
            for idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    continue
                call_id = tc.get("id")
                if not isinstance(call_id, str) or not call_id:
                    call_id = f"call_{idx}"
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    raw_args = json.dumps(raw_args, ensure_ascii=False)
                elif not isinstance(raw_args, str):
                    raw_args = "{}"
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": raw_args},
                    }
                )
        if not answer and not tool_calls:
            if finish_reason == "length":
                raise ToolError(
                    "深度推理思考过程超出了输出上限，请调大 max_tokens 后重试。"
                )
            raise ToolError("深度推理模型未返回有效回答。")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return answer, tool_calls, usage

    @staticmethod
    def _parse_openai_response(data) -> tuple[str, dict]:
        answer, _, usage = DelegateClient._parse_openai_turn(data)
        return answer, usage

    @staticmethod
    def _parse_anthropic_turn(data) -> tuple[str, list[dict], dict]:
        if not isinstance(data, dict):
            raise ToolError("深度推理返回格式异常。")
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ToolError("深度推理服务未返回有效内容块。")
        parts: list[str] = []
        tool_uses: list[dict] = []
        for idx, item in enumerate(blocks):
            if not isinstance(item, dict):
                continue
            btype = item.get("type")
            if btype == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif btype == "tool_use" and isinstance(item.get("name"), str):
                tu_id = item.get("id")
                if not isinstance(tu_id, str) or not tu_id:
                    tu_id = f"toolu_{idx}"
                tool_uses.append(
                    {
                        "id": tu_id,
                        "name": item["name"],
                        "input": item.get("input", {}),
                    }
                )
        answer = _strip_thinking("\n".join(parts))
        if not answer and not tool_uses:
            if data.get("stop_reason") == "max_tokens":
                raise ToolError(
                    "深度推理思考过程超出了输出上限，请调大 max_tokens 后重试。"
                )
            raise ToolError("深度推理模型未返回有效回答。")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return answer, tool_uses, usage

    @staticmethod
    def _parse_anthropic_response(data) -> tuple[str, dict]:
        answer, _, usage = DelegateClient._parse_anthropic_turn(data)
        return answer, usage

    def make_tool(
        self,
        *,
        context_provider: Callable[[], str] | None = None,
        tools_provider: Callable[[], list[dict]] | None = None,
        tool_executor: Callable[[str, dict], Awaitable[dict]] | None = None,
    ) -> Tool:
        async def run(args: dict) -> dict:
            session_ctx = ""
            if context_provider is not None:
                try:
                    provided = context_provider()
                    if isinstance(provided, str):
                        session_ctx = provided.strip()
                except Exception:
                    session_ctx = ""
            avail_tools: list[dict] | None = None
            if tools_provider is not None:
                try:
                    provided_tools = tools_provider()
                    if isinstance(provided_tools, list):
                        avail_tools = provided_tools
                except Exception:
                    avail_tools = None
            return await self.ask(
                args["question"],
                extra_context=args.get("context", ""),
                session_context=session_ctx,
                available_tools=avail_tools,
                tool_executor=tool_executor,
            )

        with self._lock:
            cfg = self.config
            source = cfg.model or "未配置"
            tool_timeout = min(120.0, max(20.0, float(cfg.timeout) + 5.0))
            can_act = bool(cfg.enable_tools and tool_executor is not None)

        desc = (
            "【首选专家工具】遇到联网搜索、知识问答、攻略规划、美食旅行推荐、资料查证整理、复杂推理、算法数学、代码调试、"
            "方案对比、多步复合任务、回忆历史对话与用户偏好，或用户提到专家模式/强模型/深度思考时直接调用本工具。"
            "专家模型直接负责全部检索、知识分析与规划，并可自主调用联网搜索、新闻、天气、本地记忆检索（memory_search）、"
            "本机应用、音量与 MCP 工具，整包返回适合直接语音播报的准确结论。"
            if can_act
            else "【首选专家工具】遇到知识问答、攻略规划、美食旅行推荐、复杂推理、算法数学、代码调试、深度分析、方案对比，"
            "或用户要求专家模式/强模型/深度思考时直接调用本工具。传入完整清晰的问题，必要时附带背景，专家直接返回准确口语结论。"
        )

        return Tool(
            name="ask_expert",
            title="深度推理",
            description=desc,
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "需要深度推理或复合任务执行的完整用户需求",
                    },
                    "context": {
                        "type": "string",
                        "maxLength": 2000,
                        "description": "可选的补充背景信息",
                    },
                },
                "required": ["question"],
                "additionalProperties": False,
            },
            run=run,
            source=source,
            timeout=tool_timeout,
            allow_auto=True,
        )
