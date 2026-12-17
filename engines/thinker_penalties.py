"""Spoken repetition penalties and n-gram loop guards for Thinker decoding."""

from __future__ import annotations

import math
from typing import Any, Optional
import unicodedata

import mlx.core as mx
import numpy as np


_PROTECTED_TOKEN_TEXT_CHARS = frozenset("<>/=\n\r")
_PURE_PUNCT_CHARS = frozenset(
    "，。！？、；：“”‘’\"'（）()[]【】《》—…·.,!?;:-~` \t\n\r"
)
_BODY_REPEAT_STOPWORDS = frozenset(
    "的了是在我你不有就也和都这那一个啊吗呢吧哈"
)
_PROTECTED_SPECIAL_TOKENS = (
    "</think>",
    "<think>",
    "<tool_call>",
    "</tool_call>",
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
)


def _collect_protected_ids(
    tokenizer: Any,
    eos_token_id: Any = None,
) -> set[int]:
    protected: set[int] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set, frozenset)):
            for item in val:
                _add(item)
            return
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            ival = int(val)
            if ival >= 0:
                protected.add(ival)

    _add(eos_token_id)
    if tokenizer is None:
        return protected
    _add(getattr(tokenizer, "eos_token_id", None))
    _add(getattr(tokenizer, "bos_token_id", None))
    _add(getattr(tokenizer, "pad_token_id", None))
    _add(getattr(tokenizer, "all_special_ids", None))
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for tok_str in _PROTECTED_SPECIAL_TOKENS:
            try:
                _add(convert(tok_str))
            except Exception:
                pass
    return protected


def _is_pure_punct_or_ws(text: str) -> bool:
    if not text:
        return True
    for ch in text:
        if ch.isspace() or ch in _PURE_PUNCT_CHARS:
            continue
        if unicodedata.category(ch)[0] in ("P", "C", "Z"):
            continue
        return False
    return True


def _decode_token_piece(tokenizer: Any, tid: int, cache: dict[int, str]) -> str:
    piece = cache.get(tid)
    if piece is not None:
        return piece
    text = ""
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            text = decode_fn([tid], skip_special_tokens=False)
        except TypeError:
            try:
                text = decode_fn([tid])
            except Exception:
                text = ""
        except Exception:
            text = ""
    if not text:
        conv = getattr(tokenizer, "convert_ids_to_tokens", None)
        if callable(conv):
            try:
                raw = conv([tid])
                if isinstance(raw, list) and raw and isinstance(raw[0], str):
                    text = raw[0]
            except Exception:
                pass
    cache[tid] = text
    return text


def _build_repeat_penalties(
    tokenizer: Any,
    recent_spoken: list[str],
    protected_ids: set[int],
) -> tuple[dict[int, float], dict[int, float]]:
    if tokenizer is None or not recent_spoken:
        return {}, {}
    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        return {}, {}

    recent = [
        s.strip()
        for s in recent_spoken
        if isinstance(s, str) and s.strip()
    ][-4:]
    if not recent:
        return {}, {}

    protected = set(protected_ids or ())
    protected.update(_collect_protected_ids(tokenizer))

    turn_tokens: list[list[int]] = []
    for text in recent:
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            try:
                ids = encode_fn(text)
            except Exception:
                ids = []
        except Exception:
            ids = []
        tok_list = [int(t) for t in ids] if ids else []
        if tok_list:
            turn_tokens.append(tok_list)

    if not turn_tokens:
        return {}, {}

    piece_cache: dict[int, str] = {}

    def _is_forbidden_token(tid: int) -> tuple[bool, str]:
        if tid < 0 or tid in protected:
            return True, ""
        piece = _decode_token_piece(tokenizer, tid, piece_cache)
        if not piece or "\ufffd" in piece:
            return True, piece
        if any(ch in _PROTECTED_TOKEN_TEXT_CHARS for ch in piece):
            return True, piece
        if _is_pure_punct_or_ws(piece):
            return True, piece
        return False, piece

    opener_counts: dict[int, int] = {}
    body_turn_counts: dict[int, int] = {}

    for toks in turn_tokens:
        seen_opener: set[int] = set()
        for tid in toks[:8]:
            if tid in seen_opener:
                continue
            forbidden, piece = _is_forbidden_token(tid)
            if forbidden:
                continue
            stripped = piece.strip()
            if len(stripped) == 1 and (stripped.isascii() or stripped.isdigit()):
                continue
            seen_opener.add(tid)
            opener_counts[tid] = opener_counts.get(tid, 0) + 1

        seen_body: set[int] = set()
        for tid in toks:
            if tid in seen_body:
                continue
            forbidden, piece = _is_forbidden_token(tid)
            if forbidden:
                continue
            stripped = piece.strip()
            if not stripped or stripped in _BODY_REPEAT_STOPWORDS:
                continue
            if len(stripped) == 1 and (stripped.isascii() or stripped.isdigit()):
                continue
            seen_body.add(tid)
            body_turn_counts[tid] = body_turn_counts.get(tid, 0) + 1

    opener_penalties: dict[int, float] = {
        tid: min(5.0, 1.8 * cnt)
        for tid, cnt in opener_counts.items()
        if cnt >= 1
    }
    body_penalties: dict[int, float] = {
        tid: min(2.5, 0.9 * (cnt - 1))
        for tid, cnt in body_turn_counts.items()
        if cnt >= 2
    }
    return opener_penalties, body_penalties


def _infer_vocab_size(model: Any) -> Optional[int]:
    vocab = getattr(getattr(model, "args", None), "vocab_size", None)
    if isinstance(vocab, (int, np.integer)) and int(vocab) > 0:
        return int(vocab)
    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if weight is not None and hasattr(weight, "shape") and len(weight.shape) >= 1:
        return int(weight.shape[0])
    return None


def _pack_penalty_arrays(
    pen_map: dict[int, float], *, bucket: bool = True
) -> Optional[tuple[mx.array, mx.array]]:
    if not pen_map:
        return None
    items = sorted(pen_map.items())
    ids = [int(tid) for tid, _ in items]
    neg_vals = [-float(val) for _, val in items]
    if bucket:
        cap = 64
        while cap < len(ids):
            cap *= 2
        pad = cap - len(ids)
        if pad:
            ids.extend([0] * pad)
            neg_vals.extend([0.0] * pad)
    return (
        mx.array(ids, dtype=mx.int32),
        mx.array(neg_vals, dtype=mx.float32),
    )


class _PenaltyPlan:
    __slots__ = (
        "opener_window",
        "opener_map",
        "body_map",
        "opener_pair",
        "body_pair",
    )

    def __init__(
        self,
        opener_window: int,
        opener_map: dict[int, float],
        body_map: dict[int, float],
    ):
        self.opener_window = opener_window
        self.opener_map = opener_map
        self.body_map = body_map
        self.opener_pair = _pack_penalty_arrays(opener_map)
        self.body_pair = (
            self.opener_pair
            if opener_map == body_map
            else _pack_penalty_arrays(body_map)
        )

    def active_map(self, pos: int) -> dict[int, float]:
        return self.opener_map if pos < self.opener_window else self.body_map

    def full_pair(self, pos: int) -> Optional[tuple[mx.array, mx.array]]:
        return self.opener_pair if pos < self.opener_window else self.body_pair

    def apply_single(self, logits: mx.array, pos: int) -> mx.array:
        pair = self.full_pair(pos)
        if pair is None:
            return logits
        return logits.at[:, pair[0]].add(pair[1].astype(logits.dtype))

    def argmax_batch(self, logits_2d: mx.array, start_pos: int) -> mx.array:
        t_len = int(logits_2d.shape[0])
        if start_pos >= self.opener_window:
            if self.body_pair is not None:
                logits_2d = logits_2d.at[:, self.body_pair[0]].add(
                    self.body_pair[1].astype(logits_2d.dtype)
                )
            return mx.argmax(logits_2d, axis=-1)
        if start_pos + t_len <= self.opener_window:
            if self.opener_pair is not None:
                logits_2d = logits_2d.at[:, self.opener_pair[0]].add(
                    self.opener_pair[1].astype(logits_2d.dtype)
                )
            return mx.argmax(logits_2d, axis=-1)
        split = self.opener_window - start_pos
        head = logits_2d[:split]
        if self.opener_pair is not None:
            head = head.at[:, self.opener_pair[0]].add(
                self.opener_pair[1].astype(head.dtype)
            )
        tail = logits_2d[split:]
        if self.body_pair is not None:
            tail = tail.at[:, self.body_pair[0]].add(
                self.body_pair[1].astype(tail.dtype)
            )
        return mx.concatenate(
            [mx.argmax(head, axis=-1), mx.argmax(tail, axis=-1)], axis=0
        )


def _build_penalty_plan(
    opener_penalties: Optional[dict[int, float]],
    body_penalties: Optional[dict[int, float]],
    opener_window: int,
    vocab_size: Optional[int],
) -> Optional[_PenaltyPlan]:
    if not opener_penalties and not body_penalties:
        return None
    window = max(0, int(opener_window))

    def _clean(raw: Optional[dict[int, float]]) -> dict[int, float]:
        if not raw:
            return {}
        out: dict[int, float] = {}
        for tid, val in raw.items():
            try:
                itid = int(tid)
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if itid < 0 or not math.isfinite(fval) or fval <= 0.0:
                continue
            if vocab_size is not None and itid >= vocab_size:
                continue
            out[itid] = fval
        return out

    raw_opener = _clean(opener_penalties) if window > 0 else {}
    body_map = _clean(body_penalties)
    if not raw_opener and not body_map:
        return None
    if not raw_opener:
        return _PenaltyPlan(0, body_map, body_map)
    opener_map = dict(body_map)
    for tid, val in raw_opener.items():
        opener_map[tid] = opener_map.get(tid, 0.0) + val
    return _PenaltyPlan(window, opener_map, body_map)


class _RepeatLoopGuard:
    """Stop single-turn generation gracefully if an identical n-gram repeats too often."""

    __slots__ = ("_n", "_limit", "_window", "_counts")

    def __init__(self, ngram_size: int = 8, max_repeats: int = 3):
        self._n = max(1, int(ngram_size))
        self._limit = max(2, int(max_repeats))
        self._window: list[int] = []
        self._counts: dict[tuple[int, ...], int] = {}

    def observe(self, token_id: int) -> bool:
        w = self._window
        w.append(int(token_id))
        if len(w) > self._n:
            del w[0]
        if len(w) == self._n:
            key = tuple(w)
            cnt = self._counts.get(key, 0) + 1
            self._counts[key] = cnt
            if cnt >= self._limit:
                return True
        return False
