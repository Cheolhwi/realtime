"""Optimized Dual-AR inference engine for Fish Speech S2 Pro."""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
import gc
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import shutil
import tempfile
import time
import types
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from mlx_audio.lm.models.base import create_attention_mask
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.tts.models.fish_qwen3_omni.config import ModelConfig
from mlx_audio.tts.models.fish_qwen3_omni.fish_speech import (
    Identity,
    Model as FishSpeechModel,
    RAS_HIGH_TEMP,
    RAS_HIGH_TOP_P,
    RAS_WIN_SIZE,
    _adjust_speed,
    _format_duration,
)
from mlx_audio.tts.models.fish_qwen3_omni.prompt import (
    Conversation,
    Message,
    TextPart,
    VQPart,
)
from mlx_audio.tts.models.fish_qwen3_omni.tokenizer import IM_END_TOKEN, IM_START_TOKEN
from mlx_audio.utils import apply_quantization

from engines.assets import GIB, read_json, stamp, write_json
from engines.dac import FastDACDecoder


@mx.compile
def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


def _sample_logits_core(
    logits: mx.array,
    temperature: float,
    top_p: float,
    top_k: int,
) -> mx.array:
    if temperature <= 0:
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    vocab_size = int(logits.shape[-1])
    effective_k = vocab_size if (top_k <= 0 or top_k > vocab_size) else int(top_k)
    if effective_k == 1:
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    inv_temp = 1.0 / max(float(temperature), 1e-5)
    logits_f32 = logits.astype(mx.float32)

    if effective_k < vocab_size:
        part_idx = mx.argpartition(-logits, effective_k - 1, axis=-1)[..., :effective_k]
        part_logits = mx.take_along_axis(logits, part_idx, axis=-1)
        order = mx.argsort(-part_logits, axis=-1)
        sorted_idx = mx.take_along_axis(part_idx, order, axis=-1)
        sorted_logits = mx.take_along_axis(part_logits, order, axis=-1).astype(mx.float32)
        lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        cum_probs = mx.cumsum(mx.exp(sorted_logits - lse), axis=-1)
    else:
        sorted_idx = mx.argsort(-logits, axis=-1)
        sorted_logits = mx.take_along_axis(logits_f32, sorted_idx, axis=-1)
        cum_probs = mx.cumsum(mx.softmax(sorted_logits, axis=-1), axis=-1)

    keep_first = mx.zeros((*cum_probs.shape[:-1], 1), dtype=mx.bool_)
    tokens_to_remove = mx.concatenate([keep_first, cum_probs[..., 1:] > top_p], axis=-1)
    filtered = mx.where(tokens_to_remove, -mx.inf, sorted_logits)
    rank = mx.random.categorical(filtered * inv_temp, axis=-1)
    return mx.take_along_axis(sorted_idx, rank[..., None], axis=-1).squeeze(-1).astype(mx.int32)


_COMPILED_SAMPLERS: dict[tuple[float, float, int], Any] = {}


def sample_logits(
    logits: mx.array,
    temperature: float,
    top_p: float,
    top_k: int,
) -> mx.array:
    key = (float(temperature), float(top_p), int(top_k))
    fn = _COMPILED_SAMPLERS.get(key)
    if fn is None:
        if len(_COMPILED_SAMPLERS) >= 16:
            _COMPILED_SAMPLERS.clear()

        @partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
        def _compiled(x: mx.array) -> mx.array:
            return _sample_logits_core(x, key[0], key[1], key[2])

        fn = _compiled
        _COMPILED_SAMPLERS[key] = fn
    return fn(logits)


class FastRoPE(nn.Module):
    def __init__(self, head_dim: int, rope_base: float):
        super().__init__()
        self.head_dim = int(head_dim)
        self.rope_base = float(rope_base)

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        return mx.fast.rope(
            x,
            dims=self.head_dim,
            traditional=True,
            base=self.rope_base,
            scale=1.0,
            offset=offset,
        )


class FusedFeedForward(nn.Module):
    def __init__(self, w13: nn.Module, w2: nn.Module, hidden_dim: int):
        super().__init__()
        self.w13 = w13
        self.w2 = w2
        self.hidden_dim = int(hidden_dim)

    def forward_inline(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w13(x), [self.hidden_dim], axis=-1)
        return self.w2(nn.silu(gate) * up)

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w13(x), [self.hidden_dim], axis=-1)
        return self.w2(_swiglu(gate, up))

    @classmethod
    def from_feed_forward(cls, ff: nn.Module) -> "FusedFeedForward":
        if isinstance(ff, cls):
            return ff
        w1, w2, w3 = ff.w1, ff.w2, ff.w3
        if isinstance(w1, nn.QuantizedLinear) and isinstance(w3, nn.QuantizedLinear):
            if (
                w1.bits != w3.bits
                or w1.group_size != w3.group_size
                or w1.mode != w3.mode
            ):
                raise ValueError("Mismatched quantization config between w1 and w3")
            hidden_dim = int(w1.weight.shape[0])
            in_dims = int(w1.scales.shape[1]) * int(w1.group_size)
            has_bias = w1.get("bias") is not None and w3.get("bias") is not None
            w13 = nn.QuantizedLinear(
                in_dims,
                hidden_dim + int(w3.weight.shape[0]),
                bias=has_bias,
                group_size=w1.group_size,
                bits=w1.bits,
                mode=w1.mode,
            )
            w13.weight = mx.concatenate([w1.weight, w3.weight], axis=0)
            w13.scales = mx.concatenate([w1.scales, w3.scales], axis=0)
            if w1.get("biases") is not None:
                w13.biases = mx.concatenate([w1.biases, w3.biases], axis=0)
            if has_bias:
                w13.bias = mx.concatenate([w1.bias, w3.bias], axis=0)
        elif isinstance(w1, nn.Linear) and isinstance(w3, nn.Linear):
            hidden_dim = int(w1.weight.shape[0])
            in_dims = int(w1.weight.shape[1])
            has_bias = w1.get("bias") is not None and w3.get("bias") is not None
            w13 = nn.Linear(in_dims, hidden_dim + int(w3.weight.shape[0]), bias=has_bias)
            w13.weight = mx.concatenate([w1.weight, w3.weight], axis=0)
            if has_bias:
                w13.bias = mx.concatenate([w1.bias, w3.bias], axis=0)
        else:
            raise TypeError(f"Unsupported FeedForward projection types: {type(w1)}, {type(w3)}")
        mx.eval(w13.parameters())
        return cls(w13=w13, w2=w2, hidden_dim=hidden_dim)


def build_sliced_semantic_head(
    embeddings: nn.Module,
    im_end_id: int,
    semantic_start_id: int,
    semantic_end_id: int,
) -> nn.Module:
    row_ids = mx.array(
        [int(im_end_id)] + list(range(int(semantic_start_id), int(semantic_end_id) + 1)),
        dtype=mx.int32,
    )
    out_dims = int(row_ids.shape[0])
    if isinstance(embeddings, nn.QuantizedEmbedding):
        in_dims = int(embeddings.scales.shape[1]) * int(embeddings.group_size)
        head = nn.QuantizedLinear(
            in_dims,
            out_dims,
            bias=False,
            group_size=embeddings.group_size,
            bits=embeddings.bits,
            mode=embeddings.mode,
        )
        head.weight = mx.contiguous(embeddings.weight[row_ids])
        head.scales = mx.contiguous(embeddings.scales[row_ids])
        if embeddings.get("biases") is not None:
            head.biases = mx.contiguous(embeddings.biases[row_ids])
    elif isinstance(embeddings, nn.Embedding):
        in_dims = int(embeddings.weight.shape[1])
        head = nn.Linear(in_dims, out_dims, bias=False)
        head.weight = mx.contiguous(embeddings.weight[row_ids])
    else:
        raise TypeError(f"Unsupported embeddings type: {type(embeddings)}")
    mx.eval(head.parameters())
    return head


def _requantize_linear(
    module: nn.Module,
    target_bits: Optional[int],
    group_size: int = 64,
    mode: str = "affine",
) -> nn.Module:
    if isinstance(module, Identity):
        return module
    if target_bits is None or target_bits >= 16:
        if isinstance(module, nn.QuantizedLinear):
            w = mx.dequantize(
                module.weight,
                module.scales,
                module.get("biases"),
                group_size=module.group_size,
                bits=module.bits,
                mode=module.mode,
            )
            has_bias = module.get("bias") is not None
            lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=has_bias)
            lin.weight = w
            if has_bias:
                lin.bias = module.bias
            return lin
        return module

    if isinstance(module, nn.QuantizedLinear):
        if (
            module.bits == target_bits
            and module.group_size == group_size
            and module.mode == mode
        ):
            return module
        w_fp = mx.dequantize(
            module.weight,
            module.scales,
            module.get("biases"),
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
        bias = module.get("bias")
    elif isinstance(module, nn.Linear):
        w_fp = module.weight
        bias = module.get("bias")
    else:
        return module

    out_dims, in_dims = int(w_fp.shape[0]), int(w_fp.shape[1])
    if in_dims % group_size != 0:
        return module

    qw, scales, biases = mx.quantize(w_fp, group_size=group_size, bits=target_bits, mode=mode)
    new_lin = nn.QuantizedLinear(
        in_dims,
        out_dims,
        bias=bias is not None,
        group_size=group_size,
        bits=target_bits,
        mode=mode,
    )
    new_lin.weight = qw
    new_lin.scales = scales
    if biases is not None:
        new_lin.biases = biases
    if bias is not None:
        new_lin.bias = bias
    return new_lin


def requantize_s2_model(
    s2_model: FishSpeechModel,
    *,
    slow_bits: int = 4,
    fast_bits: int = 4,
    fast_output_bits: Optional[int] = None,
    group_size: int = 64,
    mode: str = "affine",
) -> FishSpeechModel:
    """Re-quantize S2 Pro slow/fast linear layers while preserving 8-bit embeddings."""
    tr = s2_model.model
    out_bits = fast_bits if fast_output_bits is None else fast_output_bits

    def _quantize_block(block: nn.Module, bits: int) -> None:
        block.attention.wqkv = _requantize_linear(block.attention.wqkv, bits, group_size, mode)
        block.attention.wo = _requantize_linear(block.attention.wo, bits, group_size, mode)
        ff = block.feed_forward
        if isinstance(ff, FusedFeedForward):
            ff.w13 = _requantize_linear(ff.w13, bits, group_size, mode)
            ff.w2 = _requantize_linear(ff.w2, bits, group_size, mode)
        else:
            ff.w1 = _requantize_linear(ff.w1, bits, group_size, mode)
            ff.w2 = _requantize_linear(ff.w2, bits, group_size, mode)
            ff.w3 = _requantize_linear(ff.w3, bits, group_size, mode)
        mx.eval(block.parameters())

    for idx, layer in enumerate(tr.layers):
        _quantize_block(layer, slow_bits)
        if (idx + 1) % 6 == 0:
            mx.clear_cache()

    for layer in tr.fast_layers:
        _quantize_block(layer, fast_bits)

    if isinstance(tr.fast_project_in, (nn.Linear, nn.QuantizedLinear)):
        tr.fast_project_in = _requantize_linear(tr.fast_project_in, fast_bits, group_size, mode)
        mx.eval(tr.fast_project_in.parameters())

    tr.fast_output = _requantize_linear(tr.fast_output, out_bits, group_size, mode)
    mx.eval(tr.fast_output.parameters())
    mx.clear_cache()
    return s2_model


def s2_cache_dir(
    cache_dir: Union[str, Path],
    slow_bits: int,
    fast_bits: int,
    fast_output_bits: Optional[int] = None,
) -> Path:
    suffix = f"s2-q{slow_bits}f{fast_bits}"
    if fast_output_bits is not None and fast_output_bits != fast_bits:
        suffix += f"o{fast_output_bits}"
    return Path(cache_dir) / suffix


def s2_cache_key(
    src_path: Union[str, Path],
    *,
    slow_bits: int,
    fast_bits: int,
    fast_output_bits: Optional[int] = None,
    group_size: int = 64,
    mode: str = "affine",
) -> str:
    src = Path(src_path)
    ready = read_json(src.parent / "ready.json")
    rev = ready.get("revisions", {}).get("s2")
    if not rev:
        stamps = {}
        for name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            p = src / name
            if p.is_file():
                stamps[name] = stamp(p)
        rev = stamps
    out_bits = fast_bits if fast_output_bits is None else fast_output_bits
    identity = (
        rev,
        version("mlx"),
        version("mlx-audio"),
        f"s2:{mode}:s{slow_bits}:f{fast_bits}:o{out_bits}:g{group_size}:v1",
    )
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def _is_cache_usable(path: Path, key: str) -> bool:
    try:
        receipt = read_json(path / "complete.json")
        if not receipt or receipt.get("key") != key or not receipt.get("files"):
            return False
        return all(
            Path(f).name == f and stamp(path / f) == v
            for f, v in receipt["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _save_s2_quantized_cache(
    s2_model: FishSpeechModel,
    src_path: Path,
    target: Path,
    key: str,
    *,
    slow_bits: int,
    group_size: int = 64,
    mode: str = "affine",
    min_free_gib: int = 10,
) -> bool:
    cache_root = target.parent
    cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if _is_cache_usable(target, key) or shutil.disk_usage(cache_root).free < min_free_gib * GIB:
        return False

    config = read_json(src_path / "config.json")
    q_cfg: dict[str, Any] = {"bits": slow_bits, "group_size": group_size, "mode": mode}
    for sub, module in s2_model.model.named_modules():
        if hasattr(module, "scales") and hasattr(module, "bits"):
            m_mode = getattr(module, "mode", "affine")
            if (
                module.bits != slow_bits
                or module.group_size != group_size
                or m_mode != mode
            ):
                q_cfg[f"model.{sub}"] = {
                    "bits": module.bits,
                    "group_size": module.group_size,
                    "mode": m_mode,
                }
    config["quantization"] = q_cfg
    config["quantization_config"] = q_cfg

    weights = {
        f"model.{k}": v for k, v in tree_flatten(s2_model.model.parameters())
    }
    mx.eval(weights)

    with tempfile.TemporaryDirectory(dir=cache_root, prefix=".building-s2-") as tmp:
        packed = Path(tmp) / "packed"
        packed.mkdir()
        mx.save_safetensors(str(packed / "model.safetensors"), weights)
        write_json(packed / "config.json", config)
        receipt = {
            "key": key,
            "files": {f.name: stamp(f) for f in packed.iterdir() if f.is_file()},
        }
        write_json(packed / "complete.json", receipt)
        stale = Path(tmp) / "stale"
        if target.exists():
            target.rename(stale)
        packed.rename(target)
    return True


def _load_s2_from_cache(
    target: Path,
    src_path: Path,
    *,
    strict: bool = True,
) -> FishSpeechModel:
    config = read_json(target / "config.json")
    model = FishSpeechModel(ModelConfig.from_dict(config))
    weights = mx.load(str(target / "model.safetensors"))
    apply_quantization(model, config, weights)
    model.load_weights(list(weights.items()), strict=strict)
    mx.eval(model.parameters())
    return FishSpeechModel.post_load_hook(model, src_path)


class _PrefixEntry:
    __slots__ = ("tokens", "kv_state", "nbytes")

    def __init__(self, tokens: np.ndarray, kv_state: list[tuple[mx.array, mx.array]]):
        self.tokens = tokens
        self.kv_state = kv_state
        self.nbytes = sum(k.nbytes + v.nbytes for k, v in kv_state)

    @property
    def length(self) -> int:
        return int(self.tokens.shape[1])


class S2PrefixKVCache:
    """Bounded LRU RAM KV cache for S2 Pro system + reference voice prefixes."""

    def __init__(
        self,
        max_entries: int = 4,
        max_bytes: int = 160 * 1024 * 1024,
        min_prefix_tokens: int = 4,
    ):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self._entries: OrderedDict[bytes, _PrefixEntry] = OrderedDict()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.saved_prefill_tokens = 0

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def match_and_clone(
        self, prompt_np: np.ndarray
    ) -> tuple[Optional[list[KVCache]], int]:
        total_len = int(prompt_np.shape[1])
        if total_len <= self.min_prefix_tokens or not self._entries:
            self.misses += 1
            return None, 0

        best_key: Optional[bytes] = None
        best_entry: Optional[_PrefixEntry] = None
        best_len = 0

        for key, entry in self._entries.items():
            limit = min(total_len - 1, entry.length)
            if limit <= best_len:
                continue
            mismatch = np.any(prompt_np[:, :limit] != entry.tokens[:, :limit], axis=0)
            match_len = limit if not np.any(mismatch) else int(np.argmax(mismatch))
            if match_len > best_len:
                best_len = match_len
                best_key = key
                best_entry = entry

        if best_entry is None or best_len < self.min_prefix_tokens:
            self.misses += 1
            return None, 0

        self._entries.move_to_end(best_key)
        self.hits += 1
        self.saved_prefill_tokens += best_len

        cloned: list[KVCache] = []
        for k_cached, v_cached in best_entry.kv_state:
            c = KVCache()
            c.keys = k_cached[:, :, :best_len, :]
            c.values = v_cached[:, :, :best_len, :]
            c.offset = best_len
            cloned.append(c)
        return cloned, best_len

    def store(
        self,
        prompt_np: np.ndarray,
        cache: list[KVCache],
        store_len: int,
    ) -> None:
        if store_len < self.min_prefix_tokens or not cache or cache[0].keys is None:
            return
        prefix_tokens = np.ascontiguousarray(prompt_np[:, :store_len], dtype=np.int32)
        key = hashlib.sha256(prefix_tokens.tobytes()).digest()
        if key in self._entries:
            self._entries.move_to_end(key)
            return

        kv_state: list[tuple[mx.array, mx.array]] = []
        for c in cache:
            k_compact = mx.contiguous(c.keys[:, :, :store_len, :])
            v_compact = mx.contiguous(c.values[:, :, :store_len, :])
            kv_state.append((k_compact, v_compact))
        mx.async_eval(kv_state)

        entry = _PrefixEntry(prefix_tokens, kv_state)
        if entry.nbytes > self.max_bytes:
            return

        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._total_bytes + entry.nbytes > self.max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= evicted.nbytes

        self._entries[key] = entry
        self._total_bytes += entry.nbytes


class FastS2Engine:
    """Compiled S2 Pro slow+fast Dual-AR execution with prefix KV caching and pipelining."""

    def __init__(
        self,
        s2_model: FishSpeechModel,
        *,
        prefix_cache_entries: int = 4,
        prefix_cache_max_bytes: int = 160 * 1024 * 1024,
        adaptive_chunking: bool = True,
    ):
        self.s2 = s2_model
        self.tr = s2_model.model
        self.config = s2_model.config
        self.adaptive_chunking = bool(adaptive_chunking)

        self.im_end_id = int(
            s2_model.tokenizer.get_token_id(IM_END_TOKEN)
            if s2_model.tokenizer is not None
            else self.config.eos_token_id
        )
        self.semantic_start_id = int(self.config.semantic_start_token_id)
        self.semantic_end_id = int(self.config.semantic_end_token_id)
        self.num_codebooks = int(self.tr.num_codebooks)
        self.codebook_vocab_size = int(self.config.audio_decoder_config.vocab_size)

        self.semantic_head = build_sliced_semantic_head(
            self.tr.embeddings,
            self.im_end_id,
            self.semantic_start_id,
            self.semantic_end_id,
        )
        self.cb_offsets = (
            mx.arange(self.num_codebooks, dtype=mx.int32)[None, :, None]
            * self.codebook_vocab_size
        )
        self.inv_embed_scale = 1.0 / math.sqrt(self.num_codebooks + 1)
        mx.eval(self.cb_offsets)

        self.prefix_cache = S2PrefixKVCache(
            max_entries=prefix_cache_entries,
            max_bytes=prefix_cache_max_bytes,
        )
        self._fast_decoders: dict[tuple[float, float, int], Any] = {}
        self._sem_samplers: dict[tuple[float, float, int], Any] = {}

    def embed_vectorized(self, inp: mx.array) -> mx.array:
        semantic_ids = inp[:, 0]
        cb_idx = inp[:, 1:] + self.cb_offsets
        vq_sum = self.tr.codebook_embeddings(cb_idx).sum(axis=1)
        semantic_mask = (semantic_ids >= self.semantic_start_id) & (
            semantic_ids <= self.semantic_end_id
        )
        mask = semantic_mask[:, :, None]
        x = self.tr.embeddings(semantic_ids) + mx.where(mask, vq_sum, 0)
        return mx.where(mask, x * self.inv_embed_scale, x)

    def slow_forward_last(
        self,
        inp: mx.array,
        cache: list[KVCache],
    ) -> tuple[mx.array, mx.array]:
        x = self.embed_vectorized(inp)
        mask = create_attention_mask(x, cache[0])
        for layer, layer_cache in zip(self.tr.layers, cache):
            x = layer(x, mask=mask, cache=layer_cache)
        last_norm = self.tr.norm(x[:, -1:, :])
        logits = self.semantic_head(last_norm)[:, 0, :]
        hidden = self.tr.fast_project_in(last_norm)[:, 0, :]
        return logits, hidden

    def _get_semantic_sampler(
        self, temperature: float, top_p: float, top_k: int
    ) -> Any:
        key = (float(temperature), float(top_p), int(top_k))
        fn = self._sem_samplers.get(key)
        if fn is not None:
            return fn
        if len(self._sem_samplers) >= 8:
            self._sem_samplers.clear()

        ras_slots = mx.arange(RAS_WIN_SIZE, dtype=mx.int32)
        temp_v, top_p_v, top_k_v = key

        @partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
        def _sample_ras(
            logits_4097: mx.array, ras_buf: mx.array, ras_pos: mx.array
        ) -> tuple[mx.array, mx.array, mx.array]:
            normal = _sample_logits_core(logits_4097, temp_v, top_p_v, top_k_v)
            use_high = (normal[0] > 0) & mx.any(ras_buf == normal[0])
            high = _sample_logits_core(logits_4097, RAS_HIGH_TEMP, RAS_HIGH_TOP_P, top_k_v)
            chosen = mx.where(use_high, high, normal)
            new_ras = mx.where(ras_slots == ras_pos, chosen[0], ras_buf)
            semantic_code = mx.maximum(chosen - 1, 0).astype(mx.int32)
            return chosen, semantic_code, new_ras

        self._sem_samplers[key] = _sample_ras
        return _sample_ras

    def _fast_layer_step(
        self,
        layer: nn.Module,
        x: mx.array,
        k_buf: mx.array,
        v_buf: mx.array,
        offset: int,
        seq_len: int,
        mask: Optional[str],
    ) -> tuple[mx.array, mx.array, mx.array]:
        attn = layer.attention
        bsz = int(x.shape[0])
        h = layer.attention_norm(x)
        q_size = attn.n_heads * attn.head_dim
        kv_size = attn.n_kv_heads * attn.head_dim

        qkv = attn.wqkv(h)
        q, k, v = mx.split(qkv, [q_size, q_size + kv_size], axis=-1)
        q = q.reshape(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

        q = attn.q_norm(q)
        k = attn.k_norm(k)
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)

        end = offset + seq_len
        k_buf[:, :, offset:end, :] = k
        v_buf[:, :, offset:end, :] = v

        y = mx.fast.scaled_dot_product_attention(
            q,
            k_buf[:, :, :end, :],
            v_buf[:, :, :end, :],
            scale=attn.scale,
            mask=mask,
        )
        y = attn.wo(y.transpose(0, 2, 1, 3).reshape(bsz, seq_len, q_size))
        h2 = x + y
        ff = layer.feed_forward
        ff_in = layer.ffn_norm(h2)
        if isinstance(ff, FusedFeedForward):
            ff_out = ff.forward_inline(ff_in)
        else:
            ff_out = ff(ff_in)
        return h2 + ff_out, k_buf, v_buf

    def _get_fast_decoder(
        self, temperature: float, top_p: float, top_k: int
    ) -> Any:
        key = (float(temperature), float(top_p), int(top_k))
        fn = self._fast_decoders.get(key)
        if fn is not None:
            return fn
        if len(self._fast_decoders) >= 8:
            self._fast_decoders.clear()

        tr = self.tr
        fast_layers = tr.fast_layers
        n_fast = len(fast_layers)
        n_kv_heads = int(fast_layers[0].attention.n_kv_heads)
        head_dim = int(fast_layers[0].attention.head_dim)
        num_cb = self.num_codebooks
        temp_v, top_p_v, top_k_v = key

        @partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
        def _fast_decode_9step(hidden_state: mx.array, semantic_code: mx.array) -> mx.array:
            bsz = int(hidden_state.shape[0])
            dtype = hidden_state.dtype
            k_bufs = [
                mx.zeros((bsz, n_kv_heads, num_cb, head_dim), dtype=dtype)
                for _ in range(n_fast)
            ]
            v_bufs = [
                mx.zeros((bsz, n_kv_heads, num_cb, head_dim), dtype=dtype)
                for _ in range(n_fast)
            ]

            x = mx.concatenate(
                [hidden_state[:, None, :], tr.fast_embeddings(semantic_code)[:, None, :]],
                axis=1,
            )
            for l_idx, layer in enumerate(fast_layers):
                x, k_bufs[l_idx], v_bufs[l_idx] = self._fast_layer_step(
                    layer, x, k_bufs[l_idx], v_bufs[l_idx], offset=0, seq_len=2, mask="causal"
                )
            logits = tr.fast_output(tr.fast_norm(x[:, 1, :]))
            code = _sample_logits_core(logits, temp_v, top_p_v, top_k_v)
            codes = [semantic_code, code]

            for step in range(1, num_cb - 1):
                x = tr.fast_embeddings(code)[:, None, :]
                pos = step + 1
                for l_idx, layer in enumerate(fast_layers):
                    x, k_bufs[l_idx], v_bufs[l_idx] = self._fast_layer_step(
                        layer, x, k_bufs[l_idx], v_bufs[l_idx], offset=pos, seq_len=1, mask=None
                    )
                logits = tr.fast_output(tr.fast_norm(x[:, 0, :]))
                code = _sample_logits_core(logits, temp_v, top_p_v, top_k_v)
                codes.append(code)

            return mx.stack(codes, axis=1).astype(mx.int32)

        self._fast_decoders[key] = _fast_decode_9step
        return _fast_decode_9step

    def _prefill_with_cache(
        self, prompt: mx.array, base_prefix_len: Optional[int] = None
    ) -> tuple[mx.array, mx.array, list[KVCache]]:
        prompt_np = np.asarray(prompt[0], dtype=np.int32)
        total_len = int(prompt_np.shape[1])

        cache, match_len = self.prefix_cache.match_and_clone(prompt_np)
        if cache is None:
            cache = self.tr.make_cache()
            match_len = 0

        logits, hidden_state = self.slow_forward_last(prompt[:, :, match_len:], cache)
        mx.async_eval(logits, hidden_state)

        store_len = (
            min(total_len - 1, base_prefix_len)
            if base_prefix_len is not None and base_prefix_len >= self.prefix_cache.min_prefix_tokens
            else total_len - 1
        )
        if match_len < store_len:
            self.prefix_cache.store(prompt_np, cache, store_len)
        return logits, hidden_state, cache

    def iter_codes_for_batch(
        self,
        conversation: Conversation,
        batch_text: str,
        max_new_tokens: int,
        top_p: float,
        top_k: int,
        temperature: float,
        base_prefix_len: Optional[int] = None,
    ):
        if self.s2.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Call post_load_hook first.")

        prompt_conversation = Conversation(list(conversation.messages))
        prompt_conversation.append(
            Message(
                role="assistant",
                parts=[],
                modality="voice",
                add_im_start=True,
                add_im_end=False,
            )
        )
        prompt = prompt_conversation.encode_for_inference(
            self.s2.tokenizer, num_codebooks=self.num_codebooks
        )[None, :, :]

        logits, hidden_state, cache = self._prefill_with_cache(
            prompt, base_prefix_len=base_prefix_len
        )
        sem_sampler = self._get_semantic_sampler(temperature, top_p, top_k)
        fast_decoder = self._get_fast_decoder(temperature, top_p, top_k)

        ras_buf = mx.full((RAS_WIN_SIZE,), -1, dtype=mx.int32)
        ras_pos = 0
        text_token_count = len(self.s2.tokenizer.encode(batch_text))
        semantic_token_budget = min(max_new_tokens, max(32, text_token_count * 12))

        for step_idx in range(semantic_token_budget):
            chosen_idx, semantic_code, ras_buf = sem_sampler(
                logits, ras_buf, mx.array(ras_pos, dtype=mx.int32)
            )
            mx.async_eval(chosen_idx, ras_buf)
            codes = fast_decoder(hidden_state, semantic_code)
            mx.async_eval(codes)

            if int(chosen_idx[0].item()) == 0:
                break

            ras_pos = (ras_pos + 1) % RAS_WIN_SIZE
            if step_idx + 1 < semantic_token_budget:
                sem_token = (self.semantic_start_id + semantic_code).astype(mx.int32)
                next_input = mx.concatenate([sem_token[:, None], codes], axis=1)[:, :, None]
                logits, hidden_state = self.slow_forward_last(next_input, cache)
                mx.async_eval(logits, hidden_state)

            yield codes[0]

    def generate_stream(
        self,
        base_conversation: Conversation,
        batches: list[str],
        max_tokens: int,
        top_p: float,
        top_k: int,
        temperature: float,
        speed: float,
        streaming_interval: float,
    ):
        if self.s2.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Call post_load_hook first.")
        if self.s2.codec is None:
            raise ValueError("Codec not loaded. Call post_load_hook first.")

        frame_rate = self.s2.sample_rate / self.s2.codec.frame_length
        base_chunk_frames = max(1, int(streaming_interval * frame_rate))
        use_adaptive = self.adaptive_chunking and streaming_interval <= 0.15
        steady_chunk_frames = max(base_chunk_frames, 4) if use_adaptive else base_chunk_frames

        base_prefix_len: Optional[int] = None
        if base_conversation.messages:
            base_encoded = base_conversation.encode_for_inference(
                self.s2.tokenizer, num_codebooks=self.num_codebooks
            )
            user_header_len = len(self.s2.tokenizer.encode(f"{IM_START_TOKEN}user\n"))
            base_prefix_len = int(base_encoded.shape[1]) + user_header_len

        conversation = Conversation(list(base_conversation.messages))
        sem_sampler = self._get_semantic_sampler(temperature, top_p, top_k)
        fast_decoder = self._get_fast_decoder(temperature, top_p, top_k)

        for segment_idx, batch_text in enumerate(batches):
            is_last_segment = segment_idx == len(batches) - 1
            conversation.append(
                Message(
                    role="user",
                    parts=[TextPart(batch_text)],
                    add_im_start=True,
                    add_im_end=True,
                )
            )
            prompt_conversation = Conversation(list(conversation.messages))
            prompt_conversation.append(
                Message(
                    role="assistant",
                    parts=[],
                    modality="voice",
                    add_im_start=True,
                    add_im_end=False,
                )
            )
            prompt = prompt_conversation.encode_for_inference(
                self.s2.tokenizer, num_codebooks=self.num_codebooks
            )[None, :, :]

            self.s2.codec.reset_streaming_state()
            logits, hidden_state, cache = self._prefill_with_cache(
                prompt, base_prefix_len=base_prefix_len
            )

            ras_buf = mx.full((RAS_WIN_SIZE,), -1, dtype=mx.int32)
            ras_pos = 0
            text_token_count = len(self.s2.tokenizer.encode(batch_text))
            semantic_token_budget = min(max_tokens, max(32, text_token_count * 12))

            steps: list[mx.array] = []
            decoded = 0
            emitted_chunks = 0
            chunk_start = time.perf_counter()

            for step_idx in range(semantic_token_budget):
                chosen_idx, semantic_code, ras_buf = sem_sampler(
                    logits, ras_buf, mx.array(ras_pos, dtype=mx.int32)
                )
                mx.async_eval(chosen_idx, ras_buf)
                codes = fast_decoder(hidden_state, semantic_code)
                mx.async_eval(codes)

                if int(chosen_idx[0].item()) == 0:
                    break

                ras_pos = (ras_pos + 1) % RAS_WIN_SIZE
                steps.append(codes[0])

                target_frames = base_chunk_frames if emitted_chunks < 2 else steady_chunk_frames
                has_next_step = step_idx + 1 < semantic_token_budget

                if len(steps) - decoded >= target_frames:
                    chunk_codes = mx.stack(steps[decoded:], axis=1).astype(mx.int32)
                    audio = self.s2.codec.streaming_step(chunk_codes[None])[0, 0]
                    if abs(speed - 1.0) > 1e-6:
                        audio = _adjust_speed(audio, speed)
                    mx.async_eval(audio)

                    if has_next_step:
                        sem_token = (self.semantic_start_id + semantic_code).astype(mx.int32)
                        next_input = mx.concatenate([sem_token[:, None], codes], axis=1)[:, :, None]
                        logits, hidden_state = self.slow_forward_last(next_input, cache)
                        mx.async_eval(logits, hidden_state)

                    mx.eval(audio)
                    yield self._make_stream_result(
                        audio,
                        frames=int(chunk_codes.shape[1]),
                        segment_idx=segment_idx,
                        started=chunk_start,
                        is_final=False,
                    )
                    decoded = len(steps)
                    emitted_chunks += 1
                    chunk_start = time.perf_counter()
                elif has_next_step:
                    sem_token = (self.semantic_start_id + semantic_code).astype(mx.int32)
                    next_input = mx.concatenate([sem_token[:, None], codes], axis=1)[:, :, None]
                    logits, hidden_state = self.slow_forward_last(next_input, cache)
                    mx.async_eval(logits, hidden_state)

            if not steps:
                raise RuntimeError(
                    f"No audio tokens were generated for batch text: {batch_text!r}"
                )

            if len(steps) > decoded or is_last_segment:
                if len(steps) > decoded:
                    rem_codes = mx.stack(steps[decoded:], axis=1).astype(mx.int32)
                    audio = self.s2.codec.streaming_step(rem_codes[None])[0, 0]
                    if abs(speed - 1.0) > 1e-6:
                        audio = _adjust_speed(audio, speed)
                    frames = int(rem_codes.shape[1])
                else:
                    audio = mx.zeros((0,), dtype=mx.float32)
                    frames = 0
                mx.eval(audio)
                yield self._make_stream_result(
                    audio,
                    frames=frames,
                    segment_idx=segment_idx,
                    started=chunk_start,
                    is_final=is_last_segment,
                )

            conversation.append(
                Message(
                    role="assistant",
                    parts=[VQPart(mx.stack(steps, axis=1).astype(mx.int32))],
                    modality="voice",
                    add_im_start=True,
                    add_im_end=True,
                )
            )

    def _make_stream_result(
        self,
        audio: mx.array,
        *,
        frames: int,
        segment_idx: int,
        started: float,
        is_final: bool,
    ) -> GenerationResult:
        elapsed = max(time.perf_counter() - started, 1e-6)
        samples = int(audio.shape[0])
        audio_duration = float(samples) / float(self.s2.sample_rate)
        return GenerationResult(
            audio=audio,
            samples=samples,
            sample_rate=self.s2.sample_rate,
            segment_idx=segment_idx,
            token_count=frames,
            audio_duration=_format_duration(audio_duration),
            real_time_factor=audio_duration / elapsed,
            prompt={"tokens": frames, "tokens-per-sec": frames / elapsed},
            audio_samples={
                "samples": samples,
                "samples-per-sec": float(samples) / elapsed,
            },
            processing_time_seconds=elapsed,
            peak_memory_usage=float(mx.get_peak_memory() / 1e9),
            is_streaming_chunk=True,
            is_final_chunk=is_final,
        )


def optimize_s2(
    s2_model: FishSpeechModel,
    *,
    slow_bits: Optional[int] = 4,
    fast_bits: Optional[int] = 4,
    fast_output_bits: Optional[int] = None,
    group_size: int = 64,
    dac_q8: bool = True,
    dac_dtype: Union[str, mx.Dtype] = mx.float16,
    drop_encoder: bool = False,
    prefix_cache_entries: int = 4,
    prefix_cache_max_bytes: int = 160 * 1024 * 1024,
    adaptive_chunking: bool = True,
    skip_requantize: bool = False,
) -> FishSpeechModel:
    """Apply Splash & oMLX optimizations in-place to a loaded Fish Speech S2 Pro model."""
    if not skip_requantize and (slow_bits is not None or fast_bits is not None):
        requantize_s2_model(
            s2_model,
            slow_bits=8 if slow_bits is None else slow_bits,
            fast_bits=8 if fast_bits is None else fast_bits,
            fast_output_bits=fast_output_bits,
            group_size=group_size,
        )

    tr = s2_model.model
    tc = s2_model.config.text_config
    ac = s2_model.config.audio_decoder_config

    for layer in tr.layers:
        layer.attention.rope = FastRoPE(tc.head_dim, tc.rope_base)
        layer.feed_forward = FusedFeedForward.from_feed_forward(layer.feed_forward)

    for layer in tr.fast_layers:
        layer.attention.rope = FastRoPE(ac.head_dim, ac.rope_base)
        layer.feed_forward = FusedFeedForward.from_feed_forward(layer.feed_forward)

    engine = FastS2Engine(
        s2_model,
        prefix_cache_entries=prefix_cache_entries,
        prefix_cache_max_bytes=prefix_cache_max_bytes,
        adaptive_chunking=adaptive_chunking,
    )

    tr._embed = types.MethodType(lambda _self, inp: engine.embed_vectorized(inp), tr)
    s2_model._s2_engine = engine
    s2_model._prefix_cache = engine.prefix_cache
    s2_model._iter_codes_for_batch = types.MethodType(
        lambda _self, *args, **kwargs: engine.iter_codes_for_batch(*args, **kwargs),
        s2_model,
    )
    s2_model._generate_stream = types.MethodType(
        lambda _self, *args, **kwargs: engine.generate_stream(*args, **kwargs),
        s2_model,
    )

    if s2_model.codec is not None:
        s2_model.codec = FastDACDecoder.from_dac(
            s2_model.codec,
            dtype=dac_dtype,
            use_q8=dac_q8,
            drop_encoder=drop_encoder,
        )

    gc.collect()
    mx.clear_cache()
    return s2_model


def load_s2_optimized(
    model_path: Union[str, Path],
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    slow_bits: int = 4,
    fast_bits: int = 4,
    fast_output_bits: Optional[int] = None,
    group_size: int = 64,
    dac_q8: bool = True,
    dac_dtype: Union[str, mx.Dtype] = mx.float16,
    drop_encoder: bool = False,
    prefix_cache_entries: int = 4,
    prefix_cache_max_bytes: int = 160 * 1024 * 1024,
    adaptive_chunking: bool = True,
    strict: bool = True,
) -> FishSpeechModel:
    """Load S2 Pro with optional atomic SSD cache for re-quantized weights, then optimize."""
    from mlx_audio import tts

    src = Path(model_path)
    bundled = read_json(src.parent / "revisions.json").get("s2", {}).get("local_conversion") == "s2-q4f4"
    if bundled:
        slow_bits = fast_bits = fast_output_bits = 4
    out_bits = fast_bits if fast_output_bits is None else fast_output_bits
    needs_requant = not (slow_bits == 8 and fast_bits == 8 and out_bits == 8)

    model: Optional[FishSpeechModel] = None
    target: Optional[Path] = None
    key: Optional[str] = None

    key = s2_cache_key(
        src,
        slow_bits=slow_bits,
        fast_bits=fast_bits,
        fast_output_bits=out_bits,
        group_size=group_size,
    )

    if bundled:
        model = _load_s2_from_cache(src, src, strict=strict)
    elif cache_dir is not None and needs_requant:
        target = s2_cache_dir(cache_dir, slow_bits, fast_bits, out_bits)
        if _is_cache_usable(target, key):
            try:
                model = _load_s2_from_cache(target, src, strict=strict)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError):
                model = None

    if model is None:
        model = tts.load(str(src), strict=strict)
        if needs_requant:
            requantize_s2_model(
                model,
                slow_bits=slow_bits,
                fast_bits=fast_bits,
                fast_output_bits=out_bits,
                group_size=group_size,
            )
            if target is not None and key is not None:
                try:
                    _save_s2_quantized_cache(
                        model,
                        src,
                        target,
                        key,
                        slow_bits=slow_bits,
                        group_size=group_size,
                    )
                except OSError:
                    pass

    optimized = optimize_s2(
        model,
        slow_bits=slow_bits,
        fast_bits=fast_bits,
        fast_output_bits=out_bits,
        group_size=group_size,
        dac_q8=dac_q8,
        dac_dtype=dac_dtype,
        drop_encoder=drop_encoder,
        prefix_cache_entries=prefix_cache_entries,
        prefix_cache_max_bytes=prefix_cache_max_bytes,
        adaptive_chunking=adaptive_chunking,
        skip_requantize=True,
    )
    optimized._s2_cache_key = key
    return optimized
