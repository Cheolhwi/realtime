"""Optimized inference engine for Fish Speech S2 Pro and Fish S1 DAC."""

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

from assets import GIB, read_json, stamp, write_json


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


class _FastMatmul:
    __slots__ = ("use_q8", "w", "scales", "biases", "bias", "group_size", "bits", "mode")

    def __init__(
        self,
        weight_oi: mx.array,
        bias: Optional[mx.array],
        *,
        dtype: mx.Dtype = mx.float16,
        use_q8: bool = True,
        group_size: int = 64,
        min_out_q8: int = 64,
    ):
        out_ch, in_ch = int(weight_oi.shape[0]), int(weight_oi.shape[1])
        self.group_size = group_size
        self.bits = 8
        self.mode = "affine"
        self.bias = mx.contiguous(bias.astype(dtype)) if bias is not None else None
        if use_q8 and in_ch >= group_size and in_ch % group_size == 0 and out_ch >= min_out_q8:
            qw, scales, biases = mx.quantize(
                weight_oi.astype(dtype),
                group_size=group_size,
                bits=8,
                mode="affine",
            )
            self.use_q8 = True
            self.w = qw
            self.scales = scales
            self.biases = biases
            mx.eval(self.w, self.scales, self.biases)
        else:
            self.use_q8 = False
            self.w = mx.contiguous(weight_oi.T.astype(dtype))
            self.scales = None
            self.biases = None
            mx.eval(self.w)
        if self.bias is not None:
            mx.eval(self.bias)

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_q8:
            y = mx.quantized_matmul(
                x,
                self.w,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            y = x @ self.w
        return y + self.bias if self.bias is not None else y


class FastSnake1d:
    __slots__ = ("alpha", "inv_alpha")

    def __init__(self, alpha: mx.array, dtype: mx.Dtype = mx.float16):
        a_f32 = alpha.astype(mx.float32).reshape(1, 1, -1)
        self.alpha = mx.contiguous(a_f32.astype(dtype))
        self.inv_alpha = mx.contiguous((1.0 / (a_f32 + 1e-9)).astype(dtype))
        mx.eval(self.alpha, self.inv_alpha)

    def __call__(self, x: mx.array) -> mx.array:
        s = mx.sin(self.alpha * x)
        return x + self.inv_alpha * (s * s)


def _extract_causal_conv1d(layer: nn.Module) -> tuple[mx.array, Optional[mx.array], int, int, int]:
    if hasattr(layer, "_weight") and hasattr(layer, "conv"):
        w = layer._weight()
        bias = layer.bias
        inner = layer.conv.conv
    elif hasattr(layer, "conv") and hasattr(layer.conv, "weight"):
        w = layer.conv.weight
        bias = layer.conv.bias
        inner = layer.conv
    else:
        raise TypeError(f"Unsupported CausalConv1d module: {type(layer)}")
    return (
        w.astype(mx.float32),
        bias.astype(mx.float32) if bias is not None else None,
        int(inner.kernel_size),
        int(inner.dilation),
        int(inner.groups),
    )


def _extract_causal_trans_conv1d(layer: nn.Module) -> tuple[mx.array, Optional[mx.array], int, int, int]:
    if hasattr(layer, "_weight") and hasattr(layer, "conv"):
        w = layer._weight()
        bias = layer.bias
        inner = layer.conv.conv
        stride = int(layer.conv.stride)
        k = int(layer.conv.kernel_size)
    elif hasattr(layer, "conv") and hasattr(layer.conv, "weight"):
        w = layer.conv.weight
        bias = layer.conv.bias
        inner = layer.conv
        stride = int(layer.stride)
        k = int(layer.kernel_size)
    else:
        raise TypeError(f"Unsupported CausalTransConv1d module: {type(layer)}")
    return (
        w.astype(mx.float32),
        bias.astype(mx.float32) if bias is not None else None,
        k,
        stride,
        int(inner.groups),
    )


class FastCausalConv1d:
    """NLC causal Conv1d lowered to direct matmul (k=1) or dilated im2col + matmul."""

    __slots__ = (
        "in_channels",
        "out_channels",
        "kernel_size",
        "dilation",
        "groups",
        "padding",
        "dtype",
        "proj",
        "w_mlx",
        "bias",
    )

    def __init__(
        self,
        weight_oik: mx.array,
        bias: Optional[mx.array],
        *,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        dtype: mx.Dtype = mx.float16,
        use_q8: bool = True,
    ):
        self.out_channels = int(weight_oik.shape[0])
        self.in_channels = int(weight_oik.shape[1]) * int(groups)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.padding = (self.kernel_size - 1) * self.dilation
        self.dtype = dtype

        if self.groups == 1:
            w_mat = weight_oik.transpose(0, 2, 1).reshape(
                self.out_channels, self.kernel_size * self.in_channels
            )
            self.proj = _FastMatmul(w_mat, bias, dtype=dtype, use_q8=use_q8)
            self.w_mlx = None
            self.bias = None
        else:
            self.proj = None
            self.w_mlx = mx.contiguous(weight_oik.transpose(0, 2, 1).astype(dtype))
            self.bias = mx.contiguous(bias.astype(dtype)) if bias is not None else None
            mx.eval(self.w_mlx)
            if self.bias is not None:
                mx.eval(self.bias)

    @classmethod
    def from_module(
        cls, layer: nn.Module, *, dtype: mx.Dtype = mx.float16, use_q8: bool = True
    ) -> "FastCausalConv1d":
        w, bias, k, d, g = _extract_causal_conv1d(layer)
        return cls(w, bias, kernel_size=k, dilation=d, groups=g, dtype=dtype, use_q8=use_q8)

    def init_state(self, batch_size: int) -> Optional[mx.array]:
        if self.padding == 0:
            return None
        return mx.zeros((batch_size, self.padding, self.in_channels), dtype=self.dtype)

    def step_fn(
        self, x_nlc: mx.array, buf: Optional[mx.array]
    ) -> tuple[mx.array, Optional[mx.array]]:
        if self.padding == 0:
            return self.proj(x_nlc), None

        full = mx.concatenate([buf, x_nlc], axis=1)
        new_buf = full[:, -self.padding :, :]
        if self.groups == 1:
            t_len = int(x_nlc.shape[1])
            d = self.dilation
            cols = mx.concatenate(
                [full[:, j * d : j * d + t_len, :] for j in range(self.kernel_size)],
                axis=-1,
            )
            return self.proj(cols), new_buf

        y = mx.conv1d(
            full,
            self.w_mlx,
            stride=1,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
        )
        if self.bias is not None:
            y = y + self.bias
        return y, new_buf


class FastCausalTransConv1d:
    """NLC causal ConvTranspose1d lowered to matmul + exact 2-half causal overlap-add."""

    __slots__ = (
        "in_channels",
        "out_channels",
        "kernel_size",
        "stride",
        "groups",
        "dtype",
        "mode",
        "proj",
        "w_mlx",
        "bias",
    )

    def __init__(
        self,
        weight_iok: mx.array,
        bias: Optional[mx.array],
        *,
        kernel_size: int,
        stride: int,
        groups: int = 1,
        dtype: mx.Dtype = mx.float16,
        use_q8: bool = True,
    ):
        self.in_channels = int(weight_iok.shape[0])
        self.out_channels = int(weight_iok.shape[1]) * int(groups)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.groups = int(groups)
        self.dtype = dtype
        self.bias = mx.contiguous(bias.astype(dtype)) if bias is not None else None
        if self.bias is not None:
            mx.eval(self.bias)

        if self.groups == 1 and self.kernel_size in (self.stride, 2 * self.stride):
            self.mode = "direct" if self.kernel_size == self.stride else "overlap2"
            w_mat = weight_iok.transpose(2, 1, 0).reshape(
                self.kernel_size * self.out_channels, self.in_channels
            )
            self.proj = _FastMatmul(w_mat, None, dtype=dtype, use_q8=use_q8)
            self.w_mlx = None
        else:
            self.mode = "fallback"
            self.proj = None
            self.w_mlx = mx.contiguous(weight_iok.transpose(1, 2, 0).astype(dtype))
            mx.eval(self.w_mlx)

    @classmethod
    def from_module(
        cls, layer: nn.Module, *, dtype: mx.Dtype = mx.float16, use_q8: bool = True
    ) -> "FastCausalTransConv1d":
        w, bias, k, s, g = _extract_causal_trans_conv1d(layer)
        return cls(w, bias, kernel_size=k, stride=s, groups=g, dtype=dtype, use_q8=use_q8)

    def init_state(self, batch_size: int) -> Optional[mx.array]:
        if self.mode == "direct":
            return None
        if self.mode == "overlap2":
            return mx.zeros((batch_size, 1, self.stride, self.out_channels), dtype=self.dtype)
        overlap = self.kernel_size - self.stride
        if overlap <= 0:
            return None
        return mx.zeros((batch_size, overlap, self.out_channels), dtype=self.dtype)

    def step_fn(
        self, x_nlc: mx.array, carry: Optional[mx.array]
    ) -> tuple[mx.array, Optional[mx.array]]:
        bsz, t_len, _ = int(x_nlc.shape[0]), int(x_nlc.shape[1]), int(x_nlc.shape[2])
        if self.mode == "direct":
            y = self.proj(x_nlc).reshape(bsz, t_len * self.stride, self.out_channels)
            if self.bias is not None:
                y = y + self.bias
            return y, None

        if self.mode == "overlap2":
            proj = self.proj(x_nlc).reshape(bsz, t_len, 2, self.stride, self.out_channels)
            h0 = proj[:, :, 0, :, :]
            h1 = proj[:, :, 1, :, :]
            prev = mx.concatenate([carry, h1[:, :-1, :, :]], axis=1)
            y = (h0 + prev).reshape(bsz, t_len * self.stride, self.out_channels)
            if self.bias is not None:
                y = y + self.bias
            return y, h1[:, -1:, :, :]

        y = mx.conv_transpose1d(
            x_nlc,
            self.w_mlx,
            stride=self.stride,
            padding=0,
            dilation=1,
            groups=self.groups,
        )
        valid = t_len * self.stride
        if carry is not None:
            n = int(carry.shape[1])
            y = mx.concatenate([y[:, :n, :] + carry, y[:, n:, :]], axis=1)
        new_carry = y[:, valid:, :] if int(y.shape[1]) > valid else None
        out = y[:, :valid, :]
        if self.bias is not None:
            out = out + self.bias
        return out, new_carry


class FastConvNeXtBlock:
    __slots__ = ("dwconv", "norm_w", "norm_b", "norm_eps", "pwconv1", "pwconv2", "gamma")

    def __init__(
        self, block: nn.Module, *, dtype: mx.Dtype = mx.float16, use_q8: bool = True
    ):
        self.dwconv = FastCausalConv1d.from_module(block.dwconv, dtype=dtype, use_q8=False)
        self.norm_w = mx.contiguous(block.norm.weight.astype(dtype))
        self.norm_b = mx.contiguous(block.norm.bias.astype(dtype))
        self.norm_eps = float(block.norm.eps)
        self.pwconv1 = _FastMatmul(
            block.pwconv1.weight.astype(mx.float32),
            block.pwconv1.bias.astype(mx.float32) if block.pwconv1.get("bias") is not None else None,
            dtype=dtype,
            use_q8=use_q8,
        )
        self.pwconv2 = _FastMatmul(
            block.pwconv2.weight.astype(mx.float32),
            block.pwconv2.bias.astype(mx.float32) if block.pwconv2.get("bias") is not None else None,
            dtype=dtype,
            use_q8=use_q8,
        )
        self.gamma = (
            mx.contiguous(block.gamma.astype(dtype)) if block.gamma is not None else None
        )
        mx.eval(self.norm_w, self.norm_b)
        if self.gamma is not None:
            mx.eval(self.gamma)

    def init_state(self, batch_size: int) -> Optional[mx.array]:
        return self.dwconv.init_state(batch_size)

    def step_fn(
        self, x_nlc: mx.array, buf: Optional[mx.array]
    ) -> tuple[mx.array, Optional[mx.array]]:
        h, new_buf = self.dwconv.step_fn(x_nlc, buf)
        h = mx.fast.layer_norm(h, self.norm_w, self.norm_b, self.norm_eps)
        h = self.pwconv2(nn.gelu(self.pwconv1(h)))
        if self.gamma is not None:
            h = self.gamma * h
        return x_nlc + h, new_buf


class FastResidualUnit:
    __slots__ = ("snake1", "conv1", "snake2", "conv2")

    def __init__(
        self, unit: nn.Module, *, dtype: mx.Dtype = mx.float16, use_q8: bool = True
    ):
        self.snake1 = FastSnake1d(unit.block[0].alpha, dtype=dtype)
        self.conv1 = FastCausalConv1d.from_module(unit.block[1], dtype=dtype, use_q8=use_q8)
        self.snake2 = FastSnake1d(unit.block[2].alpha, dtype=dtype)
        self.conv2 = FastCausalConv1d.from_module(unit.block[3], dtype=dtype, use_q8=use_q8)

    def init_state(self, batch_size: int) -> Optional[mx.array]:
        return self.conv1.init_state(batch_size)

    def step_fn(
        self, x_nlc: mx.array, buf: Optional[mx.array]
    ) -> tuple[mx.array, Optional[mx.array]]:
        y = self.snake1(x_nlc)
        y, new_buf = self.conv1.step_fn(y, buf)
        y = self.snake2(y)
        y, _ = self.conv2.step_fn(y, None)
        return x_nlc + y, new_buf


class FastDecoderBlock:
    __slots__ = ("snake", "up_conv", "res_units")

    def __init__(
        self, block: nn.Module, *, dtype: mx.Dtype = mx.float16, use_q8: bool = True
    ):
        self.snake = FastSnake1d(block.block[0].alpha, dtype=dtype)
        self.up_conv = FastCausalTransConv1d.from_module(
            block.block[1], dtype=dtype, use_q8=use_q8
        )
        self.res_units = [
            FastResidualUnit(block.block[i], dtype=dtype, use_q8=use_q8)
            for i in range(2, len(block.block))
        ]

    def init_states(self, batch_size: int) -> list[mx.array]:
        states: list[mx.array] = []
        up_state = self.up_conv.init_state(batch_size)
        if up_state is not None:
            states.append(up_state)
        for ru in self.res_units:
            ru_state = ru.init_state(batch_size)
            if ru_state is not None:
                states.append(ru_state)
        return states

    def step_fn(
        self, x_nlc: mx.array, states: list[mx.array]
    ) -> tuple[mx.array, list[mx.array]]:
        idx = 0
        out_states: list[mx.array] = []
        y = self.snake(x_nlc)
        if self.up_conv.mode != "direct":
            y, up_s = self.up_conv.step_fn(y, states[idx])
            idx += 1
            out_states.append(up_s)
        else:
            y, _ = self.up_conv.step_fn(y, None)
        for ru in self.res_units:
            y, ru_s = ru.step_fn(y, states[idx])
            idx += 1
            out_states.append(ru_s)
        return y, out_states


class _FastDACTransformerLayer:
    __slots__ = (
        "n_head",
        "n_local_heads",
        "head_dim",
        "q_size",
        "kv_size",
        "scale",
        "rope_base",
        "norm_eps",
        "hidden_dim",
        "attn_norm_w",
        "wqkv",
        "wo",
        "attn_gamma",
        "ffn_norm_w",
        "w13",
        "w2",
        "ffn_gamma",
    )

    def __init__(
        self,
        layer: nn.Module,
        rope_base: float,
        *,
        dtype: mx.Dtype = mx.float16,
        use_q8: bool = True,
    ):
        attn = layer.attention
        ff = layer.feed_forward
        self.n_head = int(attn.n_head)
        self.n_local_heads = int(attn.n_local_heads)
        self.head_dim = int(attn.head_dim)
        self.q_size = self.n_head * self.head_dim
        self.kv_size = self.n_local_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_base = float(rope_base)
        self.norm_eps = float(layer.attention_norm.eps)

        self.attn_norm_w = mx.contiguous(layer.attention_norm.weight.astype(dtype))
        self.ffn_norm_w = mx.contiguous(layer.ffn_norm.weight.astype(dtype))
        self.attn_gamma = mx.contiguous(layer.attention_layer_scale.gamma.astype(dtype))
        self.ffn_gamma = mx.contiguous(layer.ffn_layer_scale.gamma.astype(dtype))

        self.wqkv = _FastMatmul(attn.wqkv.weight.astype(mx.float32), None, dtype=dtype, use_q8=use_q8)
        self.wo = _FastMatmul(attn.wo.weight.astype(mx.float32), None, dtype=dtype, use_q8=use_q8)

        w1_w = ff.w1.weight.astype(mx.float32)
        w3_w = ff.w3.weight.astype(mx.float32)
        self.hidden_dim = int(w1_w.shape[0])
        self.w13 = _FastMatmul(
            mx.concatenate([w1_w, w3_w], axis=0), None, dtype=dtype, use_q8=use_q8
        )
        self.w2 = _FastMatmul(ff.w2.weight.astype(mx.float32), None, dtype=dtype, use_q8=use_q8)
        mx.eval(self.attn_norm_w, self.ffn_norm_w, self.attn_gamma, self.ffn_gamma)

    def step_fn(
        self,
        x: mx.array,
        offset_arr: mx.array,
        mask: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        bsz, t_len, _ = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        h = mx.fast.rms_norm(x, self.attn_norm_w, self.norm_eps)
        qkv = self.wqkv(h)
        q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(bsz, t_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, t_len, self.n_local_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, t_len, self.n_local_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(
            q, dims=self.head_dim, traditional=True, base=self.rope_base, scale=1.0, offset=offset_arr
        )
        k = mx.fast.rope(
            k, dims=self.head_dim, traditional=True, base=self.rope_base, scale=1.0, offset=offset_arr
        )

        k_all = mx.concatenate([k_cache, k], axis=2)
        v_all = mx.concatenate([v_cache, v], axis=2)
        new_k = k_all[:, :, t_len:, :]
        new_v = v_all[:, :, t_len:, :]

        y = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
        y = self.wo(y.transpose(0, 2, 1, 3).reshape(bsz, t_len, self.q_size))
        x = x + y * self.attn_gamma

        h2 = mx.fast.rms_norm(x, self.ffn_norm_w, self.norm_eps)
        g, u = mx.split(self.w13(h2), [self.hidden_dim], axis=-1)
        x = x + self.w2(nn.silu(g) * u) * self.ffn_gamma
        return x, new_k, new_v


class FastWindowLimitedTransformer:
    """NLC WindowLimitedTransformer with Q8 fused linears and already-rotated KV cache."""

    def __init__(
        self,
        module: nn.Module,
        *,
        dtype: mx.Dtype = mx.float16,
        use_q8: bool = True,
    ):
        cfg = module.config
        self.dtype = dtype
        self.window_size = int(module.window_size) if module.window_size is not None else int(cfg.block_size)
        self.keep = self.window_size - 1
        self.block_size = int(cfg.block_size)
        self.n_local_heads = int(cfg.n_local_heads)
        self.head_dim = int(cfg.head_dim)
        self.rope_base = float(cfg.rope_base)
        self.norm_eps = float(module.norm.eps)

        self.input_proj = (
            _FastMatmul(
                module.input_proj.weight.astype(mx.float32),
                module.input_proj.bias.astype(mx.float32) if module.input_proj.get("bias") is not None else None,
                dtype=dtype,
                use_q8=use_q8,
            )
            if isinstance(module.input_proj, nn.Linear)
            else None
        )
        self.output_proj = (
            _FastMatmul(
                module.output_proj.weight.astype(mx.float32),
                module.output_proj.bias.astype(mx.float32) if module.output_proj.get("bias") is not None else None,
                dtype=dtype,
                use_q8=use_q8,
            )
            if isinstance(module.output_proj, nn.Linear)
            else None
        )
        self.layers = [
            _FastDACTransformerLayer(layer, self.rope_base, dtype=dtype, use_q8=use_q8)
            for layer in module.layers
        ]
        self.norm_w = mx.contiguous(module.norm.weight.astype(dtype))
        mx.eval(self.norm_w)

    @property
    def num_state_tensors(self) -> int:
        return 2 * len(self.layers)

    def init_states(self, batch_size: int) -> list[mx.array]:
        shape = (batch_size, self.n_local_heads, self.keep, self.head_dim)
        states: list[mx.array] = []
        for _ in self.layers:
            states.append(mx.zeros(shape, dtype=self.dtype))
            states.append(mx.zeros(shape, dtype=self.dtype))
        return states

    def rebase_k_caches(self, states: list[mx.array], shift: int) -> list[mx.array]:
        freqs = 1.0 / (
            self.rope_base
            ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )
        angles = float(shift) * freqs
        cos = mx.cos(angles)[None, None, None, :]
        sin = mx.sin(angles)[None, None, None, :]

        rebased = list(states)
        for i in range(0, len(rebased), 2):
            k = rebased[i]
            k_f32 = k.astype(mx.float32).reshape(*k.shape[:-1], -1, 2)
            ke, ko = k_f32[..., 0], k_f32[..., 1]
            k_rot = mx.stack([ke * cos - ko * sin, ko * cos + ke * sin], axis=-1)
            rebased[i] = k_rot.reshape(k.shape).astype(k.dtype)
        return rebased

    def step_fn(
        self,
        x_nlc: mx.array,
        offset_arr: mx.array,
        valid_arr: mx.array,
        states: list[mx.array],
    ) -> tuple[mx.array, list[mx.array]]:
        if self.input_proj is not None:
            x_nlc = self.input_proj(x_nlc)

        t_len = int(x_nlc.shape[1])
        keep = self.keep
        rows = mx.arange(keep, keep + t_len, dtype=mx.int32)[:, None]
        cols = mx.arange(keep + t_len, dtype=mx.int32)[None, :]
        mask = (cols >= (keep - valid_arr)) & (cols <= rows) & (cols > (rows - self.window_size))
        mask = mask[None, None, :, :]

        out_states: list[mx.array] = []
        x = x_nlc
        for i, layer in enumerate(self.layers):
            k_c = states[2 * i]
            v_c = states[2 * i + 1]
            x, new_k, new_v = layer.step_fn(x, offset_arr, mask, k_c, v_c)
            out_states.append(new_k)
            out_states.append(new_v)

        x = mx.fast.rms_norm(x, self.norm_w, self.norm_eps)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x, out_states


class FastDACDecoder(nn.Module):
    """NLC-native, Q8/FP16 compiled streaming Fish S1 DAC decoder."""

    def __init__(
        self,
        dac: nn.Module,
        *,
        dtype: Union[str, mx.Dtype] = mx.float16,
        use_q8: bool = True,
        drop_encoder: bool = False,
    ):
        super().__init__()
        if isinstance(dtype, str):
            dtype = getattr(mx, dtype)
        self.dtype = dtype
        self.use_q8 = bool(use_q8)
        self.sample_rate = int(dac.sample_rate)
        self.frame_length = int(dac.frame_length)
        self.hop_length = int(dac.hop_length)
        self.causal = bool(dac.causal)

        if hasattr(dac, "fold_weight_norm"):
            dac.fold_weight_norm()

        q = dac.quantizer
        sem_q = q.semantic_quantizer.quantizers[0]
        res_qs = list(q.quantizer.quantizers)
        self._sem_codebook_size = int(sem_q.codebook_size)
        self._res_codebook_size = int(res_qs[0].codebook_size) if res_qs else 0
        self._num_res_codebooks = len(res_qs)
        self._codebook_dim = int(sem_q.codebook_dim)

        self._sem_cb = mx.contiguous(sem_q.codebook.weight.astype(dtype))
        self._res_cbs = [mx.contiguous(rq.codebook.weight.astype(dtype)) for rq in res_qs]
        self._res_cb_stacked = (
            mx.contiguous(mx.concatenate(self._res_cbs, axis=0))
            if self._res_cbs
            else None
        )
        self._res_offsets = (
            (mx.arange(self._num_res_codebooks, dtype=mx.int32) * self._res_codebook_size)[
                None, :, None
            ]
            if self._num_res_codebooks
            else None
        )

        sem_w = sem_q.out_proj._weight()[:, :, 0].T.astype(dtype)
        sem_b = sem_q.out_proj.bias.astype(dtype)
        res_ws = [rq.out_proj._weight()[:, :, 0].T.astype(dtype) for rq in res_qs]
        res_bs = [rq.out_proj.bias.astype(dtype) for rq in res_qs]
        self._sem_out_w = mx.contiguous(sem_w)
        self._sem_out_b = mx.contiguous(sem_b)
        self._res_out_ws = [mx.contiguous(w) for w in res_ws]
        self._res_out_bs = [mx.contiguous(b) for b in res_bs]
        self._all_out_w = mx.contiguous(mx.concatenate([sem_w] + res_ws, axis=0))
        all_bias = sem_b.astype(mx.float32)
        for b in res_bs:
            all_bias = all_bias + b.astype(mx.float32)
        self._all_out_b = mx.contiguous(all_bias.astype(dtype))
        mx.eval(
            self._sem_cb,
            self._sem_out_w,
            self._sem_out_b,
            self._all_out_w,
            self._all_out_b,
        )
        if self._res_cb_stacked is not None:
            mx.eval(self._res_cb_stacked, self._res_offsets)

        self._post_module = (
            FastWindowLimitedTransformer(q.post_module, dtype=dtype, use_q8=use_q8)
            if not isinstance(q.post_module, Identity) and hasattr(q.post_module, "layers")
            else None
        )
        self._upsample: list[tuple[FastCausalTransConv1d, FastConvNeXtBlock]] = [
            (
                FastCausalTransConv1d.from_module(block[0], dtype=dtype, use_q8=use_q8),
                FastConvNeXtBlock(block[1], dtype=dtype, use_q8=use_q8),
            )
            for block in q.upsample
        ]

        dec_layers = dac.decoder.model
        self._dec_in = FastCausalConv1d.from_module(dec_layers[0], dtype=dtype, use_q8=use_q8)
        self._dec_blocks = [
            FastDecoderBlock(dec_layers[i], dtype=dtype, use_q8=use_q8)
            for i in range(1, len(dec_layers) - 3)
        ]
        self._dec_snake = FastSnake1d(dec_layers[-3].alpha, dtype=dtype)
        self._dec_out = FastCausalConv1d.from_module(dec_layers[-2], dtype=dtype, use_q8=False)

        if not drop_encoder:
            self._encoder = dac.encoder
            self._downsample = q.downsample
            self._pre_module = q.pre_module
            self._semantic_quantizer = q.semantic_quantizer
            self._residual_quantizer = q.quantizer
        else:
            self._encoder = None
            self._downsample = None
            self._pre_module = None
            self._semantic_quantizer = None
            self._residual_quantizer = None

        self._states: Optional[list[mx.array]] = None
        self._state_batch = 0
        self._position = 0
        self._compiled_steps: dict[tuple[int, int, int], Any] = {}

    @classmethod
    def from_dac(
        cls,
        dac: nn.Module,
        *,
        dtype: Union[str, mx.Dtype] = mx.float16,
        use_q8: bool = True,
        drop_encoder: bool = False,
    ) -> "FastDACDecoder":
        if isinstance(dac, cls):
            return dac
        return cls(dac, dtype=dtype, use_q8=use_q8, drop_encoder=drop_encoder)

    def _codes_to_latents_nlc(self, indices: mx.array) -> mx.array:
        bsz, n_cb, t_len = int(indices.shape[0]), int(indices.shape[1]), int(indices.shape[2])
        c0 = mx.clip(indices[:, 0, :], 0, self._sem_codebook_size - 1)
        z0 = self._sem_cb[c0]
        if n_cb == 1 + self._num_res_codebooks and self._res_cb_stacked is not None:
            cr = mx.clip(indices[:, 1:, :], 0, self._res_codebook_size - 1)
            zr = self._res_cb_stacked[cr + self._res_offsets]
            zr = zr.transpose(0, 2, 1, 3).reshape(bsz, t_len, self._num_res_codebooks * self._codebook_dim)
            return mx.concatenate([z0, zr], axis=-1) @ self._all_out_w + self._all_out_b

        z_q = z0 @ self._sem_out_w + self._sem_out_b
        for i in range(min(n_cb - 1, self._num_res_codebooks)):
            ci = mx.clip(indices[:, i + 1, :], 0, self._res_codebook_size - 1)
            z_q = z_q + self._res_cbs[i][ci] @ self._res_out_ws[i] + self._res_out_bs[i]
        return z_q

    def _init_states(self, batch_size: int) -> list[mx.array]:
        states: list[mx.array] = []
        if self._post_module is not None:
            states.extend(self._post_module.init_states(batch_size))
        for up_conv, cnext in self._upsample:
            us = up_conv.init_state(batch_size)
            if us is not None:
                states.append(us)
            cs = cnext.init_state(batch_size)
            if cs is not None:
                states.append(cs)
        dec_in_s = self._dec_in.init_state(batch_size)
        if dec_in_s is not None:
            states.append(dec_in_s)
        for blk in self._dec_blocks:
            states.extend(blk.init_states(batch_size))
        dec_out_s = self._dec_out.init_state(batch_size)
        if dec_out_s is not None:
            states.append(dec_out_s)
        return states

    def _step_pure(
        self,
        indices: mx.array,
        offset_arr: mx.array,
        valid_arr: mx.array,
        *states: mx.array,
    ) -> tuple[mx.array, ...]:
        idx = 0
        out_states: list[mx.array] = []

        x = self._codes_to_latents_nlc(indices)

        if self._post_module is not None:
            n_pm = self._post_module.num_state_tensors
            x, pm_out = self._post_module.step_fn(
                x, offset_arr, valid_arr, list(states[idx : idx + n_pm])
            )
            idx += n_pm
            out_states.extend(pm_out)

        for up_conv, cnext in self._upsample:
            if up_conv.mode != "direct":
                x, us = up_conv.step_fn(x, states[idx])
                idx += 1
                out_states.append(us)
            else:
                x, _ = up_conv.step_fn(x, None)
            x, cs = cnext.step_fn(x, states[idx])
            idx += 1
            out_states.append(cs)

        if self._dec_in.padding > 0:
            x, s = self._dec_in.step_fn(x, states[idx])
            idx += 1
            out_states.append(s)
        else:
            x, _ = self._dec_in.step_fn(x, None)

        for blk in self._dec_blocks:
            n_blk = (0 if blk.up_conv.mode == "direct" else 1) + len(blk.res_units)
            x, blk_out = blk.step_fn(x, list(states[idx : idx + n_blk]))
            idx += n_blk
            out_states.extend(blk_out)

        x = self._dec_snake(x)
        if self._dec_out.padding > 0:
            x, s = self._dec_out.step_fn(x, states[idx])
            idx += 1
            out_states.append(s)
        else:
            x, _ = self._dec_out.step_fn(x, None)

        audio = mx.tanh(x).astype(mx.float32).swapaxes(1, 2)
        return (audio, *out_states)

    def _run_step(
        self,
        indices: mx.array,
        position: int,
        states: list[mx.array],
    ) -> tuple[mx.array, int, list[mx.array]]:
        bsz, n_cb, t_len = int(indices.shape[0]), int(indices.shape[1]), int(indices.shape[2])
        if self._post_module is not None and position + t_len > self._post_module.block_size:
            keep = self._post_module.keep
            n_pm = self._post_module.num_state_tensors
            shift = -(position - keep)
            states = self._post_module.rebase_k_caches(states[:n_pm], shift) + states[n_pm:]
            position = keep

        keep = self._post_module.keep if self._post_module is not None else 0
        offset_arr = mx.array(position, dtype=mx.int32)
        valid_arr = mx.array(min(position, keep), dtype=mx.int32)

        shape_key = (bsz, n_cb, t_len)
        if t_len in (1, 2, 4) or shape_key in self._compiled_steps:
            fn = self._compiled_steps.get(shape_key)
            if fn is None and len(self._compiled_steps) < 8:
                fn = mx.compile(self._step_pure)
                self._compiled_steps[shape_key] = fn
            res = (fn or self._step_pure)(indices, offset_arr, valid_arr, *states)
        else:
            res = self._step_pure(indices, offset_arr, valid_arr, *states)

        return res[0], position + t_len, list(res[1:])

    def reset_streaming_state(self) -> None:
        self._states = None
        self._state_batch = 0
        self._position = 0

    def streaming_step(self, indices: mx.array) -> mx.array:
        if not self.causal:
            raise NotImplementedError("Streaming requires a causal codec.")
        if indices.ndim == 2:
            indices = indices[None]
        bsz = int(indices.shape[0])
        t_len = int(indices.shape[2])
        if t_len == 0:
            return mx.zeros((bsz, 1, 0), dtype=mx.float32)

        if self._states is None or self._state_batch != bsz:
            self._states = self._init_states(bsz)
            self._state_batch = bsz
            self._position = 0

        audio, self._position, self._states = self._run_step(
            indices, self._position, self._states
        )
        return audio

    def decode(
        self, indices: mx.array, feature_lengths: mx.array, chunk_frames: int = 32
    ) -> tuple[mx.array, mx.array]:
        if indices.ndim == 2:
            indices = indices[None]
        bsz, _, total_t = int(indices.shape[0]), int(indices.shape[1]), int(indices.shape[2])
        if total_t == 0:
            return mx.zeros((bsz, 1, 0), dtype=mx.float32), feature_lengths * self.frame_length

        states = self._init_states(bsz)
        pos = 0
        chunks: list[mx.array] = []
        for start in range(0, total_t, chunk_frames):
            audio_chunk, pos, states = self._run_step(
                indices[:, :, start : start + chunk_frames], pos, states
            )
            chunks.append(audio_chunk)
        audio = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=-1)
        return audio, feature_lengths * self.frame_length

    def encode(
        self,
        audio_data: mx.array,
        audio_lengths: Optional[mx.array] = None,
        n_quantizers: Optional[int] = None,
        **kwargs,
    ) -> tuple[mx.array, mx.array]:
        if self._encoder is None:
            raise RuntimeError("DAC encoder weights were dropped (drop_encoder=True).")
        if audio_data.ndim == 2:
            audio_data = audio_data[:, None, :]

        length = int(audio_data.shape[-1])
        right_pad = math.ceil(length / self.frame_length) * self.frame_length - length
        audio_data = mx.pad(audio_data, [(0, 0), (0, 0), (0, right_pad)])
        if audio_lengths is None:
            audio_lengths = mx.array([length + right_pad], dtype=mx.int32)

        z = self._encoder(audio_data)
        for block in self._downsample:
            for layer in block:
                z = layer(z)
        z = self._pre_module(z)
        semantic_z, semantic_codes, _, _, _ = self._semantic_quantizer(z)
        residual_z = z - semantic_z
        _, codes, _, _, _ = self._residual_quantizer(residual_z, n_quantizers=n_quantizers)
        indices = mx.concatenate([semantic_codes, codes], axis=1)
        indices_lens = mx.ceil(audio_lengths / self.frame_length).astype(mx.int32)
        return indices, indices_lens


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
