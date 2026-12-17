"""Optimized Fish Realtime1-Mini ATD inference engine for Apple Silicon MLX."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import hashlib
from importlib.metadata import version as pkg_version
from pathlib import Path
import shutil
import tempfile
import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engines.assets import GIB, read_json, stamp, write_json
from mlx_audio.dsp import hanning, mel_filters, stft
from mlx_audio.lm.convert import save_config, save_model
from mlx_audio.lm.models.activations import swiglu
from mlx_audio.lm.models.base import (
    create_attention_mask,
    create_causal_mask,
    scaled_dot_product_attention,
)
from mlx_audio.lm.models.cache import (
    ArraysCache,
    KVCache,
    RotatingKVCache,
    _BaseCache,
    create_attention_mask as _cache_create_attention_mask,
)
from mlx_audio.lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP
from mlx_audio.stt.models.fish_omni.encoder import (
    BLOCK_FRAMES,
    HOP,
    N_FFT,
    OVERLAP,
    SAMPLE_RATE,
    AudioAttention,
    AudioEncoder,
    waveform,
)
from mlx_audio.utils import load_weights
from mlx_audio.vad.models.fish_atd.decode import (
    BACKGROUND,
    END,
    SILENT,
    VOICE,
    Aggregator,
    TurnState,
)
from mlx_audio.vad.models.fish_atd.model import (
    CHUNK_SAMPLES,
    ChunkResult,
    Model as FishAtdModel,
    ModelConfig as FishAtdModelConfig,
)
from mlx_lm.models.gated_delta import gated_delta_update as packed_gated_delta_update

SNAPSHOT_SCHEMA = "atd-q4-g64-pruned-v1"
SNAPSHOT_DIRNAME = "atd-q4"
QUANT_BITS = 4
QUANT_GROUP_SIZE = 64
QUANT_MODE = "affine"
MIN_FREE_DISK_BYTES = 20 * GIB
DEFAULT_KV_CAPACITY = 2560
DEFAULT_KV_STEP = 2560

_MEL_WINDOW: mx.array | None = None
_MEL_FILTERS_T: mx.array | None = None


def _mel_tables() -> tuple[mx.array, mx.array]:
    global _MEL_WINDOW, _MEL_FILTERS_T
    if _MEL_WINDOW is None or _MEL_FILTERS_T is None:
        _MEL_WINDOW = hanning(N_FFT, periodic=True)
        _MEL_FILTERS_T = mx.contiguous(
            mel_filters(
                SAMPLE_RATE, N_FFT, 128, norm="slaney", mel_scale="slaney"
            ).T
        )
        mx.eval(_MEL_WINDOW, _MEL_FILTERS_T)
    return _MEL_WINDOW, _MEL_FILTERS_T


@mx.compile
def _post_stft_mel(
    spectrum: mx.array,
    filters_t: mx.array,
    floor: float,
    norm_offset: float,
    norm_scale: float,
) -> mx.array:
    mel = (mx.abs(spectrum) ** 2) @ filters_t
    return (
        mx.maximum(mx.log10(mx.maximum(mel, 1e-10)), floor) + norm_offset
    ) / norm_scale


def fast_log_mel(
    pcm,
    floor: float = -6.558402478694916,
    norm_offset: float = 4.0,
    norm_scale: float = 4.0,
) -> mx.array:
    x = pcm if isinstance(pcm, mx.array) else mx.array(pcm, dtype=mx.float32)
    if x.dtype != mx.float32:
        x = x.astype(mx.float32)
    window, filters_t = _mel_tables()
    spectrum = stft(x, n_fft=N_FFT, hop_length=HOP, window=window, center=False)
    return _post_stft_mel(
        spectrum, filters_t, float(floor), float(norm_offset), float(norm_scale)
    )


def _used_token_ids(td) -> list[int]:
    ordered = [
        *td.turn_token_ids,
        td.audio_start_token_id,
        td.audio_end_token_id,
        td.turn_slot_token_id,
        td.state_token_ids["idle"],
        td.state_token_ids["playing"],
    ]
    seen: set[int] = set()
    unique: list[int] = []
    for tid in ordered:
        tid_int = int(tid)
        if tid_int not in seen:
            seen.add(tid_int)
            unique.append(tid_int)
    return unique


class PrunedEmbedding(nn.Module):
    """Compact embedding table holding only ATD's 13 active token rows."""

    def __init__(self, token_ids: list[int] | tuple[int, ...], weight: mx.array):
        super().__init__()
        self.weight = weight
        self._token_ids = tuple(int(t) for t in token_ids)
        self._id_to_row = {tid: idx for idx, tid in enumerate(self._token_ids)}
        self._min_id = min(self._token_ids)
        self._max_id = max(self._token_ids)
        span = self._max_id - self._min_id + 1
        if span <= 524_288:
            lut = np.full(span, -1, dtype=np.int32)
            for tid, row in self._id_to_row.items():
                lut[tid - self._min_id] = row
            self._lut: mx.array | None = mx.array(lut)
        else:
            self._lut = None
        self._turn_head_t: mx.array | None = None
        self._prefix_start: dict[int, mx.array] = {}
        self._end_state: dict[bool, mx.array] = {}

    @classmethod
    def empty(cls, td, hidden_size: int, dtype=mx.bfloat16) -> PrunedEmbedding:
        token_ids = _used_token_ids(td)
        return cls(token_ids, mx.zeros((len(token_ids), hidden_size), dtype=dtype))

    @classmethod
    def from_embedding(cls, embed: nn.Embedding, td) -> PrunedEmbedding:
        token_ids = _used_token_ids(td)
        rows = mx.contiguous(embed.weight[mx.array(token_ids, dtype=mx.int32)])
        return cls(token_ids, rows)

    def build_static_cache(self, td) -> None:
        w = self.weight
        turn_rows = [self._id_to_row[int(t)] for t in td.turn_token_ids]
        self._turn_head_t = mx.contiguous(w[mx.array(turn_rows, dtype=mx.int32)].T)

        start_row = w[self._id_to_row[int(td.audio_start_token_id)]]
        prefix_ids = [*td.turn_token_ids, td.turn_slot_token_id]
        self._prefix_start = {
            int(tid): mx.contiguous(
                mx.stack([w[self._id_to_row[int(tid)]], start_row], axis=0)[None, ...]
            )
            for tid in prefix_ids
        }

        end_row = w[self._id_to_row[int(td.audio_end_token_id)]]
        idle_row = w[self._id_to_row[int(td.state_token_ids["idle"])]]
        play_row = w[self._id_to_row[int(td.state_token_ids["playing"])]]
        self._end_state = {
            False: mx.contiguous(mx.stack([end_row, idle_row], axis=0)[None, ...]),
            True: mx.contiguous(mx.stack([end_row, play_row], axis=0)[None, ...]),
        }
        to_eval = [self._turn_head_t, *self._prefix_start.values(), *self._end_state.values()]
        if self._lut is not None:
            to_eval.append(self._lut)
        mx.eval(*to_eval)

    def __call__(self, ids) -> mx.array:
        ids_arr = ids if isinstance(ids, mx.array) else mx.array(ids, dtype=mx.int32)
        if self._lut is not None:
            local = self._lut[ids_arr - self._min_id]
            return self.weight[local]
        flat = np.asarray(ids_arr).reshape(-1).tolist()
        mapped = [self._id_to_row[int(x)] for x in flat]
        local = mx.array(mapped, dtype=mx.int32).reshape(ids_arr.shape)
        return self.weight[local]

    def as_linear(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


class FixedKVCache(_BaseCache):
    """Pre-allocated KV cache avoiding repeated 256-token concatenations."""

    def __init__(self, capacity: int = DEFAULT_KV_CAPACITY, step: int = DEFAULT_KV_STEP):
        self.capacity = int(capacity)
        self.step = int(step)
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n = keys.shape[2]
        if self.keys is None:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            alloc = max(self.capacity, ((n + self.step - 1) // self.step) * self.step)
            self.keys = mx.zeros((B, n_kv_heads, alloc, k_head_dim), dtype=keys.dtype)
            self.values = mx.zeros(
                (B, n_kv_heads, alloc, v_head_dim), dtype=values.dtype
            )
        elif prev + n > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            deficit = prev + n - self.keys.shape[2]
            extra = ((deficit + self.step - 1) // self.step) * self.step
            self.keys = mx.concatenate(
                [self.keys, mx.zeros((B, n_kv_heads, extra, k_head_dim), keys.dtype)],
                axis=2,
            )
            self.values = mx.concatenate(
                [
                    self.values,
                    mx.zeros((B, n_kv_heads, extra, v_head_dim), values.dtype),
                ],
                axis=2,
            )

        self.offset = prev + n
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def load_prefix(self, keys: mx.array, values: mx.array) -> None:
        B, n_kv_heads, n, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        alloc = max(self.capacity, ((n + self.step - 1) // self.step) * self.step)
        if (
            self.keys is None
            or self.keys.shape != (B, n_kv_heads, alloc, k_head_dim)
            or self.keys.dtype != keys.dtype
            or self.values is None
            or self.values.shape != (B, n_kv_heads, alloc, v_head_dim)
            or self.values.dtype != values.dtype
        ):
            self.keys = mx.zeros((B, n_kv_heads, alloc, k_head_dim), dtype=keys.dtype)
            self.values = mx.zeros(
                (B, n_kv_heads, alloc, v_head_dim), dtype=values.dtype
            )
        self.keys[..., :n, :] = keys
        self.values[..., :n, :] = values
        self.offset = n

    def reset(self) -> None:
        self.offset = 0

    def size(self) -> int:
        return self.offset

    @property
    def state(self):
        if self.keys is None:
            return None, None
        if self.offset == self.keys.shape[2]:
            return self.keys, self.values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else self.keys.shape[2]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(self, *args, **kwargs):
        return _cache_create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self) -> bool:
        return self.keys is None or self.offset == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def _fuse_linears(layers: list[nn.Module]) -> nn.Module:
    first = layers[0]
    if isinstance(first, nn.QuantizedLinear):
        if not all(
            isinstance(layer, nn.QuantizedLinear)
            and layer.group_size == first.group_size
            and layer.bits == first.bits
            and layer.mode == first.mode
            and layer.weight.shape[1] == first.weight.shape[1]
            for layer in layers
        ):
            raise ValueError("Incompatible QuantizedLinear layers for fusion")
        in_dims = first.scales.shape[1] * first.group_size
        out_dims = sum(layer.weight.shape[0] for layer in layers)
        has_bias = any("bias" in layer for layer in layers)
        fused = nn.QuantizedLinear(
            in_dims,
            out_dims,
            bias=has_bias,
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        fused.weight = mx.concatenate([layer.weight for layer in layers], axis=0)
        fused.scales = mx.concatenate([layer.scales for layer in layers], axis=0)
        if "biases" in first and first.biases is not None:
            fused.biases = mx.concatenate([layer.biases for layer in layers], axis=0)
        if has_bias:
            bias_dtype = next(layer.bias.dtype for layer in layers if "bias" in layer)
            fused.bias = mx.concatenate(
                [
                    layer.bias
                    if "bias" in layer
                    else mx.zeros((layer.weight.shape[0],), dtype=bias_dtype)
                    for layer in layers
                ],
                axis=0,
            )
        return fused

    if isinstance(first, nn.Linear):
        if not all(
            isinstance(layer, nn.Linear)
            and layer.weight.shape[1] == first.weight.shape[1]
            for layer in layers
        ):
            raise ValueError("Incompatible Linear layers for fusion")
        in_dims = first.weight.shape[1]
        out_dims = sum(layer.weight.shape[0] for layer in layers)
        has_bias = any("bias" in layer for layer in layers)
        fused = nn.Linear(in_dims, out_dims, bias=has_bias)
        fused.weight = mx.concatenate([layer.weight for layer in layers], axis=0)
        if has_bias:
            bias_dtype = next(layer.bias.dtype for layer in layers if "bias" in layer)
            fused.bias = mx.concatenate(
                [
                    layer.bias
                    if "bias" in layer
                    else mx.zeros((layer.weight.shape[0],), dtype=bias_dtype)
                    for layer in layers
                ],
                axis=0,
            )
        return fused

    raise TypeError(f"Unsupported layer type for fusion: {type(first)}")


class FusedAudioAttention(nn.Module):
    def __init__(self, attn: AudioAttention):
        super().__init__()
        self.heads = attn.heads
        self.scale = attn.scale
        self._dim = attn.q_proj.weight.shape[0]
        self._head_dim = self._dim // self.heads
        self.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
        self.out_proj = attn.out_proj
        self.rope = attn.rope

    def __call__(self, x: mx.array, mask, cache=None) -> mx.array:
        B, T, _ = x.shape
        q, k, v = mx.split(self.qkv_proj(x), 3, axis=-1)
        q = q.reshape(B, T, self.heads, self._head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.heads, self._head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.heads, self._head_dim).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.out_proj(y.transpose(0, 2, 1, 3).reshape(x.shape))


class FusedQwen3NextMLP(nn.Module):
    def __init__(self, mlp: Qwen3NextMLP):
        super().__init__()
        self.gate_up_proj = _fuse_linears([mlp.gate_proj, mlp.up_proj])
        self.down_proj = mlp.down_proj

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.gate_up_proj(x), 2, axis=-1)
        return self.down_proj(swiglu(gate, up))


class FusedQwen3NextAttention(nn.Module):
    def __init__(self, attn: Qwen3NextAttention):
        super().__init__()
        self.num_key_value_heads = attn.num_key_value_heads
        self.num_attention_heads = attn.num_attention_heads
        self.head_dim = attn.head_dim
        self.scale = attn.scale
        self._q_dim = attn.q_proj.weight.shape[0]
        self._qk_dim = self._q_dim + attn.k_proj.weight.shape[0]
        self.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
        self.o_proj = attn.o_proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.rope = attn.rope

    def pre_sdpa(
        self, x: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        B, L, _ = x.shape
        q_proj_output, keys, values = mx.split(
            self.qkv_proj(x), [self._q_dim, self._qk_dim], axis=-1
        )
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            keys.reshape(B, L, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        return queries, keys, values, gate

    def post_sdpa(
        self, output: mx.array, gate: mx.array, B: int, L: int
    ) -> mx.array:
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    def __call__(
        self, x: mx.array, mask: mx.array | str | None = None, cache: Any = None
    ) -> mx.array:
        B, L, _ = x.shape
        queries, keys, values, gate = self.pre_sdpa(x)
        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        return self.post_sdpa(output, gate, B, L)


class FastGatedDeltaNet(nn.Module):
    """GatedDeltaNet backed by mlx_lm's packed 8-row SIMD Metal kernel (FP32 state)."""

    def __init__(self, gdn):
        super().__init__()
        self.hidden_size = gdn.hidden_size
        self.num_v_heads = gdn.num_v_heads
        self.num_k_heads = gdn.num_k_heads
        self.head_k_dim = gdn.head_k_dim
        self.head_v_dim = gdn.head_v_dim
        self.key_dim = gdn.key_dim
        self.value_dim = gdn.value_dim
        self.conv_kernel_size = gdn.conv_kernel_size
        self.layer_norm_epsilon = gdn.layer_norm_epsilon
        self.conv_dim = gdn.conv_dim
        self.conv1d = gdn.conv1d
        self.in_proj_qkv = gdn.in_proj_qkv
        self.in_proj_z = gdn.in_proj_z
        self.in_proj_b = gdn.in_proj_b
        self.in_proj_a = gdn.in_proj_a
        self.dt_bias = gdn.dt_bias
        self.A_log = gdn.A_log
        self.norm = gdn.norm
        self.out_proj = gdn.out_proj
        self.sharding_group = gdn.sharding_group

    def step_functional(
        self, inputs: mx.array, conv_state: mx.array, ssm_state: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        n_keep = self.conv_kernel_size - 1
        new_conv_state = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        inv_scale = k.shape[-1] ** -0.5
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)

        out, new_ssm_state = packed_gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            ssm_state,
            None,
            use_kernel=not self.training,
        )

        out = self.norm(out, z)
        out = self.out_proj(out.reshape(B, S, -1))
        return out, new_conv_state, new_ssm_state

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        if self.sharding_group is not None:
            from mlx.nn.layers.distributed import sum_gradients

            inputs = sum_gradients(self.sharding_group)(inputs)

        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        state = cache[1] if cache else None
        inv_scale = k.shape[-1] ** -0.5
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)

        out, state = packed_gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask,
            use_kernel=not self.training,
        )

        if cache is not None:
            cache[1] = state
            cache.advance(S)

        out = self.norm(out, z)
        out = self.out_proj(out.reshape(B, S, -1))
        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return out


class FastAudioEncoder(nn.Module):
    """Compiled ATD AudioEncoder slicing [:, start:end] before ln_post/proj1/proj2."""

    def __init__(
        self,
        encoder: AudioEncoder,
        default_slice: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.window = encoder.window
        self.conv2d1 = encoder.conv2d1
        self.conv2d2 = encoder.conv2d2
        self.conv2d3 = encoder.conv2d3
        self.conv_out = encoder.conv_out
        self.layers = encoder.layers
        self.ln_post = encoder.ln_post
        self.proj1 = encoder.proj1
        self.proj2 = encoder.proj2
        self._default_slice = (
            tuple(default_slice) if default_slice is not None else None
        )
        self._compiled: dict[tuple[tuple[int, int], tuple[int, int] | None], Any] = {}

    def make_cache(self):
        return [RotatingKVCache(max_size=self.window) for _ in self.layers]

    def _get_compiled(
        self, shape: tuple[int, int], frame_slice: tuple[int, int] | None
    ):
        key = (shape, frame_slice)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        frames, bins = shape
        blocks, tail = divmod(frames, BLOCK_FRAMES)
        tokens = blocks * 13 + (tail + 7) // 8
        pad_frames = (BLOCK_FRAMES - tail) if tail else 0
        full_tokens = (blocks + (1 if tail else 0)) * 13
        if tokens == 1:
            mask = None
        elif tokens > self.window:
            mask = create_causal_mask(tokens, window_size=self.window)
        else:
            mask = "causal"

        @mx.compile
        def _encode(mel: mx.array) -> mx.array:
            m = mx.pad(mel, [(0, pad_frames), (0, 0)]) if pad_frames else mel
            x = m.reshape(-1, BLOCK_FRAMES, bins, 1).transpose(0, 2, 1, 3)
            x = nn.gelu(self.conv2d1(x.astype(self.conv2d1.weight.dtype)))
            x = nn.gelu(self.conv2d2(x))
            x = nn.gelu(self.conv2d3(x))
            x = x.transpose(0, 2, 3, 1).reshape(1, -1, x.shape[3] * x.shape[1])
            if tokens < full_tokens:
                x = x[:, :tokens]
            x = self.conv_out(x)
            for layer in self.layers:
                x = layer(x, mask, None)
            if frame_slice is not None:
                start, end = frame_slice
                x = x[:, start:end]
            return self.proj2(nn.gelu(self.proj1(self.ln_post(x))))

        self._compiled[key] = _encode
        return _encode

    def encode_chunk(
        self, mel: mx.array, frame_slice: tuple[int, int] | None = None
    ) -> mx.array:
        target_slice = self._default_slice if frame_slice is None else tuple(frame_slice)
        return self._get_compiled(mel.shape, target_slice)(mel)

    def __call__(
        self,
        mel: mx.array,
        cache=None,
        frame_slice: tuple[int, int] | None = None,
    ) -> mx.array:
        if cache is None:
            norm_slice = tuple(frame_slice) if frame_slice is not None else None
            return self._get_compiled(mel.shape, norm_slice)(mel)
        frames, bins = mel.shape
        blocks, tail = divmod(frames, BLOCK_FRAMES)
        tokens = blocks * 13 + (tail + 7) // 8
        if tail:
            mel = mx.pad(mel, [(0, BLOCK_FRAMES - tail), (0, 0)])
        x = mel.reshape(-1, BLOCK_FRAMES, bins, 1).transpose(0, 2, 1, 3)
        x = nn.gelu(self.conv2d1(x.astype(self.conv2d1.weight.dtype)))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        x = x.transpose(0, 2, 3, 1).reshape(1, -1, x.shape[3] * x.shape[1])
        x = self.conv_out(x[:, :tokens])
        mask = create_attention_mask(x, cache[0], window_size=self.window)
        for layer, state in zip(self.layers, cache):
            x = layer(x, mask, state)
        if frame_slice is not None:
            start, end = frame_slice
            x = x[:, start:end]
        return self.proj2(nn.gelu(self.proj1(self.ln_post(x))))


class _CompiledAtdLM:
    def __init__(self, lm, turn_head_t: mx.array, embed_dtype, expected_audio_len: int = 4):
        self.lm = lm
        self.layers = lm.layers
        self.turn_head_t = turn_head_t
        self.embed_dtype = embed_dtype
        self._expected_audio_len = int(expected_audio_len)
        self._zero_pool: dict[tuple[tuple[int, ...], Any], mx.array] = {}
        self._compiled_enabled = True

        self.stages: list[tuple[list[int], int]] = []
        gdn_run: list[int] = []
        for idx, layer in enumerate(self.layers):
            if layer.is_linear:
                gdn_run.append(idx)
            else:
                self.stages.append((gdn_run, idx))
                gdn_run = []
        self.tail_gdn = gdn_run

        self._segments = self._build_segments()

    def _zeros(self, shape: tuple[int, ...], dtype) -> mx.array:
        key = (shape, dtype)
        arr = self._zero_pool.get(key)
        if arr is None:
            arr = mx.zeros(shape, dtype=dtype)
            mx.eval(arr)
            self._zero_pool[key] = arr
        return arr

    def _run_gdn(
        self, layer, x: mx.array, conv_state: mx.array, ssm_state: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        r, new_conv, new_ssm = layer.linear_attn.step_functional(
            layer.input_layernorm(x), conv_state, ssm_state
        )
        h = x + r
        return h + layer.mlp(layer.post_attention_layernorm(h)), new_conv, new_ssm

    def _build_segments(self):
        layers = self.layers
        norm = self.lm.norm
        head_t = self.turn_head_t

        if not self.stages:
            tail = self.tail_gdn

            @mx.compile
            def _all_gdn(prefix_emb, audio, end_emb, *states):
                x = mx.concatenate(
                    [prefix_emb, audio.astype(prefix_emb.dtype), end_emb], axis=1
                )
                out_states = []
                for i, idx in enumerate(tail):
                    x, nc, ns = self._run_gdn(
                        layers[idx], x, states[2 * i], states[2 * i + 1]
                    )
                    out_states.extend((nc, ns))
                h = norm(x)
                logits = (h[0, -1] @ head_t).astype(mx.float32)
                return (logits, *out_states)

            return [_all_gdn]

        segments = []

        gdn0, fa0 = self.stages[0]

        @mx.compile
        def _seg_first(prefix_emb, audio, end_emb, *states):
            x = mx.concatenate(
                [prefix_emb, audio.astype(prefix_emb.dtype), end_emb], axis=1
            )
            out_states = []
            for i, idx in enumerate(gdn0):
                x, nc, ns = self._run_gdn(
                    layers[idx], x, states[2 * i], states[2 * i + 1]
                )
                out_states.extend((nc, ns))
            fa = layers[fa0]
            q, k, v, gate = fa.self_attn.pre_sdpa(fa.input_layernorm(x))
            return (x, q, k, v, gate, *out_states)

        segments.append(_seg_first)

        for stage_idx in range(1, len(self.stages)):
            prev_fa_idx = self.stages[stage_idx - 1][1]
            gdn_ids, fa_idx = self.stages[stage_idx]

            def _make_mid(pfa_idx: int, g_ids: list[int], cur_fa_idx: int):
                @mx.compile
                def _seg_mid(prev_x, attn_out, prev_gate, *states):
                    B, L, _ = prev_x.shape
                    pfa = layers[pfa_idx]
                    r = pfa.self_attn.post_sdpa(attn_out, prev_gate, B, L)
                    h = prev_x + r
                    x = h + pfa.mlp(pfa.post_attention_layernorm(h))
                    out_states = []
                    for i, idx in enumerate(g_ids):
                        x, nc, ns = self._run_gdn(
                            layers[idx], x, states[2 * i], states[2 * i + 1]
                        )
                        out_states.extend((nc, ns))
                    fa = layers[cur_fa_idx]
                    q, k, v, gate = fa.self_attn.pre_sdpa(fa.input_layernorm(x))
                    return (x, q, k, v, gate, *out_states)

                return _seg_mid

            segments.append(_make_mid(prev_fa_idx, gdn_ids, fa_idx))

        last_fa_idx = self.stages[-1][1]
        tail_ids = self.tail_gdn

        @mx.compile
        def _seg_last(prev_x, attn_out, prev_gate, *states):
            B, L, _ = prev_x.shape
            pfa = layers[last_fa_idx]
            r = pfa.self_attn.post_sdpa(attn_out, prev_gate, B, L)
            h = prev_x + r
            x = h + pfa.mlp(pfa.post_attention_layernorm(h))
            out_states = []
            for i, idx in enumerate(tail_ids):
                x, nc, ns = self._run_gdn(
                    layers[idx], x, states[2 * i], states[2 * i + 1]
                )
                out_states.extend((nc, ns))
            h_final = norm(x)
            logits = (h_final[0, -1] @ head_t).astype(mx.float32)
            return (logits, *out_states)

        segments.append(_seg_last)
        return segments

    def _gather_gdn_states(self, gdn_ids: list[int], cache) -> list[mx.array]:
        states: list[mx.array] = []
        for idx in gdn_ids:
            c = cache[idx]
            la = self.layers[idx].linear_attn
            conv_s = (
                c[0]
                if c[0] is not None
                else self._zeros((1, la.conv_kernel_size - 1, la.conv_dim), self.embed_dtype)
            )
            ssm_s = (
                c[1]
                if c[1] is not None
                else self._zeros(
                    (1, la.num_v_heads, la.head_v_dim, la.head_k_dim), mx.float32
                )
            )
            states.extend((conv_s, ssm_s))
        return states

    def _scatter_gdn_states(
        self, gdn_ids: list[int], new_states: tuple[mx.array, ...], cache
    ) -> None:
        for i, idx in enumerate(gdn_ids):
            c = cache[idx]
            c[0] = new_states[2 * i]
            c[1] = new_states[2 * i + 1]

    def can_run(self, audio: mx.array, cache) -> bool:
        if (
            not self._compiled_enabled
            or cache is None
            or audio.shape[0] != 1
            or audio.shape[1] != self._expected_audio_len
        ):
            return False
        if len(cache) != len(self.layers):
            return False
        for idx, layer in enumerate(self.layers):
            c = cache[idx]
            if c is None:
                return False
            if layer.is_linear:
                if getattr(c, "lengths", None) is not None or getattr(
                    c, "left_padding", None
                ) is not None:
                    return False
            elif not isinstance(c, (FixedKVCache, KVCache)):
                return False
        return True

    def __call__(
        self,
        prefix_emb: mx.array,
        audio: mx.array,
        end_emb: mx.array,
        cache,
    ) -> mx.array:
        if not self.stages:
            states = self._gather_gdn_states(self.tail_gdn, cache)
            res = self._segments[0](prefix_emb, audio, end_emb, *states)
            self._scatter_gdn_states(self.tail_gdn, res[1:], cache)
            return res[0]

        gdn0, fa0 = self.stages[0]
        res = self._segments[0](
            prefix_emb, audio, end_emb, *self._gather_gdn_states(gdn0, cache)
        )
        x, q, k, v, gate = res[0], res[1], res[2], res[3], res[4]
        self._scatter_gdn_states(gdn0, res[5:], cache)

        for stage_idx, (_, fa_idx) in enumerate(self.stages):
            sa = self.layers[fa_idx].self_attn
            kc = cache[fa_idx]
            q = sa.rope(q, offset=kc.offset)
            k = sa.rope(k, offset=kc.offset)
            k, v = kc.update_and_fetch(k, v)
            attn_out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=sa.scale, mask="causal"
            )
            if stage_idx + 1 < len(self.stages):
                next_gdn, _ = self.stages[stage_idx + 1]
                res = self._segments[stage_idx + 1](
                    x, attn_out, gate, *self._gather_gdn_states(next_gdn, cache)
                )
                x, q, k, v, gate = res[0], res[1], res[2], res[3], res[4]
                self._scatter_gdn_states(next_gdn, res[5:], cache)
            else:
                res = self._segments[-1](
                    x, attn_out, gate, *self._gather_gdn_states(self.tail_gdn, cache)
                )
                self._scatter_gdn_states(self.tail_gdn, res[1:], cache)
                return res[0]

        raise RuntimeError("Unreachable compiled LM stage")


@dataclass
class _PrerollSnapshot:
    n_zero: int
    history: mx.array
    prefix: int
    ctx_chunk: int
    layer_states: tuple[tuple[mx.array, mx.array], ...]


def _get_or_build_preroll_snapshot(model, n_zero: int) -> _PrerollSnapshot | None:
    if n_zero <= 0:
        return None
    snapshots = getattr(model, "_preroll_snapshots", None)
    if snapshots is None:
        snapshots = {}
        model._preroll_snapshots = snapshots
    snap = snapshots.get(n_zero)
    if snap is not None:
        return snap

    td = model.config.turn_detection
    turn_ids = dict(zip(td.turn_token_names, td.turn_token_ids, strict=True))
    cal = td.mel_calibration
    zero_pcm = np.zeros(CHUNK_SAMPLES + OVERLAP, dtype=np.float32)
    zero_frames = fast_log_mel(
        zero_pcm, cal["floor"], cal["norm_offset"], cal["norm_scale"]
    )
    mx.eval(zero_frames)

    snap_kv_cap = max(64, n_zero * 8)
    cache = [
        ArraysCache(size=2)
        if layer.is_linear
        else FixedKVCache(capacity=snap_kv_cap, step=64)
        for layer in model.language_model.layers
    ]
    history = mx.zeros((td.chunk_frames, 128))
    prefix = turn_ids[SILENT]
    for _ in range(n_zero):
        history = mx.concatenate([history[zero_frames.shape[0] :], zero_frames])
        logits = model(history, prefix, False, cache)
        mx.eval(logits)
        prefix = td.turn_slot_token_id

    layer_states: list[tuple[mx.array, mx.array]] = []
    to_eval: list[mx.array] = [history]
    for c in cache:
        if isinstance(c, ArraysCache):
            s0 = mx.contiguous(c[0])
            s1 = mx.contiguous(c[1])
            layer_states.append((s0, s1))
            to_eval.extend((s0, s1))
        else:
            k, v = c.state
            k = mx.contiguous(k)
            v = mx.contiguous(v)
            layer_states.append((k, v))
            to_eval.extend((k, v))
    mx.eval(*to_eval)

    snap = _PrerollSnapshot(
        n_zero=n_zero,
        history=history,
        prefix=prefix,
        ctx_chunk=n_zero,
        layer_states=tuple(layer_states),
    )
    snapshots[n_zero] = snap
    return snap


def warm_preroll(model, preroll_chunks: int | None = None) -> _PrerollSnapshot | None:
    td = model.config.turn_detection
    n_preroll = td.preroll_chunks if preroll_chunks is None else preroll_chunks
    return _get_or_build_preroll_snapshot(model, n_preroll - 1)


class FastTurnSession:
    """Drop-in replacement for fish_atd.TurnSession with preroll snapshot and FixedKVCache."""

    input_sample_rate = SAMPLE_RATE

    def __init__(
        self,
        model,
        *,
        preroll_chunks: int | None = None,
        soft_reset_chunks: int | None = None,
        hard_reset_chunks: int | None = None,
        reset_quiet_chunks: int | None = None,
    ):
        self.model = model
        td = self.td = model.config.turn_detection
        self.turn_ids = dict(zip(td.turn_token_names, td.turn_token_ids, strict=True))
        self.preroll = td.preroll_chunks if preroll_chunks is None else preroll_chunks
        overrides = {
            "soft_reset_chunks": soft_reset_chunks,
            "hard_reset_chunks": hard_reset_chunks,
            "reset_quiet_chunks": reset_quiet_chunks,
        }
        self.cfg = replace(
            td.decode_defaults, **{k: v for k, v in overrides.items() if v is not None}
        )
        soft, hard = self.cfg.soft_reset_chunks, self.cfg.hard_reset_chunks
        if not 0 <= soft < hard <= td.max_chunks:
            raise ValueError("Invalid soft or hard context reset limit")
        if not 0 <= self.preroll < self.cfg.hard_reset_chunks:
            raise ValueError("Invalid preroll_chunks")
        self.cache = None
        self.reset()

    def reset(self):
        self.chunk = 0
        self.quiet = 0
        self.overlap = None
        self._reset_context(SILENT, keep_turn=False)

    def _reset_context(self, background: str, *, keep_turn: bool):
        if self.cache is None:
            self.cache = self.model.language_model.make_cache()
        else:
            reusable = True
            for c in self.cache:
                if isinstance(c, FixedKVCache):
                    c.reset()
                elif isinstance(c, ArraysCache):
                    c.cache = [None] * len(c.cache)
                    c.lengths = None
                    c.left_padding = None
                else:
                    reusable = False
                    break
            if not reusable:
                self.cache = self.model.language_model.make_cache()
        self.history = mx.zeros((self.td.chunk_frames, 128))
        self.ctx_chunk = 0
        self.background = background
        self.prefix = self.turn_ids[background]
        if not keep_turn:
            self.aggregator = Aggregator(self.cfg)
            self.turn = TurnState(self.cfg)

    def _restore_preroll_snapshot(self, snap: _PrerollSnapshot) -> None:
        for c, (s0, s1) in zip(self.cache, snap.layer_states, strict=True):
            if isinstance(c, ArraysCache):
                c[0] = s0
                c[1] = s1
                c.lengths = None
                c.left_padding = None
            elif isinstance(c, FixedKVCache):
                c.load_prefix(s0, s1)
            else:
                c.keys = mx.array(s0)
                c.values = mx.array(s1)
                c.offset = s0.shape[2]
        self.history = snap.history
        self.prefix = snap.prefix
        self.ctx_chunk = snap.ctx_chunk

    @property
    def samples_needed(self) -> int:
        return CHUNK_SAMPLES + (OVERLAP if self.chunk == 0 else 0)

    def _forward_mel(self, frames: mx.array, playing: bool) -> mx.array:
        self.history = mx.concatenate([self.history[frames.shape[0] :], frames])
        logits = self.model(self.history, self.prefix, playing, self.cache)
        self.prefix = self.td.turn_slot_token_id
        self.ctx_chunk += 1
        return logits

    def _forward(self, pcm: np.ndarray, playing: bool) -> mx.array:
        cal = self.td.mel_calibration
        frames = fast_log_mel(pcm, cal["floor"], cal["norm_offset"], cal["norm_scale"])
        return self._forward_mel(frames, playing)

    def step(
        self, pcm, playing: bool = False, *, mel_frames: mx.array | None = None
    ) -> ChunkResult:
        """Supply 5,360 samples initially, then 5,120 new samples per step."""
        if not isinstance(playing, bool):
            raise TypeError("playing must be a bool")
        if pcm is None:
            if mel_frames is None or self.chunk == 0:
                raise ValueError(
                    "pcm is required on chunk 0 or when mel_frames is None"
                )
            pcm_arr = None
        else:
            pcm_arr = waveform(pcm)
            if len(pcm_arr) != self.samples_needed:
                raise ValueError(
                    f"Expected {self.samples_needed} samples, got {len(pcm_arr)}"
                )

        if self.chunk == 0:
            if self.preroll:
                if self.preroll > 1:
                    snap = _get_or_build_preroll_snapshot(self.model, self.preroll - 1)
                    self._restore_preroll_snapshot(snap)
                tail_preroll = np.zeros(CHUNK_SAMPLES + OVERLAP, dtype=np.float32)
                tail_preroll[CHUNK_SAMPLES:] = pcm_arr[:OVERLAP]
                mx.eval(self._forward(tail_preroll, False))
        elif pcm_arr is not None:
            pcm_arr = np.concatenate([self.overlap, pcm_arr])

        if pcm_arr is not None:
            self.overlap = pcm_arr[-OVERLAP:].copy()

        context = self.ctx_chunk
        scores = (
            self._forward_mel(mel_frames, playing)
            if mel_frames is not None
            else self._forward(pcm_arr, playing)
        )
        probabilities = mx.softmax(scores)
        mx.eval(scores, probabilities)
        logits = dict(zip(self.turn_ids, scores.tolist()))
        if not np.isfinite(list(logits.values())).all():
            raise FloatingPointError("Non-finite ATD logits")
        probs = {k: round(p, 5) for k, p in zip(self.turn_ids, probabilities.tolist())}
        raw = max(logits, key=logits.get)
        aggregated = self.aggregator.step(raw, probs)
        decoded = self.turn.step(aggregated)
        self.quiet = 0 if decoded in VOICE or decoded == END else self.quiet + 1
        if raw in BACKGROUND:
            self.background = raw
        reason = None
        if self.ctx_chunk >= self.cfg.hard_reset_chunks:
            reason = "hard"
        elif (
            self.ctx_chunk > self.cfg.soft_reset_chunks
            and not self.turn.active
            and self.quiet >= self.cfg.reset_quiet_chunks
        ):
            reason = "quiet"
        if reason:
            self._reset_context(self.background, keep_turn=self.turn.active)
        self.chunk += 1
        return ChunkResult(
            self.chunk - 1,
            context,
            round(self.chunk * 0.32, 2),
            raw,
            aggregated,
            decoded,
            logits,
            probs,
            reason,
        )


class FastFishAtdModel(FishAtdModel):
    """Runtime-patched subclass of FishAtdModel routing __call__ through compiled paths."""

    def __call__(self, mel, prefix, playing, cache):
        td = self.config.turn_detection
        start, end = td.chunk_encoder_frames
        if isinstance(self.audio_encoder, FastAudioEncoder):
            audio = self.audio_encoder.encode_chunk(mel, frame_slice=(start, end))
        else:
            audio = self.audio_encoder(mel)[:, start:end]

        lm = self.language_model.model
        embed = lm.embed_tokens
        if isinstance(embed, PrunedEmbedding) and embed._turn_head_t is not None:
            prefix_emb = embed._prefix_start.get(int(prefix))
            end_emb = embed._end_state[bool(playing)]
            if prefix_emb is not None:
                compiled_lm = getattr(self, "_compiled_lm", None)
                if compiled_lm is not None and compiled_lm.can_run(audio, cache):
                    return compiled_lm(prefix_emb, audio, end_emb, cache)
                inputs = mx.concatenate(
                    [prefix_emb, audio.astype(prefix_emb.dtype), end_emb], axis=1
                )
                hidden = lm(None, input_embeddings=inputs, cache=cache)
                return (hidden[0, -1] @ embed._turn_head_t).astype(mx.float32)

        state = td.state_token_ids["playing" if playing else "idle"]
        ids = mx.array(
            [[prefix, td.audio_start_token_id, td.audio_end_token_id, state]]
        )
        text = embed(ids)
        inputs = mx.concatenate(
            [text[:, :2], audio.astype(text.dtype), text[:, 2:]], axis=1
        )
        hidden = lm(None, input_embeddings=inputs, cache=cache)
        rows = embed(mx.array(td.turn_token_ids))
        return (hidden[0, -1] @ rows.T).astype(mx.float32)

    def create_streaming_session(self, **kwargs):
        return FastTurnSession(self, **kwargs)

    def warm_preroll(self, preroll_chunks: int | None = None):
        return warm_preroll(self, preroll_chunks=preroll_chunks)


def _linear_quant_predicate(path: str, module: nn.Module) -> bool:
    del path
    return (
        isinstance(module, nn.Linear)
        and module.weight.shape[-1] % QUANT_GROUP_SIZE == 0
    )


def _quantize_atd_linears(atd) -> bool:
    has_unquantized = any(
        _linear_quant_predicate(path, mod) for path, mod in atd.named_modules()
    )
    if not has_unquantized:
        return False
    nn.quantize(
        atd,
        group_size=QUANT_GROUP_SIZE,
        bits=QUANT_BITS,
        mode=QUANT_MODE,
        class_predicate=_linear_quant_predicate,
    )
    return True


def _prune_atd_embeddings(atd) -> bool:
    lm = atd.language_model.model
    if isinstance(lm.embed_tokens, PrunedEmbedding):
        return False
    td = atd.config.turn_detection
    pruned = PrunedEmbedding.from_embedding(lm.embed_tokens, td)
    lm.embed_tokens = pruned
    return True


def _materialize_atd(atd) -> None:
    mx.eval(atd.language_model.model.embed_tokens.parameters())
    mx.clear_cache()
    for layer in atd.audio_encoder.layers:
        mx.eval(layer.parameters())
        mx.clear_cache()
    for layer in atd.language_model.model.layers:
        mx.eval(layer.parameters())
        mx.clear_cache()
    mx.eval(atd.parameters())
    mx.clear_cache()


def _make_fast_cache(text_model):
    return [
        ArraysCache(size=2)
        if layer.is_linear
        else FixedKVCache(capacity=DEFAULT_KV_CAPACITY, step=DEFAULT_KV_STEP)
        for layer in text_model.layers
    ]


def optimize_atd(atd):
    """Apply all verified ATD optimizations idempotently."""
    quantized = _quantize_atd_linears(atd)
    pruned = _prune_atd_embeddings(atd)
    if quantized or pruned:
        _materialize_atd(atd)

    td = atd.config.turn_detection
    lm = atd.language_model.model
    if isinstance(lm.embed_tokens, PrunedEmbedding) and (
        lm.embed_tokens._turn_head_t is None or quantized or pruned
    ):
        lm.embed_tokens.build_static_cache(td)

    mutated_structure = False

    for layer in atd.audio_encoder.layers:
        if isinstance(layer.self_attn, AudioAttention):
            layer.self_attn = FusedAudioAttention(layer.self_attn)
            mutated_structure = True

    for layer in lm.layers:
        if layer.is_linear:
            if not isinstance(layer.linear_attn, FastGatedDeltaNet):
                layer.linear_attn = FastGatedDeltaNet(layer.linear_attn)
                mutated_structure = True
        else:
            if isinstance(layer.self_attn, Qwen3NextAttention):
                layer.self_attn = FusedQwen3NextAttention(layer.self_attn)
                mutated_structure = True
        if isinstance(layer.mlp, Qwen3NextMLP):
            layer.mlp = FusedQwen3NextMLP(layer.mlp)
            mutated_structure = True

    if mutated_structure:
        mx.eval(atd.parameters())
        mx.clear_cache()

    if not isinstance(atd.audio_encoder, FastAudioEncoder):
        atd.audio_encoder = FastAudioEncoder(
            atd.audio_encoder, default_slice=tuple(td.chunk_encoder_frames)
        )

    atd.language_model.make_cache = types.MethodType(
        _make_fast_cache, atd.language_model
    )

    if isinstance(lm.embed_tokens, PrunedEmbedding) and lm.embed_tokens._turn_head_t is not None:
        if getattr(atd, "_compiled_lm", None) is None or mutated_structure:
            start, end = td.chunk_encoder_frames
            atd._compiled_lm = _CompiledAtdLM(
                lm,
                lm.embed_tokens._turn_head_t,
                lm.embed_tokens.weight.dtype,
                expected_audio_len=end - start,
            )

    if mutated_structure or not hasattr(atd, "_preroll_snapshots"):
        atd._preroll_snapshots = {}

    if isinstance(atd, FastFishAtdModel):
        pass
    elif isinstance(atd, FishAtdModel):
        atd.__class__ = FastFishAtdModel
    else:
        atd.create_streaming_session = types.MethodType(
            lambda self, **kwargs: FastTurnSession(self, **kwargs), atd
        )
        atd.warm_preroll = types.MethodType(warm_preroll, atd)

    atd.eval()
    return atd


def _resolve_revision(src: Path, revision: str) -> str:
    if revision:
        return revision
    ready = read_json(src.parent / "ready.json")
    return str(ready.get("revisions", {}).get("atd", ""))


def _snapshot_key(revision: str) -> str:
    identity = (
        revision,
        pkg_version("mlx"),
        pkg_version("mlx-audio"),
        SNAPSHOT_SCHEMA,
    )
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def _snapshot_usable(path: Path, key: str) -> bool:
    try:
        receipt = read_json(path / "complete.json")
        if not receipt or receipt.get("key") != key or not receipt.get("files"):
            return False
        return all(
            Path(name).name == name and stamp(path / name) == meta
            for name, meta in receipt["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _load_atd_snapshot(target: Path) -> FishAtdModel:
    config = read_json(target / "config.json")
    model_config = FishAtdModelConfig.from_dict(config)
    atd = FishAtdModel(model_config)
    _quantize_atd_linears(atd)
    hidden_size = atd.language_model.args.hidden_size
    atd.language_model.model.embed_tokens = PrunedEmbedding.empty(
        atd.config.turn_detection, hidden_size=hidden_size, dtype=mx.bfloat16
    )
    weights = load_weights(target)
    atd.load_weights(list(weights.items()), strict=True)
    del weights
    mx.eval(atd.parameters())
    atd.eval()
    mx.clear_cache()
    if atd.model_type != "fish_atd":
        raise ValueError(f"Expected fish_atd snapshot, got {atd.model_type!r}")
    return atd


def _save_atd_snapshot(atd, src: Path, target: Path, key: str) -> bool:
    cache_dir = target.parent
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if _snapshot_usable(target, key):
        return False
    if shutil.disk_usage(cache_dir).free < MIN_FREE_DISK_BYTES:
        return False
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=".building-atd-") as tmp:
        staging = Path(tmp) / "packed"
        staging.mkdir()
        for f in src.iterdir():
            if (
                f.is_file()
                and (
                    f.name in ("LICENSE", "NOTICE", "README.md")
                    or f.suffix in (".jinja", ".model", ".txt", ".json")
                )
                and f.name not in ("model.safetensors.index.json", "config.json")
            ):
                shutil.copyfile(f, staging / f.name)
        config = read_json(src / "config.json")
        config["quantization"] = {
            "bits": QUANT_BITS,
            "group_size": QUANT_GROUP_SIZE,
            "mode": QUANT_MODE,
        }
        embed = atd.language_model.model.embed_tokens
        if isinstance(embed, PrunedEmbedding):
            config["pruned_embed_token_ids"] = list(embed._token_ids)
        save_model(staging, atd)
        save_config(config, staging / "config.json")
        receipt = {
            "key": key,
            "schema": SNAPSHOT_SCHEMA,
            "files": {f.name: stamp(f) for f in staging.iterdir()},
        }
        write_json(staging / "complete.json", receipt)
        if target.exists():
            stale = Path(tmp) / "stale"
            target.rename(stale)
        staging.rename(target)
    return True


def load_and_optimize_atd(
    src: Path | str,
    cache_dir: Path | str | None = None,
    use_ssd: bool = True,
    revision: str = "",
):
    """Load ATD from atomic Q4+pruned SSD snapshot if valid, else quantize, prune, cache, and optimize."""
    src_path = Path(src)
    if read_json(src_path.parent / "revisions.json").get("atd", {}).get("local_conversion") == SNAPSHOT_SCHEMA:
        return optimize_atd(_load_atd_snapshot(src_path))
    cache_path = Path(cache_dir) if cache_dir is not None else None
    rev = _resolve_revision(src_path, revision)
    key = _snapshot_key(rev)
    target = (cache_path / SNAPSHOT_DIRNAME) if cache_path is not None else None

    atd = None
    if use_ssd and target is not None and _snapshot_usable(target, key):
        try:
            atd = _load_atd_snapshot(target)
        except Exception:
            atd = None
            gc.collect()
            mx.clear_cache()

    if atd is None:
        from mlx_audio import vad

        atd = vad.load(str(src_path), strict=True, lazy=True)
        if getattr(atd, "model_type", None) != "fish_atd":
            raise ValueError(f"Expected fish_atd checkpoint, got {atd.model_type!r}")
        _quantize_atd_linears(atd)
        _prune_atd_embeddings(atd)
        _materialize_atd(atd)
        atd.eval()
        if use_ssd and target is not None:
            try:
                _save_atd_snapshot(atd, src_path, target, key)
            except Exception:
                pass

    return optimize_atd(atd)
