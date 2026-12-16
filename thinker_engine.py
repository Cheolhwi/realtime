"""Optimized Thinker (`fish_omni`) inference engine for Apple Silicon MLX."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time
from types import MethodType
from typing import Any, Callable, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.dsp import hanning, mel_filters, stft
from mlx_audio.lm.generate import StreamingDetokenizer, _supports_input_embeddings
from mlx_audio.lm.models.activations import swiglu
from mlx_audio.lm.models.base import (
    create_attention_mask,
    create_causal_mask,
    scaled_dot_product_attention,
)
from mlx_audio.lm.models.cache import ArraysCache, KVCache, _BaseCache, make_prompt_cache
from mlx_audio.lm.models.qwen3_5 import DecoderLayer, GatedDeltaNet
from mlx_audio.lm.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from mlx_audio.lm.sample_utils import make_sampler
from mlx_audio.stt.models.fish_omni.encoder import (
    BLOCK_FRAMES,
    HOP,
    N_FFT,
    OVERLAP,
    SAMPLE_RATE,
    AudioAttention,
    AudioEncoder,
    AudioLayer,
    waveform,
)
from mlx_lm.models.gated_delta import gated_delta_update as _fast_gated_delta_update
from mlx.nn.layers.distributed import sum_gradients

BLOCK_SAMPLES = BLOCK_FRAMES * HOP
generation_stream = mx.new_thread_local_stream(mx.default_device())

_MEL_WINDOW: Optional[mx.array] = None
_MEL_FILTERS_T: Optional[mx.array] = None
_ROUTER_CACHE: dict[tuple[int, bool], Callable[[mx.array], tuple[mx.array, mx.array]]] = {}
_GDN_NORM_CACHE: dict[int, Callable[[mx.array, mx.array], tuple[mx.array, mx.array]]] = {}


@partial(mx.compile, shapeless=True)
def _mel_log_scale(
    spectrum: mx.array,
    filters_t: mx.array,
    floor: float,
    norm_offset: float,
    norm_scale: float,
) -> mx.array:
    mel = (mx.abs(spectrum) ** 2) @ filters_t
    return (mx.maximum(mx.log10(mx.maximum(mel, 1e-10)), floor) + norm_offset) / norm_scale


def fast_log_mel(
    pcm,
    floor: float = -6.558402478694916,
    norm_offset: float = 4.0,
    norm_scale: float = 4.0,
) -> mx.array:
    global _MEL_WINDOW, _MEL_FILTERS_T
    if _MEL_WINDOW is None:
        _MEL_WINDOW = hanning(N_FFT, periodic=True)
        _MEL_FILTERS_T = mx.contiguous(
            mel_filters(SAMPLE_RATE, N_FFT, 128, norm="slaney", mel_scale="slaney").T
        )
        mx.eval(_MEL_WINDOW, _MEL_FILTERS_T)
    spectrum = stft(
        mx.array(pcm, dtype=mx.float32),
        n_fft=N_FFT,
        hop_length=HOP,
        window=_MEL_WINDOW,
        center=False,
    )
    return _mel_log_scale(spectrum, _MEL_FILTERS_T, floor, norm_offset, norm_scale)


def _can_fuse_linears(layers: list[nn.Module]) -> bool:
    if len(layers) < 2:
        return False
    first = layers[0]
    if isinstance(first, nn.QuantizedLinear):
        has_qbias = first.get("biases") is not None
        return all(
            isinstance(layer, nn.QuantizedLinear)
            and layer.group_size == first.group_size
            and layer.bits == first.bits
            and layer.mode == first.mode
            and (layer.get("biases") is not None) == has_qbias
            for layer in layers[1:]
        )
    if type(first) is nn.Linear:
        return all(type(layer) is nn.Linear for layer in layers[1:])
    return False


def _fuse_linears(layers: list[nn.Module]) -> nn.Module:
    first = layers[0]
    if isinstance(first, nn.QuantizedLinear):
        fused = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
        nn.Module.__init__(fused)
        fused.group_size = first.group_size
        fused.bits = first.bits
        fused.mode = first.mode
        fused.weight = mx.concatenate([layer.weight for layer in layers], axis=0)
        fused.scales = mx.concatenate([layer.scales for layer in layers], axis=0)
        if first.get("biases") is not None:
            fused.biases = mx.concatenate([layer.biases for layer in layers], axis=0)
        else:
            fused.biases = None
        if any("bias" in layer for layer in layers):
            dtype = next(layer["bias"].dtype for layer in layers if "bias" in layer)
            fused.bias = mx.concatenate(
                [
                    layer["bias"]
                    if "bias" in layer
                    else mx.zeros((layer.weight.shape[0],), dtype=dtype)
                    for layer in layers
                ],
                axis=0,
            )
        fused.freeze()
        return fused

    fused = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(fused)
    fused.weight = mx.concatenate([layer.weight for layer in layers], axis=0)
    if any("bias" in layer for layer in layers):
        dtype = next(layer["bias"].dtype for layer in layers if "bias" in layer)
        fused.bias = mx.concatenate(
            [
                layer["bias"]
                if "bias" in layer
                else mx.zeros((layer.weight.shape[0],), dtype=dtype)
                for layer in layers
            ],
            axis=0,
        )
    return fused


class FastRotatingKVCache(_BaseCache):
    """Preallocated sliding-window KV cache that avoids per-chunk concatenations."""

    def __init__(self, max_size: int, keep: int = 0):
        if keep != 0:
            raise ValueError("FastRotatingKVCache requires keep=0")
        self.keep = keep
        self.max_size = max_size
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset = 0
        self._pos = 0
        self._cap = max(2 * max_size, max_size + 64)

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> Tuple[mx.array, mx.array]:
        B, H, S, Dk = keys.shape
        Dv = values.shape[3]
        keep_hist = min(self._pos, self.max_size - 1)

        if self.keys is None:
            self._cap = max(self._cap, S + self.max_size)
            self.keys = mx.zeros((B, H, self._cap, Dk), dtype=keys.dtype)
            self.values = mx.zeros((B, H, self._cap, Dv), dtype=values.dtype)
        elif self._pos + S > self._cap:
            new_cap = max(self._cap, keep_hist + S + self.max_size)
            pad_len = new_cap - keep_hist
            if keep_hist > 0:
                src = self._pos - keep_hist
                self.keys = mx.concatenate(
                    [
                        self.keys[..., src : self._pos, :],
                        mx.zeros((B, H, pad_len, Dk), dtype=keys.dtype),
                    ],
                    axis=2,
                )
                self.values = mx.concatenate(
                    [
                        self.values[..., src : self._pos, :],
                        mx.zeros((B, H, pad_len, Dv), dtype=values.dtype),
                    ],
                    axis=2,
                )
            else:
                self.keys = mx.zeros((B, H, new_cap, Dk), dtype=keys.dtype)
                self.values = mx.zeros((B, H, new_cap, Dv), dtype=values.dtype)
            self._cap = new_cap
            self._pos = keep_hist

        start = self._pos
        end = start + S
        self.keys[..., start:end, :] = keys
        self.values[..., start:end, :] = values
        self._pos = end
        self.offset += S
        win_start = max(0, end - (self.max_size - 1 + S))
        return self.keys[..., win_start:end, :], self.values[..., win_start:end, :]

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        window_size = window_size or self.max_size
        if N > 1:
            offset = min(self.max_size - 1, self.offset)
            if offset + N > window_size or return_array:
                return create_causal_mask(N, offset, window_size=window_size)
            return "causal"
        if self.offset >= window_size and self.max_size > window_size:
            mask_size = min(self.offset + 1, self.max_size)
            return mx.arange(mask_size) >= (mask_size - window_size)
        return None

    def size(self) -> int:
        return min(self.offset, self.max_size)

    def empty(self) -> bool:
        return self.keys is None

    def is_trimmable(self) -> bool:
        return self.offset < self.max_size

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        self._pos -= n
        return n

    @property
    def state(self):
        if self.keys is None:
            return []
        win_start = max(0, self._pos - self.max_size)
        return (
            self.keys[..., win_start : self._pos, :],
            self.values[..., win_start : self._pos, :],
        )

    @state.setter
    def state(self, v):
        k, val = v
        self.keys = k
        self.values = val
        self._cap = k.shape[2]
        self._pos = k.shape[2]
        self.offset = k.shape[2]

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class _FastAudioAttention(AudioAttention):
    def __call__(self, x, mask, cache):
        B, S, _ = x.shape
        q, k, v = mx.split(self.qkv_proj(x), 3, axis=-1)
        q = q.reshape(B, S, self.heads, -1).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, self.heads, -1).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, self.heads, -1).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.out_proj(y.transpose(0, 2, 1, 3).reshape(x.shape))


class _FastAudioLayer(AudioLayer):
    def __call__(self, x, mask, cache):
        attn = self.self_attn
        B, S, _ = x.shape
        qkv = self._compiled_qkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, S, attn.heads, -1).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, attn.heads, -1).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, attn.heads, -1).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
        y_flat = y.transpose(0, 2, 1, 3).reshape(x.shape)
        return self._compiled_post_ffn(x, y_flat)


class _FastAudioEncoder(AudioEncoder):
    def make_cache(self):
        return [FastRotatingKVCache(max_size=self.window) for _ in self.layers]

    def __call__(self, mel, cache=None):
        frames, bins = mel.shape
        blocks, tail = divmod(frames, BLOCK_FRAMES)
        tokens = blocks * 13 + (tail + 7) // 8
        if tail:
            mel = mx.pad(mel, [(0, BLOCK_FRAMES - tail), (0, 0)])
        x = mel.reshape(-1, BLOCK_FRAMES, bins, 1).transpose(0, 2, 1, 3)
        x = self._compiled_conv(x)
        x = x.transpose(0, 2, 3, 1).reshape(1, -1, x.shape[3] * x.shape[1])
        x = self.conv_out(x[:, :tokens])
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(x, cache[0], window_size=self.window)
        for layer, state in zip(self.layers, cache):
            x = layer(x, mask, state)
        return self._compiled_post(x)


def _get_gdn_qk_norm(head_k_dim: int):
    fn = _GDN_NORM_CACHE.get(head_k_dim)
    if fn is None:
        inv_scale = head_k_dim**-0.5
        inv_scale_sq = inv_scale * inv_scale
        rms_eps = 1e-6 * inv_scale_sq

        @partial(mx.compile, shapeless=True)
        def _norm_qk(q: mx.array, k: mx.array) -> tuple[mx.array, mx.array]:
            return (
                inv_scale_sq * mx.fast.rms_norm(q, None, rms_eps),
                inv_scale * mx.fast.rms_norm(k, None, rms_eps),
            )

        _GDN_NORM_CACHE[head_k_dim] = _norm_qk
        fn = _norm_qk
    return fn


class GDNCache(ArraysCache):
    def __init__(self, size: int = 2, left_padding: Optional[List[int]] = None):
        super().__init__(size=size, left_padding=left_padding)
        self.recording = False
        self.conv_input: Optional[mx.array] = None
        self.gdn_inputs: Optional[tuple] = None

    def clear_tape(self) -> None:
        self.recording = False
        self.conv_input = None
        self.gdn_inputs = None

    def __deepcopy__(self, memo):
        dup = GDNCache(size=len(self.cache))
        memo[id(self)] = dup
        dup.cache = deepcopy(self.cache, memo)
        dup.left_padding = deepcopy(self.left_padding, memo)
        dup.lengths = deepcopy(self.lengths, memo)
        return dup


def finish_verification(layers, cache, keep: int, rejected: int, *, sync: bool = True) -> None:
    to_eval = []
    for lyr, c in zip(layers, cache):
        if getattr(lyr, "is_linear", False):
            conv_in = getattr(c, "conv_input", None)
            gdn_in = getattr(c, "gdn_inputs", None)
            if rejected > 0:
                if conv_in is None or gdn_in is None:
                    raise RuntimeError("Missing GDN verification tape for rollback")
                gdn = lyr.linear_attn
                n_keep = gdn.conv_kernel_size - 1
                new_cs = mx.contiguous(conv_in[:, keep : keep + n_keep, :])
                q, k, v, a, b, state_0 = gdn_in
                _, new_rs = _fast_gated_delta_update(
                    q[:, :keep],
                    k[:, :keep],
                    v[:, :keep],
                    a[:, :keep],
                    b[:, :keep],
                    gdn.A_log,
                    gdn.dt_bias,
                    state_0,
                    None,
                    use_kernel=not gdn.training,
                )
                c[0] = new_cs
                c[1] = new_rs
                c.advance(-rejected)
                to_eval.extend((new_cs, new_rs))
            if hasattr(c, "clear_tape"):
                c.clear_tape()
            else:
                c.recording = False
                c.conv_input = None
                c.gdn_inputs = None
        elif rejected > 0:
            c.trim(rejected)
    if to_eval:
        if sync:
            mx.eval(to_eval)
        else:
            mx.async_eval(to_eval)


class _FastGatedDeltaNet(GatedDeltaNet):
    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape

        if self.sharding_group is not None:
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
        recording = cache is not None and getattr(cache, "recording", False)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            if recording:
                cache.conv_input = conv_input
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)

        state = cache[1] if cache is not None else None
        q, k = self._norm_qk(q, k)
        if recording:
            cache.gdn_inputs = (q, k, v, a, b, state)

        out, state = _fast_gated_delta_update(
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


@partial(mx.compile, shapeless=True)
def _apply_output_gate(output: mx.array, gate: mx.array) -> mx.array:
    return output * mx.sigmoid(gate)


class _FastQwen3NextAttention(Qwen3NextAttention):
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape

        q_proj_output, keys, values = mx.split(
            self.qkv_proj(x), self._qkv_splits, axis=-1
        )
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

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
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(_apply_output_gate(output, gate))


class _FastQwen3NextMLP(Qwen3NextMLP):
    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.gate_up_proj(x), 2, axis=-1)
        return self.down_proj(swiglu(gate, up))


def _get_moe_router(top_k: int, norm_topk_prob: bool):
    key = (top_k, norm_topk_prob)
    fn = _ROUTER_CACHE.get(key)
    if fn is None:
        @mx.compile
        def _route(gates: mx.array) -> tuple[mx.array, mx.array]:
            probs = mx.softmax(gates, axis=-1, precise=True)
            inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            if norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            return inds, scores

        _ROUTER_CACHE[key] = _route
        fn = _route
    return fn


@partial(mx.compile, shapeless=True)
def _moe_combine(
    y: mx.array,
    scores: mx.array,
    shared_y: mx.array,
    shared_gate: mx.array,
) -> mx.array:
    return (y * scores[..., None]).sum(axis=-2) + mx.sigmoid(shared_gate) * shared_y


class _FastQwen3NextSparseMoeBlock(Qwen3NextSparseMoeBlock):
    def __call__(self, x: mx.array) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)

        inds, scores = self._route(self.gate(x))
        y = self.switch_mlp(x, inds)
        shared_y = self.shared_expert(x)
        shared_gate = self.shared_expert_gate(x)
        y = _moe_combine(y, scores, shared_y, shared_gate)

        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)

        return y


def _is_greedy_sampler(sampler: Optional[Callable[[mx.array], mx.array]]) -> bool:
    if sampler is None or getattr(sampler, "_is_greedy", False):
        return True
    code = getattr(sampler, "__code__", None)
    if (
        code is None
        or code.co_name != "<lambda>"
        or code.co_argcount != 1
        or getattr(sampler, "__closure__", None)
    ):
        return False
    return (
        "argmax" in code.co_names
        and set(code.co_names) <= {"mx", "argmax"}
        and all(
            c in (None, -1) or c == ("axis",)
            for c in code.co_consts
        )
    )


def fast_generate_step(
    prompt: mx.array,
    model: nn.Module,
    *,
    max_tokens: int = 256,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None,
    max_kv_size: Optional[int] = None,
    prompt_cache: Optional[Any] = None,
    prefill_step_size: int = 2048,
    prompt_progress_callback: Optional[Callable[[int, int], None]] = None,
    input_embeddings: Optional[mx.array] = None,
    clear_cache_interval: int = 0,
) -> Generator[Tuple[int, Optional[mx.array]], None, None]:
    if not isinstance(prompt, mx.array):
        prompt = mx.array(prompt)
    if input_embeddings is not None:
        if not _supports_input_embeddings(model):
            raise ValueError("Model does not support input embeddings.")
        if len(prompt) and len(prompt) != len(input_embeddings):
            raise ValueError("prompt and input_embeddings must have the same length.")
    elif not len(prompt):
        raise ValueError("Either input_embeddings or prompt must be provided.")

    if prompt_cache is None:
        prompt_cache = make_prompt_cache(model, max_kv_size=max_kv_size)
    prompt_progress_callback = prompt_progress_callback or (lambda *_: None)
    greedy = _is_greedy_sampler(sampler)
    if sampler is None:
        sampler = lambda logits: mx.argmax(logits, axis=-1)

    tie_embeddings = bool(getattr(getattr(model, "args", None), "tie_word_embeddings", False))
    backbone = getattr(model, "model", None)
    has_split_head = (
        backbone is not None
        and callable(backbone)
        and (
            hasattr(model, "lm_head")
            or (tie_embeddings and hasattr(backbone, "embed_tokens"))
        )
    )
    backbone_takes_emb = has_split_head and _supports_input_embeddings(backbone)

    def _run_backbone(input_tokens, embeddings=None):
        if embeddings is not None and backbone_takes_emb:
            return backbone(input_tokens, cache=prompt_cache, input_embeddings=embeddings)
        return backbone(input_tokens, cache=prompt_cache)

    def _last_logits(input_tokens, embeddings=None):
        if has_split_head and (embeddings is None or backbone_takes_emb):
            hidden = _run_backbone(input_tokens, embeddings)
            last_h = hidden[:, -1:, :]
            logits = (
                backbone.embed_tokens.as_linear(last_h)
                if tie_embeddings
                else model.lm_head(last_h)
            )
            return logits[:, 0, :]
        if embeddings is None:
            return model(input_tokens, cache=prompt_cache)[:, -1, :]
        return model(input_tokens, cache=prompt_cache, input_embeddings=embeddings)[:, -1, :]

    tokens = None

    compiled_t1 = (
        getattr(model, "_compiled_decode_step", None)
        if (greedy and not logits_processors)
        else None
    )

    def _step(input_tokens, embeddings=None):
        nonlocal tokens
        with mx.stream(generation_stream):
            if (
                compiled_t1 is not None
                and embeddings is None
                and input_tokens.ndim == 1
                and input_tokens.shape[0] == 1
            ):
                fast_tok = compiled_t1(input_tokens, prompt_cache)
                if fast_tok is not None:
                    return fast_tok, None
            logits = _last_logits(
                input_tokens[None],
                embeddings[None] if embeddings is not None else None,
            )
            if logits_processors and len(input_tokens):
                tokens = (
                    mx.concatenate([tokens, input_tokens])
                    if tokens is not None
                    else input_tokens
                )
                for processor in logits_processors:
                    logits = processor(tokens, logits)
            if greedy:
                return mx.argmax(logits, axis=-1), None
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return sampler(logprobs), logprobs.squeeze(0)

    if max_tokens <= 0:
        return

    with mx.stream(generation_stream):
        total = len(input_embeddings) if input_embeddings is not None else len(prompt)
        processed = 0
        prompt_progress_callback(processed, total)
        while total - processed > prefill_step_size:
            count = min(prefill_step_size, total - processed - 1)
            chunk_tokens = prompt[:count][None]
            chunk_emb = (
                input_embeddings[:count][None] if input_embeddings is not None else None
            )
            if has_split_head and (chunk_emb is None or backbone_takes_emb):
                _run_backbone(chunk_tokens, chunk_emb)
            elif chunk_emb is None:
                model(chunk_tokens, cache=prompt_cache)
            else:
                model(chunk_tokens, cache=prompt_cache, input_embeddings=chunk_emb)
            mx.eval([cache.state for cache in prompt_cache])
            if logits_processors and len(prompt):
                tokens = (
                    mx.concatenate([tokens, prompt[:count]])
                    if tokens is not None
                    else prompt[:count]
                )
            processed += count
            prompt_progress_callback(processed, total)
            prompt = prompt[count:]
            if input_embeddings is not None:
                input_embeddings = input_embeddings[count:]
            mx.clear_cache()

        token, logprobs = _step(prompt, input_embeddings)

    if logprobs is not None:
        mx.async_eval(token, logprobs)
    else:
        mx.async_eval(token)

    count = 0
    while count < max_tokens:
        if count + 1 < max_tokens:
            next_token, next_logprobs = _step(token)
            if next_logprobs is not None:
                mx.async_eval(next_token, next_logprobs)
            else:
                mx.async_eval(next_token)
        else:
            next_token, next_logprobs = None, None
        if count == 0:
            mx.eval(token)
            prompt_progress_callback(total, total)
        yield token.item(), logprobs
        count += 1
        if clear_cache_interval > 0 and count % clear_cache_interval == 0:
            mx.clear_cache()
        token, logprobs = next_token, next_logprobs


class ThinkerMTP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        self.layers = [
            DecoderLayer(args=args, layer_idx=args.full_attention_interval - 1)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.draft_head: Optional[nn.Module] = None
        self.draft_token_ids: Optional[mx.array] = None
        self._compiled_by_t: dict[int, tuple[Callable, Callable]] = {}
        self._compiled_draft_argmax: Optional[Callable] = None
        self._cache_key: str = "mtp-custom"

    def __call__(
        self,
        input_embeddings: mx.array,
        hidden_states: mx.array,
        cache: Optional[Any] = None,
        *,
        last_only: bool = False,
    ) -> mx.array:
        layer_cache = cache[0] if isinstance(cache, list) else cache
        t_len = int(input_embeddings.shape[1])
        pair = (
            self._compiled_by_t.get(t_len)
            if (input_embeddings.shape[0] == 1 and layer_cache is not None)
            else None
        )
        if pair is not None:
            pre_fn, post_fn = pair
            attn = self.layers[0].self_attn
            x, queries, gate, keys, values = pre_fn(input_embeddings, hidden_states)
            offset = layer_cache.offset
            keys = attn.rope(keys, offset=offset)
            keys, values = layer_cache.update_and_fetch(keys, values)
            if last_only and t_len > 1 and 1 in self._compiled_by_t:
                q_last = attn.rope(queries[:, :, -1:, :], offset=offset + t_len - 1)
                out = scaled_dot_product_attention(
                    q_last, keys, values, cache=layer_cache, scale=attn.scale, mask=None
                )
                return self._compiled_by_t[1][1](x[:, -1:, :], out, gate[:, -1:, :])
            mask = None if t_len == 1 else create_attention_mask(x, layer_cache)
            queries = attn.rope(queries, offset=offset)
            out = scaled_dot_product_attention(
                queries, keys, values, cache=layer_cache, scale=attn.scale, mask=mask
            )
            res = post_fn(x, out, gate)
            return res[:, -1:, :] if (last_only and t_len > 1) else res

        e = self.pre_fc_norm_embedding(input_embeddings)
        h = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(mx.concatenate([e, h], axis=-1))
        mask = create_attention_mask(x, layer_cache)
        x = self.layers[0](x, mask=mask, cache=layer_cache)
        res = self.norm(x)
        return res[:, -1:, :] if (last_only and t_len > 1) else res


def _optimize_mtp_module(mtp: ThinkerMTP) -> None:
    layer = mtp.layers[0]
    attn = layer.self_attn
    if not hasattr(attn, "qkv_proj") and _can_fuse_linears(
        [attn.q_proj, attn.k_proj, attn.v_proj]
    ):
        q_dim = attn.num_attention_heads * attn.head_dim * 2
        kv_dim = attn.num_key_value_heads * attn.head_dim
        attn.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
        attn._qkv_splits = [q_dim, q_dim + kv_dim]
        mx.eval(attn.qkv_proj.parameters())
        del attn.q_proj, attn.k_proj, attn.v_proj
        attn.__class__ = _FastQwen3NextAttention

    mlp = layer.mlp
    if isinstance(mlp, Qwen3NextSparseMoeBlock):
        shared = mlp.shared_expert
        if not hasattr(shared, "gate_up_proj") and _can_fuse_linears(
            [shared.gate_proj, shared.up_proj]
        ):
            shared.gate_up_proj = _fuse_linears([shared.gate_proj, shared.up_proj])
            mx.eval(shared.gate_up_proj.parameters())
            del shared.gate_proj, shared.up_proj
            shared.__class__ = _FastQwen3NextMLP
        mlp._route = _get_moe_router(mlp.top_k, mlp.norm_topk_prob)
        mlp.__class__ = _FastQwen3NextSparseMoeBlock

    mtp._compiled_by_t = {}
    if hasattr(attn, "qkv_proj"):
        for t_len in (1, 2, 3, 4):
            def _make_pair(T: int):
                @mx.compile
                def _pre(inp_emb: mx.array, hid: mx.array):
                    e = mtp.pre_fc_norm_embedding(inp_emb)
                    h = mtp.pre_fc_norm_hidden(hid)
                    x = mtp.fc(mx.concatenate([e, h], axis=-1))
                    xn = layer.input_layernorm(x)
                    q_out, k_raw, v_raw = mx.split(
                        attn.qkv_proj(xn), attn._qkv_splits, axis=-1
                    )
                    queries, gate = mx.split(
                        q_out.reshape(1, T, attn.num_attention_heads, -1), 2, axis=-1
                    )
                    gate = gate.reshape(1, T, -1)
                    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
                    keys = attn.k_norm(
                        k_raw.reshape(1, T, attn.num_key_value_heads, -1)
                    ).transpose(0, 2, 1, 3)
                    values = v_raw.reshape(
                        1, T, attn.num_key_value_heads, -1
                    ).transpose(0, 2, 1, 3)
                    return x, queries, gate, keys, values

                @mx.compile
                def _post(x: mx.array, attn_out: mx.array, gate: mx.array):
                    flat = attn_out.transpose(0, 2, 1, 3).reshape(1, T, -1)
                    r = attn.o_proj(flat * mx.sigmoid(gate))
                    h = x + r
                    y = h + layer.mlp(layer.post_attention_layernorm(h))
                    return mtp.norm(y)

                return _pre, _post

            mtp._compiled_by_t[t_len] = _make_pair(t_len)


def load_thinker_mtp(
    language_model,
    path_or_dir: Path | str,
    *,
    draft_k: int = 1,
) -> ThinkerMTP:
    src = Path(path_or_dir)
    cache_key = src.name
    bits, group_size, mode = 4, 64, "affine"
    if src.is_dir():
        cfg = json.loads((src / "config.json").read_text())
        qcfg = cfg.get("quantization", {})
        bits = int(qcfg.get("bits", 4))
        group_size = int(qcfg.get("group_size", 64))
        mode = str(qcfg.get("mode", "affine"))
        weights_file = src / cfg["weights_file"]
        complete = src / "complete.json"
        if complete.is_file():
            cache_key = json.loads(complete.read_text()).get("key", cache_key)
    else:
        weights_file = src

    weights = mx.load(str(weights_file))
    mtp = ThinkerMTP(language_model.args)
    if any(k.endswith(".scales") for k in weights):
        nn.quantize(
            mtp,
            group_size=group_size,
            bits=bits,
            mode=mode,
            class_predicate=lambda p, _m: f"{p}.scales" in weights,
        )
    mtp.load_weights(list(weights.items()), strict=True)
    mx.eval(mtp.parameters())
    _optimize_mtp_module(mtp)
    mtp._cache_key = cache_key

    language_model.mtp = mtp
    language_model._mtp_draft_k = int(draft_k)
    language_model._compiled_verify_steps = {}
    return mtp


def attach_draft_shortlist(
    language_model,
    tokenizer,
    *,
    n_ascii: int = 40000,
    n_cjk: int = 55328,
    eos_token_id: Optional[int] = None,
    cache_path: Optional[Path | str] = None,
) -> int:
    mtp = getattr(language_model, "mtp", None)
    if mtp is None:
        raise RuntimeError("MTP module is not loaded on language_model")

    vocab_n = int(getattr(tokenizer, "vocab_size", 248044))
    eos = (
        eos_token_id
        if eos_token_id is not None
        else getattr(language_model, "_eos_token_id", 248046)
    )
    ids_np = None
    cpath = Path(cache_path) if cache_path is not None else None
    if cpath is not None and cpath.is_file() and not cpath.is_symlink():
        try:
            loaded = np.load(cpath, allow_pickle=False)
            if (
                isinstance(loaded, np.ndarray)
                and loaded.dtype == np.int32
                and loaded.ndim == 1
                and loaded.size > 0
                and int(loaded.max()) < int(language_model.args.vocab_size)
                and (eos is None or int(eos) in loaded)
            ):
                ids_np = loaded
        except (OSError, ValueError, EOFError):
            ids_np = None

    if ids_np is None:
        cjk_punct = set("，。！？、；：“”‘’（）《》【】—…·")
        ascii_ids: list[int] = []
        cjk_ids: list[int] = []
        punct_ids: list[int] = []
        for tid in range(vocab_n):
            s = tokenizer.decode([tid])
            if not s:
                continue
            if any("\u4e00" <= ch <= "\u9fff" for ch in s):
                cjk_ids.append(tid)
            elif any(ch in cjk_punct for ch in s):
                punct_ids.append(tid)
            elif all(ord(ch) < 128 for ch in s):
                ascii_ids.append(tid)
        pool = set(ascii_ids[:n_ascii]) | set(cjk_ids[:n_cjk]) | set(punct_ids)
        if eos is not None:
            pool.add(int(eos))
        ids_np = np.asarray(sorted(pool), dtype=np.int32)
        if cpath is not None:
            tmp = cpath.with_suffix(".tmp.npy")
            try:
                cpath.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tmp.open("wb") as fh:
                    np.save(fh, ids_np, allow_pickle=False)
                tmp.replace(cpath)
            except OSError:
                tmp.unlink(missing_ok=True)

    row_ids = mx.array(ids_np, dtype=mx.int32)

    tie = bool(getattr(getattr(language_model, "args", None), "tie_word_embeddings", False))
    src_head = language_model.model.embed_tokens if tie else language_model.lm_head
    if isinstance(src_head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        in_dims = int(src_head.scales.shape[1]) * int(src_head.group_size)
        head = nn.QuantizedLinear(
            in_dims,
            int(row_ids.shape[0]),
            bias=False,
            group_size=src_head.group_size,
            bits=src_head.bits,
            mode=src_head.mode,
        )
        head.weight = mx.contiguous(src_head.weight[row_ids])
        head.scales = mx.contiguous(src_head.scales[row_ids])
        if src_head.get("biases") is not None:
            head.biases = mx.contiguous(src_head.biases[row_ids])
    else:
        head = nn.Linear(int(src_head.weight.shape[1]), int(row_ids.shape[0]), bias=False)
        head.weight = mx.contiguous(src_head.weight[row_ids])

    mx.eval(head.parameters(), row_ids)
    mtp.draft_head = head
    mtp.draft_token_ids = row_ids
    mtp._compiled_draft_argmax = None
    return int(row_ids.shape[0])


def clear_draft_shortlist(language_model) -> None:
    mtp = getattr(language_model, "mtp", None)
    if mtp is not None:
        mtp.draft_head = None
        mtp.draft_token_ids = None
        mtp._compiled_draft_argmax = None


def _advance_mtp_cache(
    mtp: ThinkerMTP,
    mtp_cache: KVCache,
    last_hidden: Optional[mx.array],
    embeddings: mx.array,
    hidden_states: mx.array,
) -> mx.array:
    seq_len = int(embeddings.shape[1])
    if last_hidden is None:
        if seq_len > 1:
            mtp(embeddings[:, 1:, :], hidden_states[:, :-1, :], mtp_cache)
    else:
        pair_hid = (
            last_hidden
            if seq_len == 1
            else mx.concatenate([last_hidden, hidden_states[:, :-1, :]], axis=1)
        )
        mtp(embeddings, pair_hid, mtp_cache)
    return hidden_states[:, -1:, :]


def _build_compiled_step(language_model, T: int, *, record_tapes: bool):
    backbone = getattr(language_model, "model", None)
    layers = getattr(backbone, "layers", None)
    if backbone is None or not layers or T < 1:
        return None
    tie_embeddings = bool(
        getattr(getattr(language_model, "args", None), "tie_word_embeddings", False)
    )
    if not tie_embeddings and not hasattr(language_model, "lm_head"):
        return None

    segments = []
    cur = []
    for idx, lyr in enumerate(layers):
        if getattr(lyr, "is_linear", False):
            cur.append((idx, lyr))
        else:
            segments.append((tuple(cur), idx, lyr))
            cur = []
    tail_linear = tuple(cur)
    if not segments:
        return None
    if not all(hasattr(fa_lyr.self_attn, "qkv_proj") for _, _, fa_lyr in segments):
        return None

    def _inline_gdn(xs, glist, flat_states):
        out_states = []
        tapes = []
        for k, (_, lyr) in enumerate(glist):
            rs = flat_states[2 * k]
            cs = flat_states[2 * k + 1]
            h_in = lyr.input_layernorm(xs)
            gdn = lyr.linear_attn
            qkv = gdn.in_proj_qkv(h_in)
            z = gdn.in_proj_z(h_in).reshape(1, T, gdn.num_v_heads, gdn.head_v_dim)
            b = gdn.in_proj_b(h_in)
            a = gdn.in_proj_a(h_in)
            conv_in = mx.concatenate([cs, qkv], axis=1)
            new_cs = conv_in[:, -(gdn.conv_kernel_size - 1) :, :]
            conv_out = nn.silu(gdn.conv1d(conv_in))
            q, k_t, v = mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], axis=-1)
            q = q.reshape(1, T, gdn.num_k_heads, gdn.head_k_dim)
            k_t = k_t.reshape(1, T, gdn.num_k_heads, gdn.head_k_dim)
            v = v.reshape(1, T, gdn.num_v_heads, gdn.head_v_dim)
            q, k_t = gdn._norm_qk(q, k_t)
            y, new_rs = _fast_gated_delta_update(
                q, k_t, v, a, b, gdn.A_log, gdn.dt_bias, rs, None, use_kernel=True
            )
            r = gdn.out_proj(gdn.norm(y, z).reshape(1, T, -1))
            h = xs + r
            xs = h + lyr.mlp(lyr.post_attention_layernorm(h))
            out_states.append(new_rs)
            out_states.append(new_cs)
            if record_tapes:
                tapes.extend((conv_in, q, k_t, v, a, b))
        return xs, out_states, tapes

    def _inline_fa_pre(xs, fa_lyr):
        attn = fa_lyr.self_attn
        xn = fa_lyr.input_layernorm(xs)
        q_out, k_raw, v_raw = mx.split(attn.qkv_proj(xn), attn._qkv_splits, axis=-1)
        queries, gate = mx.split(
            q_out.reshape(1, T, attn.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(1, T, -1)
        queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
        keys = attn.k_norm(
            k_raw.reshape(1, T, attn.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = v_raw.reshape(1, T, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        return xs, queries, gate, keys, values

    def _inline_fa_post(x_res, attn_out, gate, fa_lyr):
        attn = fa_lyr.self_attn
        flat = attn_out.transpose(0, 2, 1, 3).reshape(1, T, -1)
        h = x_res + attn.o_proj(flat * mx.sigmoid(gate))
        return h + fa_lyr.mlp(fa_lyr.post_attention_layernorm(h))

    g0, fa0_idx, fa0_lyr = segments[0]

    @mx.compile
    def _first_seg(toks, *flat_states):
        xs = backbone.embed_tokens(toks[None])
        xs, out_states, tapes = _inline_gdn(xs, g0, flat_states)
        x_res, q, gate, k_fa, v_fa = _inline_fa_pre(xs, fa0_lyr)
        return (x_res, q, gate, k_fa, v_fa, *out_states, *tapes)

    mid_segs = []
    for seg_i in range(1, len(segments)):
        prev_fa_lyr = segments[seg_i - 1][2]
        glist, fa_idx, fa_lyr = segments[seg_i]

        def _make_mid(p_fa, gl, c_fa):
            @mx.compile
            def _mid(x_res, attn_out, gate, *flat_states):
                xs = _inline_fa_post(x_res, attn_out, gate, p_fa)
                xs, out_states, tapes = _inline_gdn(xs, gl, flat_states)
                nx_res, q, ngate, k_fa, v_fa = _inline_fa_pre(xs, c_fa)
                return (nx_res, q, ngate, k_fa, v_fa, *out_states, *tapes)

            return _mid

        mid_segs.append((glist, fa_idx, fa_lyr, _make_mid(prev_fa_lyr, glist, fa_lyr)))

    last_fa_lyr = segments[-1][2]

    @mx.compile
    def _tail_seg(x_res, attn_out, gate, *flat_states):
        xs = _inline_fa_post(x_res, attn_out, gate, last_fa_lyr)
        xs, out_states, tapes = _inline_gdn(xs, tail_linear, flat_states)
        h_norm = backbone.norm(xs)
        logits = (
            backbone.embed_tokens.as_linear(h_norm)
            if tie_embeddings
            else language_model.lm_head(h_norm)
        )
        if record_tapes:
            return (h_norm, mx.argmax(logits[0], axis=-1), *out_states, *tapes)
        return (mx.argmax(logits[:, 0, :], axis=-1), *out_states)

    linear_indices = tuple(
        li for glist, _, _ in segments for li, _ in glist
    ) + tuple(li for li, _ in tail_linear)

    def _unpack_gdn(res, start_idx, glist, prev_rs, cache, to_eval):
        n_g = len(glist)
        tape_base = start_idx + 2 * n_g
        for k, (li, _) in enumerate(glist):
            c = cache[li]
            new_rs = res[start_idx + 2 * k]
            new_cs = res[start_idx + 2 * k + 1]
            c[1] = new_rs
            c[0] = new_cs
            if record_tapes:
                tb = tape_base + 6 * k
                conv_in, q, k_t, v, a, b = res[tb : tb + 6]
                c.conv_input = conv_in
                c.gdn_inputs = (q, k_t, v, a, b, prev_rs[k])
                to_eval.extend((new_rs, new_cs, conv_in, q, k_t, v, a, b))
            c.advance(T)

    def _run_step(toks, cache):
        for li in linear_indices:
            c = cache[li]
            if c[0] is None or c[1] is None:
                return None
        to_eval = []
        flat0, prev0 = [], []
        for li, _ in g0:
            c = cache[li]
            prev0.append(c[1])
            flat0.append(c[1])
            flat0.append(c[0])
        res = _first_seg(toks, *flat0)
        x_res, q, gate, k_fa, v_fa = res[0], res[1], res[2], res[3], res[4]
        _unpack_gdn(res, 5, g0, prev0, cache, to_eval)

        fa_mask = None if T == 1 else create_attention_mask(x_res, cache[fa0_idx])

        fa_c = cache[fa0_idx]
        attn = fa0_lyr.self_attn
        off = fa_c.offset
        q = attn.rope(q, offset=off)
        k_fa = attn.rope(k_fa, offset=off)
        k_fa, v_fa = fa_c.update_and_fetch(k_fa, v_fa)
        attn_out = scaled_dot_product_attention(
            q, k_fa, v_fa, cache=fa_c, scale=attn.scale, mask=fa_mask
        )

        for glist, fa_idx, fa_lyr, mid_fn in mid_segs:
            flat, prev_rs = [], []
            for li, _ in glist:
                c = cache[li]
                prev_rs.append(c[1])
                flat.append(c[1])
                flat.append(c[0])
            res = mid_fn(x_res, attn_out, gate, *flat)
            x_res, q, gate, k_fa, v_fa = res[0], res[1], res[2], res[3], res[4]
            _unpack_gdn(res, 5, glist, prev_rs, cache, to_eval)
            fa_c = cache[fa_idx]
            attn = fa_lyr.self_attn
            off = fa_c.offset
            q = attn.rope(q, offset=off)
            k_fa = attn.rope(k_fa, offset=off)
            k_fa, v_fa = fa_c.update_and_fetch(k_fa, v_fa)
            attn_out = scaled_dot_product_attention(
                q, k_fa, v_fa, cache=fa_c, scale=attn.scale, mask=fa_mask
            )

        t_flat, t_prev = [], []
        for li, _ in tail_linear:
            c = cache[li]
            t_prev.append(c[1])
            t_flat.append(c[1])
            t_flat.append(c[0])
        res = _tail_seg(x_res, attn_out, gate, *t_flat)
        if record_tapes:
            _unpack_gdn(res, 2, tail_linear, t_prev, cache, to_eval)
            return res[0], res[1], to_eval
        _unpack_gdn(res, 1, tail_linear, t_prev, cache, to_eval)
        return res[0]

    return _run_step


def _build_compiled_verify_step(language_model, T: int):
    if T < 2:
        return None
    return _build_compiled_step(language_model, T, record_tapes=True)


def _get_compiled_verify_step(language_model, T: int):
    table = getattr(language_model, "_compiled_verify_steps", None)
    if table is None:
        table = {}
        language_model._compiled_verify_steps = table
    if T not in table:
        table[T] = _build_compiled_verify_step(language_model, T)
    return table[T]


def speculative_generate_step(
    prompt: mx.array,
    model: nn.Module,
    *,
    max_tokens: int = 256,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None,
    max_kv_size: Optional[int] = None,
    prompt_cache: Optional[Any] = None,
    prefill_step_size: int = 2048,
    prompt_progress_callback: Optional[Callable[[int, int], None]] = None,
    input_embeddings: Optional[mx.array] = None,
    clear_cache_interval: int = 0,
    mtp_cache: Optional[KVCache] = None,
    mtp_last_hidden: Optional[mx.array] = None,
    num_draft_tokens: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    profile_phases: bool = False,
) -> Generator[Tuple[int, Optional[mx.array]], None, None]:
    mtp: Optional[ThinkerMTP] = getattr(model, "mtp", None)
    if (
        mtp is None
        or not _is_greedy_sampler(sampler)
        or logits_processors
        or max_tokens <= 1
    ):
        yield from fast_generate_step(
            prompt,
            model,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            max_kv_size=max_kv_size,
            prompt_cache=prompt_cache,
            prefill_step_size=prefill_step_size,
            prompt_progress_callback=prompt_progress_callback,
            input_embeddings=input_embeddings,
            clear_cache_interval=clear_cache_interval,
        )
        return

    if not isinstance(prompt, mx.array):
        prompt = mx.array(prompt)
    if input_embeddings is not None:
        if len(prompt) and len(prompt) != len(input_embeddings):
            raise ValueError("prompt and input_embeddings must have the same length.")
    elif not len(prompt):
        raise ValueError("Either input_embeddings or prompt must be provided.")

    if prompt_cache is None:
        prompt_cache = model.make_cache()
    if mtp_cache is None:
        mtp_cache = KVCache()
        mtp_last_hidden = None

    prompt_progress_callback = prompt_progress_callback or (lambda *_: None)
    backbone = model.model
    tie_embeddings = bool(getattr(getattr(model, "args", None), "tie_word_embeddings", False))
    eos_id = (
        eos_token_id
        if eos_token_id is not None
        else getattr(model, "_eos_token_id", None)
    )
    draft_k = int(
        num_draft_tokens
        if num_draft_tokens is not None
        else getattr(model, "_mtp_draft_k", 2)
    )
    draft_k = max(1, draft_k)

    def _full_logits(h: mx.array) -> mx.array:
        return (
            backbone.embed_tokens.as_linear(h) if tie_embeddings else model.lm_head(h)
        )

    draft_argmax = getattr(mtp, "_compiled_draft_argmax", None)
    if draft_argmax is None:
        if mtp.draft_head is not None and mtp.draft_token_ids is not None:
            d_head = mtp.draft_head
            d_ids = mtp.draft_token_ids

            @mx.compile
            def _draft_arg(h: mx.array) -> mx.array:
                idx = mx.argmax(d_head(h)[:, 0, :], axis=-1)
                return d_ids[idx]

            draft_argmax = _draft_arg
        else:

            @mx.compile
            def _draft_arg(h: mx.array) -> mx.array:
                return mx.argmax(_full_logits(h)[:, 0, :], axis=-1)

            draft_argmax = _draft_arg
        mtp._compiled_draft_argmax = draft_argmax

    compiled_t1 = getattr(model, "_compiled_decode_step", None)
    stats = {
        "proposed_tokens": 0,
        "accepted_tokens": 0,
        "verification_steps": 0,
        "draft_k": draft_k,
        "shortlist_size": (
            int(mtp.draft_token_ids.shape[0])
            if mtp.draft_token_ids is not None
            else int(model.args.vocab_size)
        ),
        "draft_ms": 0.0,
        "verify_ms": 0.0,
        "rollback_ms": 0.0,
        "extend_ms": 0.0,
    }

    total = len(input_embeddings) if input_embeddings is not None else len(prompt)
    processed = 0
    prompt_progress_callback(processed, total)
    last_h = mtp_last_hidden

    with mx.stream(generation_stream):
        while total - processed > prefill_step_size:
            count = min(prefill_step_size, total - processed - 1)
            if input_embeddings is not None:
                chunk_emb = input_embeddings[:count][None]
                input_embeddings = input_embeddings[count:]
                if len(prompt):
                    prompt = prompt[count:]
            else:
                chunk_emb = backbone.embed_tokens(prompt[:count][None])
                prompt = prompt[count:]
            chunk_hid = backbone(None, cache=prompt_cache, input_embeddings=chunk_emb)
            last_h = _advance_mtp_cache(mtp, mtp_cache, last_h, chunk_emb, chunk_hid)
            mx.eval([c.state for c in prompt_cache], mtp_cache.state, last_h)
            processed += count
            prompt_progress_callback(processed, total)
            mx.clear_cache()

        final_emb = (
            input_embeddings[None]
            if input_embeddings is not None
            else backbone.embed_tokens(prompt[None])
        )
        final_hid = backbone(None, cache=prompt_cache, input_embeddings=final_emb)
        first_tok_arr = mx.argmax(_full_logits(final_hid[:, -1:, :])[:, 0, :], axis=-1)
        mx.eval(first_tok_arr, final_hid, [c.state for c in prompt_cache])

    current = int(first_tok_arr.item())
    prompt_progress_callback(total, total)
    emitted = 1
    yield current, None
    if emitted >= max_tokens or (eos_id is not None and current == eos_id):
        model._last_mtp_stats = stats
        return

    with mx.stream(generation_stream):
        last_h = _advance_mtp_cache(mtp, mtp_cache, last_h, final_emb, final_hid)
        cur_emb = backbone.embed_tokens(mx.array([[current]], dtype=mx.int32))
        draft_hidden = mtp(cur_emb, last_h, mtp_cache)[:, -1:, :]
        prefetched_p0 = None if profile_phases else draft_argmax(draft_hidden)

    try:
        while emitted < max_tokens:
            count = min(draft_k, max_tokens - emitted - 1)
            if count <= 0:
                with mx.stream(generation_stream):
                    cur_arr = mx.array([current], dtype=mx.int32)
                    tok_arr = (
                        compiled_t1(cur_arr, prompt_cache)
                        if compiled_t1 is not None
                        else None
                    )
                    if tok_arr is None:
                        h = backbone(cur_arr[None], cache=prompt_cache)[:, -1:, :]
                        tok_arr = mx.argmax(_full_logits(h)[:, 0, :], axis=-1)
                    mx.eval(tok_arr)
                tok = int(tok_arr.item())
                emitted += 1
                yield tok, None
                break

            with mx.stream(generation_stream):
                draft_base = mtp_cache.offset
                t_d0 = time.perf_counter() if profile_phases else 0.0
                prop_arrs = []
                d_cur = draft_hidden
                for j in range(count):
                    p_arr = (
                        prefetched_p0
                        if (j == 0 and prefetched_p0 is not None)
                        else draft_argmax(d_cur)
                    )
                    prop_arrs.append(p_arr)
                    if j + 1 < count:
                        d_cur = mtp(
                            backbone.embed_tokens(p_arr.reshape(1, 1)),
                            d_cur,
                            mtp_cache,
                        )[:, -1:, :]
                prefetched_p0 = None
                verify_ids = mx.concatenate(
                    [mx.array([current], dtype=mx.int32), *prop_arrs], axis=0
                )
                if profile_phases:
                    mx.eval(verify_ids)
                    mx.synchronize()
                    stats["draft_ms"] += (time.perf_counter() - t_d0) * 1000.0

                t_v0 = time.perf_counter() if profile_phases else 0.0
                T = count + 1
                verify_fn = _get_compiled_verify_step(model, T)
                compiled_res = (
                    verify_fn(verify_ids, prompt_cache) if verify_fn is not None else None
                )
                if compiled_res is not None:
                    hidden_ver, preds_arr, eval_list = compiled_res
                else:
                    for lyr, c in zip(backbone.layers, prompt_cache):
                        if getattr(lyr, "is_linear", False):
                            c.recording = True
                    hidden_ver = backbone(verify_ids[None], cache=prompt_cache)
                    preds_arr = mx.argmax(_full_logits(hidden_ver)[0], axis=-1)
                    eval_list = [c.state for c in prompt_cache]

                mx.eval(verify_ids, preds_arr, hidden_ver, *eval_list)
                if profile_phases:
                    mx.synchronize()
                    stats["verify_ms"] += (time.perf_counter() - t_v0) * 1000.0

                proposals = verify_ids[1:].tolist()
                preds = preds_arr.tolist()
                accepted = 0
                for prop, pred in zip(proposals, preds):
                    if prop != pred:
                        break
                    accepted += 1
                    if eos_id is not None and pred == eos_id:
                        break
                keep = accepted + 1
                rejected = count - accepted
                output = preds[:keep]

                t_r0 = time.perf_counter() if profile_phases else 0.0
                finish_verification(
                    backbone.layers,
                    prompt_cache,
                    keep=keep,
                    rejected=rejected,
                    sync=profile_phases,
                )
                if profile_phases:
                    mx.synchronize()
                    stats["rollback_ms"] += (time.perf_counter() - t_r0) * 1000.0

                stats["proposed_tokens"] += count
                stats["accepted_tokens"] += accepted
                stats["verification_steps"] += 1

                stop_after = (emitted + keep >= max_tokens) or (
                    eos_id is not None and eos_id in output
                )
                if not stop_after:
                    t_e0 = time.perf_counter() if profile_phases else 0.0
                    mtp_cache.trim(mtp_cache.offset - draft_base)
                    out_emb = backbone.embed_tokens(mx.array([output], dtype=mx.int32))
                    draft_hidden = mtp(
                        out_emb, hidden_ver[:, :keep, :], mtp_cache, last_only=True
                    )
                    if profile_phases:
                        mx.eval(draft_hidden, mtp_cache.state)
                        mx.synchronize()
                        stats["extend_ms"] += (time.perf_counter() - t_e0) * 1000.0
                    else:
                        prefetched_p0 = draft_argmax(draft_hidden)
                        mx.async_eval(draft_hidden, prefetched_p0, mtp_cache.state)

            for tok in output:
                current = tok
                emitted += 1
                yield tok, None
                if (eos_id is not None and tok == eos_id) or emitted >= max_tokens:
                    return
            if clear_cache_interval > 0 and emitted % clear_cache_interval == 0:
                mx.clear_cache()
    finally:
        for lyr, c in zip(backbone.layers, prompt_cache):
            if getattr(lyr, "is_linear", False) and hasattr(c, "clear_tape"):
                c.clear_tape()
        prop_n = stats["proposed_tokens"]
        steps_n = stats["verification_steps"]
        stats["acceptance_rate"] = round(stats["accepted_tokens"] / prop_n, 4) if prop_n else 0.0
        stats["mean_tokens_per_round"] = (
            round((stats["accepted_tokens"] + steps_n) / steps_n, 3) if steps_n else 0.0
        )
        for k in ("draft_ms", "verify_ms", "rollback_ms", "extend_ms"):
            stats[k] = round(stats[k], 2)
        model._last_mtp_stats = stats


def _shared_suffix_prefix(model, suffix: list[int]) -> list[int]:
    if len(suffix) <= 1 or not hasattr(model, "_continuation"):
        return []
    cont_fn = model._continuation
    cache = getattr(model, "_shared_suffix_cache", None)
    if cache is None:
        cache = {}
        model._shared_suffix_cache = cache
    key = (
        tuple(suffix),
        id(getattr(cont_fn, "__func__", cont_fn)),
        id(getattr(model, "tokenizer", None)),
    )
    if key in cache:
        return list(cache[key])
    try:
        c_empty = list(cont_fn(""))
        c_sample = list(cont_fn("a"))
    except Exception:
        cache[key] = ()
        return []
    limit = min(len(suffix) - 1, len(c_empty), len(c_sample))
    k = 0
    while k < limit and suffix[k] == c_empty[k] == c_sample[k]:
        k += 1
    shared = tuple(suffix[:k])
    cache[key] = shared
    return list(shared)


class FastThinkerSession:
    """Drop-in replacement for ThinkerSession with collapsed turn-end passes and idle prefill."""

    input_sample_rate = SAMPLE_RATE

    def __init__(self, model, prefix, suffix, sampler, max_tokens, enable_thinking):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.model = model
        self.prefix = list(prefix)
        self.suffix = list(suffix)
        self.sampler = sampler
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._thinking = enable_thinking
        self._started_reply = False
        self._end_think = model.tokenizer.convert_tokens_to_ids("</think>")
        self._detokenizer = StreamingDetokenizer(model.tokenizer)
        self._audio_cache = model.audio_encoder.make_cache()
        self._cache = model.language_model.make_cache()
        self._mtp_cache = (
            KVCache() if getattr(model.language_model, "mtp", None) is not None else None
        )
        self._mtp_last_hidden = None
        self._mtp_context = None
        self._queue = SimpleQueue()
        self._closed = False
        self._pcm = np.empty(0, dtype=np.float32)
        self._decoder = None
        self._tool_tokens = []
        self._context = None
        self._context_tokens = 0
        self._shared_prefix: list[int] = []
        self._fallback_state = None
        self.prompt_tokens = 0
        self.context_tokens = 0
        self.generation_tokens = 0
        self.first_token_time = None
        self.done = False

    def feed(self, samples):
        if self._closed:
            raise RuntimeError("Cannot feed a closed session")
        self._queue.put(waveform(samples))

    def close(self):
        if not self._closed:
            self._closed = True
            self._queue.put(None)

    def prefill_pending(self) -> bool:
        """Prefill pending text prefix (e.g., Turn 2 continuation) during idle gaps."""
        if self._closed or self.prompt_tokens != 0 or not self.prefix:
            return False
        lm = self.model.language_model.model
        mtp = getattr(self.model.language_model, "mtp", None)
        emb = lm.embed_tokens(mx.array([self.prefix]))
        hidden = lm(None, input_embeddings=emb, cache=self._cache)
        if mtp is not None and self._mtp_cache is not None:
            self._mtp_last_hidden = _advance_mtp_cache(
                mtp, self._mtp_cache, self._mtp_last_hidden, emb, hidden
            )
            mx.eval(
                [state.state for state in self._cache],
                self._mtp_cache.state,
                self._mtp_last_hidden,
            )
        else:
            mx.eval([state.state for state in self._cache])
        self.prompt_tokens = len(self.prefix)
        self.context_tokens += len(self.prefix)
        return True

    def _encode_audio(self, pcm, audio_cache):
        return self.model.audio_encoder(fast_log_mel(pcm), cache=audio_cache)

    def _prefill_embeddings(
        self,
        audio_embeddings: mx.array,
        *,
        include_prefix: bool,
        prefix_tokens: list[int],
        extra_tokens: Optional[list[int]] = None,
        cache=None,
        mtp_cache=None,
        mtp_last_hidden=None,
    ):
        lm = self.model.language_model.model
        parts = []
        target_dtype = audio_embeddings.dtype
        if include_prefix and prefix_tokens:
            prefix_emb = lm.embed_tokens(mx.array([prefix_tokens]))
            target_dtype = prefix_emb.dtype
            parts.append(prefix_emb)
        parts.append(audio_embeddings.astype(target_dtype))
        if extra_tokens:
            extra_emb = lm.embed_tokens(mx.array([extra_tokens]))
            parts.append(extra_emb.astype(target_dtype))
        combined = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        new_last_h = mtp_last_hidden
        if cache is not None:
            hidden = lm(None, input_embeddings=combined, cache=cache)
            mtp = getattr(self.model.language_model, "mtp", None)
            if mtp is not None and mtp_cache is not None:
                new_last_h = _advance_mtp_cache(
                    mtp, mtp_cache, mtp_last_hidden, combined, hidden
                )
                mx.eval(
                    [state.state for state in cache],
                    mtp_cache.state,
                    new_last_h,
                )
            else:
                mx.eval([state.state for state in cache])
        return combined, new_last_h

    def _prefill(self, pcm):
        embeddings = self._encode_audio(pcm, self._audio_cache)
        combined, self._mtp_last_hidden = self._prefill_embeddings(
            embeddings,
            include_prefix=(self.prompt_tokens == 0),
            prefix_tokens=self.prefix,
            cache=self._cache,
            mtp_cache=self._mtp_cache,
            mtp_last_hidden=self._mtp_last_hidden,
        )
        self.prompt_tokens += combined.shape[1]
        self.context_tokens += int(combined.shape[1])

    def _drain_queue(self):
        chunks = [self._pcm]
        final = False
        while True:
            try:
                chunk = self._queue.get_nowait()
            except Empty:
                break
            if chunk is None:
                final = True
                break
            chunks.append(chunk)
        if not final and len(chunks) == 1:
            return None, False
        pcm = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        while len(pcm) >= BLOCK_SAMPLES + OVERLAP:
            self._prefill(pcm[: BLOCK_SAMPLES + OVERLAP])
            pcm = pcm[BLOCK_SAMPLES:]
        return pcm, final

    def _consume_audio(self):
        pcm, final = self._drain_queue()
        if pcm is None:
            return
        if not final:
            self._pcm = pcm.copy()
            return
        if not len(pcm):
            raise ValueError("Expected nonempty audio")

        multiple = self.model.config.fish_audio_frontend["pad_multiple"]
        tail_pcm = np.pad(pcm, (0, -len(pcm) % multiple))
        tail_emb = self._encode_audio(tail_pcm, self._audio_cache)
        combined, _ = self._prefill_embeddings(
            tail_emb,
            include_prefix=(self.prompt_tokens == 0),
            prefix_tokens=self.prefix,
            extra_tokens=self.suffix,
            cache=None,
        )
        self._pcm = None
        self._audio_cache = None
        self.prompt_tokens += combined.shape[1]
        self.context_tokens += int(combined.shape[1])
        if getattr(self.model.language_model, "mtp", None) is not None and self._mtp_cache is not None:
            self._decoder = speculative_generate_step(
                mx.array([], dtype=mx.int32),
                self.model.language_model,
                prompt_cache=self._cache,
                sampler=self.sampler,
                max_tokens=self.max_tokens,
                input_embeddings=combined[0],
                mtp_cache=self._mtp_cache,
                mtp_last_hidden=self._mtp_last_hidden,
                eos_token_id=self.model.config.eos_token_id,
            )
        else:
            self._decoder = fast_generate_step(
                mx.array([], dtype=mx.int32),
                self.model.language_model,
                prompt_cache=self._cache,
                sampler=self.sampler,
                max_tokens=self.max_tokens,
                input_embeddings=combined[0],
            )

    def draft(self):
        if self._closed:
            raise RuntimeError("Cannot draft from a closed session")
        self._consume_audio()
        branch = FastThinkerSession(
            self.model,
            self.prefix,
            self.suffix,
            self.sampler,
            self.max_tokens,
            self.enable_thinking,
        )
        branch.prompt_tokens = self.prompt_tokens
        branch.context_tokens = self.context_tokens
        branch._pcm = self._pcm
        branch._cache = deepcopy(self._cache)
        branch._mtp_cache = (
            deepcopy(self._mtp_cache) if self._mtp_cache is not None else None
        )
        branch._mtp_last_hidden = self._mtp_last_hidden
        branch._audio_cache = deepcopy(self._audio_cache)
        branch._closed = True

        pcm = branch._pcm
        if pcm is None or not len(pcm):
            raise ValueError("Expected nonempty audio")

        shared = _shared_suffix_prefix(self.model, branch.suffix)
        if shared:
            branch._fallback_state = (
                deepcopy(branch._cache),
                deepcopy(branch._audio_cache),
                pcm.copy(),
                branch.prompt_tokens,
                list(branch.prefix),
                deepcopy(branch._mtp_cache) if branch._mtp_cache is not None else None,
                branch._mtp_last_hidden,
                branch.context_tokens,
            )

        multiple = self.model.config.fish_audio_frontend["pad_multiple"]
        tail_pcm = np.pad(pcm, (0, -len(pcm) % multiple))
        tail_emb = branch._encode_audio(tail_pcm, branch._audio_cache)
        combined, branch._mtp_last_hidden = branch._prefill_embeddings(
            tail_emb,
            include_prefix=(branch.prompt_tokens == 0),
            prefix_tokens=branch.prefix,
            extra_tokens=shared or None,
            cache=branch._cache,
            mtp_cache=branch._mtp_cache,
            mtp_last_hidden=branch._mtp_last_hidden,
        )
        branch._pcm = None
        branch._audio_cache = None
        branch._context = deepcopy(branch._cache)
        branch._context_tokens = branch.context_tokens + int(combined.shape[1])
        branch._mtp_context = (
            (deepcopy(branch._mtp_cache), branch._mtp_last_hidden)
            if branch._mtp_cache is not None
            else None
        )
        branch._shared_prefix = shared

        remaining_suffix = branch.suffix[len(shared) :]
        branch.prompt_tokens += combined.shape[1] + len(remaining_suffix)
        branch.context_tokens = branch._context_tokens + len(remaining_suffix)
        if (
            getattr(self.model.language_model, "mtp", None) is not None
            and branch._mtp_cache is not None
        ):
            branch._decoder = speculative_generate_step(
                mx.array(remaining_suffix),
                self.model.language_model,
                prompt_cache=branch._cache,
                sampler=branch.sampler,
                max_tokens=branch.max_tokens,
                mtp_cache=branch._mtp_cache,
                mtp_last_hidden=branch._mtp_last_hidden,
                eos_token_id=self.model.config.eos_token_id,
            )
        else:
            branch._decoder = fast_generate_step(
                mx.array(remaining_suffix),
                self.model.language_model,
                prompt_cache=branch._cache,
                sampler=branch.sampler,
                max_tokens=branch.max_tokens,
            )
        return branch

    def resume_tool(
        self,
        block,
        result,
        *,
        history_exchanges: Optional[list[tuple[str, dict]]] = None,
    ):
        """Decode from the pre-answer snapshot. next_turn still records only heard speech."""
        from voice_tools import response_tokens

        if self._context is None:
            raise RuntimeError("Only a draft can resume a tool call")
        if history_exchanges is None:
            tokens = response_tokens(self.model, self._shared_prefix, block, result)
        else:
            tokens = response_tokens(
                self.model,
                self._shared_prefix,
                block,
                result,
                history_exchanges=history_exchanges,
            )
        self.cancel()
        self._cache = deepcopy(self._context)
        self.context_tokens = self._context_tokens
        self._decoder = None
        self._tool_tokens = tokens
        self._detokenizer = StreamingDetokenizer(self.model.tokenizer)
        self.done = self._started_reply = False
        self.generation_tokens = 0

    def _prefill_tool(self):
        # Yield between short batches so ATD keeps polling during long search results.
        batch, self._tool_tokens = self._tool_tokens[:32], self._tool_tokens[32:]
        lm = self.model.language_model
        self.context_tokens += len(batch)
        if self._tool_tokens:
            lm.model(mx.array([batch]), cache=self._cache)
            mx.eval([c.state for c in self._cache])
        else:
            self._decoder = fast_generate_step(
                mx.array(batch), lm, prompt_cache=self._cache,
                sampler=self.sampler, max_tokens=self.max_tokens,
            )

    def summarize_context(
        self, instruction: Optional[str] = None, *, max_tokens: int = 160
    ) -> str:
        """Generate a side-effect-free context summary from a cloned KV/GDN cache."""
        limit = max(1, int(max_tokens))
        prompt_text = (
            instruction.strip()
            if isinstance(instruction, str) and instruction.strip()
            else "请用简洁中文总结以上对话的关键信息、已查询到的事实和待办事项，控制在两百字以内，不用 Markdown。"
        )
        tok = getattr(self.model, "tokenizer", None)
        cfg = getattr(self.model, "config", None)
        audio_pad_id = getattr(cfg, "audio_pad_token_id", None)
        eos_id = getattr(cfg, "eos_token_id", None)

        prompt_ids: list[int] = []
        apply_tpl = getattr(tok, "apply_chat_template", None)
        if callable(apply_tpl):
            try:
                plain_ids = list(
                    apply_tpl(
                        [{"role": "user", "content": prompt_text}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                        tokenize=True,
                        return_dict=False,
                    )
                )
            except Exception:
                plain_ids = []

            audio_open: list[int] = []
            audio_tail: list[int] = []
            if audio_pad_id is not None:
                try:
                    audio_ids = list(
                        apply_tpl(
                            [
                                {
                                    "role": "user",
                                    "content": "<|audio_start|><|audio_pad|><|audio_end|>\n"
                                    + prompt_text,
                                }
                            ],
                            add_generation_prompt=True,
                            enable_thinking=False,
                            tokenize=True,
                            return_dict=False,
                        )
                    )
                    if audio_pad_id in audio_ids:
                        pad_idx = audio_ids.index(audio_pad_id)
                        audio_open = audio_ids[:pad_idx]
                        audio_tail = audio_ids[pad_idx + 1 :]
                except Exception:
                    audio_open = []
                    audio_tail = []

            if plain_ids or audio_tail:
                if self.prompt_tokens == 0 and self.prefix:
                    pending = list(self.prefix)
                    if (
                        audio_open
                        and plain_ids
                        and len(pending) >= len(audio_open)
                        and pending[-len(audio_open) :] == audio_open
                    ):
                        prompt_ids = pending[: -len(audio_open)] + plain_ids
                    elif plain_ids:
                        prompt_ids = pending + plain_ids
                    else:
                        prompt_ids = pending + audio_tail
                elif (
                    audio_open
                    and audio_tail
                    and self.prefix
                    and len(self.prefix) >= len(audio_open)
                    and self.prefix[-len(audio_open) :] == audio_open
                ):
                    prompt_ids = audio_tail
                else:
                    prompt_ids = plain_ids or audio_tail

        if not prompt_ids and tok is not None and callable(getattr(tok, "encode", None)):
            try:
                encoded = list(tok.encode(prompt_text))
            except Exception:
                encoded = []
            if encoded:
                if self.prompt_tokens == 0 and self.prefix:
                    prompt_ids = list(self.prefix) + encoded
                else:
                    prompt_ids = encoded

        if not prompt_ids:
            return ""

        cache_copy = deepcopy(self._cache)
        gen = fast_generate_step(
            mx.array(prompt_ids, dtype=mx.int32),
            self.model.language_model,
            prompt_cache=cache_copy,
            max_tokens=limit,
        )
        tokens: list[int] = []
        try:
            for token, _ in gen:
                if eos_id is not None and token == eos_id:
                    break
                tokens.append(int(token))
        finally:
            gen.close()

        if not tokens or tok is None:
            return ""
        text = ""
        decode_fn = getattr(tok, "decode", None)
        if callable(decode_fn):
            try:
                text = decode_fn(tokens, skip_special_tokens=True)
            except TypeError:
                text = decode_fn(tokens)
        else:
            detok = StreamingDetokenizer(tok)
            for t in tokens:
                detok.add_token(t)
            detok.finalize()
            text = detok.text
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        return text.strip()

    def next_turn(self, spoken):
        if self._context is None:
            raise RuntimeError("Only a draft can be continued")
        cont = list(self.model._continuation(spoken))
        shared = self._shared_prefix
        fallback = self._fallback_state
        self._fallback_state = None
        next_mtp_cache = None
        next_mtp_last_h = None

        if shared and cont[: len(shared)] == shared:
            next_prefix = cont[len(shared) :]
            next_cache = self._context
            next_context_tokens = self._context_tokens
            self._context = None
            if self._mtp_context is not None:
                next_mtp_cache, next_mtp_last_h = self._mtp_context
                self._mtp_context = None
        elif shared and fallback is not None:
            (
                pre_cache,
                pre_audio_cache,
                tail_pcm,
                pre_prompt_tokens,
                pre_prefix,
                pre_mtp_cache,
                pre_mtp_last_h,
                pre_context_tokens,
            ) = fallback
            multiple = self.model.config.fish_audio_frontend["pad_multiple"]
            padded = np.pad(tail_pcm, (0, -len(tail_pcm) % multiple))
            tail_emb = self._encode_audio(padded, pre_audio_cache)
            combined_fb, next_mtp_last_h = self._prefill_embeddings(
                tail_emb,
                include_prefix=(pre_prompt_tokens == 0),
                prefix_tokens=pre_prefix,
                extra_tokens=None,
                cache=pre_cache,
                mtp_cache=pre_mtp_cache,
                mtp_last_hidden=pre_mtp_last_h,
            )
            next_prefix = cont
            next_cache = pre_cache
            next_context_tokens = pre_context_tokens + int(combined_fb.shape[1])
            next_mtp_cache = pre_mtp_cache
            self._context = None
            self._mtp_context = None
        else:
            next_prefix = cont
            next_cache = self._context
            next_context_tokens = self._context_tokens
            self._context = None
            if self._mtp_context is not None:
                next_mtp_cache, next_mtp_last_h = self._mtp_context
                self._mtp_context = None

        session = FastThinkerSession(
            self.model,
            next_prefix,
            self.suffix,
            self.sampler,
            self.max_tokens,
            self.enable_thinking,
        )
        session._cache = next_cache
        session.context_tokens = next_context_tokens
        if next_mtp_cache is not None:
            session._mtp_cache = next_mtp_cache
            session._mtp_last_hidden = next_mtp_last_h
        return session

    def cancel(self):
        if self._decoder is not None:
            self._decoder.close()
        self.done = True

    def step(self, *, max_decode_tokens=4):
        if max_decode_tokens < 1:
            raise ValueError("max_decode_tokens must be positive")
        if self.done:
            return []
        if self._tool_tokens:
            self._prefill_tool()
            return []
        if self._decoder is None:
            self._consume_audio()
            if self._decoder is None:
                return []

        deltas = []
        for _ in range(max_decode_tokens):
            try:
                token, _ = next(self._decoder)
            except StopIteration:
                self.done = True
                break
            if self.first_token_time is None:
                self.first_token_time = time.perf_counter()
            self.generation_tokens += 1
            self.context_tokens += 1
            eos = token == self.model.config.eos_token_id
            if self._thinking:
                if token == self._end_think:
                    self._thinking = False
            elif not eos:
                self._detokenizer.add_token(token)
            self.done = eos or self.generation_tokens == self.max_tokens
            if self.done:
                self._detokenizer.finalize()
                self._decoder.close()
            text = self._detokenizer.last_segment
            if not self._started_reply:
                text = text.lstrip()
            if text:
                self._started_reply = True
                deltas.append(text)
            if self.done:
                break
        return deltas


def _optimize_audio_encoder(
    audio_encoder: AudioEncoder, audio_encoder_bits: Optional[int], group_size: int = 64
) -> None:
    if audio_encoder_bits in (4, 8):
        def _audio_quant_pred(_path, module):
            return (
                type(module) is nn.Linear
                and module.weight.shape[-1] % group_size == 0
            )

        nn.quantize(
            audio_encoder,
            group_size=group_size,
            bits=audio_encoder_bits,
            class_predicate=_audio_quant_pred,
        )
        mx.eval(audio_encoder.parameters())

    for layer in audio_encoder.layers:
        attn = layer.self_attn
        if not hasattr(attn, "qkv_proj") and _can_fuse_linears(
            [attn.q_proj, attn.k_proj, attn.v_proj]
        ):
            attn.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
            mx.eval(attn.qkv_proj.parameters())
            del attn.q_proj, attn.k_proj, attn.v_proj
            attn.__class__ = _FastAudioAttention

        if hasattr(attn, "qkv_proj"):
            qkv_compile = (
                partial(mx.compile, shapeless=True)
                if isinstance(attn.qkv_proj, nn.QuantizedLinear)
                else mx.compile
            )
            ffn_compile = (
                partial(mx.compile, shapeless=True)
                if (
                    isinstance(attn.out_proj, nn.QuantizedLinear)
                    and isinstance(layer.fc1, nn.QuantizedLinear)
                    and isinstance(layer.fc2, nn.QuantizedLinear)
                )
                else mx.compile
            )

            @qkv_compile
            def _qkv(x, _layer=layer, _attn=attn):
                return _attn.qkv_proj(_layer.self_attn_layer_norm(x))

            @ffn_compile
            def _post_ffn(x, y_flat, _layer=layer, _attn=attn):
                h = x + _attn.out_proj(y_flat)
                return h + _layer.fc2(nn.gelu(_layer.fc1(_layer.final_layer_norm(h))))

            layer._compiled_qkv = _qkv
            layer._compiled_post_ffn = _post_ffn
            layer.__class__ = _FastAudioLayer

    @partial(mx.compile, shapeless=True)
    def _conv(x, _enc=audio_encoder):
        x = nn.gelu(_enc.conv2d1(x.astype(_enc.conv2d1.weight.dtype)))
        x = nn.gelu(_enc.conv2d2(x))
        return nn.gelu(_enc.conv2d3(x))

    post_compile = (
        partial(mx.compile, shapeless=True)
        if (
            isinstance(audio_encoder.proj1, nn.QuantizedLinear)
            and isinstance(audio_encoder.proj2, nn.QuantizedLinear)
        )
        else mx.compile
    )

    @post_compile
    def _post(x, _enc=audio_encoder):
        return _enc.proj2(nn.gelu(_enc.proj1(_enc.ln_post(x))))

    audio_encoder._compiled_conv = _conv
    audio_encoder._compiled_post = _post
    audio_encoder.__class__ = _FastAudioEncoder


def _build_compiled_decode_step(language_model):
    return _build_compiled_step(language_model, 1, record_tapes=False)


def _optimize_language_model(language_model) -> None:
    for layer in language_model.layers:
        if layer.is_linear:
            gdn = layer.linear_attn
            gdn._norm_qk = _get_gdn_qk_norm(gdn.head_k_dim)
            gdn.__class__ = _FastGatedDeltaNet
        else:
            attn = layer.self_attn
            if not hasattr(attn, "qkv_proj") and _can_fuse_linears(
                [attn.q_proj, attn.k_proj, attn.v_proj]
            ):
                q_dim = attn.num_attention_heads * attn.head_dim * 2
                kv_dim = attn.num_key_value_heads * attn.head_dim
                attn.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
                attn._qkv_splits = [q_dim, q_dim + kv_dim]
                mx.eval(attn.qkv_proj.parameters())
                del attn.q_proj, attn.k_proj, attn.v_proj
                attn.__class__ = _FastQwen3NextAttention

        mlp = layer.mlp
        if isinstance(mlp, Qwen3NextSparseMoeBlock):
            shared = mlp.shared_expert
            if not hasattr(shared, "gate_up_proj") and _can_fuse_linears(
                [shared.gate_proj, shared.up_proj]
            ):
                shared.gate_up_proj = _fuse_linears([shared.gate_proj, shared.up_proj])
                mx.eval(shared.gate_up_proj.parameters())
                del shared.gate_proj, shared.up_proj
                shared.__class__ = _FastQwen3NextMLP
            mlp._route = _get_moe_router(mlp.top_k, mlp.norm_topk_prob)
            mlp.__class__ = _FastQwen3NextSparseMoeBlock
        elif isinstance(mlp, Qwen3NextMLP):
            if not hasattr(mlp, "gate_up_proj") and _can_fuse_linears(
                [mlp.gate_proj, mlp.up_proj]
            ):
                mlp.gate_up_proj = _fuse_linears([mlp.gate_proj, mlp.up_proj])
                mx.eval(mlp.gate_up_proj.parameters())
                del mlp.gate_proj, mlp.up_proj
                mlp.__class__ = _FastQwen3NextMLP

    language_model._compiled_decode_step = _build_compiled_decode_step(language_model)
    language_model._compiled_verify_steps = {}
    language_model.make_cache = MethodType(
        lambda lm: [GDNCache() if lyr.is_linear else KVCache() for lyr in lm.layers],
        language_model,
    )


def _fast_create_streaming_session(
    self,
    *,
    prompt=None,
    system_prompt=None,
    history=None,
    tools=None,
    enable_thinking=True,
    max_tokens=1024,
    temperature=0.0,
    top_p=0.9,
    top_k=30,
):
    prefix, suffix = self._prompt(
        prompt, system_prompt, history, tools, enable_thinking
    )
    sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
    if temperature == 0.0:
        sampler._is_greedy = True
    return FastThinkerSession(
        self, prefix, suffix, sampler, max_tokens, enable_thinking
    )


def optimize_thinker(
    thinker,
    audio_encoder_bits: int = 4,
    *,
    mtp_cache_dir: Optional[Path | str] = None,
    mtp_draft_k: int = 1,
    mtp_shortlist: bool = True,
):
    """Apply verified Splash/oMLX optimizations to a loaded fish_omni Thinker model."""
    if getattr(thinker, "_thinker_engine_optimized", False):
        return thinker

    _optimize_audio_encoder(thinker.audio_encoder, audio_encoder_bits)
    _optimize_language_model(thinker.language_model)
    thinker.language_model._eos_token_id = getattr(
        thinker.config, "eos_token_id", 248046
    )

    if mtp_cache_dir is not None:
        try:
            import mtp_weights

            mtp_dir = Path(mtp_cache_dir) / "thinker-mtp"
            if mtp_weights.mtp_cache_usable(mtp_dir, mtp_weights.mtp_cache_key()):
                load_thinker_mtp(thinker.language_model, mtp_dir, draft_k=mtp_draft_k)
                if mtp_shortlist and getattr(thinker, "tokenizer", None) is not None:
                    attach_draft_shortlist(
                        thinker.language_model,
                        thinker.tokenizer,
                        n_ascii=40000,
                        n_cjk=55328,
                        eos_token_id=thinker.language_model._eos_token_id,
                        cache_path=mtp_dir / "shortlist_a40k_c55k.npy",
                    )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"跳过 Thinker MTP 加速，使用编译单步解码。{exc}")

    thinker.fast_generate_step = fast_generate_step
    thinker.speculative_generate_step = speculative_generate_step
    thinker.create_streaming_session = MethodType(
        _fast_create_streaming_session, thinker
    )
    thinker._thinker_engine_optimized = True
    mx.clear_cache()
    return thinker
