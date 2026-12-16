"""Optimized Thinker (`fish_omni`) inference engine for Apple Silicon MLX."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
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
from mlx_audio.lm.models.cache import _BaseCache, make_prompt_cache
from mlx_audio.lm.models.qwen3_5 import GatedDeltaNet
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
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)

        state = cache[1] if cache is not None else None
        q, k = self._norm_qk(q, k)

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
        self._queue = SimpleQueue()
        self._closed = False
        self._pcm = np.empty(0, dtype=np.float32)
        self._decoder = None
        self._context = None
        self._shared_prefix: list[int] = []
        self._fallback_state = None
        self.prompt_tokens = 0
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
        lm(mx.array([self.prefix]), cache=self._cache)
        mx.eval([state.state for state in self._cache])
        self.prompt_tokens = len(self.prefix)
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
    ) -> mx.array:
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
        if cache is not None:
            lm(None, input_embeddings=combined, cache=cache)
            mx.eval([state.state for state in cache])
        return combined

    def _prefill(self, pcm):
        embeddings = self._encode_audio(pcm, self._audio_cache)
        combined = self._prefill_embeddings(
            embeddings,
            include_prefix=(self.prompt_tokens == 0),
            prefix_tokens=self.prefix,
            cache=self._cache,
        )
        self.prompt_tokens += combined.shape[1]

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
        combined = self._prefill_embeddings(
            tail_emb,
            include_prefix=(self.prompt_tokens == 0),
            prefix_tokens=self.prefix,
            extra_tokens=self.suffix,
            cache=None,
        )
        self._pcm = None
        self._audio_cache = None
        self.prompt_tokens += combined.shape[1]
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
        branch._pcm = self._pcm
        branch._cache = deepcopy(self._cache)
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
            )

        multiple = self.model.config.fish_audio_frontend["pad_multiple"]
        tail_pcm = np.pad(pcm, (0, -len(pcm) % multiple))
        tail_emb = branch._encode_audio(tail_pcm, branch._audio_cache)
        combined = branch._prefill_embeddings(
            tail_emb,
            include_prefix=(branch.prompt_tokens == 0),
            prefix_tokens=branch.prefix,
            extra_tokens=shared or None,
            cache=branch._cache,
        )
        branch._pcm = None
        branch._audio_cache = None
        branch._context = deepcopy(branch._cache)
        branch._shared_prefix = shared

        remaining_suffix = branch.suffix[len(shared) :]
        branch.prompt_tokens += combined.shape[1] + len(remaining_suffix)
        branch._decoder = fast_generate_step(
            mx.array(remaining_suffix),
            self.model.language_model,
            prompt_cache=branch._cache,
            sampler=branch.sampler,
            max_tokens=branch.max_tokens,
        )
        return branch

    def next_turn(self, spoken):
        if self._context is None:
            raise RuntimeError("Only a draft can be continued")
        cont = list(self.model._continuation(spoken))
        shared = self._shared_prefix
        fallback = self._fallback_state
        self._fallback_state = None

        if shared and cont[: len(shared)] == shared:
            next_prefix = cont[len(shared) :]
            next_cache = self._context
            self._context = None
        elif shared and fallback is not None:
            pre_cache, pre_audio_cache, tail_pcm, pre_prompt_tokens, pre_prefix = fallback
            multiple = self.model.config.fish_audio_frontend["pad_multiple"]
            padded = np.pad(tail_pcm, (0, -len(tail_pcm) % multiple))
            tail_emb = self._encode_audio(padded, pre_audio_cache)
            self._prefill_embeddings(
                tail_emb,
                include_prefix=(pre_prompt_tokens == 0),
                prefix_tokens=pre_prefix,
                extra_tokens=None,
                cache=pre_cache,
            )
            next_prefix = cont
            next_cache = pre_cache
            self._context = None
        else:
            next_prefix = cont
            next_cache = self._context
            self._context = None

        session = FastThinkerSession(
            self.model,
            next_prefix,
            self.suffix,
            self.sampler,
            self.max_tokens,
            self.enable_thinking,
        )
        session._cache = next_cache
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
    backbone = getattr(language_model, "model", None)
    layers = getattr(backbone, "layers", None)
    if backbone is None or not layers:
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

    def _compile_linear_group(glist):
        if not glist:
            return None

        @mx.compile
        def _run(x, *flat_states):
            xs = x
            out_states = []
            for k, (_, lyr) in enumerate(glist):
                rs = flat_states[2 * k]
                cs = flat_states[2 * k + 1]
                h_in = lyr.input_layernorm(xs)
                gdn = lyr.linear_attn
                qkv = gdn.in_proj_qkv(h_in)
                z = gdn.in_proj_z(h_in).reshape(1, 1, gdn.num_v_heads, gdn.head_v_dim)
                b = gdn.in_proj_b(h_in)
                a = gdn.in_proj_a(h_in)
                conv_in = mx.concatenate([cs, qkv], axis=1)
                new_cs = conv_in[:, -(gdn.conv_kernel_size - 1) :, :]
                conv_out = nn.silu(gdn.conv1d(conv_in))
                q, k_t, v = mx.split(
                    conv_out, [gdn.key_dim, 2 * gdn.key_dim], axis=-1
                )
                q = q.reshape(1, 1, gdn.num_k_heads, gdn.head_k_dim)
                k_t = k_t.reshape(1, 1, gdn.num_k_heads, gdn.head_k_dim)
                v = v.reshape(1, 1, gdn.num_v_heads, gdn.head_v_dim)
                q, k_t = gdn._norm_qk(q, k_t)
                y, new_rs = _fast_gated_delta_update(
                    q, k_t, v, a, b, gdn.A_log, gdn.dt_bias, rs, None, use_kernel=True
                )
                r = gdn.out_proj(gdn.norm(y, z).reshape(1, 1, -1))
                h = xs + r
                xs = h + lyr.mlp(lyr.post_attention_layernorm(h))
                out_states.append(new_rs)
                out_states.append(new_cs)
            return (xs, *out_states)

        return _run

    compiled_segments = [
        (glist, fa_idx, fa_lyr, _compile_linear_group(glist))
        for glist, fa_idx, fa_lyr in segments
    ]
    compiled_tail = _compile_linear_group(tail_linear)

    @mx.compile
    def _embed(tok):
        return backbone.embed_tokens(tok[None])

    @mx.compile
    def _head_argmax(h):
        h = backbone.norm(h)
        logits = (
            backbone.embed_tokens.as_linear(h)
            if tie_embeddings
            else language_model.lm_head(h)
        )
        return mx.argmax(logits[:, 0, :], axis=-1)

    linear_indices = tuple(
        li for glist, _, _, _ in compiled_segments for li, _ in glist
    ) + tuple(li for li, _ in tail_linear)

    def _step_t1(tok, cache):
        for li in linear_indices:
            c = cache[li]
            if c[0] is None or c[1] is None:
                return None
        x = _embed(tok)
        for glist, fa_idx, fa_lyr, seg_fn in compiled_segments:
            if seg_fn is not None:
                flat = []
                for li, _ in glist:
                    c = cache[li]
                    flat.append(c[1])
                    flat.append(c[0])
                res = seg_fn(x, *flat)
                x = res[0]
                for k, (li, _) in enumerate(glist):
                    c = cache[li]
                    c[1] = res[1 + 2 * k]
                    c[0] = res[2 + 2 * k]
                    c.advance(1)
            x = fa_lyr(x, mask=None, cache=cache[fa_idx])
        if compiled_tail is not None:
            flat = []
            for li, _ in tail_linear:
                c = cache[li]
                flat.append(c[1])
                flat.append(c[0])
            res = compiled_tail(x, *flat)
            x = res[0]
            for k, (li, _) in enumerate(tail_linear):
                c = cache[li]
                c[1] = res[1 + 2 * k]
                c[0] = res[2 + 2 * k]
                c.advance(1)
        return _head_argmax(x)

    return _step_t1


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


def optimize_thinker(thinker, audio_encoder_bits: int = 4):
    """Apply verified Splash/oMLX optimizations to a loaded fish_omni Thinker model."""
    if getattr(thinker, "_thinker_engine_optimized", False):
        return thinker

    _optimize_audio_encoder(thinker.audio_encoder, audio_encoder_bits)
    _optimize_language_model(thinker.language_model)

    thinker.fast_generate_step = fast_generate_step
    thinker.create_streaming_session = MethodType(
        _fast_create_streaming_session, thinker
    )
    thinker._thinker_engine_optimized = True
    mx.clear_cache()
    return thinker
