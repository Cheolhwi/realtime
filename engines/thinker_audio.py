"""Compiled log-mel frontend, rotating KV cache, and audio encoder for Thinker."""

from __future__ import annotations

from functools import partial
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.dsp import hanning, mel_filters, stft
from mlx_audio.lm.models.base import create_attention_mask, create_causal_mask
from mlx_audio.lm.models.cache import _BaseCache
from mlx_audio.stt.models.fish_omni.encoder import (
    BLOCK_FRAMES,
    HOP,
    N_FFT,
    SAMPLE_RATE,
    AudioAttention,
    AudioEncoder,
    AudioLayer,
)

_MEL_WINDOW: Optional[mx.array] = None
_MEL_FILTERS_T: Optional[mx.array] = None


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
