"""Compiled NLC-native Fish S1 DAC streaming audio vocoder."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx_audio.tts.models.fish_qwen3_omni.fish_speech import Identity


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
