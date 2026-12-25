# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""AscTile implementation of the Engram residual gate.

The operator consumes a residual stream ``x`` and a key stream ``key`` of shape
``[..., hc_mult, dim]`` (a 2-D input implies ``hc_mult == 1``), a per-token
``value`` of shape ``[..., dim]`` and an ``[hc_mult, dim]`` fp32 ``weight``.
Leading dimensions are flattened into tokens. The output is bf16 with the same
shape as ``x`` and is the residual update

    gate = sigmoid(sign(dot) * sqrt(max(|dot|, clamp_value)))
    y    = x + gate * value

where ``dot = sum(x * weight * key) * rstd / sqrt(dim)`` and
``rstd = rsqrt(mean(x^2) + eps) * rsqrt(mean(key^2) + eps)``.

``image_mask`` (bool, shape ``[...]``) selects tokens that must be returned
unchanged. Rows are distributed across blocks with a grid-stride loop, and each
row is processed in statically unrolled ``CHUNK``-wide passes so the kernel is
not limited by a whole-row UB resident budget.
"""

# Reference implementation: https://gitcode.com/cann/cannbot-dsl/tree/master/samples/vector/engram_gate

from __future__ import annotations

import math

from asc.experimental import asctile
import pytest
import torch

CHUNK = 2048
MAX_BLOCK_NUM = 48
EPS = 1.0e-6
CLAMP_VALUE = 1.0e-6


@asctile.jit(reuse_alloc=True, vf_fusion=True)
def engram_gate_kernel(x_ptr: asctile.GlobalAddress, key_ptr: asctile.GlobalAddress, value_ptr: asctile.GlobalAddress,
                       weight_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                       mask_ptr: asctile.GlobalAddress, total_tokens: asctile.ConstExpr, hc_mult: asctile.ConstExpr,
                       dim: asctile.ConstExpr, chunk: asctile.ConstExpr, inv_sqrt_dim, epsilon, clamp_value):
    """One ``(token, hc)`` row per grid-stride iteration."""
    num_rows = total_tokens * hc_mult
    x_gm = asctile.global_tensor(x_ptr, [num_rows * dim])
    key_gm = asctile.global_tensor(key_ptr, [num_rows * dim])
    value_gm = asctile.global_tensor(value_ptr, [total_tokens * dim])
    weight_gm = asctile.global_tensor(weight_ptr, [hc_mult * dim])
    out_gm = asctile.global_tensor(out_ptr, [num_rows * dim])
    mask_gm = asctile.global_tensor(mask_ptr, [total_tokens])
    num_chunks = (dim + chunk - 1) // chunk
    inv_dim = 1.0 / dim

    for row in asctile.range(asctile.block_idx(), num_rows, asctile.block_num()):
        token = row // hc_mult
        hc = row - token * hc_mult
        x_base = row * dim
        value_base = token * dim
        weight_base = hc * dim
        masked = asctile.copy_in(mask_gm, [token])

        if masked != 0:
            # Image tokens bypass the gate and copy the residual through.
            for chunk_idx in asctile.static_range(num_chunks):
                offset = chunk_idx * chunk
                real = chunk if offset + chunk <= dim else dim - offset
                x = asctile.copy_in(x_gm, [x_base + offset], [chunk], real_shape=[real])
                asctile.copy_out(x, out_gm, [x_base + offset], real_shape=[real])
        else:
            acc_x2 = asctile.zeros([chunk], asctile.float32)
            acc_key2 = asctile.zeros([chunk], asctile.float32)
            acc_dot = asctile.zeros([chunk], asctile.float32)
            for chunk_idx in asctile.static_range(num_chunks):
                offset = chunk_idx * chunk
                real = chunk if offset + chunk <= dim else dim - offset
                x = asctile.copy_in(x_gm, [x_base + offset], [chunk], real_shape=[real])
                key = asctile.copy_in(key_gm, [x_base + offset], [chunk], real_shape=[real])
                weight = asctile.copy_in(weight_gm, [weight_base + offset], [chunk], real_shape=[real])
                x_f32 = x.to(asctile.float32)
                key_f32 = key.to(asctile.float32)
                acc_x2 = acc_x2 + x_f32 * x_f32
                acc_key2 = acc_key2 + key_f32 * key_f32
                acc_dot = acc_dot + x_f32 * weight * key_f32

            x2_sum = asctile.reduce_sum(acc_x2)
            key2_sum = asctile.reduce_sum(acc_key2)
            dot_sum = asctile.reduce_sum(acc_dot)
            x2_tile = asctile.full([chunk], x2_sum, asctile.float32)
            key2_tile = asctile.full([chunk], key2_sum, asctile.float32)
            dot_tile = asctile.full([chunk], dot_sum, asctile.float32)

            x_rms = asctile.sqrt(x2_tile * inv_dim + epsilon)
            key_rms = asctile.sqrt(key2_tile * inv_dim + epsilon)
            normalized_dot = (dot_tile * inv_sqrt_dim) / (x_rms * key_rms)
            magnitude = asctile.sqrt(asctile.maximum(asctile.abs(normalized_dot), clamp_value))
            signed_root = asctile.where(normalized_dot < 0, -magnitude, magnitude)
            gate = 1.0 / (1.0 + asctile.exp(-signed_root))

            for chunk_idx in asctile.static_range(num_chunks):
                offset = chunk_idx * chunk
                real = chunk if offset + chunk <= dim else dim - offset
                x = asctile.copy_in(x_gm, [x_base + offset], [chunk], real_shape=[real])
                value = asctile.copy_in(value_gm, [value_base + offset], [chunk], real_shape=[real])
                x_f32 = x.to(asctile.float32)
                value_f32 = value.to(asctile.float32)
                out = x_f32 + gate * value_f32
                asctile.copy_out(out.to(asctile.bfloat16), out_gm, [x_base + offset], real_shape=[real])


def shape_contract(x: torch.Tensor):
    if x.ndim < 2:
        raise ValueError("x must have shape [..., hc_mult, dim] with ndim >= 2")
    if x.ndim == 2:
        lead = x.shape[:-1]
        hc_mult = 1
    else:
        lead = x.shape[:-2]
        hc_mult = int(x.shape[-2])
    dim = int(x.shape[-1])
    total_tokens = math.prod(int(size) for size in lead)
    return tuple(lead), hc_mult, dim, total_tokens


def engram_gate_launch_args(x: torch.Tensor, key: torch.Tensor, value: torch.Tensor, weight: torch.Tensor,
                            image_mask: torch.Tensor | None = None, eps: float = EPS, clamp_value: float = CLAMP_VALUE):
    """Validate inputs and prepare kernel arguments plus the output tensor.

    Preparing the arguments and buffers once lets the profiling loop measure only kernel launches.
    """
    lead, hc_mult, dim, total_tokens = shape_contract(x)
    if total_tokens <= 0 or hc_mult <= 0 or dim <= 0:
        raise ValueError("x dimensions must be positive")
    if tuple(key.shape) != tuple(x.shape):
        raise ValueError("key must have the same shape as x")
    if tuple(value.shape) != lead + (dim, ):
        raise ValueError(f"value must have shape {lead + (dim,)}")
    if tuple(weight.shape) != (hc_mult, dim):
        raise ValueError(f"weight must have shape {(hc_mult, dim)}")
    if (x.dtype, key.dtype, value.dtype, weight.dtype) != (torch.bfloat16, torch.bfloat16, torch.bfloat16,
                                                           torch.float32):
        raise TypeError("x, key and value must be bfloat16 and weight must be float32")
    if image_mask is not None and (tuple(image_mask.shape) != lead or image_mask.dtype != torch.bool):
        raise ValueError(f"image_mask must be bool with shape {lead}")

    # The mask ABI is fp32: 0.0 computes the gate, 1.0 passes the residual through.
    mask = torch.zeros(total_tokens, dtype=torch.float32, device=x.device)
    if image_mask is not None:
        mask.copy_(image_mask.reshape(total_tokens).to(device=mask.device, dtype=torch.float32))

    out = torch.empty_like(x)
    x_rows = x.reshape(total_tokens, hc_mult, dim)
    key_rows = key.reshape(total_tokens, hc_mult, dim)
    value_rows = value.reshape(total_tokens, dim)
    out_rows = out.reshape(total_tokens, hc_mult, dim)
    num_rows = total_tokens * hc_mult
    block_num = min(num_rows, MAX_BLOCK_NUM)
    args = (
        x_rows,
        key_rows,
        value_rows,
        weight,
        out_rows,
        mask,
        asctile.ConstExpr(total_tokens),
        asctile.ConstExpr(hc_mult),
        asctile.ConstExpr(dim),
        asctile.ConstExpr(CHUNK),
        1.0 / math.sqrt(dim),
        float(eps),
        float(clamp_value),
    )
    return args, out, block_num


def engram_gate_ref(x: torch.Tensor, key: torch.Tensor, value: torch.Tensor, weight: torch.Tensor,
                    image_mask: torch.Tensor | None = None, eps: float = EPS,
                    clamp_value: float = CLAMP_VALUE) -> torch.Tensor:
    """Independent fp32 reference evaluated from the semantic formula."""
    lead, hc_mult, dim, total_tokens = shape_contract(x)
    x_f32 = x.float().reshape(total_tokens, hc_mult, dim)
    key_f32 = key.float().reshape(total_tokens, hc_mult, dim)
    value_f32 = value.float().reshape(total_tokens, dim).unsqueeze(-2)
    weight_f32 = weight.float()

    x2_sum = (x_f32 * x_f32).sum(-1, keepdim=True)
    key2_sum = (key_f32 * key_f32).sum(-1, keepdim=True)
    dot_sum = (x_f32 * weight_f32 * key_f32).sum(-1, keepdim=True)
    rstd = torch.rsqrt(x2_sum / dim + eps) * torch.rsqrt(key2_sum / dim + eps)
    normalized_dot = dot_sum * rstd / math.sqrt(dim)
    magnitude = torch.sqrt(torch.clamp(normalized_dot.abs(), min=clamp_value))
    signed_root = torch.where(normalized_dot < 0, -magnitude, magnitude)
    gate = torch.sigmoid(signed_root)
    out = (x_f32 + gate * value_f32).to(torch.bfloat16)

    if image_mask is not None:
        out = torch.where(image_mask.reshape(total_tokens, 1, 1), x.reshape(total_tokens, hc_mult, dim), out)
    return out.reshape(x.shape)


@pytest.mark.parametrize("x_shape, mask_mode", [
    pytest.param((8, 64), "half", id="2d"),
    pytest.param((5, 1), "half", id="dim1"),
    pytest.param((4, 4, 5120), "half", id="default_hc4"),
    pytest.param((3, 2, 130), "half", id="tail"),
    pytest.param((2, 3, 2, 17), "half", id="leading_dims"),
    pytest.param((2, 2, 1, 96), "all", id="all_masked"),
    pytest.param((128, 4, 64), "half", id="grid_stride"),
])
def test_engram_gate(profiler, runs, compile_only, x_shape, mask_mode):
    lead, hc_mult, dim, total_tokens = shape_contract(torch.empty(x_shape, dtype=torch.bfloat16))
    x = torch.randn(x_shape, dtype=torch.bfloat16)
    key = torch.randn(x_shape, dtype=torch.bfloat16)
    value = torch.randn(lead + (dim, ), dtype=torch.bfloat16)
    weight = torch.randn(hc_mult, dim, dtype=torch.float32)
    if mask_mode == "all":
        image_mask = torch.ones(lead, dtype=torch.bool)
    else:
        image_mask = torch.rand(lead) < 0.5

    args, out, block_num = engram_gate_launch_args(x, key, value, weight, image_mask=image_mask)
    with profiler.profile():
        for run_idx in range(runs):
            engram_gate_kernel[block_num](*args)
    if compile_only:
        return

    expected = engram_gate_ref(x, key, value, weight, image_mask=image_mask)
    torch.testing.assert_close(out, expected, atol=EPS, rtol=EPS)
    assert torch.equal(out[image_mask], x[image_mask]), "masked tokens must pass the residual through unchanged"
