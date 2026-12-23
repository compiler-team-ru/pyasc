# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import torch


def assert_close(a, b, atol=None, rtol=None):
    if a.element_size() == 1 and a.is_floating_point():
        torch.testing.assert_close(a.to(torch.float32), b.to(torch.float32), atol=atol, rtol=rtol)
    else:
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def pack_fp4(input):
    y = input.shape[0]
    x = input.shape[1]
    flat = input.flatten()
    high = flat[::2].view(torch.uint8)
    low = flat[1::2].view(torch.uint8)
    combined = (low & 0x0F) << 4 | (high & 0x0F)
    result = combined.reshape(y, x // 2)
    return result.view(torch.float4_e2m1fn_x2)


float4_e2m1fn_values = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def fp4_to_float(tensor):
    result = torch.empty(tensor.shape, dtype=torch.float32)
    count = math.prod(tensor.shape)
    tensor_flat = tensor.reshape(count).view(torch.uint8)
    result_flat = result.reshape(count)
    for i in range(count):
        result_flat[i] = float4_e2m1fn_values[tensor_flat[i]]
    return result


def fp4x2_to_float(tensor):
    result_shape = list(tensor.shape)
    result_shape[-1] *= 2
    result = torch.empty(result_shape, dtype=torch.float32)
    count = math.prod(tensor.shape)

    tensor_flat = tensor.reshape(count).view(torch.uint8)
    result_flat = result.reshape(count * 2)
    for i in range(count):
        result_flat[i * 2] = float4_e2m1fn_values[tensor_flat[i] % 16]
        result_flat[i * 2 + 1] = float4_e2m1fn_values[tensor_flat[i] // 16]
    return result
