# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental.asctile.runtime.ooo_scheduler.cost_model import (Pipe, TaskFeatures, TensorLocation, estimate,
                                                                       params_for_arch)
import pytest


class TestLatencyParams:

    def test_arch_lookup(self):
        assert params_for_arch("c310").cube_throughput_fp16 == 8192
        assert params_for_arch("C220").cube_throughput_fp16 == 4096

    def test_unknown_arch(self):
        with pytest.raises(ValueError, match="no cost model parameters"):
            params_for_arch("c999")


class TestTransferEstimates:

    def test_gm_to_ub_load(self, builder):
        # 128 f32 = 512 B over 100 B/cycle: base 90 + 6 = 96 cycles, II 13 (C310).
        cost = estimate(
            TaskFeatures(0, "load", Pipe.PIPE_MTE2, tile_size=128, dtype=builder.get_f32_type(),
                         dst_loc=TensorLocation.UB))
        assert cost.latency == 96
        assert cost.ii == 13

    def test_ub_to_gm_store(self, builder):
        # 128 f32 = 512 B over 115 B/cycle: base 180 + 5 = 185 cycles, II 10 (C310).
        cost = estimate(
            TaskFeatures(1, "store", Pipe.PIPE_MTE3, tile_size=128, dtype=builder.get_f32_type(),
                         src_loc=TensorLocation.UB))
        assert cost.latency == 185
        assert cost.ii == 10

    def test_l1_to_l0a_copy(self, builder):
        # 16x16 f16 = 512 B over 256 B/cycle: base 5 + 2 = 7 cycles (C310).
        cost = estimate(
            TaskFeatures(2, "copy", Pipe.PIPE_MTE1, tile_size=256, dtype=builder.get_f16_type(),
                         src_loc=TensorLocation.L1, dst_loc=TensorLocation.L0A))
        assert cost.latency == 7

    def test_gm_to_l1_cube_staging(self, builder):
        cost = estimate(
            TaskFeatures(3, "load", Pipe.PIPE_MTE2, tile_size=1024, dtype=builder.get_f16_type(),
                         dst_loc=TensorLocation.L1))
        assert cost.latency == 190
        assert cost.ii == 64

    def test_unknown_path_raises(self, builder):
        with pytest.raises(ValueError, match="unknown transfer path"):
            estimate(
                TaskFeatures(4, "copy", Pipe.PIPE_MTE2, dtype=builder.get_f32_type(), src_loc=TensorLocation.BT,
                             dst_loc=TensorLocation.UB))


class TestComputeEstimates:

    def test_matmul_fp16(self, builder):
        # 128x128x128 MACs: 2*2^21 ops / 8192 per cycle = 512 + base 8 = 520 (C310).
        cost = estimate(TaskFeatures(5, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_f16_type()))
        assert cost.latency == 520
        assert cost.ii == 1

    def test_matmul_fp8(self, builder):
        # fp8 cube MACs issue at 16384/cycle (C310): 2*2^21 / 16384 = 256 + 8.
        cost = estimate(TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_f8e5m2_type()))
        assert cost.latency == 264
        assert cost.ii == 1

    def test_matmul_int8(self, builder):
        # int8 uses the fp8 cube rate; on C220 (8192/cycle) it is twice slower.
        cost = estimate(TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_i8_type()))
        assert cost.latency == 264
        c220 = estimate(TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_i8_type()),
                        params_for_arch("c220"))
        assert c220.latency == 528

    def test_matmul_hf32(self, builder):
        # hf32 is a matmul parameter, not a dtype: the task keeps the f32
        # element type and is priced at the HF32 MAC rate (4096 vs 512).
        plain = estimate(TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_f32_type()))
        hf32 = estimate(
            TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_f32_type(), hf32=True))
        assert plain.latency == 8 + 2 * 128**3 // 512
        assert hf32.latency == 8 + 2 * 128**3 // 4096

    def test_matmul_unsupported_dtype(self, builder):
        with pytest.raises(ValueError, match="unsupported matmul dtype"):
            estimate(TaskFeatures(6, "matmul", Pipe.PIPE_M, tile_size=512, dtype=builder.get_f64_type()))

    def test_vector_add(self):
        # 128 elements / 51 per cycle: 4 + 3 = 7 cycles (C310).
        cost = estimate(TaskFeatures(7, "add", Pipe.PIPE_V, tile_size=128))
        assert cost.latency == 7

    def test_vector_exp(self):
        # Special functions: 128 / 8 = 16 + base 4 = 20 cycles (C310).
        cost = estimate(TaskFeatures(8, "exp", Pipe.PIPE_V, tile_size=128))
        assert cost.latency == 20

    def test_reduce_slowdown(self):
        plain = estimate(TaskFeatures(9, "add", Pipe.PIPE_V, tile_size=128))
        reduce_cost = estimate(TaskFeatures(10, "reduce", Pipe.PIPE_V, tile_size=128))
        assert reduce_cost.latency > plain.latency

    def test_scalar(self):
        cost = estimate(TaskFeatures(11, "scalar", Pipe.PIPE_S))
        assert cost.latency == 1


class TestArchDifference:

    def test_c220_slower_than_c310(self, builder):
        load = TaskFeatures(12, "load", Pipe.PIPE_MTE2, tile_size=128, dtype=builder.get_f32_type(),
                            dst_loc=TensorLocation.UB)
        assert estimate(load, params_for_arch("c220")).latency > estimate(load, params_for_arch("c310")).latency
        matmul = TaskFeatures(13, "matmul", Pipe.PIPE_M, tile_size=128**3, dtype=builder.get_f16_type())
        assert estimate(matmul, params_for_arch("c220")).latency > estimate(matmul, params_for_arch("c310")).latency
