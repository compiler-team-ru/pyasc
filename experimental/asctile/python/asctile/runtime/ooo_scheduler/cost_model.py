# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from asc._C.libpyasc import asctile, ir

Pipe = ir.Pipe
TensorLocation = asctile.ir.asctile_TensorLocation


@dataclass(frozen=True)
class LatencyParams:
    """Hardware cost parameters of one Ascend architecture."""

    # Cube (matmul): completion overhead and throughput in MACs/cycle.
    cube_base_latency: int = 8
    cube_throughput_fp16: int = 8192
    cube_throughput_bf16: int = 8192
    cube_throughput_fp32: int = 512
    cube_throughput_hf32: int = 4096
    cube_throughput_fp8: int = 16384
    # int8 cube MACs issue at the fp8 rate on C310/C220.
    cube_throughput_int8: int = 16384
    cube_min_ii: int = 1

    # Vector ALU throughput in elements/cycle per op class.
    vec_add_throughput: int = 51
    vec_mul_throughput: int = 51
    vec_div_throughput: int = 13
    vec_cmp_throughput: int = 51
    vec_logic_throughput: int = 51
    vec_special_func_throughput: int = 8
    vec_default_throughput: int = 16
    vec_base_latency: int = 4

    # Scalar pipe.
    scalar_latency: int = 1
    scalar_ii: int = 1

    # MTE2: GM -> UB / GM -> L1 (AIV load path; on the AIC it serves L1).
    mte2_gm_to_ub_base_latency: int = 90
    mte2_gm_to_ub_bandwidth: int = 100
    mte2_gm_to_ub_min_ii: int = 13
    mte2_gm_to_l1_base_latency: int = 190
    mte2_gm_to_l1_min_ii: int = 64

    # MTE3: UB -> GM (store path).
    mte3_ub_to_gm_base_latency: int = 180
    mte3_ub_to_gm_bandwidth: int = 115
    mte3_ub_to_gm_min_ii: int = 10

    # MTE1: L1 -> L0A/L0B (cube operand staging).
    mte1_base_latency: int = 5
    mte1_issue_overhead: int = 3
    l1_to_l0_bandwidth: int = 256

    # Fixpipe: L0C -> UB/GM.
    fixpipe_base_latency: int = 58
    fixpipe_l0c_to_gm_base_latency: int = 200
    fixpipe_bandwidth: int = 128

    # On-chip memory capacities in bytes (for the solver knapsack).
    ub_capacity: int = 248 * 1024
    l1_capacity: int = 512 * 1024
    l0c_capacity: int = 256 * 1024
    l0a_capacity: int = 64 * 1024
    l0b_capacity: int = 64 * 1024

    @staticmethod
    def c310() -> "LatencyParams":
        """Calibrated Ascend 950PR (C310, A5) parameters."""
        return LatencyParams()

    @staticmethod
    def c220() -> "LatencyParams":
        """Ascend 910B/C (C220, A2/A3) parameters — initial estimates, to be calibrated."""
        return LatencyParams(
            cube_base_latency=16,
            cube_throughput_fp16=4096,
            cube_throughput_bf16=4096,
            cube_throughput_fp32=256,
            cube_throughput_hf32=2048,
            cube_throughput_fp8=8192,
            cube_throughput_int8=8192,
            vec_add_throughput=32,
            vec_mul_throughput=32,
            vec_div_throughput=8,
            vec_cmp_throughput=32,
            vec_logic_throughput=32,
            vec_special_func_throughput=4,
            mte2_gm_to_ub_base_latency=120,
            mte2_gm_to_ub_bandwidth=64,
            mte2_gm_to_ub_min_ii=16,
            mte2_gm_to_l1_base_latency=220,
            mte2_gm_to_l1_min_ii=64,
            mte3_ub_to_gm_base_latency=200,
            mte3_ub_to_gm_bandwidth=64,
            mte3_ub_to_gm_min_ii=12,
            ub_capacity=232 * 1024,
            l1_capacity=512 * 1024,
        )


@dataclass(frozen=True)
class TaskFeatures:
    """Features of one schedulable task, extracted from asctile-dialect IR.

    The schema is the C++-to-Python contract of the ``MarkScheduleTask`` pass;
    typed fields cross the boundary through their pybind11 registrations.
    """

    task_id: int
    op: str
    """Operation family: ``load``, ``store``, ``copy``, ``matmul``, ``matmul_acc``, ``elementwise``,
    ``reduce``, ``softmax``, ``norm``, ``cast``, ``fixpipe_store``, ``scalar``, ``group``, ``other``."""

    pipe: Pipe
    """Resource pipe (the ``ascendc::Pipe`` enum value)."""

    tile_size: int = 0
    """Number of elements transferred or computed; for matmul the work ``m*n*k``
    (the cost model prices ``2*tile_size`` MAC operations)."""

    src_loc: Optional[TensorLocation] = None
    """Source location; ``None`` on the GM side of a load (op-implied) and for compute tasks."""

    dst_loc: Optional[TensorLocation] = None
    """Destination location; ``None`` on the GM side of a store and for compute."""

    dtype: Optional[ir.Type] = None
    """MLIR element type of the task tile; ``None`` when the serialized feature is unset."""

    hf32: bool = False
    """The hf32 matmul parameter: fp32 inputs rounded to HF32, priced at the HF32 MAC rate."""

    sub_ops: Tuple[TaskFeatures, ...] = ()
    """Sub-task features of an aggregated construct (``op == "group"``): a leaf
    loop scheduled as one atomic task."""

    trips: int = 1
    """Iterations of the aggregated construct (the leaf-loop trip count). The
    aggregate latency is ``trips * sum(sub latencies)``."""


@dataclass(frozen=True)
class TaskCost:
    """Estimated cost of one task."""

    latency: int
    """Completion latency in cycles."""

    ii: int
    """Minimum issue interval in cycles."""


# Pipe-bit encoding shared with the solver, keyed by the ascendc::Pipe enum values.
PIPE_BITS: Dict[Pipe, int] = {
    Pipe.PIPE_MTE1: 1,
    Pipe.PIPE_MTE2: 2,
    Pipe.PIPE_MTE3: 4,
    Pipe.PIPE_M: 8,
    Pipe.PIPE_V: 16,
    Pipe.PIPE_FIX: 32,
    Pipe.PIPE_S: 64,
}

VEC_THROUGHPUT_BY_OP: Dict[str, str] = {
    "add": "vec_add_throughput",
    "sub": "vec_add_throughput",
    "mul": "vec_mul_throughput",
    "div": "vec_div_throughput",
    "minimum": "vec_add_throughput",
    "maximum": "vec_add_throughput",
    "equal": "vec_cmp_throughput",
    "not_equal": "vec_cmp_throughput",
    "greater": "vec_cmp_throughput",
    "less": "vec_cmp_throughput",
    "cmp": "vec_cmp_throughput",
    "bitwise_and": "vec_logic_throughput",
    "bitwise_or": "vec_logic_throughput",
    "bitwise_xor": "vec_logic_throughput",
    "relu": "vec_add_throughput",
    "exp": "vec_special_func_throughput",
    "log": "vec_special_func_throughput",
    "sqrt": "vec_special_func_throughput",
    "rsqrt": "vec_special_func_throughput",
    "tanh": "vec_special_func_throughput",
    "erf": "vec_special_func_throughput",
    "elementwise": "vec_default_throughput",
}

# Reduction/norm throughput relative to the plain ALU class (multi-pass).
REDUCE_SLOWDOWN = 2
NORM_SLOWDOWN = 4


def get_transfer_bytes(tile_size: int, dtype: Optional[ir.Type]) -> int:
    if dtype is None:
        raise ValueError("missing transfer dtype")
    return tile_size * dtype.get_int_or_float_bit_width() // 8


def estimate_transfer(features: TaskFeatures, params: LatencyParams) -> TaskCost:
    # GM is not stored in the features: the operation kind implies it
    # (load: GM -> dst, store/fixpipe_store: src -> GM).
    src = features.src_loc.name if features.src_loc is not None else ("GM" if features.op == "load" else "")
    dst = features.dst_loc.name if features.dst_loc is not None else ("GM" if features.op in ("store",
                                                                                              "fixpipe_store") else "")
    path = f"{src}->{dst}"
    size = get_transfer_bytes(features.tile_size, features.dtype)
    if path == "GM->UB":
        return TaskCost(
            params.mte2_gm_to_ub_base_latency +
            (size + params.mte2_gm_to_ub_bandwidth - 1) // params.mte2_gm_to_ub_bandwidth, params.mte2_gm_to_ub_min_ii)
    if path == "GM->L1":
        return TaskCost(params.mte2_gm_to_l1_base_latency, params.mte2_gm_to_l1_min_ii)
    if path == "UB->GM":
        return TaskCost(
            params.mte3_ub_to_gm_base_latency +
            (size + params.mte3_ub_to_gm_bandwidth - 1) // params.mte3_ub_to_gm_bandwidth, params.mte3_ub_to_gm_min_ii)
    if path in ("L1->L0A", "L1->L0B", "L1->BT"):
        transfer = (size + params.l1_to_l0_bandwidth - 1) // params.l1_to_l0_bandwidth
        return TaskCost(params.mte1_base_latency + transfer, params.mte1_issue_overhead)
    if path in ("L0C->UB", "L0C->GM"):
        base = params.fixpipe_l0c_to_gm_base_latency if path == "L0C->GM" else params.fixpipe_base_latency
        return TaskCost(base + (size + params.fixpipe_bandwidth - 1) // params.fixpipe_bandwidth, 2)
    if path == "UB->L1":
        return TaskCost(params.mte2_gm_to_ub_base_latency // 2 + size // params.mte2_gm_to_ub_bandwidth,
                        params.mte2_gm_to_ub_min_ii)
    raise ValueError(f"unknown transfer path: {path}")


def estimate_matmul(features: TaskFeatures, params: LatencyParams) -> TaskCost:
    dtype_name = features.dtype.get_py_name() if features.dtype is not None else None
    if features.hf32 and dtype_name == "float32":
        # hf32 is a matmul parameter (fp32 inputs rounded to HF32), not a dtype.
        throughput = params.cube_throughput_hf32
    else:
        throughput = {
            "float16": params.cube_throughput_fp16,
            "bfloat16": params.cube_throughput_bf16,
            "float32": params.cube_throughput_fp32,
            "float8_e5m2": params.cube_throughput_fp8,
            "float8_e4m3fn": params.cube_throughput_fp8,
            "int8": params.cube_throughput_int8,
        }.get(dtype_name, 0)
    if throughput <= 0:
        raise ValueError(f"unsupported matmul dtype: {features.dtype}")
    return TaskCost(params.cube_base_latency + (2 * features.tile_size + throughput - 1) // throughput,
                    params.cube_min_ii)


def estimate_vector(features: TaskFeatures, params: LatencyParams) -> TaskCost:
    attr = VEC_THROUGHPUT_BY_OP.get(features.op)
    slowdown = 1
    if attr is None:
        if features.op == "reduce":
            attr, slowdown = "vec_add_throughput", REDUCE_SLOWDOWN
        elif features.op in ("softmax", "norm"):
            attr, slowdown = "vec_special_func_throughput", NORM_SLOWDOWN
        else:
            attr = "vec_default_throughput"
    throughput = max(getattr(params, attr) // slowdown, 1)
    return TaskCost(params.vec_base_latency + (features.tile_size + throughput - 1) // throughput, 1)


def estimate(features: TaskFeatures, params: Optional[LatencyParams] = None) -> TaskCost:
    """Estimate ``(latency, ii)`` of one task.

    An aggregated construct (``op == "group"``) costs the serial sum of its
    serialized sub-tasks scaled by the trip count — a conservative estimate
    that does not model sub-pipe overlap inside the construct.

    Raises ``ValueError`` for task kinds outside the model; the caller is
    expected to exclude such loops from auto-scheduling (fallback path).
    """
    if params is None:
        params = LatencyParams()
    if features.sub_ops:
        sub_costs = [estimate(sub, params) for sub in features.sub_ops]
        latency = features.trips * sum(max(cost.latency, 1) for cost in sub_costs)
        ii = max((max(cost.ii, 1) for cost in sub_costs), default=1)
        return TaskCost(max(latency, 1), ii)
    if features.pipe in (Pipe.PIPE_MTE1, Pipe.PIPE_MTE2, Pipe.PIPE_MTE3, Pipe.PIPE_FIX):
        return estimate_transfer(features, params)
    if features.pipe == Pipe.PIPE_M:
        return estimate_matmul(features, params)
    if features.pipe == Pipe.PIPE_V:
        return estimate_vector(features, params)
    if features.pipe == Pipe.PIPE_S:
        return TaskCost(params.scalar_latency, params.scalar_ii)
    raise ValueError(f"unknown pipe: {features.pipe}")


ARCH_PARAMS: Dict[str, LatencyParams] = {
    "c310": LatencyParams.c310(),
    "c220": LatencyParams.c220(),
}


def params_for_arch(arch: str) -> LatencyParams:
    """Return the calibrated parameters for an architecture (``c220``/``c310``)."""
    key = arch.lower()
    if key not in ARCH_PARAMS:
        raise ValueError(f"no cost model parameters for architecture: {arch}")
    return ARCH_PARAMS[key]
