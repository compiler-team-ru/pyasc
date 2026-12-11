# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Solve driver: the Python side of the ``ScheduleOOOExecution`` pass contract.

The C++ pass extracts a scheduling problem (task features + dependency graph)
from the marked IR and calls back into Python with the bound contract
objects (``ScheduleProblem`` and friends, pybind11 instance fields). This
module turns that problem into a concrete one for :func:`solve_loop`: task
costs come from the analytic cost model, same-pipe exclusivity pairs and
per-scope memory knapsacks are derived here, and the result is returned as
a ``ScheduleSolution`` object.
"""

from __future__ import annotations

import os
import sys

from typing import Callable, List, Sequence, Tuple

from asc._C.libpyasc import asctile, ir

from .cost_model import PIPE_BITS, LatencyParams, TaskFeatures, estimate, params_for_arch
from .solver import solve_loop

# The solve contract of OOOScheduler.h, bound by the pybind11 passes module.
ScheduleBuffer = asctile.passes.asctile.ScheduleBuffer
ScheduleDep = asctile.passes.asctile.ScheduleDep
ScheduleProblem = asctile.passes.asctile.ScheduleProblem
ScheduleSolution = asctile.passes.asctile.ScheduleSolution
ScheduleTask = asctile.passes.asctile.ScheduleTask
Pipe = ir.Pipe
TensorLocation = asctile.ir.asctile_TensorLocation


def make_solve_callback(arch: str, num_stages: int = 8,
                        reuse_alloc: bool = False) -> Callable[[ScheduleProblem], ScheduleSolution]:
    """Build the ``ScheduleOOOExecution`` pass callback for one architecture.

    Parameters
    ----------
    arch:
        Architecture key of the cost model (``"c310"``/``"c220"``).
    num_stages:
        Maximum ring depth offered to the solver.
    reuse_alloc:
        Whether allocation reuse is enabled. When enabled,
        ``ReuseTensorAllocation`` runs after unrolling, allowing single-version
        L0 scratch clones to be packed.
    """
    params = params_for_arch(arch)

    def callback(problem: ScheduleProblem) -> ScheduleSolution:
        task_features = [to_features(task) for task in problem.tasks]
        latencies, iis = estimate_costs(task_features, params)
        resource_flags = [PIPE_BITS[task.pipe] for task in problem.tasks]
        data_deps = [(dep.from_task, dep.to_task, dep.distance, latencies[dep.from_task]) for dep in problem.data_deps]
        resource_deps = same_pipe_pairs(resource_flags)
        buffers = problem.buffers
        buffer_sizes = [int(buffer.size_bytes) for buffer in buffers]
        # L0A/L0B operands are single-version scratch. With post-unroll allocation reuse their
        # clones are packed by lifetime; without it keep the conservative
        # shared-unroll model and its sequential fallback.
        fixed_buffers = [
            index for index, buffer in enumerate(buffers) if reuse_alloc and buffer.location in ("L0A", "L0B")
        ]
        memory_constraints = memory_groups(buffers, params, fixed_buffers)

        # A user unroll_factor caps the ring depth (ScheduleOOOExecution forwards it
        # as num_stages); -1 keeps the configured default.
        effective_stages = min(num_stages, problem.num_stages) if problem.num_stages > 0 else num_stages

        solved = solve_loop(
            num_stages=effective_stages,
            latencies=latencies,
            iis=iis,
            resource_flags=resource_flags,
            data_deps=data_deps,
            resource_deps=resource_deps,
            buffer_sizes=buffer_sizes,
            memory_groups=memory_constraints,
            fixed_buffers=fixed_buffers,
        )
        ii = max(solved.ii, 1)
        stages = [start // ii for start in solved.start_times]
        phases = [start % ii for start in solved.start_times]
        if os.environ.get("PYASC_SCHEDULE_VERBOSE"):
            print(
                f"[auto-schedule] tasks={len(task_features)} ii={ii} num_stages={effective_stages}"
                f" depths={list(solved.buffer_versions)}", file=sys.stderr)
            for task, start, latency in zip(task_features, solved.start_times, latencies):
                subs = f" sub_ops={len(task.sub_ops)} trips={task.trips}" if task.sub_ops else ""
                print(
                    f"[auto-schedule] start={start:4d} lat={latency:4d} {str(task.pipe):7s} {task.op:14s}"
                    f" tile_size={task.tile_size} {task.src_loc}->{task.dst_loc}{subs}", file=sys.stderr)
        solution = ScheduleSolution()
        solution.ii = ii
        solution.stages = stages
        solution.phases = phases
        solution.depths = list(solved.buffer_versions)
        return solution

    return callback


def to_features(task: ScheduleTask) -> TaskFeatures:
    sub_ops = tuple(to_features(sub) for sub in task.sub_ops)
    return TaskFeatures(
        task_id=int(task.task_id),
        op=str(task.op),
        pipe=task.pipe,
        tile_size=int(task.tile_size),
        src_loc=task.src_loc,
        dst_loc=task.dst_loc,
        dtype=task.dtype,
        hf32=bool(task.hf32),
        sub_ops=sub_ops,
        trips=int(task.trips),
    )


def estimate_costs(tasks: Sequence[TaskFeatures], params: LatencyParams) -> Tuple[List[int], List[int]]:
    latencies: List[int] = []
    iis: List[int] = []
    for task in tasks:
        try:
            cost = estimate(task, params)
        except ValueError as error:
            raise RuntimeError(f"auto-schedule cost model gap for '{task.op}' on {task.pipe}: {error}") from error
        latencies.append(max(cost.latency, 1))
        iis.append(max(cost.ii, 1))
    return latencies, iis


def same_pipe_pairs(resource_flags: Sequence[int]) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for i in range(len(resource_flags)):
        for j in range(i + 1, len(resource_flags)):
            if resource_flags[i] & resource_flags[j]:
                pairs.append((i, j))
    return pairs


def memory_groups(buffers: Sequence[ScheduleBuffer], params: LatencyParams,
                  fixed_buffers: Sequence[int] = ()) -> List[List[int]]:
    fixed = set(fixed_buffers)
    groups: List[List[int]] = []
    for location, capacity_attr in SCOPE_CAPACITIES.items():
        members = [index for index, buffer in enumerate(buffers) if buffer.location == location]
        if members:
            capacity = getattr(params, capacity_attr)
            # Unrolling an unknown trip count emits an epilogue loop that
            # clones one extra slot of every ring buffer; reserve it so the
            # ring cannot overflow the scope. Fixed single-version scratch is
            # packed by ReuseTensorAllocation and needs no epilogue reserve.
            capacity -= sum(buffers[index].size_bytes for index in members if index not in fixed)
            groups.append([capacity] + members)
    return groups


# On-chip capacity (bytes) of every multi-bufferable scope.
SCOPE_CAPACITIES = {
    "UB": "ub_capacity",
    "L1": "l1_capacity",
    "L0A": "l0a_capacity",
    "L0B": "l0b_capacity",
    "L0C": "l0c_capacity",
}
