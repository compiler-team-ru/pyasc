# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Z3-based modulo scheduler for the AscTile auto-scheduler.

This module implements modulo scheduling: every task start time is
``k * II + r`` (stage ``k``, phase ``r < II``); the minimal initiation interval
is found by binary search; per-buffer ring depths are decision variables under
per-scope memory capacity constraints.

Determinism: every solve runs in a private ``z3.Context`` with a fixed random
seed and under a global lock (Z3 is not thread-safe), so identical inputs
produce bit-identical schedules across runs.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import List, Optional, Sequence, Tuple

try:
    import z3

    Z3_AVAILABLE = True
except ImportError:
    Z3_AVAILABLE = False

# Determinism knobs for reproducible schedules.
Z3_SEED = 42
Z3_RLIMIT = 1000000

z3_lock = threading.Lock()


class Z3UnavailableError(RuntimeError):
    """Raised when the z3-solver package is not installed."""


class InfeasibleScheduleError(RuntimeError):
    """Raised when no feasible schedule exists for the given constraints."""


@dataclass(frozen=True)
class LoopSchedule:
    """Solution of one loop-scheduling problem."""

    start_times: List[int]
    """Absolute start time (``k * II + r``) of each task."""

    buffer_versions: List[int]
    """Ring depth of each automatic buffer."""

    ii: int
    """The minimal initiation interval found."""


def solve_loop(
        num_stages: int,
        latencies: Sequence[int],
        iis: Sequence[int],
        resource_flags: Sequence[int],
        data_deps: Sequence[Tuple[int, int, int, int]],
        resource_deps: Sequence[Tuple[int, int]],
        buffer_sizes: Sequence[int],
        memory_groups: Sequence[Sequence[int]],
        enable_offset: bool = True,
        fixed_buffers: Sequence[int] = (),
) -> LoopSchedule:
    """Solve one loop body with modulo, stage, and storage constraints.

    Parameters
    ----------
    num_stages:
        Maximum number of physical versions available to automatic buffers.
    latencies:
        Execution latency of each task in cycles.
    iis:
        Minimum issue interval of each task in cycles.
    resource_flags:
        Resource pipe mask per task (``pipe_mte1=1, pipe_mte2=2, pipe_mte3=4,
        pipe_m=8, pipe_v=16, pipe_fix=32, pipe_s=64``).
    data_deps:
        Directed ``(u, v, distance, latency)`` constraints: task ``v`` starts
        at least ``latency`` cycles after task ``u`` of the iteration ``distance``
        later. A negative distance ``-(b + 1)`` introduces the version variable
        of automatic buffer ``b`` in place of the fixed distance.
    resource_deps:
        Unordered task pairs that cannot issue concurrently on one pipe.
    buffer_sizes:
        Bytes occupied by one version of each automatic buffer.
    memory_groups:
        ``[capacity, buffer_index, ...]`` per memory scope.
    enable_offset:
        When ``False``, all tasks sharing a pipe must fit within one II window.
        When ``True`` (the AscTile default), tasks on
        one pipe may spread across pipeline stages, which is what enables
        cross-iteration overlap for pipes used at both ends of the dependency
        chain (e.g. MTE2 loads and MTE3 stores of one body).
    fixed_buffers:
        Automatic-buffer indices pinned to one physical version. These model
        single-version L0 scratch whose unrolled clones are subsequently packed
        by allocation reuse. Only the remaining ring buffers participate in the
        shared-max-depth and epilogue worst-case capacity constraints.

    Returns
    -------
    LoopSchedule
    """
    if not Z3_AVAILABLE:
        raise Z3UnavailableError(
            'z3 package is required for an out-of-order execution scheduler; it can be installed with '
            '"python -m pip install z3-solver"')
    n = len(latencies)
    if n == 0:
        raise InfeasibleScheduleError("cannot schedule an empty task list")

    with z3_lock:
        # A private context isolates this solve from accumulated global Z3
        # state and keeps results deterministic across repeated solves.
        ctx = z3.Context()
        ii_lower = max(iis) if iis else 1
        ii_upper = max(sum(latencies), sum(iis)) + 1
        best: Optional[Tuple[List[int], List[int], int]] = None
        while ii_lower < ii_upper:
            ii_mid = (ii_lower + ii_upper) // 2
            solution = solve_for_ii(ii_mid, num_stages, latencies, iis, resource_flags, data_deps, resource_deps,
                                    buffer_sizes, memory_groups, enable_offset, fixed_buffers, ctx)
            if solution is None:
                ii_lower = ii_mid + 1
            else:
                best = solution
                ii_upper = ii_mid
        if best is None:
            # No pipelined schedule is feasible: fall back to a sequential
            # schedule (all tasks in program order, one buffer version).
            start_times = sequential_start_times(latencies)
            return LoopSchedule(start_times, [1] * len(buffer_sizes), max(sum(latencies), 1))
        start_times, buffer_versions, minimal_ii = best
        return LoopSchedule(start_times, buffer_versions, minimal_ii)


def sequential_start_times(latencies: Sequence[int]) -> List[int]:
    start_times = [0] * len(latencies)
    for i in range(1, len(latencies)):
        start_times[i] = start_times[i - 1] + latencies[i - 1]
    return start_times


def solve_for_ii(
    ii: int,
    num_stages: int,
    latencies: Sequence[int],
    iis: Sequence[int],
    resource_flags: Sequence[int],
    data_deps: Sequence[Tuple[int, int, int, int]],
    resource_deps: Sequence[Tuple[int, int]],
    buffer_sizes: Sequence[int],
    memory_groups: Sequence[Sequence[int]],
    enable_offset: bool,
    fixed_buffers: Sequence[int],
    ctx: z3.Context,
) -> Optional[Tuple[List[int], List[int], int]]:
    """Feasibility check for one candidate II; returns the solution or ``None``."""
    n = len(latencies)
    solver = z3.Solver(ctx=ctx)
    solver.set("random_seed", Z3_SEED)
    solver.set("rlimit", Z3_RLIMIT)

    k_vars = [z3.Int(f"k_{i}", ctx) for i in range(n)]
    r_vars = [z3.Int(f"r_{i}", ctx) for i in range(n)]
    start_vars = [k_vars[i] * ii + r_vars[i] for i in range(n)]
    for i in range(n):
        solver.add(k_vars[i] >= 0)
        solver.add(r_vars[i] >= 0)
        solver.add(r_vars[i] < ii)

    # Automatic buffer version variables and the per-scope capacity knapsack.
    fixed = set(fixed_buffers)
    buffer_vars = [z3.Int(f"buf_{i}", ctx) for i in range(len(buffer_sizes))]
    for index, var in enumerate(buffer_vars):
        solver.add(var == 1 if index in fixed else var >= 1)
        solver.add(var <= num_stages)
    # The materialization stage unrolls the loop once by the maximum ring
    # depth, so every multi-buffered scope holds `max_depth` slots of every
    # non-fixed member buffer plus one epilogue slot each (already reserved in
    # the capacities). Fixed single-version scratch is packed by allocation
    # reuse and does not scale with that ring depth.
    max_depth = z3.Int("max_depth", ctx)
    solver.add(max_depth >= 1)
    solver.add(max_depth <= num_stages)
    for index, var in enumerate(buffer_vars):
        if index not in fixed:
            solver.add(max_depth >= var)
    for group in memory_groups:
        capacity = group[0]
        members = list(group[1:])
        if members:
            solver.add(z3.Sum([buffer_vars[i] * buffer_sizes[i] for i in members]) <= capacity)
            ring_members = [i for i in members if i not in fixed]
            fixed_size = sum(buffer_sizes[i] for i in members if i in fixed)
            if ring_members:
                solver.add(max_depth * sum(buffer_sizes[i] for i in ring_members) + fixed_size <= capacity)

    # Data dependencies with distance: register-carried deps (distance >= 0)
    # order the same-iteration producer completion before the consumer start;
    # buffer-carried deps (negative distance) are cross-iteration release
    # hazards, where the ring depth must cover the full slot lifetime from
    # the producer's start to the next writer's start.
    for u, v, distance, latency in data_deps:
        if distance >= 0:
            solver.add(start_vars[v] - start_vars[u] >= latency - ii * distance)
        else:
            buffer_id = -distance - 1
            solver.add(start_vars[v] - start_vars[u] >= latency - ii * buffer_vars[buffer_id])

    # Same-pipe exclusivity with modulo wrap-around: the chosen order protects
    # both the forward hand-off and the wrap-around hand-off.
    for i, j in resource_deps:
        if i >= j:
            continue
        o_ij = z3.Bool(f"O_{i}_{j}", ctx)
        solver.add(z3.Implies(o_ij, r_vars[j] - r_vars[i] >= iis[i]))
        solver.add(z3.Implies(o_ij, r_vars[i] - r_vars[j] + ii >= iis[j]))
        solver.add(z3.Implies(z3.Not(o_ij), r_vars[i] - r_vars[j] >= iis[j]))
        solver.add(z3.Implies(z3.Not(o_ij), r_vars[j] - r_vars[i] + ii >= iis[i]))

    if not enable_offset:
        # Every pipe's tasks must span less than one II window.
        for bit in (1, 2, 4, 8, 16, 32, 64):
            group = [i for i in range(n) if resource_flags[i] & bit]
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    solver.add(start_vars[group[a]] - start_vars[group[b]] < ii)
                    solver.add(start_vars[group[b]] - start_vars[group[a]] < ii)

    if solver.check() != z3.sat:
        return None
    model = solver.model()
    k_values = [model.eval(k_vars[i]).as_long() for i in range(n)]
    r_values = [model.eval(r_vars[i]).as_long() for i in range(n)]
    buffer_versions = [model.eval(var).as_long() for var in buffer_vars]
    # Normalize so the earliest stage is zero.
    offset = min(k_values)
    start_times = [(k_values[i] - offset) * ii + r_values[i] for i in range(n)]
    return start_times, buffer_versions, ii
