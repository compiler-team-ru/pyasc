# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental.asctile.runtime.ooo_scheduler.cost_model import params_for_arch
from asc.experimental.asctile.runtime.ooo_scheduler.driver import memory_groups
from asc.experimental.asctile.runtime.ooo_scheduler.solver import InfeasibleScheduleError, solve_loop
from .helper import make_buffer, requires_z3
import pytest

pytestmark = requires_z3

MTE3, VECTOR = 4, 16
LAT_LOAD, LAT_ADD, LAT_STORE = 100, 20, 100


def vadd_problem(num_stages=4, ub_capacity=248 * 1024):
    latencies = [LAT_LOAD, LAT_LOAD, LAT_ADD, LAT_STORE]
    iis = [1, 1, 1, 1]
    resource_flags = [MTE3, MTE3, VECTOR, MTE3]
    data_deps = [(0, 2, 0, LAT_LOAD),  # add reads xt
                 (1, 2, 0, LAT_LOAD),  # add reads yt
                 (2, 3, 0, LAT_ADD),  # store reads zt
                 (2, 0, -1, LAT_ADD),  # WAR: next load_x waits for add (xt)
                 (2, 1, -2, LAT_ADD),  # WAR: next load_y waits for add (yt)
                 (3, 2, -3, LAT_STORE),  # WAR: next add waits for store (zt)
                 ]
    resource_deps = [(0, 1), (0, 3), (1, 3)]
    buffer_sizes = [512, 512, 512]
    memory_groups = [[ub_capacity, 0, 1, 2]]
    return dict(
        num_stages=num_stages,
        latencies=latencies,
        iis=iis,
        resource_flags=resource_flags,
        data_deps=data_deps,
        resource_deps=resource_deps,
        buffer_sizes=buffer_sizes,
        memory_groups=memory_groups,
    )


def test_vadd_pipelines():
    solution = solve_loop(**vadd_problem(num_stages=4))
    assert solution.ii == 31
    assert solution.buffer_versions == [4, 4, 4]


def test_deeper_rings_reduce_ii():
    assert solve_loop(**vadd_problem(num_stages=8)).ii == 16
    assert solve_loop(**vadd_problem(num_stages=16)).ii == 8


def test_ub_capacity_limits_ring_depth():
    # 6 KB capacity caps the three 512 B rings at 4 versions each
    # (12 * 512 B), so depth 8 is unreachable and II stays at the
    # depth-4 level.
    solution = solve_loop(**vadd_problem(num_stages=8, ub_capacity=6 * 1024))
    assert sum(v * s for v, s in zip(solution.buffer_versions, [512] * 3)) <= 6 * 1024
    assert solution.ii > 16


def test_start_times_respect_data_deps():
    solution = solve_loop(**vadd_problem(num_stages=4))
    start = solution.start_times
    ii = solution.ii
    assert start[2] - start[0] >= LAT_LOAD
    assert start[2] - start[1] >= LAT_LOAD
    assert start[3] - start[2] >= LAT_ADD
    # WAR with buffer versions >= 1: the next load cannot overtake the add.
    assert start[0] + ii * 4 - start[2] >= LAT_ADD


def test_no_offset_is_sequential():
    solution = solve_loop(**vadd_problem(num_stages=4), enable_offset=False)
    assert solution.ii >= 120


def test_deterministic():
    first = solve_loop(**vadd_problem(num_stages=6))
    second = solve_loop(**vadd_problem(num_stages=6))
    assert first == second


def test_single_stage_is_sequential():
    solution = solve_loop(**vadd_problem(num_stages=1))
    assert solution.ii == 122
    assert solution.buffer_versions == [1, 1, 1]


def test_single_version_l0_scratch_with_allocation_reuse():
    latencies = [190, 190, 133, 133, 520, 3714, 133, 133, 520, 1222]
    data_deps = [(0, 3, 0, 190), (2, 4, 0, 133), (3, 4, 0, 133), (4, 5, 0, 520), (5, 6, 0, 3714), (1, 7, 0, 190),
                 (6, 8, 0, 133), (7, 8, 0, 133), (8, 9, 0, 520), (5, 9, 0, 3714), (5, 5, 1, 3714), (5, 5, 1, 3714),
                 (9, 9, 1, 1222), (3, 0, -1, 133), (7, 1, -2, 133), (4, 2, -3, 520), (4, 3, -4, 520), (9, 5, -5, 1222),
                 (6, 5, -6, 133), (8, 6, -7, 520), (8, 7, -8, 520)]
    locations = ["L1", "L1", "L0A", "L0B", "UB", "L1", "L0A", "L0B"]
    sizes = [32768, 32768, 32768, 32768, 512, 32768, 32768, 32768]
    buffers = [make_buffer(index, size, location) for index, (size, location) in enumerate(zip(sizes, locations))]
    fixed = [2, 3, 6, 7]
    resource_flags = [2, 2, 1, 1, 8, 32, 1, 1, 8, 32]
    problem = dict(
        num_stages=2,
        latencies=latencies,
        iis=[64, 64, 3, 3, 1, 13, 3, 3, 1, 2],
        resource_flags=resource_flags,
        data_deps=data_deps,
        resource_deps=[(i, j) for i in range(10) for j in range(i + 1, 10) if resource_flags[i] & resource_flags[j]],
        buffer_sizes=sizes,
    )
    params = params_for_arch("c310")

    solution = solve_loop(**problem, memory_groups=memory_groups(buffers, params, fixed), fixed_buffers=fixed)
    assert solution.ii == 3714
    assert solution.buffer_versions == [1, 1, 1, 1, 2, 2, 1, 1]

    fallback = solve_loop(**problem, memory_groups=memory_groups(buffers, params))
    assert fallback.ii == sum(latencies)
    assert fallback.buffer_versions == [1] * len(buffers)


def test_empty_task_list_rejected():
    with pytest.raises(InfeasibleScheduleError):
        solve_loop(num_stages=2, latencies=[], iis=[], resource_flags=[], data_deps=[], resource_deps=[],
                   buffer_sizes=[], memory_groups=[])
