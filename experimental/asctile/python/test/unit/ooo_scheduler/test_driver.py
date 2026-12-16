# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc._C.libpyasc import asctile, ir, passes
from asc.experimental.asctile.runtime.ooo_scheduler.driver import (Pipe, ScheduleProblem, ScheduleSolution,
                                                                   TensorLocation, make_solve_callback)
from .helper import make_buffer, make_dep, make_task, requires_z3
import pytest

pytestmark = requires_z3


@pytest.fixture
def vadd_payload(builder):
    """The vadd problem exactly as the ScheduleOOOExecution C++ pass builds it."""
    problem = ScheduleProblem()
    problem.tasks = [
        make_task(0, "load", Pipe.PIPE_MTE2, 128, builder.get_f32_type(), dst_loc=TensorLocation.UB),
        make_task(1, "load", Pipe.PIPE_MTE2, 128, builder.get_f32_type(), dst_loc=TensorLocation.UB),
        make_task(2, "add", Pipe.PIPE_V, 128, builder.get_f32_type()),
        make_task(3, "store", Pipe.PIPE_MTE3, 128, builder.get_f32_type(), src_loc=TensorLocation.UB),
    ]
    # SSA deps (producer, consumer, 0) then WAR deps (reader, writer, -(b+1)).
    problem.data_deps = [
        make_dep(0, 2, 0),
        make_dep(1, 2, 0),
        make_dep(2, 3, 0),
        make_dep(2, 0, -1),
        make_dep(2, 1, -2),
        make_dep(3, 2, -3),
    ]
    # (writer task id, aligned size bytes, location)
    problem.buffers = [
        make_buffer(0, 512, "UB"),
        make_buffer(1, 512, "UB"),
        make_buffer(2, 512, "UB"),
    ]
    return problem


def solution_as_tuple(solution: ScheduleSolution):
    return (solution.ii, list(solution.stages), list(solution.phases), list(solution.depths))


def test_dtype_round_trip_uses_mlir_type(vadd_payload, builder):
    task = vadd_payload.tasks[0]
    assert isinstance(task.dtype, ir.Type)
    assert str(task.dtype) == str(builder.get_f32_type()) == "f32"


def test_solution_shape(vadd_payload):
    callback = make_solve_callback("c310", num_stages=4)
    solution = callback(vadd_payload)
    assert isinstance(solution, ScheduleSolution)
    assert solution.ii >= 1
    assert len(solution.stages) == 4
    assert len(solution.phases) == 4
    assert len(solution.depths) == 3


def test_stages_and_phases_consistent(vadd_payload):
    solution = make_solve_callback("c310", num_stages=4)(vadd_payload)
    ii = solution.ii
    for stage, phase in zip(solution.stages, solution.phases):
        assert 0 <= phase < ii
        assert stage >= 0


def test_deeper_stages_lower_ii(vadd_payload):
    shallow = make_solve_callback("c310", num_stages=2)(vadd_payload)
    deep = make_solve_callback("c310", num_stages=16)(vadd_payload)
    assert deep.ii < shallow.ii
    assert max(deep.depths) <= 16


def test_c220_slower_than_c310(vadd_payload):
    c310 = make_solve_callback("c310", num_stages=8)(vadd_payload)
    c220 = make_solve_callback("c220", num_stages=8)(vadd_payload)
    assert c220.ii > c310.ii


def test_deterministic(vadd_payload):
    callback = make_solve_callback("c310", num_stages=8)
    assert solution_as_tuple(callback(vadd_payload)) == solution_as_tuple(callback(vadd_payload))


def test_unknown_pipe_fails_loudly(vadd_payload):
    tasks = list(vadd_payload.tasks)
    tasks[2].pipe = Pipe.PIPE_ALL
    vadd_payload.tasks = tasks
    callback = make_solve_callback("c310")
    with pytest.raises(RuntimeError, match="cost model gap|pipe"):
        callback(vadd_payload)


def test_memory_group_respects_capacity(vadd_payload):
    callback = make_solve_callback("c310", num_stages=8)
    full = callback(vadd_payload)
    assert sum(full.depths) * 512 <= 248 * 1024
    assert full.ii >= 1


def test_matmul_payload_pipelines(builder):
    payload = ScheduleProblem()
    payload.tasks = [
        make_task(0, "load", Pipe.PIPE_MTE2, 512, builder.get_f16_type(), dst_loc=TensorLocation.UB),
        make_task(1, "matmul", Pipe.PIPE_M, 16 * 16 * 32, builder.get_f16_type()),
        make_task(2, "store", Pipe.PIPE_MTE3, 256, builder.get_f16_type(), src_loc=TensorLocation.UB),
    ]
    payload.data_deps = [
        make_dep(0, 1, 0),
        make_dep(1, 2, 0),
        make_dep(1, 0, -1),
        make_dep(2, 1, -2),
    ]
    payload.buffers = [
        make_buffer(0, 1024, "UB"),
        make_buffer(1, 512, "UB"),
    ]
    solution = make_solve_callback("c310", num_stages=4)(payload)
    assert solution.ii >= 1
    assert len(solution.depths) == 2


def test_solver_exception_propagates_through_pass_manager(context):
    # The smallest body the solve stage calls a solver for: a loop with two
    # marked tasks and no unmodeled GM aliasing.
    module = ir.parse_module(
        """
        func.func public @vadd_loop(%base: tensor<?xf32, #asctile.global>, %out: tensor<?xf32, #asctile.global>, %iv: i32) {
          %c0 = arith.constant 0 : i32
          %c1 = arith.constant 1 : i32
          scf.for %i = %c0 to %iv step %c1 : i32 {
            %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
            asctile.store %x, %out[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
          }
          return
        }
        """, context)
    pipeline = passes.PassManager(context)
    asctile.passes.asctile.add_mark_schedule_task(pipeline)

    def fail_solve(problem):
        raise RuntimeError("solver callback exploded")

    asctile.passes.asctile.add_schedule_ooo_execution(pipeline, fail_solve)
    with pytest.raises(RuntimeError, match="solver callback exploded"):
        pipeline.run(module)
