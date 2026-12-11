# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared helpers of the out-of-order scheduler unit tests (fixtures live in conftest.py)."""

from asc._C.libpyasc import ir
from asc.experimental.asctile.runtime.ooo_scheduler.driver import ScheduleBuffer, ScheduleDep, ScheduleTask
from asc.experimental.asctile.runtime.ooo_scheduler.solver import Z3_AVAILABLE
import pytest

# The solve stage needs the optional z3-solver package.
requires_z3 = pytest.mark.skipif(not Z3_AVAILABLE, reason="z3-solver is not installed")


def make_task(task_id, op, pipe, tile_size, dtype: ir.Type, src_loc=None, dst_loc=None):
    task = ScheduleTask()
    task.task_id = task_id
    task.op = op
    task.pipe = pipe
    task.tile_size = tile_size
    task.src_loc = src_loc
    task.dst_loc = dst_loc
    task.dtype = dtype
    return task


def make_dep(from_task, to_task, distance):
    dep = ScheduleDep()
    dep.from_task = from_task
    dep.to_task = to_task
    dep.distance = distance
    return dep


def make_buffer(writer_task_id, size_bytes, location):
    buffer = ScheduleBuffer()
    buffer.writer_task_id = writer_task_id
    buffer.size_bytes = size_bytes
    buffer.location = location
    return buffer
