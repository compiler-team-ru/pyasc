/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCTILE_DIALECT_ASCTILE_TRANSFORMS_OOOSCHEDULER_H
#define ASCTILE_DIALECT_ASCTILE_TRANSFORMS_OOOSCHEDULER_H

#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
namespace asctile {

struct ScheduleTask {
    int32_t taskId = 0;
    std::string op;
    // Resource pipe of the task; PIPE_S (the upstream scalar default) marks
    // an unset pipe: every schedulable task assigns a modeled one.
    ascendc::Pipe pipe = ascendc::Pipe::PIPE_S;
    // Tile element count; for matmul the work m*n*k (the cost model prices
    // 2*tileSize MAC operations; buffer sizing reads the real result types).
    int64_t tileSize = 0;
    // Transfer locations; unset for compute tasks and on the GM side of
    // loads/stores, which the operation kind implies (load: GM -> dst,
    // store/fixpipe_store: src -> GM).
    std::optional<TensorLocation> srcLoc;
    std::optional<TensorLocation> dstLoc;
    // Element type of the task tile; null when the serialized feature is unset.
    Type dtype;
    // The hf32 matmul parameter (fp32 inputs rounded to HF32); priced at the
    // HF32 MAC rate by the cost model.
    bool hf32 = false;
    // Sub-task features of an aggregated construct (`op == "group"`): a leaf
    // `scf.for` scheduled as one atomic task. The cost model derives the task
    // latency from the serialized sub-tasks.
    std::vector<ScheduleTask> subOps;
    // Iterations of the aggregated construct (the leaf-loop trip count). The
    // aggregate cost is `trips * sum(sub costs)`.
    int64_t trips = 1;
};

// Directed dependency `(from, to, distance)`: task `to` must not start before
// task `from` of the iteration `distance` later has finished. Distance `0` is
// a same-iteration SSA dependency; a positive distance is a loop-carried
// recurrence through `scf.for` region iter args; distance `-(b + 1)`
// introduces the version variable of automatic buffer `b` in place of the
// fixed distance (WAR protection of the next-iteration overwrite).
struct ScheduleDep {
    int32_t from = 0;
    int32_t to = 0;
    int32_t distance = 0;
};

// One automatic (multi-bufferable) on-chip buffer: the result of the task
// `writerTaskId` consumed by other tasks of the same loop.
struct ScheduleBuffer {
    int32_t writerTaskId = 0;
    int64_t sizeBytes = 0;
    std::string location;
};

struct ScheduleProblem {
    std::vector<ScheduleTask> tasks;
    std::vector<ScheduleDep> dataDeps;
    std::vector<ScheduleBuffer> buffers;
    // Cap on the ring depth offered to the solver, or `-1` for the solver
    // default. `ScheduleOOOExecution` sets it from an explicit user `unroll_factor`
    // so the materialized ring never exceeds the requested unrolling.
    int32_t numStages = -1;
};

struct ScheduleSolution {
    int32_t ii = 0;
    std::vector<int32_t> stages; // Pipeline stage of each task.
    std::vector<int32_t> phases; // Issue phase (modulo II) of each task.
    std::vector<int32_t> depths; // Ring depth of each automatic buffer.
};

class ScheduleSolver {
public:
    virtual ~ScheduleSolver() = default;
    virtual FailureOr<ScheduleSolution> solve(const ScheduleProblem& problem) = 0;
};

} // namespace asctile
} // namespace mlir

#endif // ASCTILE_DIALECT_ASCTILE_TRANSFORMS_OOOSCHEDULER_H
