/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscTile/IR/AscTile.h"
#include "asctile/Dialect/AscTile/Transforms/OOOScheduler.h"
#include "asctile/Dialect/AscTile/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_SCHEDULEOOOEXECUTION
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

// The global-tensor access summary of a loop body, used to reject bodies with
// unmodeled GM aliasing before materializing a schedule.
class GlobalAccessSummary {
public:
    explicit GlobalAccessSummary(scf::ForOp loop)
    {
        // Aggregated constructs (cv_strategy regions, leaf loops) carry their
        // own loads/stores, so the scan covers the whole body subtree.
        loop.getBody()->walk([this](Operation* op) {
            if (auto load = dyn_cast<LoadOp>(op)) {
                loads[load.getBase()] += 1;
            } else if (auto store = dyn_cast<StoreOp>(op)) {
                stores[store.getBase()] += 1;
            } else if (auto store = dyn_cast<StoreFixpipeOp>(op)) {
                stores[store.getBase()] += 1;
            }
        });
    }

    bool isSafeToReorder() const
    {
        return llvm::all_of(stores, [this](const auto& entry) {
            const auto& [base, storeCount] = entry;
            return storeCount <= 1 && loads.count(base) == 0;
        });
    }

private:
    DenseMap<Value, int32_t> loads;
    DenseMap<Value, int32_t> stores;
};

// Reads a schedule task feature from the `asctile.schedule_task` dictionary.
std::string getStringFeature(DictionaryAttr attr, StringRef name)
{
    if (auto feature = attr.getAs<StringAttr>(name))
        return feature.getValue().str();
    return std::string();
}

int64_t getIntFeature(DictionaryAttr attr, StringRef name)
{
    if (auto feature = attr.getAs<IntegerAttr>(name))
        return feature.getInt();
    return 0;
}

// The optional task fields: the transfer locations (absent when unset, e.g.
// the op-implied GM side of loads and stores), the element type and the hf32
// matmul parameter.
void parseOptionalFeatureAttrs(DictionaryAttr attr, ScheduleTask& task)
{
    if (auto srcLoc = attr.getAs<TensorLocationAttr>("src_loc"))
        task.srcLoc = srcLoc.getValue();
    if (auto dstLoc = attr.getAs<TensorLocationAttr>("dst_loc"))
        task.dstLoc = dstLoc.getValue();
    if (auto dtype = attr.getAs<TypeAttr>("dtype"))
        task.dtype = dtype.getValue();
    if (auto hf32 = attr.getAs<BoolAttr>("hf32"))
        task.hf32 = hf32.getValue();
}

// Sub-task features of an aggregated construct (no task_id / sub_ops nesting).
ScheduleTask parseSubOpAttr(DictionaryAttr attr)
{
    ScheduleTask task;
    task.op = getStringFeature(attr, "op");
    if (auto pipe = attr.getAs<ascendc::PipeAttr>("pipe"))
        task.pipe = pipe.getValue();
    task.tileSize = getIntFeature(attr, "tile_size");
    parseOptionalFeatureAttrs(attr, task);
    return task;
}

ScheduleTask parseTaskAttr(DictionaryAttr attr)
{
    ScheduleTask task;
    task.taskId = static_cast<int32_t>(getIntFeature(attr, "task_id"));
    task.op = getStringFeature(attr, "op");
    if (auto pipe = attr.getAs<ascendc::PipeAttr>("pipe"))
        task.pipe = pipe.getValue();
    task.tileSize = getIntFeature(attr, "tile_size");
    parseOptionalFeatureAttrs(attr, task);
    if (auto trips = attr.getAs<IntegerAttr>("trips"))
        task.trips = trips.getInt();
    if (auto subOps = attr.getAs<ArrayAttr>("sub_ops")) {
        for (Attribute item : subOps) {
            if (auto sub = dyn_cast<DictionaryAttr>(item)) {
                ScheduleTask subTask = parseSubOpAttr(sub);
                task.subOps.push_back(std::move(subTask));
            }
        }
    }
    return task;
}

// Ring-buffer byte size of a local tensor result, aligned up to the buffer
// granularity of the on-chip memories.
std::optional<int64_t> getBufferSize(Value value)
{
    auto type = dyn_cast<LocalTensorType>(value.getType());
    if (!type || !type.hasStaticShape())
        return std::nullopt;
    int64_t bytes = ascendc::getTypeSize(type);
    return llvm::alignTo<ascendc::ubBlockSize>(bytes);
}

// Deterministic test double: the solution is a direct function of the problem
// shape (task count, dependency count, buffer count), so lit tests can verify
// the extraction without a Python runtime. The ring depth respects the
// num_stages cap forwarded from a user unroll_factor.
class MockScheduleSolver : public ScheduleSolver {
public:
    FailureOr<ScheduleSolution> solve(const ScheduleProblem& problem) override
    {
        ScheduleSolution solution;
        solution.ii = static_cast<int32_t>(problem.tasks.size() + problem.dataDeps.size());
        for (size_t i = 0; i < problem.tasks.size(); ++i) {
            solution.stages.push_back(static_cast<int32_t>(i));
            solution.phases.push_back(static_cast<int32_t>(i));
        }
        for (size_t b = 0; b < problem.buffers.size(); ++b) {
            int32_t depth = static_cast<int32_t>(b + 1);
            if (problem.numStages > 0)
                depth = std::min(depth, problem.numStages);
            solution.depths.push_back(depth);
        }
        return solution;
    }
};

struct ScheduleOOOExecutionPass : public asctile::impl::ScheduleOOOExecutionBase<ScheduleOOOExecutionPass> {
    std::shared_ptr<ScheduleSolver> solver;

    ScheduleOOOExecutionPass() = default;

    explicit ScheduleOOOExecutionPass(const std::shared_ptr<ScheduleSolver>& externalSolver) : solver(externalSolver) {}

    void runOnOperation() override
    {
        ScheduleSolver* activeSolver = solver.get();
        MockScheduleSolver mock;
        if (activeSolver == nullptr) {
            if (!mockSolver)
                return;
            activeSolver = &mock;
        }
        func::FuncOp func = getOperation();
        func.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) -> WalkResult {
            bool marked = llvm::any_of(loop.getBody()->without_terminator(), [](Operation& op) {
                return op.hasAttrOfType<DictionaryAttr>(attr::scheduleTask);
            });
            if (!marked)
                return WalkResult::advance();
            solveLoop(loop, *activeSolver);
            return WalkResult::skip();
        });
    }

    // Solves one marked loop or leaves it unscheduled (a plain return): the
    // extraction cannot fail the pass, an unsolvable loop is simply left as-is
    // (with a warning when the solver reports a failure reason).
    void solveLoop(scf::ForOp loop, ScheduleSolver& activeSolver)
    {
        // Extraction annotations must never leak into the lowered IR,
        // regardless of whether solving or materialization succeeds.
        auto stripTaskAttrs = llvm::make_scope_exit([&loop]() {
            for (Operation& op : loop.getBody()->without_terminator())
                op.removeAttr(attr::scheduleTask);
        });

        // Collect the marked tasks in body order. MarkScheduleTask assigned
        // contiguous task ids in the same order, so position == task id.
        SmallVector<Operation*, 8> tasks;
        for (Operation& op : loop.getBody()->without_terminator()) {
            auto attr = op.getAttrOfType<DictionaryAttr>(attr::scheduleTask);
            if (!attr)
                continue;
            if (getIntFeature(attr, "task_id") != static_cast<int64_t>(tasks.size()))
                return;
            tasks.push_back(&op);
        }
        if (tasks.size() < 2)
            return;
        // The solver does not model cross-task GM aliasing. Reject unsafe
        // bodies before paying for a solve whose result cannot be used.
        if (!GlobalAccessSummary(loop).isSafeToReorder())
            return;

        ScheduleProblem problem;
        for (Operation* task : tasks)
            problem.tasks.push_back(parseTaskAttr(task->getAttrOfType<DictionaryAttr>(attr::scheduleTask)));
        if (auto unroll = loop->getAttrOfType<IntegerAttr>(attr::unrollFactor))
            if (unroll.getInt() > 1)
                problem.numStages = static_cast<int32_t>(unroll.getInt());

        Block* body = loop.getBody();

        // Written values: task results plus accumulators mutated inside the
        // task subtree (asctile.matmul_acc stores into its accumulator
        // operand without producing a new SSA value). SSA results have
        // exactly one defining task, so only two different tasks mutating
        // the same accumulator cannot be modeled: skip the loop then.
        bool writerConflict = false;
        DenseMap<Value, int32_t> writers;
        for (auto indexedTask : llvm::enumerate(tasks)) {
            int32_t index = static_cast<int32_t>(indexedTask.index());
            Operation* task = indexedTask.value();
            for (Value result : task->getResults())
                writers.try_emplace(result, index);
            task->walk([&](MatmulAccOp matmul) {
                auto [it, inserted] = writers.try_emplace(matmul.getAcc(), index);
                if (!inserted && it->second != index)
                    writerConflict = true;
            });
            if (writerConflict)
                return;
        }

        // Reads of every task: operand values used anywhere inside the task
        // subtree (including regions of aggregated constructs) and defined
        // outside it: by other tasks, by support operations, or as loop
        // region iter args.
        SmallVector<SmallVector<Value, 4>, 8> taskReads(tasks.size());
        for (auto indexedTask : llvm::enumerate(tasks)) {
            size_t index = indexedTask.index();
            Operation* task = indexedTask.value();
            DenseSet<Value> seen;
            task->walk([&](Operation* user) {
                for (Value operand : user->getOperands()) {
                    if (!seen.insert(operand).second)
                        continue;
                    if (!operand.getDefiningOp()) {
                        if (operand.getParentBlock() == body)
                            taskReads[index].push_back(operand);
                        continue;
                    }
                    Operation* def = operand.getDefiningOp();
                    if (def == task || task->isAncestor(def))
                        continue;
                    taskReads[index].push_back(operand);
                }
            });
        }

        // Same-iteration SSA dependencies, plus the per-value reader lists
        // needed to build the WAR protection edges. Operands defined by
        // support (unmarked) operations such as asctile.cast resolve through
        // their operands, so a task chain like matmul -> cast -> store keeps
        // its dependency even though the cast is not a task itself. Mutated
        // accumulators resolve to their mutation writer.
        DenseMap<Value, SmallVector<int32_t, 2>> readersByValue;
        auto collectProducers = [&](Value value, SmallVectorImpl<std::pair<Value, int32_t>>& producers,
                                    DenseSet<Value>& visited) {
            SmallVector<Value, 4> worklist{value};
            while (!worklist.empty()) {
                Value current = worklist.pop_back_val();
                if (!visited.insert(current).second)
                    continue;
                auto writer = writers.find(current);
                if (writer != writers.end()) {
                    producers.push_back({current, writer->second});
                    continue;
                }
                Operation* def = current.getDefiningOp();
                if (!def || def->getBlock() != body)
                    continue;
                for (size_t i = def->getNumOperands(); i-- > 0;)
                    worklist.push_back(def->getOperand(i));
            }
        };
        for (auto [index, task] : llvm::enumerate(tasks)) {
            for (Value read : taskReads[index]) {
                SmallVector<std::pair<Value, int32_t>, 4> producers;
                DenseSet<Value> visited;
                collectProducers(read, producers, visited);
                for (auto [producedValue, producer] : producers) {
                    if (producer == static_cast<int32_t>(index))
                        continue;
                    problem.dataDeps.push_back({producer, static_cast<int32_t>(index), 0});
                    readersByValue[producedValue].push_back(static_cast<int32_t>(index));
                }
            }
        }

        // Loop-carried recurrences through region iter args (online-softmax
        // state, accumulated results): the writer of each yielded value must
        // finish before the next iteration's reader starts (distance 1). A
        // mutated iter arg (pass-through yield of in-place-updated state)
        // contributes its mutation writer as well.
        auto yield = cast<scf::YieldOp>(body->getTerminator());
        for (auto [arg, yielded] : llvm::zip(loop.getRegionIterArgs(), yield.getOperands())) {
            SmallVector<int32_t, 2> stateWriters;
            SmallVector<std::pair<Value, int32_t>, 4> producers;
            DenseSet<Value> visited;
            collectProducers(yielded, producers, visited);
            for (const auto& produced : producers)
                stateWriters.push_back(produced.second);
            if (auto mutation = writers.find(arg); mutation != writers.end())
                if (!llvm::is_contained(stateWriters, mutation->second))
                    stateWriters.push_back(mutation->second);
            if (stateWriters.empty())
                continue;
            for (auto [index, task] : llvm::enumerate(tasks)) {
                if (!llvm::is_contained(taskReads[index], arg))
                    continue;
                for (int32_t writer : stateWriters)
                    problem.dataDeps.push_back({writer, static_cast<int32_t>(index), 1});
            }
        }

        // Automatic buffers: task results with at least one in-body reader
        // (region-nested reads included). The WAR edge (reader, writer,
        // -(buffer + 1)) keeps the next iteration's overwrite behind this
        // iteration's reads.
        for (auto [index, task] : llvm::enumerate(tasks)) {
            for (Value result : task->getResults()) {
                auto readers = readersByValue.find(result);
                if (readers == readersByValue.end())
                    continue;
                auto size = getBufferSize(result);
                auto type = dyn_cast<LocalTensorType>(result.getType());
                std::string location = type ? stringifyTensorLocation(type.getLoc()).str() : "";
                if (!size || !type || type.getLoc() == TensorLocation::Auto || type.getLoc() == TensorLocation::FIX)
                    return;
                int32_t bufferId = static_cast<int32_t>(problem.buffers.size());
                problem.buffers.push_back({static_cast<int32_t>(index), *size, location});
                for (int32_t reader : readers->second)
                    problem.dataDeps.push_back({reader, static_cast<int32_t>(index), -(bufferId + 1)});
            }
        }

        FailureOr<ScheduleSolution> solution = activeSolver.solve(problem);
        if (failed(solution)) {
            loop->emitWarning("auto-schedule solve failed; loop left unscheduled");
            return;
        }
        materializeSolution(loop, tasks, *solution);
    }

    void materializeSolution(scf::ForOp loop, ArrayRef<Operation*> tasks, const ScheduleSolution& solution)
    {
        if (solution.stages.size() != tasks.size() || solution.phases.size() != tasks.size())
            return;
        int64_t maxDepth = 1;
        for (int32_t depth : solution.depths) {
            if (depth < 1)
                return;
            maxDepth = std::max<int64_t>(maxDepth, depth);
        }

        Builder builder(loop->getContext());
        // Persist the solved intra-iteration start times as location markers:
        // lowering forwards locations (but not unknown attributes) to every
        // operation it creates, so ReorderScheduledOps can sort the unrolled
        // ring body by them (virtual modulo time) after UnrollLoop has cloned
        // it.
        int64_t ii = solution.ii;
        for (const auto& [task, stage, phase] : llvm::zip_equal(tasks, solution.stages, solution.phases)) {
            int64_t start = stage * ii + phase;
            task->setLoc(OOOSchedulerLoc::fuse(task->getLoc(), start));
        }
        loop->setAttr(attr::scheduleIi, builder.getI64IntegerAttr(ii));
        loop->setAttr(attr::unrollFactor, builder.getI64IntegerAttr(maxDepth));
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createScheduleOOOExecutionPass(const std::shared_ptr<ScheduleSolver>& solver)
{
    return std::make_unique<ScheduleOOOExecutionPass>(solver);
}
