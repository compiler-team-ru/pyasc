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
#include "asctile/Dialect/AscTile/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_MARKSCHEDULETASK
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

// Operation family of a task, named after the cost-model vocabulary
// (python/asctile/runtime/ooo_scheduler/cost_model.py).
constexpr const char* opLoad = "load";
constexpr const char* opStore = "store";
constexpr const char* opCopy = "copy";
constexpr const char* opFixpipeStore = "fixpipe_store";
constexpr const char* opMatmul = "matmul";
constexpr const char* opReduce = "reduce";
constexpr const char* opSoftmax = "softmax";
constexpr const char* opNorm = "norm";
// An aggregated leaf scf.for scheduled as one atomic task; its cost comes
// from the serialized sub-task features.
constexpr const char* opGroup = "group";

// Features of one schedulable operation; serialized into the
// `asctile.schedule_task` dictionary attribute. The element count and the
// dtype are derived from `tile` at serialization time.
struct TaskFeatures {
    const char* op = "";
    /// Resource pipe of the task; PIPE_S (the upstream scalar default) marks
    /// an unset pipe: every schedulable task assigns a modeled one.
    ascendc::Pipe pipe = ascendc::Pipe::PIPE_S;
    /// Source/destination tensor locations of a transfer. Unset for compute
    /// tasks and on the GM side of loads and stores: TensorLocation cannot
    /// express GM, and the operation kind implies it (load: GM -> dst,
    /// store/fixpipe_store: src -> GM). The attributes are omitted when
    /// unset.
    std::optional<TensorLocation> srcLoc;
    std::optional<TensorLocation> dstLoc;
    /// The task tile: the transferred/produced local tensor for transfers
    /// and vector compute, and the lhs operand (m*k) for matmul (its element
    /// type prices the MACs).
    LocalTensorType tile;
    /// Matmul only: the result/accumulator tile (m*n); the task size and the
    /// serialized m/n/k dimensions are derived from the two tile types.
    LocalTensorType resultTile;
    /// The hf32 matmul parameter (fp32 inputs rounded to HF32), serialized as
    /// its own task field and priced at the HF32 MAC rate.
    bool hf32 = false;
};

std::optional<int64_t> getStaticTileSize(RankedTensorType type)
{
    if (!type.hasStaticShape())
        return std::nullopt;
    int64_t tileSize = 1;
    for (int64_t dim : type.getShape())
        tileSize *= dim;
    return tileSize;
}

int64_t taskTileSize(const TaskFeatures& features)
{
    if (features.resultTile)
        return getStaticTileSize(features.tile).value_or(0) * features.resultTile.getShape()[1];
    return getStaticTileSize(features.tile).value_or(0);
}

// Map an operation onto its vector-task family. Tensor-level standard
// arithmetic (the common tensor+tensor form) and the scalarized asctile
// family (produced only when one side is a splat) map to the same family,
// since both forms survive to this pass. A null return means the operation
// is not a vector-task family.
const char* getVectorOpFamily(Operation* op)
{
    return TypeSwitch<Operation*, const char*>(op)
        .Case<arith::AddFOp, arith::AddIOp, AddSOp>([](auto) { return "add"; })
        .Case<arith::SubFOp, arith::SubIOp, SubSOp>([](auto) { return "sub"; })
        .Case<arith::MulFOp, arith::MulIOp, MulSOp>([](auto) { return "mul"; })
        .Case<arith::DivFOp, DivSOp>([](auto) { return "div"; })
        .Case<arith::MaximumFOp, arith::MaxSIOp, MaxSOp>([](auto) { return "maximum"; })
        .Case<arith::MinimumFOp, arith::MinSIOp, MinSOp>([](auto) { return "minimum"; })
        .Case<arith::CmpFOp, arith::CmpIOp, CmpSOp>([](auto) { return "cmp"; })
        .Case<LeakyReluOp, ReluOp>([](auto) { return "relu"; })
        .Case<math::ExpOp, FusedExpSubOp>([](auto) { return "exp"; })
        .Case<math::LogOp>([](auto) { return "log"; })
        .Case<math::SqrtOp, math::RsqrtOp>([](auto) { return "sqrt"; })
        .Case<math::TanhOp>([](auto) { return "tanh"; })
        .Case<math::ErfOp>([](auto) { return "erf"; })
        .Case<ReduceOp, ReduceAs1dOp>([](auto) { return opReduce; })
        .Case<SoftmaxOp>([](auto) { return opSoftmax; })
        .Case<RmsNormOp, LayerNormOp>([](auto) { return opNorm; })
        .Case<
            arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp, ShLSOp, ShRSOp, PowerOp, BitwiseNotOp, math::FloorOp,
            math::CeilOp>([](auto) { return "elementwise"; })
        .Default([](auto) { return nullptr; });
}

// Map a copy operation onto a hardware pipe from its (src, dst) locations.
std::optional<ascendc::Pipe> getCopyPipe(TensorLocation src, TensorLocation dst)
{
    if (src == TensorLocation::L1 &&
        (dst == TensorLocation::L0A || dst == TensorLocation::L0B || dst == TensorLocation::BT))
        return ascendc::Pipe::PIPE_MTE1;
    if (src == TensorLocation::L0C && (dst == TensorLocation::UB || dst == TensorLocation::L1))
        return ascendc::Pipe::PIPE_FIX;
    if (src == TensorLocation::UB && dst == TensorLocation::L1)
        return ascendc::Pipe::PIPE_MTE3;
    return std::nullopt;
}

bool wouldBeSideEffectFree(Operation* op) { return isMemoryEffectFree(op) && op->getNumRegions() == 0; }

// Result of classifying one loop-body operation: task features, or
// std::nullopt for a side-effect-free scalar support operation. An
// unrecognized operation makes the loop non-schedulable.
struct OpClassification {
    std::optional<TaskFeatures> features;
    bool schedulable = true;
    // Serialized sub-task features of an aggregated construct (`features`
    // holds the aggregate summary; see `classifyAggregated`).
    SmallVector<TaskFeatures, 8> subOps;
    int64_t trips = 1;
};

// Matmul features from the tile types: the lhs operand (m*k) and the
// result/accumulator (m*n); the op verifier ties the rhs shape to them.
// Note: MatmulOp and MatmulAccOp put their operands at different indices, so
// they must be cast to their concrete types before reading matrixA/matrixB.
OpClassification classifyMatmul(Operation* op)
{
    OpClassification result;
    LocalTensorType lhsType;
    LocalTensorType resultType;
    bool hf32 = false;
    if (auto matmul = dyn_cast<MatmulOp>(op)) {
        lhsType = dyn_cast<LocalTensorType>(matmul.getMatrixA().getType());
        resultType = dyn_cast<LocalTensorType>(matmul.getResult().getType());
        hf32 = matmul.getHf32();
    } else if (auto matmulAcc = dyn_cast<MatmulAccOp>(op)) {
        lhsType = dyn_cast<LocalTensorType>(matmulAcc.getMatrixA().getType());
        resultType = dyn_cast<LocalTensorType>(matmulAcc.getAcc().getType());
        hf32 = matmulAcc.getHf32();
    } else {
        result.schedulable = false;
        return result;
    }
    if (!lhsType || !resultType || lhsType.getShape().size() != 2 || resultType.getShape().size() != 2 ||
        !lhsType.hasStaticShape() || !resultType.hasStaticShape()) {
        result.schedulable = false;
        return result;
    }
    TaskFeatures features;
    features.op = opMatmul;
    features.pipe = ascendc::Pipe::PIPE_M;
    features.tile = lhsType;
    features.resultTile = resultType;
    features.hf32 = hf32 && lhsType.getElementType().isF32();
    result.features = features;
    return result;
}

// Classify one loop-body operation. Returns task features, or std::nullopt for
// a side-effect-free scalar support operation. An unrecognized operation makes
// the loop non-schedulable (the caller checks for that separately).
OpClassification classifyOperation(Operation* op)
{
    OpClassification result;
    TypeSwitch<Operation*>(op)
        .Case([&](LoadOp load) {
            auto resultType = dyn_cast<LocalTensorType>(load.getResult().getType());
            if (!resultType) {
                result.schedulable = false;
                return;
            }
            TensorLocation dstLoc = resultType.getLoc();
            if (dstLoc == TensorLocation::Auto || dstLoc == TensorLocation::FIX) {
                result.schedulable = false;
                return;
            }
            TaskFeatures features;
            features.op = opLoad;
            features.pipe = ascendc::Pipe::PIPE_MTE2;
            features.dstLoc = dstLoc;
            features.tile = resultType;
            if (!getStaticTileSize(resultType)) {
                result.schedulable = false;
                return;
            }
            result.features = features;
        })
        .Case([&](StoreOp store) {
            auto valueType = dyn_cast<LocalTensorType>(store.getValue().getType());
            if (!valueType) {
                result.schedulable = false;
                return;
            }
            TensorLocation srcLoc = valueType.getLoc();
            if (srcLoc != TensorLocation::UB && srcLoc != TensorLocation::L0C) {
                result.schedulable = false;
                return;
            }
            TaskFeatures features;
            if (srcLoc == TensorLocation::L0C) {
                features.op = opFixpipeStore;
                features.pipe = ascendc::Pipe::PIPE_FIX;
            } else {
                features.op = opStore;
                features.pipe = ascendc::Pipe::PIPE_MTE3;
            }
            features.srcLoc = srcLoc;
            features.tile = valueType;
            if (!getStaticTileSize(valueType)) {
                result.schedulable = false;
                return;
            }
            result.features = features;
        })
        .Case([&](StoreFixpipeOp store) {
            auto valueType = dyn_cast<LocalTensorType>(store.getValue().getType());
            if (!valueType) {
                result.schedulable = false;
                return;
            }
            TaskFeatures features;
            features.op = opFixpipeStore;
            features.pipe = ascendc::Pipe::PIPE_FIX;
            features.srcLoc = TensorLocation::L0C;
            features.tile = valueType;
            if (!getStaticTileSize(valueType)) {
                result.schedulable = false;
                return;
            }
            result.features = features;
        })
        .Case([&](CopyOp copy) {
            auto baseType = dyn_cast<LocalTensorType>(copy.getBase().getType());
            auto resultType = dyn_cast<LocalTensorType>(copy.getResult().getType());
            if (!baseType || !resultType) {
                result.schedulable = false;
                return;
            }
            TensorLocation srcLoc = baseType.getLoc();
            TensorLocation dstLoc = resultType.getLoc();
            auto pipe = getCopyPipe(srcLoc, dstLoc);
            if (!pipe) {
                result.schedulable = false;
                return;
            }
            TaskFeatures features;
            features.op = opCopy;
            features.pipe = *pipe;
            features.srcLoc = srcLoc;
            features.dstLoc = dstLoc;
            features.tile = resultType;
            if (!getStaticTileSize(resultType)) {
                result.schedulable = false;
                return;
            }
            result.features = features;
        })
        .Case([&](CopyFixpipeOp copy) {
            auto baseType = dyn_cast<LocalTensorType>(copy.getBase().getType());
            if (!baseType) {
                result.schedulable = false;
                return;
            }
            TaskFeatures features;
            features.op = opCopy;
            features.pipe = ascendc::Pipe::PIPE_FIX;
            features.srcLoc = TensorLocation::L0C;
            features.dstLoc = TensorLocation::UB;
            features.tile = baseType;
            if (!getStaticTileSize(baseType)) {
                result.schedulable = false;
                return;
            }
            result.features = features;
        })
        .Case<MatmulOp, MatmulAccOp>([&](auto) { result = classifyMatmul(op); })
        .Default([&](Operation* generic) {
            if (const auto* family = getVectorOpFamily(generic)) {
                Type tensorType;
                for (Value operand : generic->getOperands()) {
                    if (isa<LocalTensorType>(operand.getType())) {
                        tensorType = operand.getType();
                        break;
                    }
                }
                for (Value res : generic->getResults()) {
                    if (isa<LocalTensorType>(res.getType())) {
                        tensorType = res.getType();
                        break;
                    }
                }
                auto localType = dyn_cast_or_null<LocalTensorType>(tensorType);
                if (!localType) {
                    if (wouldBeSideEffectFree(generic))
                        return;
                    result.schedulable = false;
                    return;
                }
                TaskFeatures features;
                features.op = family;
                features.pipe = ascendc::Pipe::PIPE_V;
                features.tile = localType;
                if (getStaticTileSize(localType).value_or(0) == 0) {
                    result.schedulable = false;
                    return;
                }
                result.features = features;
                return;
            }
            // Side-effect-free scalar support operations: arith/math on
            // non-tensor values, constants (including tensor-typed splats,
            // which are pure materializations), casts between local tensor
            // types, pure layout views (transpose/reshape/broadcast), local
            // tensor allocations (accumulator), and region terminators.
            bool hasTensorValue = false;
            for (Value operand : generic->getOperands())
                hasTensorValue |= isa<LocalTensorType>(operand.getType());
            for (Value res : generic->getResults())
                hasTensorValue |= isa<LocalTensorType>(res.getType());
            // asctile.cast between local tensor types (e.g. the quantizing
            // L0C cast consumed by an L0C store) is pure and is folded into
            // asctile.store_fixpipe by TransformStoreFixpipe later.
            if (isa<scf::YieldOp, YieldOp>(generic) || isa<tensor::CastOp>(generic) || isa<CastOp>(generic) ||
                isa<TransposeOp, ReshapeOp, BroadcastOp, AccumulatorOp>(generic) || isa<arith::ConstantOp>(generic) ||
                (!hasTensorValue && wouldBeSideEffectFree(generic)))
                return;
            result.schedulable = false;
        });
    return result;
}

// Classify an aggregated construct: a leaf `scf.for` whose body is a flat
// sequence of directly classifiable operations. The
// construct becomes ONE atomic task: the materializer and the interleaver move
// it as a unit, so its sub-operations can never interleave with the rest of
// the loop body. Latency is derived by the Python cost model as
// `trips * sum(sub-task latencies)` (a conservative serial estimate: sub-pipe
// overlap inside the construct is not modeled).
//
// `trips` is the static trip count of the leaf loop (its sub-features describe
// one iteration). Nested control flow, region-carrying
// operations, or loop-carried values inside the construct make it
// non-aggregable, which excludes the enclosing loop from scheduling.
std::optional<OpClassification> classifyAggregated(Operation* op)
{
    auto classifyFlatBody = [&](auto&& body, int64_t trips) -> std::optional<OpClassification> {
        OpClassification result;
        int64_t firstTaskIndex = -1;
        for (Operation& sub : body) {
            OpClassification subClassification = classifyOperation(&sub);
            if (!subClassification.schedulable)
                return std::nullopt;
            if (subClassification.features) {
                if (firstTaskIndex < 0)
                    firstTaskIndex = static_cast<int64_t>(result.subOps.size());
                TaskFeatures subFeatures = *subClassification.features;
                result.subOps.push_back(subFeatures);
            }
        }
        if (firstTaskIndex < 0) {
            result.features.reset();
            return result;
        }
        const TaskFeatures& firstTask = result.subOps[firstTaskIndex];
        TaskFeatures features;
        features.op = opGroup;
        // Resource pipe of the aggregate: the pipe of its first sub-task
        // (the formulation models one exclusivity pipe per task).
        features.pipe = firstTask.pipe;
        features.resultTile = firstTask.resultTile;
        features.srcLoc = firstTask.srcLoc;
        features.dstLoc = firstTask.dstLoc;
        features.tile = firstTask.tile;
        features.hf32 = firstTask.hf32;
        result.features = features;
        result.trips = trips;
        return result;
    };

    if (auto nested = dyn_cast<scf::ForOp>(op)) {
        // A leaf loop only: no region iter args (cross-iteration state inside
        // the construct is not modeled) and a static trip count.
        if (!nested.getRegionIterArgs().empty())
            return std::nullopt;
        auto lower = getConstantIntValue(nested.getLowerBound());
        auto upper = getConstantIntValue(nested.getUpperBound());
        auto step = getConstantIntValue(nested.getStep());
        if (!lower || !upper || !step || *step <= 0 || *upper <= *lower)
            return std::nullopt;
        int64_t trips = (*upper - *lower + *step - 1) / *step;
        return classifyFlatBody(nested.getBody()->without_terminator(), trips);
    }
    if (isa<CubeGroupOp, VectorGroupOp>(op))
        return classifyFlatBody(op->getRegion(0).front().without_terminator(), 1);
    return std::nullopt;
}

// The optional task fields: the transfer locations (omitted when unset, e.g.
// the op-implied GM side of loads and stores) and the hf32 matmul parameter.
void appendOptionalFeatureAttrs(Builder& builder, const TaskFeatures& features, SmallVectorImpl<NamedAttribute>& attrs)
{
    if (features.srcLoc)
        attrs.push_back(
            builder.getNamedAttr("src_loc", TensorLocationAttr::get(builder.getContext(), *features.srcLoc)));
    if (features.dstLoc)
        attrs.push_back(
            builder.getNamedAttr("dst_loc", TensorLocationAttr::get(builder.getContext(), *features.dstLoc)));
    if (features.hf32)
        attrs.push_back(builder.getNamedAttr("hf32", builder.getBoolAttr(true)));
}

DictionaryAttr buildSubOpAttr(Builder& builder, const TaskFeatures& features)
{
    SmallVector<NamedAttribute, 9> attrs = {
        builder.getNamedAttr("op", builder.getStringAttr(features.op)),
        builder.getNamedAttr("pipe", ascendc::PipeAttr::get(builder.getContext(), features.pipe)),
        builder.getNamedAttr("tile_size", builder.getI32IntegerAttr(static_cast<int32_t>(taskTileSize(features)))),
        builder.getNamedAttr("dtype", TypeAttr::get(features.tile.getElementType())),
    };
    appendOptionalFeatureAttrs(builder, features, attrs);
    return builder.getDictionaryAttr(attrs);
}

DictionaryAttr buildTaskAttr(
    Builder& builder, int64_t taskId, const TaskFeatures& features, const SmallVector<TaskFeatures, 8>& subOps,
    int64_t trips)
{
    SmallVector<NamedAttribute, 11> attrs = {
        builder.getNamedAttr("task_id", builder.getI32IntegerAttr(static_cast<int32_t>(taskId))),
        builder.getNamedAttr("op", builder.getStringAttr(features.op)),
        builder.getNamedAttr("pipe", ascendc::PipeAttr::get(builder.getContext(), features.pipe)),
        builder.getNamedAttr("tile_size", builder.getI32IntegerAttr(static_cast<int32_t>(taskTileSize(features)))),
        builder.getNamedAttr("dtype", TypeAttr::get(features.tile.getElementType())),
    };
    appendOptionalFeatureAttrs(builder, features, attrs);
    if (!subOps.empty()) {
        SmallVector<Attribute, 8> subOpAttrs;
        for (const TaskFeatures& sub : subOps)
            subOpAttrs.push_back(buildSubOpAttr(builder, sub));
        attrs.push_back(builder.getNamedAttr("sub_ops", builder.getArrayAttr(subOpAttrs)));
        attrs.push_back(builder.getNamedAttr("trips", builder.getI32IntegerAttr(static_cast<int32_t>(trips))));
    }
    return builder.getDictionaryAttr(attrs);
}

struct MarkScheduleTaskPass : public asctile::impl::MarkScheduleTaskBase<MarkScheduleTaskPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        Builder builder(func.getContext());
        func.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) -> WalkResult { return markLoop(loop, builder); });
    }

    WalkResult markLoop(scf::ForOp loop, Builder& builder)
    {
        // Collect classifications for every body operation; any non-schedulable
        // operation excludes the whole loop (walk then descends to the nested
        // loops, which may be schedulable on their own).
        SmallVector<OpClassification, 8> classifications;
        for (Operation& op : loop.getBody()->without_terminator()) {
            OpClassification classification;
            if (auto aggregated = classifyAggregated(&op)) {
                classification = std::move(*aggregated);
            } else if (isa<scf::ForOp>(op)) {
                return WalkResult::advance();
            } else {
                classification = classifyOperation(&op);
            }
            if (!classification.schedulable)
                return WalkResult::advance();
            classifications.push_back(std::move(classification));
        }
        // A loop needs a schedule only when it has at least two tasks.
        int64_t numTasks = 0;
        for (const OpClassification& classification : classifications)
            numTasks += classification.features.has_value();
        if (numTasks < 2)
            return WalkResult::advance();
        int64_t taskId = 0;
        auto* classificationIt = classifications.begin();
        for (Operation& op : loop.getBody()->without_terminator()) {
            const OpClassification& classification = *classificationIt++;
            if (!classification.features.has_value())
                continue;
            TaskFeatures features = *classification.features;
            op.setAttr(
                attr::scheduleTask,
                buildTaskAttr(builder, taskId++, features, classification.subOps, classification.trips));
        }
        // The nested constructs of a scheduled loop are aggregated into its
        // tasks: do not schedule them independently.
        return WalkResult::skip();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createMarkScheduleTaskPass() { return std::make_unique<MarkScheduleTaskPass>(); }
