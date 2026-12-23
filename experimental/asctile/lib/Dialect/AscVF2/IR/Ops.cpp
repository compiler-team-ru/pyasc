/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscVF2/IR/AscVF2.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Dialect/Utils/CVGroupCanonicalization.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "asctile/Dialect/AscVF2/IR/AscVF2Ops.cpp.inc"

using namespace mlir;
using namespace mlir::ascvf2;

namespace {

auto process(Operation* op, Block* stopBlock, const std::function<void(Operation*)>& method)
{
    method(op);
    while (op->getBlock() != stopBlock) {
        op = op->getParentOp();
        method(op);
    }
}

void adjustLifetime(Operation*& firstOp, Operation*& lastOp, DominanceInfo& di)
{
    auto* commonBlock = di.findNearestCommonDominator(firstOp->getBlock(), lastOp->getBlock());
    Block* stopBlock = commonBlock;
    Operation* op = lastOp;
    process(lastOp, stopBlock, [&](Operation* parent) {
        if (auto vfFor = dyn_cast<emitasc::VFForOp>(parent))
            lastOp = vfFor.getBody()->getTerminator();
    });
    process(firstOp, stopBlock, [&](Operation* parent) {
        if (auto vfFor = dyn_cast<emitasc::VFForOp>(parent))
            firstOp = vfFor;
    });
}

using Interval = std::pair<Operation*, Operation*>;

SmallVector<Operation*> getUsersInside(Block* block, Value value, DominanceInfo& di)
{
    SmallVector<Operation*> users;
    llvm::copy_if(value.getUsers(), std::back_inserter(users), [&](Operation* op) {
        return di.dominates(block, op->getBlock());
    });
    return users;
}

bool isSingleUse(Block* block, Value value, DominanceInfo& di) { return getUsersInside(block, value, di).size() == 1; }

bool intersect(const Interval& lhs, const Interval& rhs, DominanceInfo& di)
{
    return ascendc::opPrecedes(rhs.first, lhs.second, di) && ascendc::opPrecedes(lhs.first, rhs.second, di);
}

Value getPhyAddr(Value memref)
{
    while (auto offset = memref.getDefiningOp<emitasc::PtrOffsetOp>())
        memref = offset.getBase();
    return memref;
}

template <typename CopyOp>
CopyOp findCopyOp(Operation* op)
{
    if (auto copyOp = dyn_cast<CopyOp>(op))
        return copyOp;
    auto offsetOp = dyn_cast<emitasc::PtrOffsetOp>(op);
    if (!offsetOp || !offsetOp.getResult().hasOneUse())
        return nullptr;
    return dyn_cast<CopyOp>(*offsetOp.getResult().getUsers().begin());
}

bool hasSameOffset(Value lhs, Value rhs)
{
    auto lhsOffset = lhs.getDefiningOp<emitasc::PtrOffsetOp>();
    auto rhsOffset = rhs.getDefiningOp<emitasc::PtrOffsetOp>();
    if (!lhsOffset || !rhsOffset)
        return lhs == rhs;

    Value lhsDynamicOffset = lhsOffset.getDynamicOffset();
    Value rhsDynamicOffset = rhsOffset.getDynamicOffset();
    if (lhsDynamicOffset && rhsDynamicOffset)
        return lhsDynamicOffset == rhsDynamicOffset;
    if (!lhsDynamicOffset && !rhsDynamicOffset)
        return lhsOffset.getStaticOffsetAttr() == rhsOffset.getStaticOffsetAttr();
    return false;
}

std::optional<Interval> getInterval(VFGroupOp groupOp, Value value, Value opnd, DominanceInfo& di)
{
    auto users = getUsersInside(groupOp.getBody(), value, di);
    if (llvm::is_contained(groupOp.getInputTensors(), opnd))
        users.emplace_back(groupOp);
    if (llvm::is_contained(groupOp.getOutputTensors(), opnd))
        users.emplace_back(groupOp.getBody()->getTerminator());
    llvm::stable_sort(users, [&](Operation* lhs, Operation* rhs) { return ascendc::opPrecedes(lhs, rhs, di); });
    if (users.empty())
        return std::nullopt;
    Operation* first = users.front();
    Operation* last = users.back();
    return Interval{first, last};
}

ascendc::LocalTensorGetPhyAddrV2Op findGetPhyAddrIn(VFGroupOp groupOp, Value value)
{
    SmallVector<Operation*> filtered;
    llvm::copy_if(
        value.getUsers(), std::back_inserter(filtered), [&](Operation* op) { return groupOp->isProperAncestor(op); });
    if (filtered.size() != 1)
        return nullptr;
    return dyn_cast<ascendc::LocalTensorGetPhyAddrV2Op>(filtered.back());
}

// The group region is isolated from above, so the body reaches a boundary tensor only through the block argument
// that mirrors its operand.
ascendc::LocalTensorGetPhyAddrV2Op findGetPhyAddr(VFGroupOp groupOp, OpOperand& opnd)
{
    Block* body = groupOp.getBody();
    unsigned argNumber = opnd.getOperandNumber();
    if (argNumber >= body->getNumArguments())
        return nullptr;
    return findGetPhyAddrIn(groupOp, body->getArgument(argNumber));
}

struct EraseUnusedGroupResults : public OpRewritePattern<VFGroupOp> {
    using OpRewritePattern<VFGroupOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(VFGroupOp op, PatternRewriter& rewriter) const override
    {
        if (op.getNumResults() == 0)
            return failure();
        auto yieldOp = cast<YieldOp>(op.getBody()->getTerminator());
        SmallVector<OpResult, 4> keptResults;
        SmallVector<Type, 4> resultTypes;
        SmallVector<Value, 4> yieldOperands;
        for (auto [index, result] : llvm::enumerate(op.getResults())) {
            if (result.use_empty())
                continue;
            keptResults.push_back(result);
            resultTypes.push_back(result.getType());
            yieldOperands.push_back(yieldOp.getOperand(index));
        }
        if (resultTypes.size() == op.getNumResults())
            return failure();

        auto newOp = rewriter.create<VFGroupOp>(
            op.getLoc(), resultTypes, op.getInputTensors(), op.getOutputTensors(), op.getTempTensors());
        rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(), newOp.getRegion().end());
        auto newYield = cast<YieldOp>(newOp.getBody()->getTerminator());
        rewriter.modifyOpInPlace(newYield, [&] { newYield.getOperandsMutable().assign(yieldOperands); });
        for (auto [oldResult, newResult] : llvm::zip_equal(keptResults, newOp.getResults()))
            oldResult.replaceAllUsesWith(newResult);
        rewriter.eraseOp(op);
        return success();
    }
};

} // namespace

bool VFGroupOp::canReuse(OpOperand& lhsOpnd, OpOperand& rhsOpnd)
{
    auto groupOp = cast<VFGroupOp>(getOperation());
    auto lhsOp = findGetPhyAddr(groupOp, lhsOpnd);
    if (!lhsOp)
        return false;
    auto rhsOp = findGetPhyAddr(groupOp, rhsOpnd);
    if (!rhsOp)
        return false;
    Value lhs = lhsOp.getResult();
    Value rhs = rhsOp.getResult();
    DominanceInfo di;
    auto lhsInfo = getInterval(groupOp, lhs, lhsOpnd.get(), di);
    auto rhsInfo = getInterval(groupOp, rhs, rhsOpnd.get(), di);
    if (!lhsInfo || !rhsInfo)
        return false;
    if (intersect(lhsInfo.value(), rhsInfo.value(), di))
        return false;
    if (!ascendc::opPrecedes(lhsInfo->second, rhsInfo->first, di)) {
        std::swap(lhs, rhs);
        std::swap(lhsInfo, rhsInfo);
    }
    auto lhsInfoLong = lhsInfo;
    auto rhsInfoLong = rhsInfo;
    adjustLifetime(lhsInfoLong->first, lhsInfoLong->second, di);
    adjustLifetime(rhsInfoLong->first, rhsInfoLong->second, di);
    if (ascendc::opPrecedes(lhsInfoLong->second, rhsInfoLong->first, di))
        return true;

    auto loadOp = findCopyOp<ascendc::DataCopyLoadOp>(lhsInfo->second);
    auto storeOp = findCopyOp<ascendc::DataCopyStoreOp>(rhsInfo->first);
    Value loadTensor = loadOp ? getPhyAddr(loadOp.getSrc()) : Value();
    Value storeTensor = storeOp ? getPhyAddr(storeOp.getDst()) : Value();
    if (loadOp && storeOp && loadTensor == lhs && storeTensor == rhs && ascendc::opPrecedes(loadOp, storeOp, di) &&
        loadOp->getBlock() == storeOp->getBlock() && hasSameOffset(loadOp.getSrc(), storeOp.getDst())) {
        auto loadType = dyn_cast<ascendc::RegTensorType>(loadOp.getDstReg().getType());
        auto storeType = dyn_cast<ascendc::RegTensorType>(storeOp.getSrcReg().getType());
        if (!loadType || !storeType ||
            ascendc::getTypeSize(loadType.getElementType()) < ascendc::getTypeSize(storeType.getElementType()))
            return false;
        Operation* outerLoopOp = loadOp.getOperation();
        while (auto parent = outerLoopOp->getParentOfType<emitasc::VFForOp>()) {
            outerLoopOp = parent;
        }
        auto outerLoop = dyn_cast_or_null<emitasc::VFForOp>(outerLoopOp);
        if (outerLoop && isSingleUse(outerLoop.getBody(), lhs, di) && isSingleUse(outerLoop.getBody(), rhs, di))
            return true;
        auto loop = dyn_cast<emitasc::VFForOp>(loadOp->getParentOp());
        if (loop && !loop->getParentOfType<emitasc::VFForOp>())
            return true;
    }
    return false;
}

void VFGroupOp::getCanonicalizationPatterns(RewritePatternSet& results, MLIRContext* context)
{
    results.add<EraseUnusedGroupResults>(context);
}

LogicalResult VFGroupOp::verify()
{
    if (getOperation()->getParentOfType<VFGroupOp>())
        return emitOpError("cannot be nested in another ascvf2.vf_group");

    auto yieldOp = cast<YieldOp>(getBody()->getTerminator());
    if (yieldOp.getNumOperands() != getNumResults()) {
        return emitOpError() << "number of yield operands (" << yieldOp.getNumOperands()
                             << ") must match number of results (" << getNumResults() << ")";
    }
    for (auto [result, operand] : llvm::zip_equal(getResults(), yieldOp.getOperands())) {
        if (result.getType() != operand.getType()) {
            return emitOpError() << "yield operand #" << result.getResultNumber() << " type " << operand.getType()
                                 << " does not match result type " << result.getType();
        }
    }

    auto walkResult = walk([&](Operation* op) {
        if (op != getOperation() && isa<VFGroupOp>(op)) {
            op->emitOpError("cannot be nested in another ascvf2.vf_group");
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(walkResult.wasInterrupted());
}

LogicalResult ToBufferOp::verify()
{
    auto tensorType = dyn_cast<asctile::LocalTensorType>(getTensor().getType());
    if (!tensorType || tensorType.getLoc() != asctile::TensorLocation::UB)
        return emitOpError("source must be a UB local tensor");
    auto memrefType = getResult().getType();
    auto memorySpace = dyn_cast_if_present<IntegerAttr>(memrefType.getMemorySpace());
    if (!memorySpace || memorySpace.getValue().getSExtValue() != static_cast<int64_t>(asctile::TensorLocation::UB))
        return emitOpError("result memory space must be UB");
    return success();
}

OpFoldResult ToBufferOp::fold(FoldAdaptor)
{
    auto source = getTensor().getDefiningOp<ToTensorOp>();
    if (source && source.getBuffer().getType() == getResult().getType())
        return source.getBuffer();
    return {};
}

LogicalResult ToTensorOp::verify()
{
    auto memrefType = getBuffer().getType();
    auto memorySpace = dyn_cast_if_present<IntegerAttr>(memrefType.getMemorySpace());
    if (!memorySpace || memorySpace.getValue().getSExtValue() != static_cast<int64_t>(asctile::TensorLocation::UB))
        return emitOpError("source memory space must be UB");
    auto tensorType = dyn_cast<asctile::LocalTensorType>(getResult().getType());
    if (!tensorType || tensorType.getLoc() != asctile::TensorLocation::UB)
        return emitOpError("result must be a UB local tensor");
    return success();
}

OpFoldResult ToTensorOp::fold(FoldAdaptor)
{
    auto source = getBuffer().getDefiningOp<ToBufferOp>();
    if (source && source.getTensor().getType() == getResult().getType())
        return source.getTensor();
    return {};
}

LogicalResult ReduceOp::verify()
{
    if (getDims().size() != 1 || cast<IntegerAttr>(getDims()[0]).getInt() != 0)
        return emitOpError("only reduction over vector dimension 0 is supported");
    if (getKind() != asctile::ReduceKind::Sum && getKind() != asctile::ReduceKind::Max &&
        getKind() != asctile::ReduceKind::Min)
        return emitOpError("only sum, max, and min reductions are supported");
    return success();
}

LogicalResult ReduceBlockOp::verify()
{
    if (getKind() != asctile::ReduceKind::Sum && getKind() != asctile::ReduceKind::Max &&
        getKind() != asctile::ReduceKind::Min)
        return emitOpError("only sum, max, and min reductions are supported");
    auto inputType = dyn_cast<VectorType>(getInput().getType());
    auto resultType = dyn_cast<VectorType>(getResult().getType());
    if (inputType.getRank() != 1 || resultType.getRank() != 1)
        return emitOpError("only rank-one vectors are supported");
    Type elementType = inputType.getElementType();
    if (!elementType.isIntOrFloat() || elementType.getIntOrFloatBitWidth() % CHAR_BIT != 0)
        return emitOpError("element size must be a whole number of bytes");
    unsigned elementSize = elementType.getIntOrFloatBitWidth() / CHAR_BIT;
    if (ascendc::ubBlockSize % elementSize != 0)
        return emitOpError("element size must divide the 32-byte data block");
    int64_t blockLength = ascendc::ubBlockSize / elementSize;
    int64_t inputLength = inputType.getDimSize(0);
    if (inputLength % blockLength != 0)
        return emitOpError("input length must be a multiple of the data block length");
    if (resultType.getDimSize(0) != inputLength / blockLength)
        return emitOpError("result length must be the input length divided by the data block length");
    return success();
}

LogicalResult ReducePairOp::verify()
{
    if (getKind() != asctile::ReduceKind::Sum)
        return emitOpError("only sum reductions are supported");
    auto inputType = dyn_cast<VectorType>(getInput().getType());
    auto resultType = dyn_cast<VectorType>(getResult().getType());
    int64_t inputLength = inputType.getDimSize(0);
    if (inputLength % 2 != 0)
        return emitOpError("input length must be even");
    if (resultType.getDimSize(0) != inputLength / 2)
        return emitOpError("result length must be half of the input length");
    return success();
}

Type SimpleMaskRegOp::getElementType() { return getType().getElementType(); }

LogicalResult SimpleMaskRegOp::verify()
{
    if (!getElementType())
        return emitOpError("must have element type in its result mask register type");
    if (getCountAttr() && getDynamicCount())
        return emitOpError("cannot specify both static and dynamic count");
    if (!getCountAttr() && !getDynamicCount())
        return emitOpError("must specify either static or dynamic count");
    return success();
}

bool CastOp::areCastCompatible(TypeRange inputs, TypeRange outputs)
{
    if (inputs.size() != 1 || outputs.size() != 1)
        return false;
    auto inType = dyn_cast<VectorType>(inputs.front());
    auto outType = dyn_cast<VectorType>(outputs.front());
    return inType && outType && inType.getShape() == outType.getShape() && inType.getElementType().isIntOrFloat() &&
           outType.getElementType().isIntOrFloat();
}

//===----------------------------------------------------------------------===//
// AscVF2Dialect
//===----------------------------------------------------------------------===//

void AscVF2Dialect::registerOps()
{
    addOperations<
#define GET_OP_LIST
#include "asctile/Dialect/AscVF2/IR/AscVF2Ops.cpp.inc"
        >();
}
