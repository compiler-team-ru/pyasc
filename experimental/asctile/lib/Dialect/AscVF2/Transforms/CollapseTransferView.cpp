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
#include "asctile/Dialect/AscVF2/Transforms/Passes.h"
#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_COLLAPSETRANSFERVIEW
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

bool addsOnlyUnitDimensions(ArrayRef<int64_t> srcShape, ArrayRef<int64_t> viewShape)
{
    if (viewShape.size() <= srcShape.size())
        return false;
    size_t srcDimension = 0;
    for (int64_t viewDimension : viewShape) {
        if (srcDimension < srcShape.size() && srcShape[srcDimension] == viewDimension) {
            ++srcDimension;
        } else if (viewDimension != 1) {
            return false;
        }
    }
    return srcDimension == srcShape.size();
}

bool isUnitInsertionView(memref::ReinterpretCastOp view)
{
    auto sourceType = dyn_cast<MemRefType>(view.getSource().getType());
    auto viewType = dyn_cast<MemRefType>(view.getType());
    if (!sourceType || !viewType || !sourceType.hasStaticShape() || !viewType.hasStaticShape() ||
        !sourceType.getLayout().isIdentity() || !viewType.getLayout().isIdentity() ||
        sourceType.getMemorySpace() != viewType.getMemorySpace() ||
        sourceType.getElementType() != viewType.getElementType())
        return false;
    if (!addsOnlyUnitDimensions(sourceType.getShape(), viewType.getShape()))
        return false;
    if (view.getStaticOffsets().size() != 1 || view.getStaticOffsets().front() != 0)
        return false;
    if (view.getStaticSizes() != viewType.getShape())
        return false;
    SmallVector<int64_t> strides(viewType.getRank(), 1);
    for (int64_t dimension = viewType.getRank() - 2; dimension >= 0; --dimension)
        strides[dimension] = strides[dimension + 1] * viewType.getShape()[dimension + 1];
    return view.getStaticStrides() == ArrayRef<int64_t>(strides);
}

memref::ReinterpretCastOp getView(vector::TransferReadOp readOp)
{
    if (auto view = readOp.getBase().getDefiningOp<memref::ReinterpretCastOp>())
        return view;
    return {};
}

struct CollapseViewRead : public OpRewritePattern<vector::TransferReadOp> {
    using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(vector::TransferReadOp op, PatternRewriter& rewriter) const override
    {
        if (op.hasOutOfBoundsDim())
            return failure();
        if (!llvm::all_of(op.getInBounds(), [](Attribute attr) { return cast<BoolAttr>(attr).getValue(); }))
            return failure();
        AffineMap map = op.getPermutationMap();
        bool broadcast = map.getNumResults() == 1 && isa<AffineConstantExpr>(map.getResult(0)) &&
                         cast<AffineConstantExpr>(map.getResult(0)).getValue() == 0;
        if (!broadcast && !map.isMinorIdentity())
            return failure();
        auto view = getView(op);
        if (!view || !isUnitInsertionView(view))
            return failure();
        auto viewType = cast<MemRefType>(view.getType());
        auto sourceType = cast<MemRefType>(view.getSource().getType());
        ValueRange indices = op.getIndices();
        if (indices.size() != static_cast<size_t>(viewType.getRank()))
            return failure();
        // Projects the view indices onto the pre-view dimensions; unit dimensions added by the view are dropped
        // because an in-bounds read addresses them with a zero index.
        SmallVector<Value> sourceIndices;
        sourceIndices.reserve(sourceType.getRank());
        size_t viewDimension = 0;
        for (int64_t sourceDimension : sourceType.getShape()) {
            while (viewType.getShape()[viewDimension] != sourceDimension)
                ++viewDimension;
            sourceIndices.push_back(indices[viewDimension]);
            ++viewDimension;
        }
        AffineMap sourceMap =
            broadcast ?
                AffineMap::get(sourceType.getRank(), 0, getAffineConstantExpr(0, op.getContext()), op.getContext()) :
                AffineMap::get(
                    sourceType.getRank(), 0, rewriter.getAffineDimExpr(sourceType.getRank() - 1), op.getContext());
        rewriter.replaceOpWithNewOp<vector::TransferReadOp>(
            op, op.getVectorType(), view.getSource(), sourceIndices, AffineMapAttr::get(sourceMap), op.getPadding(),
            op.getMask(), op.getInBounds());
        return success();
    }
};

struct CollapseTransferViewPass : public ascvf2::impl::CollapseTransferViewBase<CollapseTransferViewPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;

        RewritePatternSet patterns(&getContext());
        patterns.add<CollapseViewRead>(&getContext());
        if (failed(applyPatternsAndFoldGreedily(func, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createCollapseTransferViewPass()
{
    return std::make_unique<CollapseTransferViewPass>();
}
