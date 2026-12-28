/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscVF/IR/AscVF.h"
#include "asctile/Dialect/AscVF/Transforms/Passes.h"
#include "asctile/Dialect/AscVF/Utils/RegTypeConverter.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace ascvf {
#define GEN_PASS_DEF_LEGALIZEVFGROUP
#include "asctile/Dialect/AscVF/Transforms/Passes.h.inc"
} // namespace ascvf
} // namespace mlir

using namespace mlir;

namespace {

struct ConvertVFGroup : public OpConversionPattern<ascvf::VFGroupOp> {
    using OpConversionPattern<ascvf::VFGroupOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ascvf::VFGroupOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (op.getNumResults() != op.getOutputTensors().size())
            return op.emitOpError("different number of result and outs values");
        if (failed(rewriter.convertRegionTypes(&op.getRegion(), *typeConverter)))
            return failure();
        auto newOp = rewriter.create<ascvf::VFGroupOp>(
            op.getLoc(), TypeRange{}, adaptor.getInputTensors(), adaptor.getOutputTensors(), adaptor.getTempTensors());
        rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(), newOp.getRegion().end());
        Operation* yieldOp = newOp.getBody()->getTerminator();
        SmallVector<Value> yieldOperands;
        if (failed(rewriter.getRemappedValues(yieldOp->getOperands(), yieldOperands)))
            return failure();
        rewriter.modifyOpInPlace(yieldOp, [&] { yieldOp->setOperands(ValueRange{}); });
        rewriter.replaceOp(op, newOp.getOutputTensors());
        return success();
    }
};

struct LegalizeVFGroupPass : public ascvf::impl::LegalizeVFGroupBase<LegalizeVFGroupPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        ascvf::RegTypeConverter typeConverter;
        ConversionTarget target(getContext());
        target.addDynamicallyLegalOp<ascvf::VFGroupOp>([](ascvf::VFGroupOp op) {
            return op.getNumResults() == 0 && llvm::none_of(op.getOperands(), [](Value operand) {
                       return isa<asctile::LocalTensorType>(operand.getType());
                   });
        });
        target.markUnknownOpDynamicallyLegal([](Operation*) { return true; });
        RewritePatternSet patterns(&getContext());
        patterns.add<ConvertVFGroup>(typeConverter, &getContext());
        if (failed(applyPartialConversion(func, target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf::createLegalizeVFGroupPass() { return std::make_unique<LegalizeVFGroupPass>(); }
