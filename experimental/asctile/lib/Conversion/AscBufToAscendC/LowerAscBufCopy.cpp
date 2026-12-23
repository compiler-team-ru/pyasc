/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Conversion/AscBufToAscendC/Passes.h"
#include "asctile/Dialect/AscBuf/IR/AscBuf.h"
#include "asctile/Dialect/AscTile/Utils/Utils.h"
#include "asctile/Dialect/AscendC/Utils/Attributes.h"

#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Dialect/Utils/ConstantOpBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "Common.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_LOWERASCBUFCOPY
#include "asctile/Conversion/AscBufToAscendC/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;
using namespace mlir::ascbuf;

namespace {

Value linearizeOffset(OpBuilder& builder, Location loc, ArrayRef<Value> tensorShape, ValueRange offsets)
{
    ascir::ConstantOpBuilder consts(builder);
    assert(offsets.size() == tensorShape.size() && "must be one offset for each dimension");
    Value linearOffset = consts.i32(0);
    Value stride = consts.i32(1);
    for (size_t i = tensorShape.size(); i-- > 0;) {
        Value next = builder.create<arith::MulIOp>(loc, offsets[i], stride);
        linearOffset = builder.create<arith::AddIOp>(loc, linearOffset, next);
        stride = builder.create<arith::MulIOp>(loc, tensorShape[i], stride);
    }
    return linearOffset;
}

struct TensorInfo {
    SmallVector<Value> shape;
    Value tensor;
    ascendc::BaseTensorType type;
};

// Shape of a buffer as SSA values: static dimensions become constants, dynamic
// ones are taken from the sizes attached to the defining op.
SmallVector<Value> getBufferShape(ConvertRewriter& rewriter, ShapedType type, ValueRange dynamicSizes)
{
    ascir::ConstantOpBuilder consts(rewriter);
    SmallVector<Value> shape;
    size_t dynamicSizeIndex = 0;
    for (int64_t dim : type.getShape()) {
        if (ShapedType::isDynamic(dim))
            shape.push_back(dynamicSizes[dynamicSizeIndex++]);
        else
            shape.push_back(consts.i32(dim));
    }
    return shape;
}

TensorInfo prepareTensorInfo(ConvertRewriter& rewriter, Location loc, Value base, ValueRange offsets = {})
{
    Value tensor = rewriter.getRemappedValue(base);
    auto type = cast<ascendc::BaseTensorType>(tensor.getType());

    auto globalBufferOp = asctile::searchDefiningOp<
        ascbuf::GlobalBufferOp, UnrealizedConversionCastOp, ascendc::GlobalTensorReinterpretCastOp, arith::BitcastOp>(
        base);
    assert(globalBufferOp && "can't find root ascbuf.global_buffer op");
    SmallVector<Value> shape =
        getBufferShape(rewriter, cast<ShapedType>(globalBufferOp->getResult().getType()), globalBufferOp->getSizes());
    if (!offsets.empty()) {
        Value linearOffset = linearizeOffset(rewriter, loc, shape, offsets);
        tensor = rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, type, tensor, linearOffset);
    }
    return {shape, tensor, type};
}

struct ConvertCopyGMToUB : ConvertOp<ascbuf::CopyOp> {
    using ConvertOp<ascbuf::CopyOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::CopyOp op, ConvertRewriter& rewriter) const override
    {
        if (!asctile::isInLocation(op.getSrc(), ascendc::AddressSpace::gm) ||
            !asctile::isInLocation(op.getDst(), ascendc::AddressSpace::ubuf))
            return failure();

        auto loc = op.getLoc();
        auto offsets = op.getSrcOffsets();
        TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getSrc(), offsets);
        auto padValue = op.getPadValue();
        Value dstTensor = rewriter.getRemappedValue(op.getDst());
        auto dstType = cast<ShapedType>(dstTensor.getType());
        auto dstShape = dstType.getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        if (!padValue) {
            auto elementType = dstType.getElementType();
            if (auto type = dyn_cast<IntegerType>(elementType)) {
                padValue = consts.create(type, 0);
            } else if (auto type = dyn_cast<FloatType>(elementType)) {
                padValue = consts.create(type, 0.0);
            } else {
                op.emitError("Element type not supported");
            }
        }
        auto dtypeSize = consts.i32(ascendc::getElementTypeSize(dstType));
        Value srcLastDim = srcInfo.shape.back();
        Value dstLastDimFixed = consts.i32(dstShape.back());
        auto srcLastDimDistFromOffset = rewriter.create<arith::SubIOp>(loc, srcLastDim, offsets.back());
        auto srcLastDimDistIsNeg =
            rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, srcLastDimDistFromOffset, const0);
        auto srcLastDimTailElems =
            rewriter.create<arith::SelectOp>(loc, srcLastDimDistIsNeg, const0, srcLastDimDistFromOffset);
        auto realShape = op.getRealShape();
        auto hasRealShape = !realShape.empty();
        Value dstLastDimTailElems = hasRealShape ? realShape.back() : dstLastDimFixed;
        auto lastDimElemsToCopy = rewriter.create<arith::MinSIOp>(loc, dstLastDimTailElems, srcLastDimTailElems);
        auto blockLen = rewriter.create<arith::MulIOp>(loc, lastDimElemsToCopy, dtypeSize);
        auto ubBlockSizeValue = consts.i32(ascendc::ubBlockSize);
        auto blockLenRemainder = rewriter.create<arith::RemSIOp>(loc, blockLen, ubBlockSizeValue);
        auto remainderIsZero = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, blockLenRemainder, const0);
        auto rightPadBytes = rewriter.create<arith::SelectOp>(
            loc, remainderIsZero, const0, rewriter.create<arith::SubIOp>(loc, ubBlockSizeValue, blockLenRemainder));
        auto alignedBlockSize = rewriter.create<arith::AddIOp>(loc, blockLen, rightPadBytes);
        auto rowSizeBytes = rewriter.create<arith::MulIOp>(loc, dstLastDimFixed, dtypeSize);
        if (hasRealShape) {
            auto hasGap =
                rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, rowSizeBytes, alignedBlockSize);
            auto ifHasGap = rewriter.create<scf::IfOp>(loc, hasGap, false);
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifHasGap.thenBlock());
            rewriter.create<ascendc::DuplicateL2Op>(loc, dstTensor, padValue, const0);
        }
        Value blockCount = const1;
        if (dstShape.size() > 1) {
            // innerRows = max(0, min(srcRows, dstRows + offsetRows) - offsetRows)
            // If realShape is provided, further limit innerRows to realShape[0]
            auto srcRows = srcInfo.shape[0];
            auto dstRows = consts.i32(dstShape[0]);
            auto offsetRows = offsets[0];
            auto endPos = rewriter.create<arith::AddIOp>(loc, dstRows, offsetRows);
            auto clampedEnd = rewriter.create<arith::MinSIOp>(loc, srcRows, endPos);
            auto rowCount = rewriter.create<arith::SubIOp>(loc, clampedEnd, offsetRows);
            Value innerRows = rewriter.create<arith::MaxSIOp>(loc, const0, rowCount);
            if (hasRealShape) {
                Value realRows = realShape[0];
                innerRows = rewriter.create<arith::MinSIOp>(loc, innerRows, realRows);
                auto padRows = rewriter.create<arith::SubIOp>(loc, dstRows, innerRows);
                auto padRowsIsPositive =
                    rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, padRows, const0);
                auto ifPadRows = rewriter.create<scf::IfOp>(loc, padRowsIsPositive, false);
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifPadRows.thenBlock());
                auto dstCols = consts.i32(dstShape.back());
                auto padOffset = rewriter.create<arith::MulIOp>(loc, innerRows, dstCols);
                auto padTensor = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dstType, dstTensor, padOffset);
                auto padCalCount = rewriter.create<arith::MulIOp>(loc, padRows, dstCols);
                auto dupOp = rewriter.create<ascendc::DuplicateL2Op>(loc, padTensor, padValue, padCalCount);
                dupOp->setAttr(ascendc::attr::calCountSet, rewriter.getUnitAttr());
            }
            blockCount = innerRows;
        }
        auto srcStrideElements = rewriter.create<arith::SubIOp>(loc, srcLastDim, lastDimElemsToCopy);
        auto srcStride = rewriter.create<arith::MulIOp>(loc, srcStrideElements, dtypeSize);
        auto rightPadElements = rewriter.create<arith::DivSIOp>(loc, rightPadBytes, dtypeSize);
        auto dstStrideBytes = rewriter.create<arith::SubIOp>(loc, rowSizeBytes, alignedBlockSize);
        auto dstStrideDataBlocks = rewriter.create<arith::DivSIOp>(loc, dstStrideBytes, ubBlockSizeValue);
        auto ui32Type = rewriter.getIntegerType(32, false);
        auto extParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
            ValueRange{blockCount, blockLen, srcStride, dstStrideDataBlocks, const0},
            rewriter.getTypeArrayAttr({rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
        auto padExtParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyPadExtParamsType>(getElementTypeOrSelf(dstType)),
            ValueRange{const1, const0, rightPadElements, padValue},
            rewriter.getTypeArrayAttr(
                {rewriter.getI32Type(), rewriter.getI32Type(), rewriter.getIntegerType(8, false), padValue.getType()}));
        auto copyOp =
            rewriter.create<ascendc::DataCopyPadExtL0Op>(loc, dstTensor, srcInfo.tensor, extParams, padExtParams);
        copyOp.setDirection(ascendc::TPosition::GM, ascendc::TPosition::VECCALC);
        rewriter.eraseOp(op);

        return success();
    }
};

// A global buffer is only introduced to feed buffer-semantics copies; once the
// copies are lowered it becomes a plain AscendC global tensor.
struct ConvertGlobalBuffer : ConvertOp<ascbuf::GlobalBufferOp> {
    using ConvertOp<ascbuf::GlobalBufferOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::GlobalBufferOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        Value tensor = rewriter.create<ascendc::GlobalTensorOp>(loc, typeConverter->convertType(op.getType()));
        rewriter.create<ascendc::GlobalTensorSetGlobalBufferOp>(loc, tensor, op.getBase(), /*size*/ Value{});
        rewriter.replaceOp(op, tensor);
        return success();
    }
};

struct ConvertBitcast : ConvertOp<ascbuf::BitcastOp> {
    using ConvertOp<ascbuf::BitcastOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::BitcastOp op, ConvertRewriter& rewriter) const override
    {
        auto targetType = typeConverter->convertType(op.getType());
        auto input = rewriter.getRemappedValue(op.getIn());
        rewriter.replaceOpWithNewOp<emitasc::ReinterpretCastOp>(op, targetType, input);
        return success();
    }
};

struct LowerAscBufCopyPass : public ascbuf::impl::LowerAscBufCopyBase<LowerAscBufCopyPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        BufferTypeConverter converter;
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target
            .addLegalDialect<ascendc::AscendCDialect, arith::ArithDialect, scf::SCFDialect, emitasc::EmitAscDialect>();
        target.addLegalOp<UnrealizedConversionCastOp>();
        target.addIllegalOp<ascbuf::CopyOp, ascbuf::GlobalBufferOp, ascbuf::BitcastOp>();
        RewritePatternSet patterns(context);
        patterns.add<
            //
            ConvertCopyGMToUB, ConvertGlobalBuffer, ConvertBitcast
            //
            >(converter, context);
        if (applyPartialConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createLowerAscBufCopyPass() { return std::make_unique<LowerAscBufCopyPass>(); }
