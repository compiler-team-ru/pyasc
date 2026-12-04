/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscBuf/IR/AscBuf.h"
#include "asctile/Dialect/AscBuf/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_BUFFERIZE
#include "asctile/Dialect/AscBuf/Transforms/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;

namespace {

struct ConvertBufferizableOp : OpInterfaceConversionPattern<ascbuf::BufferOp> {
    using OpInterfaceConversionPattern::OpInterfaceConversionPattern;

    LogicalResult matchAndRewrite(
        ascbuf::BufferOp op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        if (!op.hasPureTensorSemantics())
            return op.emitOpError("is partially converted which may be caused by earlier transformation errors");
        auto newOp = cast<ascbuf::BufferOp>(rewriter.create(
            op.getLoc(), op->getName().getIdentifier(), op->getOperands(), TypeRange{}, op->getAttrs()));
        SmallVector<Value, 4> inputs, outputs, temps;
        if (rewriter.getRemappedValues(newOp.getInputs(), inputs).failed())
            return failure();
        newOp.getInputsMutable().assign(inputs);
        if (rewriter.getRemappedValues(newOp.getOutputs(), outputs).failed())
            return failure();
        newOp.getOutputsMutable().assign(outputs);
        if (rewriter.getRemappedValues(newOp.getTemps(), temps).failed())
            return failure();
        newOp.getTempsMutable().assign(temps);
        rewriter.replaceOp(op, outputs);
        return success();
    }
};

struct ConvertEmptyTensor : OpConversionPattern<tensor::EmptyOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        tensor::EmptyOp op, tensor::EmptyOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto type = typeConverter->convertType<MemRefType>(op.getType());
        rewriter.replaceOpWithNewOp<memref::AllocaOp>(op, type);
        return success();
    }
};

struct ConvertGlobalTensor : OpConversionPattern<asctile::TensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        asctile::TensorOp op, asctile::TensorOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto type = typeConverter->convertType<MemRefType>(op.getType());
        rewriter.replaceOpWithNewOp<ascbuf::GlobalBufferOp>(op, type, op.getBase(), op.getSizes());
        return success();
    }
};

struct ConvertSplatConstant : OpConversionPattern<arith::ConstantOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        arith::ConstantOp op, arith::ConstantOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
        auto type = op.getType();
        if (!dense || !dense.isSplat() || !isa<asctile::LocalTensorType, asctile::GlobalTensorType>(type))
            return failure();
        Location loc = op.getLoc();
        Value scalar = rewriter.create<arith::ConstantOp>(loc, dense.getSplatValue<TypedAttr>());
        auto empty = rewriter.create<tensor::EmptyOp>(loc, type, ValueRange{});
        rewriter.replaceOpWithNewOp<ascbuf::FillOp>(op, type, empty, scalar);
        return success();
    }
};

struct ConvertDenseConstant : OpConversionPattern<arith::ConstantOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        arith::ConstantOp op, arith::ConstantOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
        auto type = op.getType();
        if (!dense || dense.isSplat() || !isa<asctile::LocalTensorType, asctile::GlobalTensorType>(type))
            return failure();
        Value buffer = rewriter.create<memref::AllocaOp>(op.getLoc(), typeConverter->convertType<MemRefType>(type));
        for (auto [i, value] : llvm::enumerate(dense.getValues<TypedAttr>())) {
            Location uloc = rewriter.getUnknownLoc();
            Value cst = rewriter.create<arith::ConstantOp>(uloc, value);
            Value idx = rewriter.create<arith::ConstantIndexOp>(uloc, i);
            rewriter.create<memref::StoreOp>(uloc, cst, buffer, ValueRange{idx});
        }
        rewriter.replaceOp(op, buffer);
        return success();
    }
};

struct BufferizePass : public ascbuf::impl::BufferizeBase<BufferizePass> {
    void runOnOperation() override
    {
        auto funcOp = getOperation();
        TypeConverter typeConverter;
        typeConverter.addConversion([](Type type) { return std::optional<Type>{type}; });
        typeConverter.addConversion([](asctile::LocalTensorType type) {
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, type.getEncoding());
        });
        typeConverter.addConversion([](asctile::GlobalTensorType type) {
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, type.getEncoding());
        });
        auto materialize = [](OpBuilder& builder, Type type, ValueRange inputs, Location loc) -> Value {
            return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
        };
        typeConverter.addArgumentMaterialization(materialize);
        typeConverter.addSourceMaterialization(materialize);
        typeConverter.addTargetMaterialization(materialize);
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addIllegalOp<tensor::EmptyOp>();
        target.addDynamicallyLegalOp<arith::ConstantOp>([](arith::ConstantOp op) {
            return !isa<asctile::LocalTensorType, asctile::GlobalTensorType>(op.getType());
        });
        target.markUnknownOpDynamicallyLegal([](Operation* op) {
            auto dps = dyn_cast<ascbuf::BufferOp>(op);
            return !dps || dps.hasPureBufferSemantics();
        });
        RewritePatternSet patterns(context);
        patterns.add<ConvertBufferizableOp, ConvertEmptyTensor, ConvertSplatConstant, ConvertDenseConstant>(
            typeConverter, context); // TODO: ConvertGlobalTensor
        if (applyFullConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createBufferizePass() { return std::make_unique<BufferizePass>(); }
