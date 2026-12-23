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

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_BUFFERIZE
#include "asctile/Dialect/AscBuf/Transforms/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;

namespace {

// A global tensor may only be bufferized once every user works on memrefs.
// Consumers are ascbuf.copy and (recursively) arith.bitcast over a bufferizable
// tensor. Other consumers (e.g. asctile.store) still expect a tensor, so a
// tensor feeding them must stay in tensor form.
bool isBufferizableUser(Operation* user)
{
    if (isa<ascbuf::CopyOp>(user))
        return true;
    if (auto bitcast = dyn_cast<arith::BitcastOp>(user))
        return llvm::all_of(bitcast->getUsers(), isBufferizableUser);
    return false;
}

bool canBufferizeGlobalTensor(asctile::TensorOp op) { return llvm::all_of(op->getUsers(), isBufferizableUser); }

asctile::TensorOp findRootGlobalTensor(Value value)
{
    while (Operation* def = value.getDefiningOp()) {
        if (auto tensorOp = dyn_cast<asctile::TensorOp>(def))
            return tensorOp;
        auto bitcast = dyn_cast<arith::BitcastOp>(def);
        if (!bitcast)
            return nullptr;
        value = bitcast.getIn();
    }
    return nullptr;
}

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

        // Global tensors are not part of the DPS input/output/temp groups (e.g. the
        // source of a GM -> UB copy), so they are still tensor-typed at this point.
        // If the producer is bufferized, use its remapped value. Otherwise the
        // global tensor stays in tensor form for its non-bufferizable users (e.g.
        // asctile.store), so build a dedicated ascbuf.global_buffer view over the
        // same base for this copy.
        rewriter.setInsertionPoint(newOp);
        for (OpOperand& operand : newOp->getOpOperands()) {
            if (!isa<asctile::GlobalTensorType>(operand.get().getType()))
                continue;
            auto root = findRootGlobalTensor(operand.get());
            if (root && !canBufferizeGlobalTensor(root)) {
                auto rootType = typeConverter->convertType<MemRefType>(root.getType());
                Value buffer =
                    rewriter.create<ascbuf::GlobalBufferOp>(op.getLoc(), rootType, root.getBase(), root.getSizes());
                auto operandType = typeConverter->convertType<MemRefType>(operand.get().getType());
                if (operandType != rootType)
                    buffer = rewriter.create<ascbuf::BitcastOp>(op.getLoc(), operandType, buffer);
                operand.set(buffer);
            } else {
                operand.set(rewriter.getRemappedValue(operand.get()));
            }
        }

        rewriter.replaceOp(op, outputs);
        return success();
    }
};

struct ConvertAllocTensor : OpConversionPattern<bufferization::AllocTensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        bufferization::AllocTensorOp op, bufferization::AllocTensorOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        auto type = typeConverter->convertType<MemRefType>(op.getType());
        assert(type.getMemorySpace() == op.getMemorySpaceAttr());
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

// An arith.bitcast on a global tensor is bufferized together with its producer
// when the whole chain feeds only copies.
bool isBufferizableGlobalBitcast(arith::BitcastOp op)
{
    if (!isa<asctile::GlobalTensorType>(op.getIn().getType()) || !isa<asctile::GlobalTensorType>(op.getType()))
        return false;
    auto root = findRootGlobalTensor(op.getIn());
    return root && canBufferizeGlobalTensor(root);
}

struct ConvertGlobalBitcast : OpConversionPattern<arith::BitcastOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        arith::BitcastOp op, arith::BitcastOp::Adaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!isBufferizableGlobalBitcast(op))
            return failure();
        auto type = typeConverter->convertType(op.getType());
        rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, type, adaptor.getIn());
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
            auto ms = IntegerAttr::get(IntegerType::get(type.getContext(), 64U), static_cast<int64_t>(type.getLoc()));
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, ms);
        });
        typeConverter.addConversion([](asctile::GlobalTensorType type) {
            auto ms = IntegerAttr::get(
                IntegerType::get(type.getContext(), 64U), static_cast<int64_t>(ascendc::AddressSpace::gm));
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, ms);
        });
        auto materialize = [](OpBuilder& builder, Type type, ValueRange inputs, Location loc) -> Value {
            return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
        };
        typeConverter.addSourceMaterialization(materialize);
        typeConverter.addTargetMaterialization(materialize);
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addIllegalOp<bufferization::AllocTensorOp>();
        target.addDynamicallyLegalOp<asctile::TensorOp>(
            [](asctile::TensorOp op) { return !canBufferizeGlobalTensor(op); });
        target.addDynamicallyLegalOp<arith::BitcastOp>(
            [](arith::BitcastOp op) { return !isBufferizableGlobalBitcast(op); });
        target.markUnknownOpDynamicallyLegal([](Operation* op) {
            auto dps = dyn_cast<ascbuf::BufferOp>(op);
            return !dps || dps.hasPureBufferSemantics();
        });
        RewritePatternSet patterns(context);
        patterns.add<ConvertBufferizableOp, ConvertAllocTensor, ConvertGlobalTensor, ConvertGlobalBitcast>(
            typeConverter, context);
        if (applyFullConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

constexpr bool numEq(asctile::TensorLocation loc, ascendc::AddressSpace as)
{
    return static_cast<int64_t>(loc) == static_cast<int64_t>(as);
}

static_assert(numEq(asctile::TensorLocation::BT, ascendc::AddressSpace::biasbuf));
static_assert(numEq(asctile::TensorLocation::FIX, ascendc::AddressSpace::fbuf));
static_assert(numEq(asctile::TensorLocation::L0A, ascendc::AddressSpace::ca));
static_assert(numEq(asctile::TensorLocation::L0B, ascendc::AddressSpace::cb));
static_assert(numEq(asctile::TensorLocation::L0C, ascendc::AddressSpace::cc));
static_assert(numEq(asctile::TensorLocation::L1, ascendc::AddressSpace::cbuf));
static_assert(numEq(asctile::TensorLocation::UB, ascendc::AddressSpace::ubuf));

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createBufferizePass() { return std::make_unique<BufferizePass>(); }
