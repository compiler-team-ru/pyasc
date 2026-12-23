/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LIB_CONVERSION_ASCBUFTOASCENDC_COMMON_H
#define LIB_CONVERSION_ASCBUFTOASCENDC_COMMON_H

#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

namespace mlir {
namespace ascbuf {

struct I1ReplacementType {
    using Int = int8_t;
    using UInt = uint8_t;

    static constexpr unsigned width = 8U;
    IntegerType iType;
    IntegerType uiType;

    explicit I1ReplacementType(MLIRContext* context)
        : iType(IntegerType::get(context, width, IntegerType::Signless)),
          uiType(IntegerType::get(context, width, IntegerType::Unsigned))
    {}
};

struct BufferTypeConverter : public TypeConverter {
    static Value addUnrealizedCast(OpBuilder& builder, Type type, ValueRange inputs, Location loc)
    {
        return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
    }

    BufferTypeConverter()
    {
        addConversion([](Type type) { return std::optional<Type>{type}; });
        addConversion([](asctile::LocalTensorType type) {
            auto elementType = type.getElementType();
            SmallVector<int64_t, 4> shape(type.getShape());
            if (elementType.isInteger(1)) {
                I1ReplacementType replType(type.getContext());
                shape = {static_cast<int64_t>(llvm::divideCeil(type.getNumElements(), replType.width))};
                elementType = replType.iType;
            }
            return ascendc::LocalTensorType::get(shape, elementType);
        });
        addConversion([](asctile::GlobalTensorType type) {
            return ascendc::GlobalTensorType::get(type.getShape(), type.getElementType());
        });
        addConversion([](MemRefType type) -> Type {
            if (type.getElementType().isInteger(1)) {
                I1ReplacementType replType(type.getContext());
                auto numElements = static_cast<int64_t>(llvm::divideCeil(type.getNumElements(), replType.width));
                type = MemRefType::get({numElements}, replType.iType, AffineMap{}, type.getMemorySpace());
            }
            auto attr = dyn_cast_if_present<IntegerAttr>(type.getMemorySpace());
            using AS = ascendc::AddressSpace;
            if (auto as = attr ? static_cast<AS>(attr.getValue().getSExtValue()) : AS::Default; as != AS::Default) {
                if (as == AS::gm)
                    return ascendc::GlobalTensorType::get(type.getShape(), type.getElementType());
                return ascendc::LocalTensorType::get(type.getShape(), type.getElementType());
            }
            return type;
        });
        addSourceMaterialization(addUnrealizedCast);
        addTargetMaterialization(addUnrealizedCast);
    }
};

using ConvertRewriter = ConversionPatternRewriter;

template <typename OpType>
struct ConvertOp : public OpConversionPattern<OpType> {
    using OpConversionPattern<OpType>::OpConversionPattern;
    using OpConversionPattern<OpType>::typeConverter;

    virtual LogicalResult matchAndRewrite(OpType, ConvertRewriter&) const
    {
        llvm_unreachable("matchAndRewrite must be overloaded");
    }

    LogicalResult matchAndRewrite(
        OpType op, [[maybe_unused]] typename OpType::Adaptor adaptor, ConvertRewriter& rewriter) const final
    {
        return matchAndRewrite(op, rewriter);
    }

    static int64_t calCount(Value tensor)
    {
        auto shaped = cast<ShapedType>(tensor.getType());
        assert(shaped.hasStaticShape() && "must be ShapedType with static shape");
        return shaped.getNumElements();
    }

    ascendc::LocalTensorReinterpretCastOp createReCastOp(
        OpBuilder& builder, Location loc, Value tensor, ArrayRef<int64_t> shape, Type elementType) const
    {
        auto type = ascendc::LocalTensorType::get(shape, elementType);
        return builder.create<ascendc::LocalTensorReinterpretCastOp>(loc, type, tensor);
    }
};

} // namespace ascbuf
} // namespace mlir

#endif // LIB_CONVERSION_ASCBUFTOASCENDC_COMMON_H
