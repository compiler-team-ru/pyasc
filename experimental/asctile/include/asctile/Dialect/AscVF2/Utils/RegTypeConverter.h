/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCTILE_DIALECT_ASCVF2_UTILS_REG_TYPE_CONVERTER_H
#define ASCTILE_DIALECT_ASCVF2_UTILS_REG_TYPE_CONVERTER_H

#include "asctile/Dialect/AscTile/IR/AscTile.h"
#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"

#include <climits>
#include <optional>

namespace mlir {
namespace ascvf2 {

struct RegTypeConverter : TypeConverter {
    // Mask buffers keep one byte per i1 element (the AscVF layout): the hardware mask store writes register-sized
    // units at element-granular addresses, so no bit packing happens in memory.
    static constexpr unsigned maskPackSize = CHAR_BIT;

    RegTypeConverter()
    {
        addConversion([](Type type) { return std::optional<Type>{type}; });
        addConversion([](asctile::LocalTensorType type) {
            return std::optional<Type>{ascendc::LocalTensorType::get(type.getShape(), type.getElementType())};
        });
        addConversion([](VectorType type) {
            if (type.getElementType().isInteger(1))
                return std::optional<Type>{ascendc::MaskRegType::get(type.getContext())};
            return std::optional<Type>{ascendc::RegTensorType::get(type.getContext(), type.getElementType())};
        });
        addConversion([](MemRefType type) -> std::optional<Type> {
            if (!type.getElementType().isInteger(1) || !type.hasStaticShape())
                return std::optional<Type>{};
            return std::optional<Type>{MemRefType::get(
                {type.getNumElements()}, IntegerType::get(type.getContext(), maskPackSize, IntegerType::Unsigned),
                AffineMap::getMultiDimIdentityMap(1, type.getContext()), type.getMemorySpace())};
        });
        // TODO: change to retrieving an attribute ascvf2::maskTypeAttr
        addConversion([](Value v) -> std::optional<Type> {
            Operation* op = v.getDefiningOp();
            if (!op)
                return std::nullopt;
            if (auto maskOp = dyn_cast<vector::MaskOp>(op)) {
                if (auto* maskedOp = ascvf2::getMaskedOperation(maskOp))
                    op = maskedOp;
            }
            return llvm::TypeSwitch<Operation*, std::optional<Type>>(op)
                .Case<arith::CmpIOp, arith::CmpFOp>([](auto op) {
                    auto type = dyn_cast<VectorType>(op.getLhs().getType());
                    if (!type)
                        return std::optional<Type>{};
                    auto maskType = ascendc::MaskRegType::get(
                        IntegerType::get(
                            type.getContext(), type.getElementType().getIntOrFloatBitWidth(), IntegerType::Unsigned));
                    return std::optional<Type>{maskType};
                })
                .Default([](Operation*) { return std::optional<Type>{}; });
        });
        addSourceMaterialization(addUnrealizedCast);
        addTargetMaterialization(addUnrealizedCast);
#if LLVM_VERSION_MAJOR < 22
        addArgumentMaterialization(addUnrealizedCast);
#endif
    }

private:
    static Value addUnrealizedCast(OpBuilder& builder, Type type, ValueRange inputs, Location loc)
    {
        return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
    }
};

} // namespace ascvf2
} // namespace mlir

#endif // ASCTILE_DIALECT_ASCVF2_UTILS_REG_TYPE_CONVERTER_H
