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
#include "asctile/Dialect/AscVF/IR/AscVF.h"
#include "asctile/Dialect/AscendC/IR/Interfaces.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Utils/Inlining.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/DialectImplementation.h"

// Inline dialect definitions
#include "asctile/Dialect/AscVF/IR/AscVFDialect.cpp.inc"

using namespace mlir;
using namespace mlir::ascvf;

//===----------------------------------------------------------------------===//
// AscVFDialect
//===----------------------------------------------------------------------===//

void AscVFDialect::initialize()
{
    registerAttributes();
    registerTypes();
    registerOps();
    addInterface<ascir::PermissiveInlinerInterface>();
}

//===----------------------------------------------------------------------===//
// External models
//===----------------------------------------------------------------------===//

namespace {

struct VFGroupSrcModel : public ascendc::OpWithSrc::ExternalModel<VFGroupSrcModel, ascvf::VFGroupOp> {
    SmallVector<Value> getSrcTensors(Operation* op) const
    {
        return llvm::to_vector(cast<ascvf::VFGroupOp>(op).getInputTensors());
    }
};

struct VFGroupReusableSrcModel
    : public ascendc::OpWithReusableSrc::ExternalModel<VFGroupReusableSrcModel, ascvf::VFGroupOp> {
    SmallVector<Value> getSrcTensors(Operation* op) const { return cast<ascendc::OpWithSrc>(op).getSrcTensors(); }

    SmallVector<Value> getDstTensors(Operation* op) const { return cast<ascendc::OpWithDst>(op).getDstTensors(); }

    bool canReuse(Operation* op, OpOperand& src, OpOperand& dst) const
    {
        return cast<ascvf::VFGroupOp>(op).canReuse(src, dst);
    }
};

struct VFGroupDstModel : public ascendc::OpWithDst::ExternalModel<VFGroupDstModel, ascvf::VFGroupOp> {
    SmallVector<Value> getDstTensors(Operation* op) const
    {
        auto group = cast<ascvf::VFGroupOp>(op);
        SmallVector<Value> tensors;
        tensors.append(group.getOutputTensors().begin(), group.getOutputTensors().end());
        tensors.append(group.getTempTensors().begin(), group.getTempTensors().end());
        return tensors;
    }
};

template <typename OpT>
struct MaskableElementwiseModel
    : public vector::MaskableOpInterface::ExternalModel<MaskableElementwiseModel<OpT>, OpT> {
    Type getExpectedMaskType(Operation* op) const
    {
        auto vectorType = cast<VectorType>(op->getResult(0).getType());
        return VectorType::get(vectorType.getShape(), Builder(op->getContext()).getI1Type());
    }

    bool supportsPassthru(Operation*) const { return true; }
};

template <typename... Ops>
void attachMaskableElementwiseModels(MLIRContext* context)
{
    (Ops::template attachInterface<MaskableElementwiseModel<Ops>>(*context), ...);
}

} // namespace

void ascvf::registerExternalModels(DialectRegistry& registry)
{
    registry.addExtension(+[](MLIRContext* context, AscVFDialect*) {
        ascvf::VFGroupOp::attachInterface<VFGroupSrcModel>(*context);
        ascvf::VFGroupOp::attachInterface<VFGroupDstModel>(*context);
        ascvf::VFGroupOp::attachInterface<VFGroupReusableSrcModel>(*context);
        // TODO: Declare common interface in TableGen
        attachMaskableElementwiseModels<
            ascvf::AddSOp, ascvf::SubSOp, ascvf::MulSOp, ascvf::DivSOp, ascvf::MinSOp, ascvf::MaxSOp, ascvf::ShLSOp,
            ascvf::ShRSOp, ascvf::LeakyReluOp, ascvf::ReluOp, ascvf::NotOp, ascvf::CastOp, ascvf::ArangeOp,
            ascvf::ReduceOp, ascvf::FusedAbsSubOp, ascvf::FusedExpSubOp>(context);
    });
    registry.addExtension(+[](MLIRContext* context, arith::ArithDialect*) {
        attachMaskableElementwiseModels<
            arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::DivFOp,
            arith::DivSIOp, arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MaxSIOp,
            arith::MinSIOp, arith::AndIOp, arith::OrIOp, arith::NegFOp>(context);
    });
    registry.addExtension(+[](MLIRContext* context, math::MathDialect*) {
        attachMaskableElementwiseModels<math::AbsFOp, math::AbsIOp, math::ExpOp, math::LogOp, math::SqrtOp>(context);
    });
}
