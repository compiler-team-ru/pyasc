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

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_ASSIGNVFGROUPTENSORS
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

ascendc::LocalTensorAutoOp resolveAllocation(Value value)
{
    while (Operation* definingOp = value.getDefiningOp()) {
        if (auto alloc = dyn_cast<ascendc::LocalTensorAutoOp>(definingOp))
            return alloc;
        if (definingOp->getNumOperands() != 1 ||
            !isa<UnrealizedConversionCastOp, ascendc::LocalTensorReinterpretCastOp>(definingOp))
            return {};
        value = definingOp->getOperand(0);
    }
    return {};
}

void assignGroupTensors(ascvf2::VFGroupOp group)
{
    SmallVector<ascendc::LocalTensorAutoOp, 4> tensors;
    group.getBody()->walk([&](ascendc::LocalTensorAutoOp tensor) {
        if (tensor->getNumOperands() == 0)
            tensors.push_back(tensor);
    });
    if (tensors.empty())
        return;

    Block* body = group.getBody();
    auto yield = cast<ascvf2::YieldOp>(body->getTerminator());

    SmallVector<ascendc::LocalTensorAutoOp, 4> outputs;
    for (Value opnd : yield.getOperands())
        if (auto alloc = resolveAllocation(opnd))
            outputs.push_back(alloc);
    SmallVector<ascendc::LocalTensorAutoOp, 4> temporaries;
    for (ascendc::LocalTensorAutoOp tensor : llvm::reverse(tensors))
        if (!llvm::is_contained(outputs, tensor))
            temporaries.push_back(tensor);

    auto escape = [&](ascendc::LocalTensorAutoOp tensor, Value argument) {
        tensor.getResult().replaceUsesWithIf(
            argument, [&](OpOperand& use) { return group->isProperAncestor(use.getOwner()); });
    };
    for (ascendc::LocalTensorAutoOp tensor : outputs) {
        tensor->moveBefore(group);
        group.getOutputTensorsMutable().append(tensor.getResult());
        unsigned position = group.getInputTensors().size() + group.getOutputTensors().size() - 1;
        escape(tensor, body->insertArgument(position, tensor.getType(), tensor.getLoc()));
    }
    for (ascendc::LocalTensorAutoOp tensor : temporaries) {
        tensor->moveBefore(group);
        group.getTempTensorsMutable().append(tensor.getResult());
        escape(tensor, body->addArgument(tensor.getType(), tensor.getLoc()));
    }
}

struct AssignVFGroupTensorsPass : public ascvf2::impl::AssignVFGroupTensorsBase<AssignVFGroupTensorsPass> {
    void runOnOperation() override
    {
        SmallVector<ascvf2::VFGroupOp, 4> groups;
        getOperation()->walk([&](ascvf2::VFGroupOp group) { groups.push_back(group); });
        for (ascvf2::VFGroupOp group : groups)
            assignGroupTensors(group);
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createAssignVFGroupTensorsPass()
{
    return std::make_unique<AssignVFGroupTensorsPass>();
}
