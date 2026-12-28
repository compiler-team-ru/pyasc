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
#include "asctile/Dialect/AscVF/Utils/Utils.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
namespace ascvf {
#define GEN_PASS_DEF_INSERTVFSYNC
#include "asctile/Dialect/AscVF/Transforms/Passes.h.inc"
} // namespace ascvf
} // namespace mlir

using namespace mlir;

namespace {

struct TransferEffects {
    DenseSet<Value> reads;
    DenseSet<Value> writes;
};

bool isSupportedScanOperation(Operation* operation)
{
    return isa<affine::AffineForOp, affine::AffineYieldOp, vector::MaskOp, vector::YieldOp, vector::TransferReadOp,
               vector::TransferWriteOp, memref::AllocaOp, ascvf::BarrierOp, ascvf::YieldOp>(operation) ||
           isPure(operation);
}

LogicalResult collectTransferEffects(Operation* operation, TransferEffects& effects)
{
    WalkResult walkResult = operation->walk<WalkOrder::PreOrder>([&](Operation* nested) {
        if (!isSupportedScanOperation(nested)) {
            nested->emitOpError("unsupported side-effecting operation in AscVF synchronization scan");
            return WalkResult::interrupt();
        }
        if (!isa<vector::TransferReadOp, vector::TransferWriteOp>(nested))
            return WalkResult::advance();

        Value source = dyn_cast<vector::TransferReadOp>(nested) ? cast<vector::TransferReadOp>(nested).getBase() :
                                                                  cast<vector::TransferWriteOp>(nested).getBase();
        std::optional<Value> root = ascvf::resolveTensorAliasRoot(source);
        if (!root) {
            nested->emitOpError("cannot resolve vector transfer source for synchronization");
            return WalkResult::interrupt();
        }
        if (isa<vector::TransferWriteOp>(nested))
            effects.writes.insert(*root);
        else
            effects.reads.insert(*root);
        return WalkResult::advance();
    });
    if (walkResult.wasInterrupted())
        return failure();
    return success();
}

struct InsertVFSyncPass : public ascvf::impl::InsertVFSyncBase<InsertVFSyncPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf::vectorFuncAttr))
            return;

        SmallVector<Operation*, 8> topLevelOperations;
        for (Operation& operation : func.getBody().front())
            topLevelOperations.push_back(&operation);

        DenseSet<Value> pendingWrites;
        for (Operation* operation : topLevelOperations) {
            if (isa<ascvf::BarrierOp>(operation)) {
                pendingWrites.clear();
                continue;
            }

            TransferEffects effects;
            if (failed(collectTransferEffects(operation, effects))) {
                signalPassFailure();
                return;
            }
            if (llvm::any_of(effects.reads, [&](Value root) { return pendingWrites.contains(root); })) {
                OpBuilder builder(operation);
                builder.create<ascvf::BarrierOp>(operation->getLoc());
                pendingWrites.clear();
            }
            for (Value root : effects.writes)
                pendingWrites.insert(root);
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf::createInsertVFSyncPass() { return std::make_unique<InsertVFSyncPass>(); }
