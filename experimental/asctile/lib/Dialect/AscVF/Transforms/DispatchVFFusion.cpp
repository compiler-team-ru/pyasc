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

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <map>
#include <set>

namespace mlir {
namespace ascvf {
#define GEN_PASS_DEF_DISPATCHVFFUSION
#include "asctile/Dialect/AscVF/Transforms/Passes.h.inc"
} // namespace ascvf
} // namespace mlir

using namespace mlir;

namespace {

void insertBarrierOp(func::FuncOp funcOp)
{
    Block& body = funcOp.getBody().front();
    for (auto& op : body.without_terminator()) {
        OpBuilder builder(&op);
        builder.create<ascvf::BarrierOp>(builder.getUnknownLoc());
    }
}

void addPasses(mlir::OpPassManager& pm, int repeatTimes)
{
    pm.addPass(ascvf::createReorderGroupedOpsPass());
    for (int i = 0; i < repeatTimes; ++i) {
        pm.addPass(ascvf::createFuseVFLoopsPass());
        pm.addPass(ascvf::createReorderGroupedOpsPass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    for (int i = 0; i < repeatTimes; ++i) {
        pm.addPass(ascvf::createPromoteMemToRegPass());
        pm.addPass(ascvf::createDropDeadWritePass());
        pm.addPass(ascvf::createMergeIntoTransferPass());
        pm.addPass(createLoopInvariantCodeMotionPass());
        pm.addPass(ascvf::createHoistTransferReadPass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
}

int calculateCanonicalizationSteps(func::FuncOp funcOp)
{
    int maxNested = 0;
    std::map<affine::AffineForOp, int> nestedLevel;
    funcOp->walk<WalkOrder::PreOrder>([&](affine::AffineForOp forOp) {
        if (auto parent = forOp->getParentOfType<affine::AffineForOp>()) {
            int level = nestedLevel[parent] + 1;
            nestedLevel[forOp] = level;
            maxNested = std::max(maxNested, level);
        } else {
            nestedLevel[forOp] = 0;
        }
    });
    return maxNested + 1;
}

struct DispatchVFFusionPass : public ascvf::impl::DispatchVFFusionBase<DispatchVFFusionPass> {
    void runOnOperation() override
    {
        ModuleOp moduleOp = getOperation();
        auto builder = OpBuilder::atBlockBegin(moduleOp.getBody());
        SmallVector<func::FuncOp> functions;
        moduleOp->walk([&](func::FuncOp funcOp) { functions.push_back(funcOp); });
        for (func::FuncOp funcOp : functions) {
            if (!funcOp->getAttr(ascvf::vectorFuncAttr))
                continue;

            int repeatTimes = calculateCanonicalizationSteps(funcOp);
            OpPassManager pipeline(func::FuncOp::getOperationName(), OpPassManager::Nesting::Explicit);
            addPasses(pipeline, repeatTimes);

            insertBarrierOp(funcOp);
            IRMapping mapping;
            auto cloned = funcOp.clone(mapping);
            builder.insert(cloned);
            cloned.setName((funcOp.getName() + "_cloned").str());
            llvm::DenseMap<Operation*, Operation*> link;
            funcOp->walk([&](ascvf::BarrierOp barrierOp) {
                Operation* origOp = barrierOp.getOperation();
                link[mapping.lookup(origOp)] = origOp;
            });
            if (runPipeline(pipeline, cloned).failed()) {
                signalPassFailure();
                return;
            }

            OpPassManager eraseBarrierPass(func::FuncOp::getOperationName(), OpPassManager::Nesting::Explicit);
            eraseBarrierPass.addPass(ascvf::createEraseBarrierPass());
            if (runPipeline(eraseBarrierPass, cloned).failed()) {
                signalPassFailure();
                return;
            }
            std::set<Operation*> existBarriers;
            cloned->walk([&](ascvf::BarrierOp barrierOp) { existBarriers.insert(link[barrierOp]); });
            funcOp->walk([&](ascvf::BarrierOp barrierOp) {
                if (existBarriers.count(barrierOp)) {
                    OpBuilder barrierBuilder(barrierOp);
                    barrierBuilder.create<ascendc::LocalMemBarOp>(
                        barrierBuilder.getUnknownLoc(), ascendc::MemType::VEC_STORE, ascendc::MemType::VEC_LOAD);
                }
                barrierOp.erase();
            });
            cloned.erase();

            if (runPipeline(pipeline, funcOp).failed())
                signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf::createDispatchVFFusionPass() { return std::make_unique<DispatchVFFusionPass>(); }
