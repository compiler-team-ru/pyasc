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
#include "asctile/Dialect/AscTile/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"

#include "ascir/Dialect/Asc/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_LEGALIZECUBEDATATRANSFER
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

bool isL0Location(TensorLocation loc) { return loc == TensorLocation::L0A || loc == TensorLocation::L0B; }

TensorType getTransposedType(LocalTensorType type)
{
    ArrayRef<int64_t> shape = type.getShape();
    SmallVector<int64_t, 2> transposedShape{shape[1], shape[0]};
    return type.cloneWith(transposedShape, type.getElementType());
}

const char* getTransposeAttrName(TensorLocation loc, bool isL1)
{
    if (loc == TensorLocation::L0A)
        return isL1 ? asctile::attr::transposeAL1 : asctile::attr::transposeAL0;
    return isL1 ? asctile::attr::transposeBL1 : asctile::attr::transposeBL0;
}

// A cube data-transfer chain describes how one L1 load feeds a cube (matrix
// multiplication) operand: load -> (L1 transpose) -> copy to L0A/L0B/BT ->
// (L0 transpose) -> matmul/accumulator. Chains are grouped by the load they
// originate from.
struct CubeDataTransferChain {
    TransposeOp l1Transpose;
    CopyOp copy;
    TransposeOp l0Transpose;
};

using ChainGroup = DenseMap<LoadOp, SmallVector<CubeDataTransferChain>>;

LogicalResult collectDataTransferChains(
    Value value, CubeDataTransferChain chain, LoadOp load, ChainGroup& byLoad, DenseSet<Value>& visited)
{
    if (!visited.insert(value).second)
        return success();
    if (value.getUses().empty()) {
        // Chain exhausted: a cube tile already copied to L0 still records its chain
        // even without a consumer, since marking/folding only need the load->copy
        // (->transpose) structure.
        if (chain.copy)
            byLoad[load].push_back(chain);
        return success();
    }
    for (OpOperand& use : value.getUses()) {
        Operation* user = use.getOwner();
        if (auto copy = dyn_cast<CopyOp>(user)) {
            chain.copy = copy;
            if (failed(collectDataTransferChains(copy.getResult(), chain, load, byLoad, visited)))
                return failure();
        } else if (auto bindScale = dyn_cast<BindScaleOp>(user)) {
            if (failed(collectDataTransferChains(bindScale.getResult(), chain, load, byLoad, visited)))
                return failure();
        } else if (auto transpose = dyn_cast<TransposeOp>(user)) {
            auto loc = transpose.getType().getLoc();
            if (loc == TensorLocation::L1) {
                chain.l1Transpose = transpose;
            } else if (isL0Location(loc)) {
                chain.l0Transpose = transpose;
            } else {
                transpose.emitError() << "Transpose op on Cube supports L1 or L0A/L0B locations only.";
                return failure();
            }
            if (failed(collectDataTransferChains(transpose.getResult(), chain, load, byLoad, visited)))
                return failure();
        } else if (auto forOp = dyn_cast<scf::ForOp>(user)) {
            auto iterArg = forOp.getTiedLoopRegionIterArg(&use);
            if (!iterArg) {
                forOp.emitError() << "L1 tensor used by scf.for must be an init argument.";
                return failure();
            }
            if (failed(collectDataTransferChains(iterArg, chain, load, byLoad, visited)))
                return failure();
        } else if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
            auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp());
            if (!forOp) {
                yieldOp.emitError() << "L1 tensor is yielded outside of a scf.for loop.";
                return failure();
            }
            unsigned index = use.getOperandNumber();
            if (index >= forOp.getRegionIterArgs().size()) {
                yieldOp.emitError() << "Unexpected scf.yield operand for L1 tensor.";
                return failure();
            }
            if (failed(collectDataTransferChains(forOp.getRegionIterArg(index), chain, load, byLoad, visited)))
                return failure();
            if (failed(collectDataTransferChains(forOp.getResult(index), chain, load, byLoad, visited)))
                return failure();
        } else if (isa<MatmulOp, MatmulAccOp, AccumulatorOp>(user)) {
            assert(chain.copy);
            byLoad[load].push_back(chain);
        } else {
            Operation* defOp = value.getDefiningOp();
            auto diag = defOp ? defOp->emitError() : mlir::emitError(value.getLoc());
            diag << "Cube tensor is expected to be used for copy, transpose or loop-carried copies only.";
            diag.attachNote(user->getLoc()) << "used here unexpectedly";
            return failure();
        }
    }
    return success();
}

LogicalResult buildCubeChains(func::FuncOp funcOp, ChainGroup& byLoad)
{
    auto result = funcOp.walk([&](LoadOp load) -> WalkResult {
        if (load.getType().getLoc() != TensorLocation::L1 || load->use_empty())
            return WalkResult::advance();
        DenseSet<Value> visited;
        CubeDataTransferChain chain;
        if (failed(collectDataTransferChains(load.getResult(), chain, load, byLoad, visited)))
            return WalkResult::interrupt();
        return WalkResult::advance();
    });
    if (result.wasInterrupted())
        return failure();
    return success();
}

void setUnitAttr(Operation* op, const char* attr) { op->setAttr(attr, UnitAttr::get(op->getContext())); }

void replaceWithTransposedOp(
    IRRewriter& rewriter, Operation* oldOp, Operation* newOp, TransposeOp transpose, const char* attr)
{
    newOp->setAttrs(oldOp->getAttrs());
    setUnitAttr(newOp, attr);
    rewriter.replaceOp(oldOp, newOp);
    rewriter.replaceOp(transpose, newOp);
}

LogicalResult markCubeTarget(ChainGroup& byLoad)
{
    for (auto& [load, chains] : byLoad) {
        std::optional<TensorLocation> targetLoc;
        for (CubeDataTransferChain& chain : chains) {
            auto loc = chain.copy.getType().getLoc();
            if (loc != TensorLocation::L0A && loc != TensorLocation::L0B && loc != TensorLocation::BT) {
                auto diag = load.emitError() << "L1 tensor copy to L0A/L0B/BT location is expected only.";
                diag.attachNote(chain.copy->getLoc()) << "used here unexpectedly";
                return failure();
            }
            if (targetLoc.has_value()) {
                if (loc != targetLoc.value()) {
                    auto diag = load.emitError()
                                << "The same L1 tensor should be copied only to tiles in same L0A/L0B location.";
                    diag.attachNote(chain.copy->getLoc()) << "copied here unexpectedly";
                    return failure();
                }
            } else {
                targetLoc = loc;
            }
        }
        if (targetLoc.value() == TensorLocation::L0A)
            setUnitAttr(load, attr::isMatrixA);
        else if (targetLoc.value() == TensorLocation::BT)
            setUnitAttr(load, attr::isBias);
    }
    return success();
}

LogicalResult applyL1Transpose(LoadOp load, MutableArrayRef<CubeDataTransferChain> chains, IRRewriter& rewriter)
{
    TransposeOp transpose = chains.front().l1Transpose;
    if (transpose.getType().getShape().size() != 2) {
        transpose.emitError() << "Transpose op on Cube supports 2-dim tensors only.";
        return failure();
    }
    std::optional<TensorLocation> expectedLoc;
    for (CubeDataTransferChain& chain : chains) {
        auto loc = chain.copy.getType().getLoc();
        if (!isL0Location(loc)) {
            auto diag = transpose.emitError()
                        << "Transpose op on L1 should be used by copy to L0A/L0B operations only.";
            diag.attachNote(chain.copy->getLoc()) << "unsupported copy op";
            return failure();
        }
        if (expectedLoc.has_value()) {
            if (loc != expectedLoc.value()) {
                auto diag = transpose.emitError() << "All users of transpose op on L1 should have same location.";
                diag.attachNote(chain.copy->getLoc()) << "copy op with different location";
                return failure();
            }
        } else {
            expectedLoc = loc;
        }
    }
    const char* attr = getTransposeAttrName(expectedLoc.value(), /*isL1=*/true);
    for (CubeDataTransferChain& chain : chains)
        setUnitAttr(chain.copy, attr);
    Type newType = getTransposedType(load.getType());
    rewriter.setInsertionPoint(load);
    LoadOp newOp = rewriter.create<LoadOp>(
        transpose.getLoc(), newType, load.getBase(), load.getOffsets(), load.getPadValue(), load.getRealShape());
    replaceWithTransposedOp(rewriter, load, newOp, transpose, attr);
    return success();
}

LogicalResult applyL0Transpose(LoadOp load, MutableArrayRef<CubeDataTransferChain> chains, IRRewriter& rewriter)
{
    bool hasTransposedCopy = llvm::any_of(chains, [](const CubeDataTransferChain& chain) { return chain.l0Transpose; });
    if (!hasTransposedCopy)
        return success();
    auto elemSize = ascendc::getElementTypeSize(load.getType());
    for (CubeDataTransferChain& chain : chains) {
        if (chain.l0Transpose && chain.copy.getType().getShape().size() != 2) {
            chain.l0Transpose.emitError() << "Transpose op on Cube supports 2-dim tensors only.";
            return failure();
        }
        if (!chain.copy.getResult().use_empty() && !chain.copy.getResult().hasOneUse()) {
            auto diag = load.emitError() << "Copy op should be used by a single operation.";
            diag.attachNote(chain.copy->getLoc()) << "unexpected user op";
            return failure();
        }
        if (elemSize != 2 && !chain.l0Transpose) {
            auto* transposeIt = llvm::find_if(chains, [](const CubeDataTransferChain& c) { return c.l0Transpose; });
            auto diag = transposeIt->l0Transpose.emitError()
                        << "All copy operations should be used by transpose op only.";
            diag.attachNote(chain.copy->getLoc()) << "op without transpose op user";
            return failure();
        }
    }
    for (CubeDataTransferChain& chain : chains) {
        if (!chain.l0Transpose)
            continue;
        CopyOp copyOp = chain.copy;
        const char* attr = getTransposeAttrName(chain.l0Transpose.getType().getLoc(), /*isL1=*/false);
        setUnitAttr(copyOp.getBase().getDefiningOp(), attr);
        Type newType = getTransposedType(copyOp.getType());
        rewriter.setInsertionPoint(copyOp);
        auto newOp = rewriter.create<CopyOp>(
            chain.l0Transpose.getLoc(), newType, copyOp.getBase(), copyOp.getOffsets(), copyOp.getDistribAttr());
        replaceWithTransposedOp(rewriter, copyOp, newOp, chain.l0Transpose, attr);
    }
    return success();
}

LogicalResult applyCubeTransposes(func::FuncOp funcOp, ChainGroup& byLoad)
{
    IRRewriter rewriter(funcOp.getContext());
    for (auto& [load, chains] : byLoad) {
        bool hasL1Transpose =
            llvm::any_of(chains, [](const CubeDataTransferChain& chain) { return chain.l1Transpose; });
        if (hasL1Transpose && !load.getResult().hasOneUse()) {
            auto* chainIt = llvm::find_if(chains, [](const CubeDataTransferChain& chain) { return chain.l1Transpose; });
            auto diag = chainIt->l1Transpose.emitError()
                        << "Transpose should be the only user of load to L1 operation.";
            diag.attachNote(load->getLoc()) << "load op with many uses";
            return failure();
        }
        if (hasL1Transpose) {
            if (failed(applyL1Transpose(load, chains, rewriter)))
                return failure();
        } else if (failed(applyL0Transpose(load, chains, rewriter))) {
            return failure();
        }
    }
    return success();
}

struct LegalizeCubeDataTransferPass : public asctile::impl::LegalizeCubeDataTransferBase<LegalizeCubeDataTransferPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        ChainGroup dataTransChains;
        if (failed(buildCubeChains(funcOp, dataTransChains))) {
            signalPassFailure();
            return;
        }
        if (failed(markCubeTarget(dataTransChains)) || failed(applyCubeTransposes(funcOp, dataTransChains))) {
            signalPassFailure();
            return;
        }
        funcOp->walk([this](TransposeOp op) {
            if (isL0Location(op.getType().getLoc())) {
                op.emitOpError() << "Transpose op on L0A/L0B is supported only for copy operation results from L1 "
                                    "loads.";
                signalPassFailure();
            }
        });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createLegalizeCubeDataTransferPass()
{
    return std::make_unique<LegalizeCubeDataTransferPass>();
}