<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software: you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Out-of-order (OOO) execution scheduler

## 1. What it does

The auto-scheduler replaces the user-guessed `unroll_factor=2` pipelining recipe with a compiler-derived schedule. For
every eligible tile loop it:

1. classifies the body operations into hardware-pipe **tasks** with cost-model features (`MarkScheduleTask`);
2. builds a dependency graph (same-iteration SSA edges, loop-carried recurrences, and anti-dependencies on task
   results);
3. formulates the loop as a **modulo scheduling** problem and solves it with the **Z3 SMT solver**: the initiation
   interval (II), the pipeline stage and issue phase of every task, and the multi-buffer ring depth of every on-chip
   buffer, under per-scope memory-capacity constraints;
4. writes the solution back as an `asctile.schedule_solution` attribute on the loop.

The solved schedule is *latency-derived*: ring depth comes from the cost model (e.g. depth 3 when Cube latency ≈ 3× load
latency) instead of a fixed constant, and independent tasks (parallel MTE1+MTE2 operand loads, bias load ∥ compute) are
packed by makespan minimization instead of running in program order. The mechanism is implemented entirely in AscTile's
Python compiler layer and is *not* an LLM-based solver.

The feature is opt-in: `ooo_scheduler=False` by default. On any failure — missing `z3-solver` package, cost-model gap,
unmodelable body, infeasible formulation — the loop is left unscheduled with a warning, and the existing `unroll_factor`
pipeline behaves exactly as before.

## 2. How it works

### 2.1 Pipeline placement

The solve stage hooks into `Compiler.schedule_passes()` (`python/asctile/runtime/compiler.py`) right **after
`ApplyCVStrategy`**: CV regions have already been inlined into their per-sub-block form, and loop bodies are still
tile-level `scf.for` bodies over `asctile` ops, before scalar/API lowering explodes one tile op into many intrinsics:

```text
asctile transforms (location, transfer, split-cube-load)   ← unchanged
    ↓
PrepareCVStrategy / ApplyCVStrategy                        ← unchanged
    ↓
MarkScheduleTask        annotate ops with task features; aggregate leaf loops
ScheduleOOOExecution    build the problem, call the Python solver, attach schedule_solution
    ↓
matmul/math transforms, wrap/merge CV groups, LowerToAsc + AscendC passes    ← unchanged
```

`vf_fusion=True` kernels are also scheduled: the VF2 block runs much later in the pipeline, and the schedule describes
the CV-applied tile-level iteration structure — the issue order of
MTE/Cube/vector tasks and the ring depths of the boundary UB tiles. The VF2 register fusion then composes on top of the
solved structure (`ReorderGroupedOps`/`FuseVFLoops` reorder only inside the outlined groups). The architecture key
(`c310`/`c220`) selects the cost-model parameters.

### 2.2 Task extraction — `MarkScheduleTask`

`lib/Dialect/AscTile/Transforms/MarkScheduleTask.cpp` walks loops in pre-order and attaches an `asctile.schedule_task`
dictionary to every schedulable operation. A loop needs at least two tasks; a nested loop whose body was aggregated is
skipped so constructs are never double-marked.

IR mapping is direct because `asctile` ops are coarse-grained and location-annotated:

| Operation | Task `op` | Pipe |
|---|---|---|
| `load` GM→UB / GM→L1 | `load` | MTE2 |
| `store` from UB | `store` | MTE3 |
| `store`/`store_fixpipe` from L0C | `fixpipe_store` | FIXPIPE |
| `copy` L1→L0A/L0B/BT | `copy` | MTE1 |
| `copy` L0C→UB/L1 | `copy` | FIXPIPE |
| `copy` UB→L1 | `copy` | MTE3 |
| `matmul` / `matmul_acc` | `matmul` | CUBE |
| vector compute families (`arith`/`math`/vector-scalar ops) | family name | VECTOR |

The task features are serialized with dialect attributes: the pipe as an `ascendc::PipeAttr` (the attribute prints the
enum value: `pipe = 4 : i32` is MTE2, `pipe_m` is the cube pipe), the element type as a `TypeAttr` (`dtype = f32`), and
the transfer locations as `TensorLocationAttr`s. Unset locations are omitted — in particular the GM side of loads and
stores, which the operation kind implies (load: GM→dst, store/fixpipe_store: src→GM); the cost model reconstructs the
transfer path from `op`. Transfer sizes are derived from the bit width of `dtype`, so no separate width field is
serialized. For matmul `tile_size` carries the work `m*n*k` (derived from the lhs and result tile types), not
the result size. The `hf32` matmul parameter (fp32 inputs rounded to HF32) is serialized as its own `hf32 = true` field
and priced at the HF32 MAC rate. The Python contract carries the `ascendc::Pipe` and `TensorLocation` enum values and
exposes `dtype` through the existing `ir.Type` binding of `mlir::Type`; unpriced element types cross the boundary
unchanged.

Scalar arithmetic, constants, `cast`, `transpose`, `reshape`, `broadcast`, `accumulator`, and splat tensors are
**support operations**: they carry no task of their own and move with their producers. A body containing anything else
(a non-classifiable op) makes the whole loop unschedulable.

**Aggregated constructs.** A leaf `scf.for` (static trip count, no iter args) with a classifiable flat body becomes ONE
atomic task (`op = "group"`): sub-task features are serialized into `sub_ops`, the trip count into `trips`, and the
cost model prices the group as `trips * sum(sub costs)`. The nested loop moves through the schedule as a unit — its
sub-operations never interleave with the rest of the body.

### 2.3 Problem construction — `ScheduleOOOExecution`

`lib/Dialect/AscTile/Transforms/ScheduleOOOExecution.cpp` extracts, per marked loop:

- **Tasks** from the `asctile.schedule_task` attributes (task ids are body positions).
- **Dependencies**:
  - distance `0` — same-iteration SSA edges (resolved through support ops such as `cast`);
  - distance `1` — loop-carried recurrences: region iter args, i.e. the writer of each yielded value to the next
    iteration's readers (online-softmax state); an in-place mutated `matmul_acc` accumulator contributes its mutation
    writer; two tasks writing the same accumulator exclude the loop;
  - distance `-(b + 1)` — WAR protection of automatic buffer `b`: the version variable of the buffer replaces the fixed
    distance, so the next-iteration overwrite cannot pass the current-iteration reader.
- **Automatic buffers**: task results read inside the loop, sized by aligned byte size.
- A user `unroll_factor > 1` is forwarded as a `numStages` **cap** (the materialized ring never exceeds the requested
  unrolling); it does not disable the solve.

The extraction can never fail the compilation: every unmodelable situation just leaves the loop unscheduled.

### 2.4 The solve contract — `OOOScheduler.h`

The FFI boundary between the MLIR pass and the Python solver is a typed contract
(`include/asctile/Dialect/AscTile/Transforms/OOOScheduler.h`): `ScheduleTask`, `ScheduleDep`, `ScheduleBuffer`,
`ScheduleProblem`, `ScheduleSolution`, and the abstract `ScheduleSolver` interface. The structs are bound directly as
pybind11 classes with instance fields (`python/src/Passes.cpp`, exposed as `asctile.passes.asctile.*` and
re-exported from `runtime.ooo_scheduler`; `ScheduleDep::from/to` become `from_task`/`to_task` — the C++ names are
Python keywords).
Task dtypes reuse the core `ir.Type` binding and remain `mlir::Type` handles instead of being translated to a separate
cost-model enum.
The Python bridge (`PyScheduleSolver`) passes the problem to the callback as a bound `ScheduleProblem` (a copy, so the
callback does not borrow the pass's C++ problem object) and receives a `ScheduleSolution` back. Python exceptions are
propagated immediately; returning `None` raises a `ValueError`. There is no dict⇄struct translation: the Python driver
reads and writes the typed fields directly.

### 2.5 Cost model

`python/asctile/runtime/ooo_scheduler/cost_model.py` — analytic per-pipe latency/II estimates:

- C310 (Ascend 950PR / A5) parameters are **calibrated for the target hardware**: cube base 8 + throughput by dtype (fp16/bf16 8192, fp8/int8 16384, fp32 512), vector per-op throughputs, MTE2 GM→UB base 90 / II
  13, GM→L1 base 190 / II 64, MTE3 base 180, MTE1 base 5, fixpipe base 58, scalar 1; scope capacities UB 248 KiB, L1 512
  KiB, L0A/L0B 64 KiB, L0C 256 KiB.
- C220 (Ascend 910B/C / A2–A3) values are **initial estimates, to be calibrated**.
- Matmul latency: `base + ceil(2·tile_size / throughput)` (`tile_size` is the matmul work `m*n*k`). Group latency:
  `trips * Σ max(sub, 1)` (conservative serial sum; sub-pipe overlap inside one aggregate is not modeled).
- Unknown pipes/paths/dtypes raise a `ValueError`; the driver surfaces it as a cost-model-gap `RuntimeError`, which the
  bridge immediately propagates to the caller.

### 2.6 Z3 solver

`python/asctile/runtime/ooo_scheduler/solver.py` — modulo scheduling via binary search on the minimal II:

- **Variables**: per task the stage `k` (≥ 0) and phase `r` (`0 ≤ r < II`) with start time `k·II + r`; per automatic
  buffer a version variable `buf ∈ [1, num_stages]`; one shared `max_depth` for the unroll-by-max-depth materialization.
- **Constraints**: data dependencies (`start_v − start_u ≥ lat − II·distance`; negative distances go through the buffer
  version variables), same-pipe exclusivity (ordering booleans protecting forward and wrap-around hand-off by the issue
  interval), and per-scope memory knapsacks — `Σ versions × size ≤ capacity` per memory group, plus the epilogue worst
  case `max_depth · Σ(ring member sizes) + fixed_size ≤ capacity` (one extra slot is reserved per ring member for the
  drain).
- **II search**: binary search in `[max(iis), sum(latencies) + 1)`; if no II is feasible the solver returns the
  **sequential fallback** (program-order starts, all depths 1) rather than an error.
- **Determinism**: a private `z3.Context()` per solve, fixed seed 42,
  `rlimit` 1e6, a global lock around every solve, and stable solution normalization — identical inputs give
  bit-identical schedules, so the kernel cache stays correct.
- The `enable_offset` mode (AscTile default) models issue-slot separation; `False` uses the pairwise
  `|start_a − start_b| < II` constraint.

### 2.7 Driver

`python/asctile/runtime/ooo_scheduler/driver.py` — `make_solve_callback(arch, num_stages, reuse_alloc)`: computes task
costs, derives same-pipe exclusivity pairs, builds per-scope memory groups (UB, L1, L0A, L0B, L0C) with the epilogue
reserve, and — with `reuse_alloc=True` — pins L0A/L0B operands as `fixed_buffers` (single physical version, clones
packed later by `ReuseTensorAllocation`). With `reuse_alloc=False` L0 operands keep the conservative multi-version model,
which can leave zero capacity and force the sequential fallback on UB/L0-tight kernels. `PYASC_SCHEDULE_VERBOSE=1` dumps
the per-task schedule to stderr.

### 2.8 User surface

Two ordinary compile options, composable with launch-time kwargs and sweepable by `asctile.autotune` exactly like
`reuse_alloc` or tile sizes:

| Option | Default | Meaning |
|---|---|---|
| `ooo_scheduler` | `False` | solve modulo schedules for tile loops with the Z3 auto-scheduler |
| `schedule_num_stages` | `8` | maximum ring depth (buffer versions) offered to the solver |

The tuner can therefore pick per kernel whether the solved pipeline beats the sequential body, and at which depth: the
knob is measurable (vadd: stages 2/4/8/16 → 5000/4612/4732/4731 ticks — 4 is the optimum; deeper rings add slot overhead
without lowering II), so larger is not automatically faster. Under `ooo_scheduler`, `unroll_factor` stops meaning
"pipelining depth" on managed loops — it becomes a depth *cap* and issue-level parallelism within an iteration; the
"recommended value is 2" guidance in [software-pipelining.md](software-pipelining.md) is obsolete for managed loops.

## 3. Limitations (as built)

**Extraction coverage.**
- A single non-classifiable body operation (nested control flow, an op the cost model has no entry for, non-fp8/int8
  cube dtypes) excludes the whole loop.
- `vf_fusion=True` composition is structural, not modeled: the schedule is solved on the pre-VF2 body, so the cost model
  prices UB-tile compute rather than the register-level form VF2 produces — for compute-heavy loops the II is an
  approximation (the MTE/Cube balance is unaffected). The top-level affine normalization/fusion and LICM of the VF2
  block must also be shown to preserve solver-managed loops once the materialization stage lands.
- The solver needs ≥ 2 tasks per loop; degenerate loops are left alone.

**Cost model accuracy.** None of these miscompiles — a mispredicted loop is skipped or scheduled conservatively — but
each can produce a correct-yet-suboptimal schedule:
- GM→L1 transfer latency is size-independent (base latency only): streaming loops look compute-bound to the solver; the
  realized steady state runs at `max(II, busy, GM)`.
- Vector tasks are costed by the *first* local tensor operand/result seen: broadcast binary ops (`a[128,1] +
  b[128,128]`) and splats can be priced by the wrong (smaller) shape.
- Aggregated constructs are priced serially (`trips * Σ sub`): overlap between sub-tasks on different pipes inside one
  region or leaf loop is not modeled.
- Same-pipe exclusivity separates tasks by the *issue interval*, not by latency: a 1000-cycle MTE2 task formally blocks
  its pipe for `ii(mte2) = 13` cycles.
- One epilogue slot is reserved for every ring member even when the static trip count is an exact multiple of the unroll
  factor (no epilogue loop is emitted then).
- C220 parameters are uncalibrated estimates.

**Determinism of results.** The schedule is deterministic; the *performance* is not guaranteed monotonic in
`schedule_num_stages` — equal-II solutions with different depths/issue times are interchangeable for Z3 (MHA: caps 1/2/4
all retain II = 3144 and differ only in ticks), so actual-tick autotuning is still required.

## 4. Expected benefits

| # | Benefit | Why the solver gets it and the fixed `unroll_factor` does not |
|--|--|
| 1 | Deeper, latency-derived pipelining | ring depth from the cost model instead of the constant 2; steady-state II drops to the critical pipe |
| 2 | Optimal overlap inside bodies | makespan minimization packs independent tasks; program order does not |
| 3 | Adaptive multi-buffer depth | rings sized per buffer under a UB knapsack instead of unconditionally doubling every tile |
| 4 | Larger tiles become feasible | UB freed by right-sized rings buys bigger tiles, checked by construction |
| 5 | Precise GM hazard handling | dependency edges per conflicting pair vs blanket serialization |
| 6 | Fewer user-facing knobs | the "unroll_factor = 2" knowledge moves from docs/users into the compiler; retargeting C220 ↔ C310 needs no re-tuning (target knowledge lives in the cost model) |
| 7 | Deterministic, explainable schedules | fixed seed + private context ⇒ bit-identical binaries, a correct kernel cache, bisectable regressions, CI-assertable properties |
| 8 | Strategic value | the cost model is reusable by `asctile.autotune`; A5 TPUSH/TPOP extends the same formulation |

The biggest wins are imbalanced-pipe loops (matmul + light epilogue), UB-constrained kernels, and mixed Cube+Vector
kernels. Single-pipe straight-line bodies see no change (the solver degenerates to program order).

## 5. Risks

| Risk | Mitigation |
|--|--|
| `z3-solver` dependency | optional; missing Z3 and Python solve errors are reported immediately |
| Compile-time blow-up on large bodies | per-solve budget (`rlimit` = 1e6), task-count cap, tight binary-search bounds |
| Non-deterministic schedules | private Z3 context per solve, fixed seed, global lock, stable normalization (§2.6) |
| Cost model inaccuracy ⇒ mis-optimization | `PYASC_SCHEDULE_VERBOSE` dumps, autotune sweeps, sequential fallback, `VerifySync`/`ComputeMemoryConsumption` stay as final safety checks |
| UB overflow from deep rings | the knapsack constraints are the mitigation; `ComputeMemoryConsumption` is the hard final check |
| Interaction with existing mechanisms | solve runs after CV strategy application and before VF2; the VF2 block's loop restructuring must be re-validated with the materialization stage; user `unroll_factor` caps instead of conflicting |

## 6. Implementation status

| Stage | Component | State |
|--|--|--|
| 1 | Cost model `runtime/ooo_scheduler/cost_model.py` (C310 calibrated, C220 estimates) | done |
| 2 | `MarkScheduleTask` (classification, leaf-loop aggregation) | done |
| 3 | Z3 solver `runtime/ooo_scheduler/solver.py` (II search, knapsack, determinism, fallback) | done |
| 4 | `ScheduleOOOExecution` driver + `OOOScheduler.h` contract + Python bridge | done |
| 5 | Compile options, autotune composability | done |
| 6 | Materialization (body reorder, ring interleaving through `unroll_factor`) | follow-up |
| 7 | Static report (`PYASC_STATIC_ANALYSIS`) | follow-up |

Tests: lit coverage for marking (flat/aggregated bodies) and solve extraction (mock solver) under
`test/Dialect/AscTile/Transforms/`; unit tests for the cost model, the Z3 formulation, and the driver callback under
`python/test/unit/ooo_scheduler/`; an end-to-end MHA performance test under `python/test/target/`.
