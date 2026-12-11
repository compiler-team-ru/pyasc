// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt --asctile-mark-schedule-task %s | FileCheck %s

// CHECK-LABEL: func.func public @vadd_loop(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 1 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = arith.addf %0, %1 {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %2, %arg0[%arg2] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 3 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @vadd_loop(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %y = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %z = arith.addf %x, %y : tensor<128xf32, #asctile.local<UB>>
    asctile.store %z, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @vec_scalar_loop(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = arith.muli %arg2, %c128_i32 : i32
// CHECK-NEXT:    %1 = asctile.load %arg0[%0] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 256 : i32}} : tensor<?xf32, #asctile.global>, tensor<256xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = asctile.adds %1, %cst {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 1 : i32, tile_size = 256 : i32}} : tensor<256xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %2, %arg0[%0] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 2 : i32, tile_size = 256 : i32}} : tensor<256xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @vec_scalar_loop(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c128 = arith.constant 128 : i32
  %cst = arith.constant 1.0 : f32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %off = arith.muli %i, %c128 : i32
    %x = asctile.load %base[%off] : tensor<?xf32, #asctile.global>, tensor<256xf32, #asctile.local<UB>>
    %z = asctile.adds %x, %cst : tensor<256xf32, #asctile.local<UB>>
    asctile.store %z, %base[%off] : tensor<256xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @matmul_loop(%arg0: tensor<?xf16, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f16, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 512 : i32}} : tensor<?xf16, #asctile.global>, tensor<16x32xf16, #asctile.local<UB>>
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f16, op = "load", pipe = 4 : i32, task_id = 1 : i32, tile_size = 512 : i32}} : tensor<?xf16, #asctile.global>, tensor<32x16xf16, #asctile.local<UB>>
// CHECK-NEXT:    %2 = asctile.matmul %0, %1 {asctile.schedule_task = {dtype = f16, op = "matmul", pipe = 2 : i32, task_id = 2 : i32, tile_size = 8192 : i32}} : tensor<16x32xf16, #asctile.local<UB>>, tensor<32x16xf16, #asctile.local<UB>> -> tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %3 = asctile.cast <default> %2 : tensor<16x16xf32, #asctile.local<UB>> to tensor<16x16xf16, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %3, %arg0[%arg2] {asctile.schedule_task = {dtype = f16, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 3 : i32, tile_size = 256 : i32}} : tensor<16x16xf16, #asctile.local<UB>>, tensor<?xf16, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @matmul_loop(%base: tensor<?xf16, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %cst = arith.constant 0.0 : f32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %a = asctile.load %base[%i] : tensor<?xf16, #asctile.global>, tensor<16x32xf16, #asctile.local<UB>>
    %b = asctile.load %base[%i] : tensor<?xf16, #asctile.global>, tensor<32x16xf16, #asctile.local<UB>>
    %c = asctile.matmul %a, %b : tensor<16x32xf16, #asctile.local<UB>>, tensor<32x16xf16, #asctile.local<UB>> -> tensor<16x16xf32, #asctile.local<UB>>
    %d = asctile.cast <default> %c : tensor<16x16xf32, #asctile.local<UB>> to tensor<16x16xf16, #asctile.local<UB>>
    asctile.store %d, %base[%i] : tensor<16x16xf16, #asctile.local<UB>>, tensor<?xf16, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @single_task(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @single_task(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
  }
  return
}

// CHECK-LABEL: func.func public @nested_control_flow(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32, %arg2: i1) {
// CHECK:       scf.for %arg3 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg3] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    scf.if %arg2 {
// CHECK-NEXT:      asctile.store %0, %arg0[%arg3] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @nested_control_flow(%base: tensor<?xf32, #asctile.global>, %iv: i32, %cond: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    scf.if %cond {
      asctile.store %x, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
    }
  }
  return
}

// CHECK-LABEL: func.func public @atomic_loop(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.atomic_rmw<Add> %0, %arg0[%arg2] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @atomic_loop(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %cst = arith.constant 1.0 : f32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    asctile.atomic_rmw <Add> %x, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @leaf_loop_body(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 27 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
// CHECK-NEXT:    %1 = asctile.accumulator : tensor<16x8xf32, #asctile.local<L0C>>
// CHECK-NEXT:    scf.for %arg3 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
// CHECK-NEXT:      %3 = asctile.copy %0[%c0_i32, %arg3] : tensor<16x8xf32, #asctile.local<L1>>, tensor<16x8xf32, #asctile.local<L0A>>
// CHECK-NEXT:      asctile.matmul_acc %1, %3, %3 : tensor<16x8xf32, #asctile.local<L0C>>, tensor<16x8xf32, #asctile.local<L0A>>, tensor<16x8xf32, #asctile.local<L0A>>
// CHECK-NEXT:    } {asctile.schedule_task = {dst_loc = 23 : i32, dtype = f32, op = "group", pipe = 3 : i32, src_loc = 27 : i32, sub_ops = [{dst_loc = 23 : i32, dtype = f32, op = "copy", pipe = 3 : i32, src_loc = 27 : i32, tile_size = 128 : i32}, {dtype = f32, op = "matmul", pipe = 2 : i32, tile_size = 1024 : i32}], task_id = 1 : i32, tile_size = 128 : i32, trips = 2 : i32}}
// CHECK-NEXT:    %2 = asctile.copy %1[%c0_i32, %c0_i32] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "copy", pipe = 10 : i32, src_loc = 25 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<16x8xf32, #asctile.local<L0C>>, tensor<16x8xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %2, %arg0[%arg2] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 3 : i32, tile_size = 128 : i32}} : tensor<16x8xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @leaf_loop_body(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
    %acc = asctile.accumulator : tensor<16x8xf32, #asctile.local<L0C>>
    scf.for %j = %c0 to %c2 step %c1 : i32 {
      %l0a = asctile.copy %x[%c0, %j] : tensor<16x8xf32, #asctile.local<L1>>, tensor<16x8xf32, #asctile.local<L0A>>
      asctile.matmul_acc %acc, %l0a, %l0a : tensor<16x8xf32, #asctile.local<L0C>>, tensor<16x8xf32, #asctile.local<L0A>>, tensor<16x8xf32, #asctile.local<L0A>>
    }
    %u = asctile.copy %acc[%c0, %c0] : tensor<16x8xf32, #asctile.local<L0C>>, tensor<16x8xf32, #asctile.local<UB>>
    asctile.store %u, %base[%i] : tensor<16x8xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @carried_leaf_loop(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       %0 = asctile.load %arg0[%c0_i32] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<UB>>
// CHECK-NEXT:  scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
// CHECK-NEXT:    %2 = scf.for %arg3 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg4 = %0) -> (tensor<16x8xf32, #asctile.local<UB>>)  : i32 {
// CHECK-NEXT:      %3 = asctile.copy %1[%c0_i32, %arg3] {asctile.schedule_task = {dst_loc = 23 : i32, dtype = f32, op = "copy", pipe = 3 : i32, src_loc = 27 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<16x8xf32, #asctile.local<L1>>, tensor<16x8xf32, #asctile.local<L0A>>
// CHECK-NEXT:      %4 = asctile.matmul %3, %3 {asctile.schedule_task = {dtype = f32, op = "matmul", pipe = 2 : i32, task_id = 1 : i32, tile_size = 1024 : i32}} : tensor<16x8xf32, #asctile.local<L0A>>, tensor<16x8xf32, #asctile.local<L0A>> -> tensor<16x8xf32, #asctile.local<UB>>
// CHECK-NEXT:      %5 = arith.addf %arg4, %4 {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<16x8xf32, #asctile.local<UB>>
// CHECK-NEXT:      scf.yield %5 : tensor<16x8xf32, #asctile.local<UB>>
// CHECK-NEXT:    }
// CHECK-NEXT:    asctile.store %2, %arg0[%arg2] : tensor<16x8xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @carried_leaf_loop(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %init = asctile.load %base[%c0] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<UB>>
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
    %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%acc = %init) -> (tensor<16x8xf32, #asctile.local<UB>>) : i32 {
      %l0a = asctile.copy %x[%c0, %j] : tensor<16x8xf32, #asctile.local<L1>>, tensor<16x8xf32, #asctile.local<L0A>>
      %m = asctile.matmul %l0a, %l0a : tensor<16x8xf32, #asctile.local<L0A>>, tensor<16x8xf32, #asctile.local<L0A>> -> tensor<16x8xf32, #asctile.local<UB>>
      %next = arith.addf %acc, %m : tensor<16x8xf32, #asctile.local<UB>>
      scf.yield %next : tensor<16x8xf32, #asctile.local<UB>>
    }
    asctile.store %r, %base[%i] : tensor<16x8xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @exp_loop(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %1 = math.exp %0 {asctile.schedule_task = {dtype = f32, op = "exp", pipe = 1 : i32, task_id = 1 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %1, %arg0[%arg2] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @exp_loop(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %e = math.exp %x : tensor<128xf32, #asctile.local<UB>>
    asctile.store %e, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @views_are_support(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 27 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
// CHECK-NEXT:    %1 = asctile.transpose %0, [1 : i32, 0 : i32] : tensor<16x8xf32, #asctile.local<L1>> to tensor<8x16xf32, #asctile.local<L1>>
// CHECK-NEXT:    %2 = asctile.accumulator : tensor<8x16xf32, #asctile.local<L0C>>
// CHECK-NEXT:    asctile.matmul_acc %2, %1, %1 {asctile.schedule_task = {dtype = f32, op = "matmul", pipe = 2 : i32, task_id = 1 : i32, tile_size = 2048 : i32}} : tensor<8x16xf32, #asctile.local<L0C>>, tensor<8x16xf32, #asctile.local<L1>>, tensor<8x16xf32, #asctile.local<L1>>
// CHECK-NEXT:    %3 = asctile.copy %2[%c0_i32, %c0_i32] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "copy", pipe = 10 : i32, src_loc = 25 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<8x16xf32, #asctile.local<L0C>>, tensor<8x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %3, %arg0[%arg2] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 3 : i32, tile_size = 128 : i32}} : tensor<8x16xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @views_are_support(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<16x8xf32, #asctile.local<L1>>
    %t = asctile.transpose %x, [1 : i32, 0 : i32] : tensor<16x8xf32, #asctile.local<L1>> to tensor<8x16xf32, #asctile.local<L1>>
    %acc = asctile.accumulator : tensor<8x16xf32, #asctile.local<L0C>>
    asctile.matmul_acc %acc, %t, %t : tensor<8x16xf32, #asctile.local<L0C>>, tensor<8x16xf32, #asctile.local<L1>>, tensor<8x16xf32, #asctile.local<L1>>
    %u = asctile.copy %acc[%c0, %c0] : tensor<8x16xf32, #asctile.local<L0C>>, tensor<8x16xf32, #asctile.local<UB>>
    asctile.store %u, %base[%i] : tensor<8x16xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @cv_group_body(%arg0: tensor<?xf32, #asctile.global>, %arg1: i32) {
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %1 = asctile.vector_group(%0 : tensor<128xf32, #asctile.local<UB>>) {
// CHECK-NEXT:      %2 = arith.mulf %0, %0 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:      %3 = arith.addf %2, %2 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:      asctile.yield %3 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    } : tensor<128xf32, #asctile.local<UB>> {asctile.schedule_task = {dtype = f32, op = "group", pipe = 1 : i32, sub_ops = [{dtype = f32, op = "mul", pipe = 1 : i32, tile_size = 128 : i32}, {dtype = f32, op = "add", pipe = 1 : i32, tile_size = 128 : i32}], task_id = 1 : i32, tile_size = 128 : i32, trips = 1 : i32}}
// CHECK-NEXT:    asctile.store %1, %arg0[%arg2] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @cv_group_body(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %g = asctile.vector_group(%x : tensor<128xf32, #asctile.local<UB>>) {
      %m = arith.mulf %x, %x : tensor<128xf32, #asctile.local<UB>>
      %a = arith.addf %m, %m : tensor<128xf32, #asctile.local<UB>>
      asctile.yield %a : tensor<128xf32, #asctile.local<UB>>
    } : tensor<128xf32, #asctile.local<UB>>
    asctile.store %g, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}
