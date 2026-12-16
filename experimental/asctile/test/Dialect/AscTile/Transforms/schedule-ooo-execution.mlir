// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt --asctile-schedule-ooo-execution=mock-solver --mlir-print-debuginfo --mlir-print-local-scope %s | FileCheck %s

// CHECK-LABEL: func.func public @vadd_loop(
// CHECK:       scf.for %arg3 = %c0_i32 to %arg2 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg3] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<0>, {{.+}}])
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg3] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<11>, {{.+}}])
// CHECK-NEXT:    %2 = arith.addf %0, %1 : tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<22>, {{.+}}])
// CHECK-NEXT:    asctile.store %2, %arg1[%arg3] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(fused[#asctile.schedule_start<33>, {{.+}}])
// CHECK-NEXT:  } {asctile.schedule_ii = 10 : i64, asctile.unroll_factor = 3 : i64}
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @vadd_loop(%base: tensor<?xf32, #asctile.global>, %zo: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %y = asctile.load %base[%i] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 1 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %z = arith.addf %x, %y {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
    asctile.store %z, %zo[%i] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 3 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}

// CHECK-LABEL: func.func public @two_chain_loop(
// CHECK:       scf.for %arg3 = %c0_i32 to %arg2 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg3] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<0>, {{.+}}])
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg3] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<16>, {{.+}}])
// CHECK-NEXT:    %2 = arith.addf %0, %1 : tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<32>, {{.+}}])
// CHECK-NEXT:    %3 = arith.addf %2, %1 : tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<48>, {{.+}}])
// CHECK-NEXT:    asctile.store %3, %arg1[%arg3] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(fused[#asctile.schedule_start<64>, {{.+}}])
// CHECK-NEXT:  } {asctile.schedule_ii = 15 : i64, asctile.unroll_factor = 2 : i64}
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @two_chain_loop(%base: tensor<?xf32, #asctile.global>, %zo: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %y = asctile.load %base[%i] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 1 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %z = arith.addf %x, %y {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 2 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
    %w = arith.addf %z, %y {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 3 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
    asctile.store %w, %zo[%i] {asctile.schedule_task = {dtype = f32, op = "store", pipe = 5 : i32, src_loc = 26 : i32, task_id = 4 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  } {asctile.unroll_factor = 2 : i64}
  return
}

// CHECK-LABEL: func.func public @single_task
// CHECK-NOT: asctile.schedule_start
// CHECK-NOT: asctile.schedule_ii
func.func public @single_task(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
  }
  return
}

// CHECK-LABEL: func.func public @loop_carried(
// CHECK:       %0 = asctile.load %arg0[%c0_i32] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %0) -> (tensor<128xf32, #asctile.local<UB>>)  : i32 {
// CHECK-NEXT:    %2 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<0>, {{.+}}])
// CHECK-NEXT:    %3 = arith.addf %arg3, %2 : tensor<128xf32, #asctile.local<UB>> loc(fused[#asctile.schedule_start<6>, {{.+}}])
// CHECK-NEXT:    scf.yield %3 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:  } {asctile.schedule_ii = 5 : i64, asctile.unroll_factor = 1 : i64}
// CHECK-NEXT:  asctile.store %1, %arg0[%c0_i32] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @loop_carried(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %acc0 = asctile.load %base[%c0] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
  %r = scf.for %i = %c0 to %iv step %c1 iter_args(%acc = %acc0) -> (tensor<128xf32, #asctile.local<UB>>) : i32 {
    %x = asctile.load %base[%i] {asctile.schedule_task = {dst_loc = 26 : i32, dtype = f32, op = "load", pipe = 4 : i32, task_id = 0 : i32, tile_size = 128 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %next = arith.addf %acc, %x {asctile.schedule_task = {dtype = f32, op = "add", pipe = 1 : i32, task_id = 1 : i32, tile_size = 128 : i32}} : tensor<128xf32, #asctile.local<UB>>
    scf.yield %next : tensor<128xf32, #asctile.local<UB>>
  }
  asctile.store %r, %base[%c0] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func public @aliased_base(
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %1 = arith.addf %0, %0 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    asctile.store %1, %arg0[%arg2] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @aliased_base(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] {asctile.schedule_task = {task_id = 0 : i32}} : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>>
    %z = arith.addf %x, %x {asctile.schedule_task = {task_id = 1 : i32}} : tensor<128xf32, #asctile.local<UB>>
    asctile.store %z, %base[%i] {asctile.schedule_task = {task_id = 2 : i32}} : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global>
  }
  return
}
