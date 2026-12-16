// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt --asctile-reorder-scheduled-ops --mlir-print-debuginfo --mlir-print-local-scope %s | FileCheck %s

// CHECK-LABEL: func.func public @unrolled_ring_interleaves(
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = arith.addi %arg2, %c0_i32 {asctile.unroll_iter = 0 : i64} : i32
// CHECK-NEXT:    %1 = asctile.load %arg0[%0] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %2 = arith.addi %arg2, %c2_i32 {asctile.unroll_iter = 1 : i64} : i32
// CHECK-NEXT:    %3 = asctile.load %arg0[%2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %4 = arith.addi %arg2, %c4_i32 {asctile.unroll_iter = 2 : i64} : i32
// CHECK-NEXT:    %5 = asctile.load %arg0[%4] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %6 = arith.addf %1, %1 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
// CHECK-NEXT:    asctile.store %6, %arg0[%0] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
// CHECK-NEXT:    %7 = arith.addf %3, %3 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
// CHECK-NEXT:    asctile.store %7, %arg0[%2] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
// CHECK-NEXT:    %8 = arith.addf %5, %5 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
// CHECK-NEXT:    asctile.store %8, %arg0[%4] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @unrolled_ring_interleaves(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c4 = arith.constant 4 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %i0 = arith.addi %i, %c0 {asctile.unroll_iter = 0 : i64} : i32
    %x0 = asctile.load %base[%i0] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %z0 = arith.addf %x0, %x0 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
    asctile.store %z0, %base[%i0] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
    %i1 = arith.addi %i, %c2 {asctile.unroll_iter = 1 : i64} : i32
    %x1 = asctile.load %base[%i1] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %z1 = arith.addf %x1, %x1 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
    asctile.store %z1, %base[%i1] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
    %i2 = arith.addi %i, %c4 {asctile.unroll_iter = 2 : i64} : i32
    %x2 = asctile.load %base[%i2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %z2 = arith.addf %x2, %x2 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
    asctile.store %z2, %base[%i2] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
  } {asctile.schedule_ii = 2 : i64}
  return
}

// CHECK-LABEL: func.func public @not_unrolled_keeps_order(
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %1 = arith.addf %0, %0 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
// CHECK-NEXT:    asctile.store %1, %arg0[%arg2] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @not_unrolled_keeps_order(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %x = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %z = arith.addf %x, %x : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<5>)
    asctile.store %z, %base[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<7>)
  } {asctile.schedule_ii = 9 : i64}
  return
}

// CHECK-LABEL: func.func public @single_clone_reorders_by_start(
// CHECK:       scf.for %arg5 = %c0_i32 to %arg4 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg5] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %1 = asctile.load %arg1[%arg5] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<1>)
// CHECK-NEXT:    %2 = arith.addf %0, %0 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<14>)
// CHECK-NEXT:    %3 = arith.addf %1, %1 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<15>)
// CHECK-NEXT:    asctile.store %2, %arg2[%arg5] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<21>)
// CHECK-NEXT:    asctile.store %3, %arg3[%arg5] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<22>)
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @single_clone_reorders_by_start(%xa: tensor<?xf32, #asctile.global>,
    %xb: tensor<?xf32, #asctile.global>, %zoa: tensor<?xf32, #asctile.global>,
    %zob: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %a = asctile.load %xa[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %za = arith.addf %a, %a : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<14>)
    %b = asctile.load %xb[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<1>)
    %zb = arith.addf %b, %b : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<15>)
    asctile.store %za, %zoa[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<21>)
    asctile.store %zb, %zob[%i] : tensor<128xf32, #asctile.local<UB>>, tensor<?xf32, #asctile.global> loc(#asctile.schedule_start<22>)
  } {asctile.schedule_ii = 7 : i64}
  return
}

// CHECK-LABEL: func.func public @single_clone_support_follows_producer(
// CHECK:       scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32  : i32 {
// CHECK-NEXT:    %0 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
// CHECK-NEXT:    %cast = tensor.cast %0 : tensor<128xf32, #asctile.local<UB>> to tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %1 = asctile.load %arg0[%arg2] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<6>)
// CHECK-NEXT:    %cast_0 = tensor.cast %1 : tensor<128xf32, #asctile.local<UB>> to tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = arith.addf %cast, %cast_0 : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<23>)
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func public @single_clone_support_follows_producer(%base: tensor<?xf32, #asctile.global>, %iv: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %iv step %c1 : i32 {
    %a = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<0>)
    %cast_a = tensor.cast %a : tensor<128xf32, #asctile.local<UB>> to tensor<128xf32, #asctile.local<UB>>
    %b = asctile.load %base[%i] : tensor<?xf32, #asctile.global>, tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<6>)
    %cast_b = tensor.cast %b : tensor<128xf32, #asctile.local<UB>> to tensor<128xf32, #asctile.local<UB>>
    %z = arith.addf %cast_a, %cast_b : tensor<128xf32, #asctile.local<UB>> loc(#asctile.schedule_start<23>)
  } {asctile.schedule_ii = 5 : i64}
  return
}
