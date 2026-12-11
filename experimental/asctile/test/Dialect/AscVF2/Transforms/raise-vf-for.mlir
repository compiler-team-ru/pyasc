// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-raise-vf-for %s | FileCheck %s

// CHECK-LABEL: func.func @raise_eligible_loops(%arg0: index, %arg1: index) {
// CHECK: ascvf2.vf_group
// CHECK: emitasc.vf_for %arg2 : index
// CHECK: emitasc.vf_for %arg3 : index
// CHECK: arith.addi
// CHECK-NOT: scf.for
func.func @raise_eligible_loops(%upper: index, %innerUpper: index) {
  ascvf2.vf_group {
  ^bb0(%arg0: index, %arg1: index):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %index = %c0 to %arg0 step %c1 {
      scf.for %nested = %c0 to %arg1 step %c1 {
        arith.addi %index, %nested : index
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @keep_ineligible_loops(%arg0: index) {
// CHECK: ascvf2.vf_group
// CHECK: scf.for %{{.*}} = %{{.*}} to %arg1 step
// CHECK: scf.for %{{.*}} = %{{.*}} to %arg1 step
// CHECK: scf.for %{{.*}} = %{{.*}} to %arg1 step {{.*}} iter_args
// CHECK: scf.yield
// CHECK-NOT: emitasc.vf_for
func.func @keep_ineligible_loops(%upper: index) {
  ascvf2.vf_group {
  ^bb0(%arg0: index):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %stepped = %c1 to %arg0 step %c2 {
      arith.addi %stepped, %c1 : index
    }
    scf.for %nonzero = %c2 to %arg0 step %c1 {
      arith.addi %nonzero, %c1 : index
    }
    %result = scf.for %carrier = %c0 to %arg0 step %c1 iter_args(%accumulator = %c0) -> (index) {
      %next = arith.addi %accumulator, %carrier : index
      scf.yield %next : index
    }
    arith.addi %result, %c1 : index
  }
  return
}

// CHECK-LABEL: func.func @raise_loop_with_register_carried_args
// CHECK: emitasc.vf_for %arg3, %arg4 : index, !ascendc.reg_tensor<f32> -> !ascendc.reg_tensor<f32>
// CHECK: ascendc.add_reg
// CHECK: emitasc.yield
// CHECK-NOT: scf.for
func.func @raise_loop_with_register_carried_args(%upper: index, %init: !ascendc.reg_tensor<f32>, %src: !ascendc.reg_tensor<f32>) {
  ascvf2.vf_group {
  ^bb0(%arg0: index, %arg1: !ascendc.reg_tensor<f32>, %arg2: !ascendc.reg_tensor<f32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %carried = scf.for %index = %c0 to %arg0 step %c1 iter_args(%acc = %arg1) -> !ascendc.reg_tensor<f32> {
      %mask = ascendc.create_mask f32, ALL : !ascendc.mask_reg
      ascendc.add_reg %acc, %acc, %arg2, %mask : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      scf.yield %acc : !ascendc.reg_tensor<f32>
    }
  }
  return
}

// CHECK-LABEL: func.func @keep_loop_outside_group(%arg0: index) {
// CHECK: scf.for
// CHECK-NOT: emitasc.vf_for
func.func @keep_loop_outside_group(%upper: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %index = %c0 to %upper step %c1 {
    arith.addi %index, %c1 : index
  }
  return
}
