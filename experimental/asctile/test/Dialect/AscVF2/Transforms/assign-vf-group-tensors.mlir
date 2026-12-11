// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-assign-vf-group-tensors %s | FileCheck %s

// CHECK-LABEL: func.func @classify_operand_lists(%arg0: !ascendc.local_tensor<8xf32>, %arg1: !ascendc.local_tensor<8xf32>, %arg2: !ascendc.local_tensor<8xf32>) {
// CHECK: ascvf2.vf_group ins(%arg0 : !ascendc.local_tensor<8xf32>) outs(%arg1 : !ascendc.local_tensor<8xf32>) tmps(%arg2 : !ascendc.local_tensor<8xf32>) {
func.func @classify_operand_lists(%input: !ascendc.local_tensor<8xf32>, %output: !ascendc.local_tensor<8xf32>, %temporary: !ascendc.local_tensor<8xf32>) {
  ascvf2.vf_group ins(%input : !ascendc.local_tensor<8xf32>) outs(%output : !ascendc.local_tensor<8xf32>) tmps(%temporary : !ascendc.local_tensor<8xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<8xf32>, %arg1: !ascendc.local_tensor<8xf32>, %arg2: !ascendc.local_tensor<8xf32>):
    %offset = arith.constant 0 : index
    %value = ascendc.reg_tensor : <f32>
    %mask = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    %inputAddress = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    %inputPointer = emitasc.ptr_offset %inputAddress[%offset] : memref<8xf32, 26>, memref<8xf32, 26>
    ascendc.data_copy_vld_reg %value, %inputPointer {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<8xf32, 26>
    %temporaryAddress = ascendc.local_tensor.get_phy_addr_v2 %arg2 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    %temporaryPointer = emitasc.ptr_offset %temporaryAddress[%offset] : memref<8xf32, 26>, memref<8xf32, 26>
    ascendc.data_copy_vst_reg %temporaryPointer, %value, %mask {dist = 16 : i32} : memref<8xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    %outputAddress = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    %outputPointer = emitasc.ptr_offset %outputAddress[%offset] : memref<8xf32, 26>, memref<8xf32, 26>
    ascendc.data_copy_vst_reg %outputPointer, %value, %mask {dist = 16 : i32} : memref<8xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    ascvf2.yield
  }
  %outputAddress = ascendc.local_tensor.get_phy_addr_v2 %output : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
  return
}

// CHECK-LABEL: func.func @classify_in_place_tensor(%arg0: !ascendc.local_tensor<8xf32>) {
// CHECK: ascvf2.vf_group ins(%arg0 : !ascendc.local_tensor<8xf32>) outs(%arg0 : !ascendc.local_tensor<8xf32>) {
func.func @classify_in_place_tensor(%tensor: !ascendc.local_tensor<8xf32>) {
  ascvf2.vf_group ins(%tensor : !ascendc.local_tensor<8xf32>) outs(%tensor : !ascendc.local_tensor<8xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<8xf32>, %arg1: !ascendc.local_tensor<8xf32>):
    %offset = arith.constant 0 : index
    %value = ascendc.reg_tensor : <f32>
    %mask = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    %address = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    %pointer = emitasc.ptr_offset %address[%offset] : memref<8xf32, 26>, memref<8xf32, 26>
    ascendc.data_copy_vld_reg %value, %pointer {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<8xf32, 26>
    %storeAddress = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    %storePointer = emitasc.ptr_offset %storeAddress[%offset] : memref<8xf32, 26>, memref<8xf32, 26>
    ascendc.data_copy_vst_reg %storePointer, %value, %mask {dist = 16 : i32} : memref<8xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    ascvf2.yield
  }
  %address = ascendc.local_tensor.get_phy_addr_v2 %tensor : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
  return
}

// CHECK-LABEL: func.func @skip_tensor_without_memory_access(%arg0: !ascendc.local_tensor<8xf32>) {
// CHECK: ascvf2.vf_group ins(%arg0 : !ascendc.local_tensor<8xf32>) {
func.func @skip_tensor_without_memory_access(%tensor: !ascendc.local_tensor<8xf32>) {
  ascvf2.vf_group ins(%tensor : !ascendc.local_tensor<8xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<8xf32>):
    %address = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @classify_interface_written_tensor(%arg0: !ascendc.local_tensor<8xf32>) {
// CHECK: ascvf2.vf_group tmps(%arg0 : !ascendc.local_tensor<8xf32>) {
func.func @classify_interface_written_tensor(%temporary: !ascendc.local_tensor<8xf32>) {
  ascvf2.vf_group tmps(%temporary : !ascendc.local_tensor<8xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<8xf32>):
    %cst = arith.constant 1.500000e+00 : f32
    %count = arith.constant 8 : i64
    ascendc.duplicate_l2 %arg0, %cst, %count : !ascendc.local_tensor<8xf32>, f32, i64
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @classify_interface_read_tensor(%arg0: !ascendc.local_tensor<1xf32>, %arg1: !ascendc.local_tensor<8xf32>) {
// CHECK: ascvf2.vf_group ins(%arg0 : !ascendc.local_tensor<1xf32>) tmps(%arg1 : !ascendc.local_tensor<8xf32>) {
func.func @classify_interface_read_tensor(%scalar: !ascendc.local_tensor<1xf32>, %temporary: !ascendc.local_tensor<8xf32>) {
  ascvf2.vf_group ins(%scalar : !ascendc.local_tensor<1xf32>) tmps(%temporary : !ascendc.local_tensor<8xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<1xf32>, %arg1: !ascendc.local_tensor<8xf32>):
    %count = arith.constant 8 : i64
    ascendc.duplicate_l2 %arg1, %arg0, %count : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<1xf32>, i64
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @hoist_yielded_allocation() -> tensor<8xf32, #asctile.local<UB>> {
// CHECK: %[[TENSOR:.*]] = ascendc.local_tensor_auto veccalc()
// CHECK: %[[GROUP:.*]] = ascvf2.vf_group outs(%[[TENSOR]] : !ascendc.local_tensor<8xf32>) {
// CHECK-NEXT: ^bb0(%[[ARG:.*]]: !ascendc.local_tensor<8xf32>):
// CHECK-NEXT: %[[VIEW:.*]] = builtin.unrealized_conversion_cast %[[ARG]] : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT: ascvf2.yield %[[VIEW]] : tensor<8xf32, #asctile.local<UB>>
// CHECK: return %[[GROUP]] : tensor<8xf32, #asctile.local<UB>>
func.func @hoist_yielded_allocation() -> tensor<8xf32, #asctile.local<UB>> {
  %result = ascvf2.vf_group {
    %tensor = ascendc.local_tensor_auto veccalc() : <8xf32>
    %view = builtin.unrealized_conversion_cast %tensor : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
    ascvf2.yield %view : tensor<8xf32, #asctile.local<UB>>
  } : tensor<8xf32, #asctile.local<UB>>
  return %result : tensor<8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @hoist_temporary_allocation() {
// CHECK: %[[TENSOR:.*]] = ascendc.local_tensor_auto veccalc()
// CHECK: ascvf2.vf_group tmps(%[[TENSOR]] : !ascendc.local_tensor<8xf32>) {
// CHECK-NEXT: ^bb0(%[[ARG:.*]]: !ascendc.local_tensor<8xf32>):
// CHECK-NEXT: %[[ADDRESS:.*]] = ascendc.local_tensor.get_phy_addr_v2 %[[ARG]]
// CHECK: return
func.func @hoist_temporary_allocation() {
  ascvf2.vf_group {
    %tensor = ascendc.local_tensor_auto veccalc() : <8xf32>
    %address = ascendc.local_tensor.get_phy_addr_v2 %tensor : !ascendc.local_tensor<8xf32>, memref<8xf32, 26>
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @keep_allocation_with_operands() {
// CHECK: ascvf2.vf_group {
// CHECK-NEXT: %[[SHAPE:.*]] = arith.constant 8 : i64
// CHECK-NEXT: ascendc.local_tensor_auto veccalc(%[[SHAPE]])
// CHECK: return
func.func @keep_allocation_with_operands() {
  ascvf2.vf_group {
    %shape = arith.constant 8 : i64
    %tensor = ascendc.local_tensor_auto veccalc(%shape) : <8xf32>
    ascvf2.yield
  }
  return
}
