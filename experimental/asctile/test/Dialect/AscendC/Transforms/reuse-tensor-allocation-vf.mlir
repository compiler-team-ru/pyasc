// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascendc-reuse-tensor-allocation %s | FileCheck %s

// CHECK-LABEL: func.func @reuse_ins_outs()
// CHECK: %0 = ascendc.local_tensor_auto veccalc() : <4096xf32>
// CHECK: %1 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<4096xf32> to !ascendc.local_tensor<4096xf32>
// CHECK: ascvf2.vf_group ins(%1 : !ascendc.local_tensor<4096xf32>) outs(%0 : !ascendc.local_tensor<4096xf32>)
func.func @reuse_ins_outs() {
  %0 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %1 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  ascvf2.vf_group ins(%0 : !ascendc.local_tensor<4096xf32>) outs(%1 : !ascendc.local_tensor<4096xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<4096xf32>, %arg1: !ascendc.local_tensor<4096xf32>):
    %c64 = arith.constant 64 : index
    %2 = ascendc.reg_tensor : <f32>
    %3 = ascendc.reg_tensor : <f32>
    %4 = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %5 = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %6 = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    emitasc.vf_for %c64 : index {
    ^bb0(%arg2: index):
      %7 = arith.muli %arg2, %c64 : index
      %8 = emitasc.ptr_offset %4[%7] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %2, %8 {dist = 14 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.exp_reg %3, %2, %6 {roundMode = 0 : i32} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %9 = emitasc.ptr_offset %5[%7] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %9, %3, %6 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
  }
  return
}

// CHECK-LABEL: func.func @dont_reuse_cast_inplace()
// CHECK: %0 = ascendc.local_tensor_auto veccalc() : <4096xbf16>
// CHECK: %1 = ascendc.local_tensor_auto veccalc() : <4096xf32>
// CHECK: ascvf2.vf_group ins(%0 : !ascendc.local_tensor<4096xbf16>) outs(%1 : !ascendc.local_tensor<4096xf32>)
func.func @dont_reuse_cast_inplace() {
  %0 = ascendc.local_tensor_auto veccalc() : <4096xbf16>
  %1 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  ascvf2.vf_group ins(%0 : !ascendc.local_tensor<4096xbf16>) outs(%1 : !ascendc.local_tensor<4096xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<4096xbf16>, %arg1: !ascendc.local_tensor<4096xf32>):
    %c64 = arith.constant 64 : index
    %2 = ascendc.reg_tensor : <bf16>
    %3 = ascendc.reg_tensor : <f32>
    %4 = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<4096xbf16>, memref<4096xbf16, 26>
    %5 = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %6 = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    emitasc.vf_for %c64 : index {
    ^bb0(%arg2: index):
      %7 = arith.muli %arg2, %c64 : index
      %8 = emitasc.ptr_offset %4[%7] : memref<4096xbf16, 26>, memref<4096xbf16, 26>
      ascendc.data_copy_vld_reg %2, %8 {dist = 14 : i32} : !ascendc.reg_tensor<bf16>, memref<4096xbf16, 26>
      ascendc.cast_reg %3, %2, %6 {roundMode = 0 : i32} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<bf16>, !ascendc.mask_reg
      %9 = emitasc.ptr_offset %5[%7] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %9, %3, %6 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
  }
  return
}

// CHECK-LABEL: func.func @reuse_tmp()
// CHECK: %0 = ascendc.local_tensor_auto veccalc() : <4096xf32>
// CHECK: %1 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<4096xf32> to !ascendc.local_tensor<4096xf32>
// CHECK: %2 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<4096xf32> to !ascendc.local_tensor<4096xf32>
// CHECK: ascvf2.vf_group ins(%1 : !ascendc.local_tensor<4096xf32>) outs(%0 : !ascendc.local_tensor<4096xf32>) tmps(%2 : !ascendc.local_tensor<4096xf32>)
func.func @reuse_tmp() {
  %0 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %1 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %2 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  ascvf2.vf_group ins(%0 : !ascendc.local_tensor<4096xf32>) outs(%2 : !ascendc.local_tensor<4096xf32>) tmps(%1 : !ascendc.local_tensor<4096xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<4096xf32>, %arg1: !ascendc.local_tensor<4096xf32>, %arg2: !ascendc.local_tensor<4096xf32>):
    %c64 = arith.constant 64 : index
    %3 = ascendc.reg_tensor : <f32>
    %4 = ascendc.reg_tensor : <f32>
    %5 = ascendc.reg_tensor : <f32>
    %6 = ascendc.reg_tensor : <f32>
    %7 = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    %8 = ascendc.local_tensor.get_phy_addr_v2 %arg2 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %9 = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %10 = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    emitasc.vf_for %c64 : index {
    ^bb0(%arg3: index):
      %11 = arith.muli %arg3, %c64 : index
      %12 = emitasc.ptr_offset %10[%11] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %3, %12 {dist = 14 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.exp_reg %4, %3, %7 {roundMode = 0 : i32} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %13 = emitasc.ptr_offset %8[%11] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %13, %4, %7 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
    ascendc.local_mem_bar VEC_STORE, VEC_LOAD
    emitasc.vf_for %c64 : index {
    ^bb0(%arg3: index):
      %11 = arith.muli %arg3, %c64 : index
      %12 = emitasc.ptr_offset %8[%11] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %6, %12 {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.mul_reg %5, %6, %6, %7 : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %13 = emitasc.ptr_offset %9[%11] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %13, %5, %7 {dist = 7 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
  }
  return
}
