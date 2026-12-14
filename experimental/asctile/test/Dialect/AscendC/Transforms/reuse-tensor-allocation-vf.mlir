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
// CHECK: %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<4096xf32> to !ascendc.local_tensor<4096xf32>
// CHECK: ascvf2.vf_group ins(%1 : !ascendc.local_tensor<4096xf32>) outs(%3 : !ascendc.local_tensor<4096xf32>) tmps(%2, %0 : !ascendc.local_tensor<4096xf32>, !ascendc.local_tensor<4096xf32>)
func.func @reuse_tmp() {
  %0 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %1 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %2 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  %3 = ascendc.local_tensor_auto veccalc() : <4096xf32>
  ascvf2.vf_group ins(%0 : !ascendc.local_tensor<4096xf32>) outs(%2 : !ascendc.local_tensor<4096xf32>) tmps(%1, %3 : !ascendc.local_tensor<4096xf32>, !ascendc.local_tensor<4096xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<4096xf32>, %arg1: !ascendc.local_tensor<4096xf32>, %arg2: !ascendc.local_tensor<4096xf32>, %arg3: !ascendc.local_tensor<4096xf32>):
    %c64 = arith.constant 64 : index
    %4 = ascendc.reg_tensor : <f32>
    %5 = ascendc.reg_tensor : <f32>
    %6 = ascendc.reg_tensor : <f32>
    %7 = ascendc.reg_tensor : <f32>
    %8 = ascendc.create_mask f32, ALL : !ascendc.mask_reg
    %9 = ascendc.local_tensor.get_phy_addr_v2 %arg2 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %10 = ascendc.local_tensor.get_phy_addr_v2 %arg3 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %11 = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    %12 = ascendc.local_tensor.get_phy_addr_v2 %arg1 : !ascendc.local_tensor<4096xf32>, memref<4096xf32, 26>
    emitasc.vf_for %c64 : index {
    ^bb0(%arg4: index):
      %13 = arith.muli %arg4, %c64 : index
      %14 = emitasc.ptr_offset %11[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %4, %14 {dist = 14 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.exp_reg %5, %4, %8 {roundMode = 0 : i32} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %15 = emitasc.ptr_offset %9[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %15, %5, %8 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
    ascendc.local_mem_bar VEC_STORE, VEC_LOAD
    emitasc.vf_for %c64 : index {
    ^bb0(%arg4: index):
      %13 = arith.muli %arg4, %c64 : index
      %14 = emitasc.ptr_offset %9[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %7, %14 {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.mul_reg %6, %7, %7, %8 : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %15 = emitasc.ptr_offset %10[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %15, %6, %8 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
    ascendc.local_mem_bar VEC_STORE, VEC_LOAD
    emitasc.vf_for %c64 : index {
    ^bb0(%arg4: index):
      %13 = arith.muli %arg4, %c64 : index
      %14 = emitasc.ptr_offset %10[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vld_reg %7, %14 {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<4096xf32, 26>
      ascendc.mul_reg %6, %7, %7, %8 : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
      %15 = emitasc.ptr_offset %12[%13] : memref<4096xf32, 26>, memref<4096xf32, 26>
      ascendc.data_copy_vst_reg %15, %6, %8 {dist = 16 : i32} : memref<4096xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
    }
  }
  return
}
