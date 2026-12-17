// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-copy-lower -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @load_gm2ub_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:         %0 = ascendc.global_tensor : !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:    ascendc.global_tensor.set_global_buffer %0, %arg0 : !ascendc.global_tensor<32x32xf32>, memref<*xf32, 22>
// CHECK-NEXT:    %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:    %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %4 = arith.muli %arg1, %c32_i32 : i32
// CHECK-NEXT:    %5 = arith.addi %arg2, %4 : i32
// CHECK-NEXT:    %6 = ascendc.global_tensor.subindex %0[%5] : !ascendc.global_tensor<32x32xf32>, i32, !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:    %7 = arith.subi %c32_i32, %arg2 : i32
// CHECK-NEXT:    %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:    %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:    %10 = arith.minsi %9, %c16_i32 : i32
// CHECK-NEXT:    %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:    %12 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:    %13 = arith.cmpi eq, %12, %c0_i32 : i32
// CHECK-NEXT:    %14 = arith.subi %c32_i32, %12 : i32
// CHECK-NEXT:    %15 = arith.select %13, %c0_i32, %14 : i32
// CHECK-NEXT:    %16 = arith.addi %11, %15 : i32
// CHECK-NEXT:    %17 = arith.addi %arg1, %c16_i32 : i32
// CHECK-NEXT:    %18 = arith.minsi %17, %c32_i32 : i32
// CHECK-NEXT:    %19 = arith.subi %18, %arg1 : i32
// CHECK-NEXT:    %20 = arith.maxsi %19, %c0_i32 : i32
// CHECK-NEXT:    %21 = arith.subi %c32_i32, %10 : i32
// CHECK-NEXT:    %22 = arith.muli %21, %c4_i32 : i32
// CHECK-NEXT:    %23 = arith.divsi %15, %c4_i32 : i32
// CHECK-NEXT:    %24 = arith.subi %c64_i32, %16 : i32
// CHECK-NEXT:    %25 = arith.divsi %24, %c32_i32 : i32
// CHECK-NEXT:    %26 = ascendc.construct !ascendc.data_copy_ext_params(%20, %11, %22, %25, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:    %27 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %23, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:    ascendc.data_copy_pad_l0_ext %1, %6, %26, %27 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<32x32xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:    return %3 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = ascbuf.global_buffer %arg0() : memref<*xf32, 22> -> memref<32x32xf32, 22>
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i32 = arith.constant 0 : i32
  %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
  %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
  ascbuf.copy %0[%arg1, %arg2], %2[%c0_i32, %c0_i32], %cst : memref<32x32xf32, 22>, memref<16x16xf32, 26>
  return %3 : tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
// CHECK:         %0 = ascendc.global_tensor : !ascendc.global_tensor<3x4x5x16xf32>
// CHECK-NEXT:    ascendc.global_tensor.set_global_buffer %0, %arg0 : !ascendc.global_tensor<3x4x5x16xf32>, memref<*xf32, 22>
// CHECK-NEXT:    %1 = ascendc.local_tensor_auto veccalc() : <2x2x3x8xf32>
// CHECK-NEXT:    %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<2x2x3x8xf32> to memref<2x2x3x8xf32, 26>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : memref<2x2x3x8xf32, 26> to tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:    %4 = arith.muli %arg3, %c16_i32 : i32
// CHECK-NEXT:    %5 = arith.addi %arg4, %4 : i32
// CHECK-NEXT:    %6 = arith.muli %arg2, %c80_i32 : i32
// CHECK-NEXT:    %7 = arith.addi %5, %6 : i32
// CHECK-NEXT:    %8 = arith.muli %arg1, %c320_i32 : i32
// CHECK-NEXT:    %9 = arith.addi %7, %8 : i32
// CHECK-NEXT:    %10 = ascendc.global_tensor.subindex %0[%9] : !ascendc.global_tensor<3x4x5x16xf32>, i32, !ascendc.global_tensor<3x4x5x16xf32>
// CHECK-NEXT:    %11 = arith.subi %c16_i32, %arg4 : i32
// CHECK-NEXT:    %12 = arith.cmpi slt, %11, %c0_i32 : i32
// CHECK-NEXT:    %13 = arith.select %12, %c0_i32, %11 : i32
// CHECK-NEXT:    %14 = arith.minsi %13, %c8_i32 : i32
// CHECK-NEXT:    %15 = arith.muli %14, %c4_i32 : i32
// CHECK-NEXT:    %16 = arith.remsi %15, %c32_i32 : i32
// CHECK-NEXT:    %17 = arith.cmpi eq, %16, %c0_i32 : i32
// CHECK-NEXT:    %18 = arith.subi %c32_i32, %16 : i32
// CHECK-NEXT:    %19 = arith.select %17, %c0_i32, %18 : i32
// CHECK-NEXT:    %20 = arith.addi %15, %19 : i32
// CHECK-NEXT:    %21 = arith.addi %arg1, %c2_i32 : i32
// CHECK-NEXT:    %22 = arith.minsi %21, %c3_i32 : i32
// CHECK-NEXT:    %23 = arith.subi %22, %arg1 : i32
// CHECK-NEXT:    %24 = arith.maxsi %23, %c0_i32 : i32
// CHECK-NEXT:    %25 = arith.subi %c16_i32, %14 : i32
// CHECK-NEXT:    %26 = arith.muli %25, %c4_i32 : i32
// CHECK-NEXT:    %27 = arith.divsi %19, %c4_i32 : i32
// CHECK-NEXT:    %28 = arith.subi %c32_i32, %20 : i32
// CHECK-NEXT:    %29 = arith.divsi %28, %c32_i32 : i32
// CHECK-NEXT:    %30 = ascendc.construct !ascendc.data_copy_ext_params(%24, %15, %26, %29, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:    %31 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %27, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:    ascendc.data_copy_pad_l0_ext %1, %10, %30, %31 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<2x2x3x8xf32>, !ascendc.global_tensor<3x4x5x16xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:    return %3 : tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
  %0 = ascbuf.global_buffer %arg0() : memref<*xf32, 22> -> memref<3x4x5x16xf32, 22>
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i32 = arith.constant 0 : i32
  %1 = ascendc.local_tensor_auto veccalc() : <2x2x3x8xf32>
  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<2x2x3x8xf32> to memref<2x2x3x8xf32, 26>
  %3 = builtin.unrealized_conversion_cast %2 : memref<2x2x3x8xf32, 26> to tensor<2x2x3x8xf32, #asctile.local<UB>>
  ascbuf.copy %0[%arg1, %arg2, %arg3, %arg4], %2[%c0_i32, %c0_i32, %c0_i32, %c0_i32], %cst : memref<3x4x5x16xf32, 22>, memref<2x2x3x8xf32, 26>
  return %3 : tensor<2x2x3x8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:         %0 = ascendc.global_tensor : !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:    ascendc.global_tensor.set_global_buffer %0, %arg0 : !ascendc.global_tensor<?x?xf32>, memref<*xf32, 22>
// CHECK-NEXT:    %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:    %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %4 = arith.muli %arg3, %arg2 : i32
// CHECK-NEXT:    %5 = arith.addi %arg4, %4 : i32
// CHECK-NEXT:    %6 = ascendc.global_tensor.subindex %0[%5] : !ascendc.global_tensor<?x?xf32>, i32, !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:    %7 = arith.subi %arg2, %arg4 : i32
// CHECK-NEXT:    %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:    %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:    %10 = arith.minsi %9, %c16_i32 : i32
// CHECK-NEXT:    %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:    %12 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:    %13 = arith.cmpi eq, %12, %c0_i32 : i32
// CHECK-NEXT:    %14 = arith.subi %c32_i32, %12 : i32
// CHECK-NEXT:    %15 = arith.select %13, %c0_i32, %14 : i32
// CHECK-NEXT:    %16 = arith.addi %11, %15 : i32
// CHECK-NEXT:    %17 = arith.addi %arg3, %c16_i32 : i32
// CHECK-NEXT:    %18 = arith.minsi %arg1, %17 : i32
// CHECK-NEXT:    %19 = arith.subi %18, %arg3 : i32
// CHECK-NEXT:    %20 = arith.maxsi %19, %c0_i32 : i32
// CHECK-NEXT:    %21 = arith.subi %arg2, %10 : i32
// CHECK-NEXT:    %22 = arith.muli %21, %c4_i32 : i32
// CHECK-NEXT:    %23 = arith.divsi %15, %c4_i32 : i32
// CHECK-NEXT:    %24 = arith.subi %c64_i32, %16 : i32
// CHECK-NEXT:    %25 = arith.divsi %24, %c32_i32 : i32
// CHECK-NEXT:    %26 = ascendc.construct !ascendc.data_copy_ext_params(%20, %11, %22, %25, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:    %27 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %23, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:    ascendc.data_copy_pad_l0_ext %1, %6, %26, %27 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<?x?xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:    return %3 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = ascbuf.global_buffer %arg0(%arg1, %arg2) : memref<*xf32, 22> -> memref<?x?xf32, 22>
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i32 = arith.constant 0 : i32
  %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
  %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
  ascbuf.copy %0[%arg3, %arg4], %2[%c0_i32, %c0_i32], %cst : memref<?x?xf32, 22>, memref<16x16xf32, 26>
  return %3 : tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:         %0 = ascendc.global_tensor : !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:    ascendc.global_tensor.set_global_buffer %0, %arg0 : !ascendc.global_tensor<?x?xf32>, memref<*xf32, 22>
// CHECK-NEXT:    %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:    %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %4 = arith.muli %arg3, %arg2 : i32
// CHECK-NEXT:    %5 = arith.addi %arg4, %4 : i32
// CHECK-NEXT:    %6 = ascendc.global_tensor.subindex %0[%5] : !ascendc.global_tensor<?x?xf32>, i32, !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:    %7 = arith.subi %arg2, %arg4 : i32
// CHECK-NEXT:    %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:    %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:    %10 = arith.minsi %arg6, %9 : i32
// CHECK-NEXT:    %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:    %12 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:    %13 = arith.cmpi eq, %12, %c0_i32 : i32
// CHECK-NEXT:    %14 = arith.subi %c32_i32, %12 : i32
// CHECK-NEXT:    %15 = arith.select %13, %c0_i32, %14 : i32
// CHECK-NEXT:    %16 = arith.addi %11, %15 : i32
// CHECK-NEXT:    %17 = arith.cmpi slt, %16, %c64_i32 : i32
// CHECK-NEXT:    scf.if %17 {
// CHECK-NEXT:      ascendc.duplicate_l2 %1, %cst, %c0_i32 : !ascendc.local_tensor<16x16xf32>, f32, i32
// CHECK-NEXT:    }
// CHECK-NEXT:    %18 = arith.addi %arg3, %c16_i32 : i32
// CHECK-NEXT:    %19 = arith.minsi %arg1, %18 : i32
// CHECK-NEXT:    %20 = arith.subi %19, %arg3 : i32
// CHECK-NEXT:    %21 = arith.maxsi %20, %c0_i32 : i32
// CHECK-NEXT:    %22 = arith.minsi %21, %arg5 : i32
// CHECK-NEXT:    %23 = arith.subi %c16_i32, %22 : i32
// CHECK-NEXT:    %24 = arith.cmpi sgt, %23, %c0_i32 : i32
// CHECK-NEXT:    scf.if %24 {
// CHECK-NEXT:      %32 = arith.muli %22, %c16_i32 : i32
// CHECK-NEXT:      %33 = ascendc.local_tensor.subindex %1[%32] : !ascendc.local_tensor<16x16xf32>, i32, !ascendc.local_tensor<16x16xf32>
// CHECK-NEXT:      %34 = arith.muli %23, %c16_i32 : i32
// CHECK-NEXT:      ascendc.duplicate_l2 %33, %cst, %34 {asc.cal_count_set} : !ascendc.local_tensor<16x16xf32>, f32, i32
// CHECK-NEXT:    }
// CHECK-NEXT:    %25 = arith.subi %arg2, %10 : i32
// CHECK-NEXT:    %26 = arith.muli %25, %c4_i32 : i32
// CHECK-NEXT:    %27 = arith.divsi %15, %c4_i32 : i32
// CHECK-NEXT:    %28 = arith.subi %c64_i32, %16 : i32
// CHECK-NEXT:    %29 = arith.divsi %28, %c32_i32 : i32
// CHECK-NEXT:    %30 = ascendc.construct !ascendc.data_copy_ext_params(%22, %11, %26, %29, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:    %31 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %27, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:    ascendc.data_copy_pad_l0_ext %1, %6, %30, %31 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<?x?xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:    return %3 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = ascbuf.global_buffer %arg0(%arg1, %arg2) : memref<*xf32, 22> -> memref<?x?xf32, 22>
  %cst = arith.constant 0.000000e+00 : f32
  %c0_i32 = arith.constant 0 : i32
  %1 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf32> to memref<16x16xf32, 26>
  %3 = builtin.unrealized_conversion_cast %2 : memref<16x16xf32, 26> to tensor<16x16xf32, #asctile.local<UB>>
  ascbuf.copy %0[%arg3, %arg4], %2[%c0_i32, %c0_i32], %cst, (%arg5, %arg6) : memref<?x?xf32, 22>, memref<16x16xf32, 26>
  return %3 : tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @global_buffer_bitcast_gm2ub(%arg0: memref<*xf8E5M2, 22>) -> tensor<32xi8, #asctile.local<UB>> {
// CHECK:         %[[GT:.*]] = ascendc.global_tensor : !ascendc.global_tensor<32xf8E5M2>
// CHECK:         ascendc.global_tensor.set_global_buffer %[[GT]], %arg0 : !ascendc.global_tensor<32xf8E5M2>, memref<*xf8E5M2, 22>
// CHECK:         ascendc.data_copy_pad_l0_ext %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<32xi8>, !ascendc.global_tensor<32xi8>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<i8>
// CHECK-NOT:     ascbuf.
func.func @global_buffer_bitcast_gm2ub(%arg0: memref<*xf8E5M2, 22>) -> tensor<32xi8, #asctile.local<UB>> {
  %0 = ascbuf.global_buffer %arg0() : memref<*xf8E5M2, 22> -> memref<32xf8E5M2, 22>
  %bc = arith.bitcast %0 : memref<32xf8E5M2, 22> to memref<32xi8, 22>
  %cst = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %1 = ascendc.local_tensor_auto veccalc() : <32xi8>
  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<32xi8> to memref<32xi8, 26>
  %3 = builtin.unrealized_conversion_cast %2 : memref<32xi8, 26> to tensor<32xi8, #asctile.local<UB>>
  ascbuf.copy %bc[%c0_i32], %2[%c0_i32], %cst : memref<32xi8, 22>, memref<32xi8, 26>
  return %3 : tensor<32xi8, #asctile.local<UB>>
}
