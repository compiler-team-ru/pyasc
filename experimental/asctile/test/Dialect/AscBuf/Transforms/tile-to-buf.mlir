// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-tile-to-buf %s | FileCheck %s

// CHECK-LABEL: func.func @binary(%arg0: tensor<4xf32, #asctile.local<UB>>, %arg1: tensor<4xf32, #asctile.local<UB>>, %arg2: tensor<4xi32, #asctile.local<UB>>, %arg3: tensor<4xi32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise add ins(%arg0, %arg1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) outs(%0 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %2 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise sub ins(%arg2, %arg3 : tensor<4xi32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) outs(%2 : tensor<4xi32, #asctile.local<UB>>) : tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:  return %1, %3 : tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @binary(%arg0: tensor<4xf32, #asctile.local<UB>>, %arg1: tensor<4xf32, #asctile.local<UB>>, %arg2: tensor<4xi32, #asctile.local<UB>>, %arg3: tensor<4xi32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) {
  %0 = arith.addf %arg0, %arg1 : tensor<4xf32, #asctile.local<UB>>
  %1 = arith.subi %arg2, %arg3 : tensor<4xi32, #asctile.local<UB>>
  return %0, %1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @unary(%arg0: tensor<4xf32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise log ins(%arg0 : tensor<4xf32, #asctile.local<UB>>) outs(%0 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %2 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise neg ins(%arg0 : tensor<4xf32, #asctile.local<UB>>) outs(%2 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %1, %3 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @unary(%arg0: tensor<4xf32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) {
  %0 = math.log %arg0 : tensor<4xf32, #asctile.local<UB>>
  %1 = arith.negf %arg0 : tensor<4xf32, #asctile.local<UB>>
  return %0, %1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @splat_constant() -> tensor<3xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %cst = arith.constant 8.000000e+00 : f32
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.fill %0, %cst : tensor<3xf32, #asctile.local<UB>>, f32, tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %1 : tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @splat_constant() -> tensor<3xf32, #asctile.local<UB>> {
  %0 = arith.constant dense<8.0> : tensor<3xf32, #asctile.local<UB>>
  return %0 : tensor<3xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:         %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %c0_i32 = arith.constant 0 : i32
// CHECK-NEXT:    %1 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = ascbuf.copy %0[%arg1, %arg2], %1[%c0_i32, %c0_i32], %cst : tensor<32x32xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>, tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    return %2 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg1, %arg2], %cst : tensor<32x32xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
// CHECK-NEXT:    %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<3x4x5x16xf32, #asctile.global>
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %c0_i32 = arith.constant 0 : i32
// CHECK-NEXT:    %1 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = ascbuf.copy %0[%arg1, %arg2, %arg3, %arg4], %1[%c0_i32, %c0_i32, %c0_i32, %c0_i32], %cst : tensor<3x4x5x16xf32, #asctile.global>, tensor<2x2x3x8xf32, #asctile.local<UB>>, tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:    return %2 : tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<3x4x5x16xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg1, %arg2, %arg3, %arg4], %cst : tensor<3x4x5x16xf32, #asctile.global>, tensor<2x2x3x8xf32, #asctile.local<UB>>
  return %1: tensor<2x2x3x8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK-NEXT:    %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %c0_i32 = arith.constant 0 : i32
// CHECK-NEXT:    %1 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = ascbuf.copy %0[%arg3, %arg4], %1[%c0_i32, %c0_i32], %cst : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>, tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    return %2 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg3, %arg4], %cst : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_gm2ub_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK-NEXT:    %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %c0_i32 = arith.constant 0 : i32
// CHECK-NEXT:    %1 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    %2 = ascbuf.copy %0[%arg3, %arg4], %1[%c0_i32, %c0_i32], %cst, (%arg5, %arg6) : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>, tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:    return %2 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  }
func.func @load_gm2ub_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg3, %arg4], %cst, (%arg5, %arg6) : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @cmpf_predicates(%arg0: tensor<16xf32, #asctile.local<UB>>, %arg1: tensor<16xf32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise cmpeq ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%0 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %2 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise cmpne ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%2 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %4 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %5 = ascbuf.elementwise cmplt ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%4 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %6 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %7 = ascbuf.elementwise cmple ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%6 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %8 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %9 = ascbuf.elementwise cmpgt ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%8 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %10 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %11 = ascbuf.elementwise cmpge ins(%arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>) outs(%10 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @cmpf_predicates(%arg0: tensor<16xf32, #asctile.local<UB>>, %arg1: tensor<16xf32, #asctile.local<UB>>) {
  %0 = arith.cmpf oeq, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  %1 = arith.cmpf one, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  %2 = arith.cmpf olt, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  %3 = arith.cmpf ole, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  %4 = arith.cmpf ogt, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  %5 = arith.cmpf oge, %arg0, %arg1 : tensor<16xf32, #asctile.local<UB>>
  return
}

// CHECK-LABEL: func.func @cmpi_predicates(%arg0: tensor<16xi32, #asctile.local<UB>>, %arg1: tensor<16xi32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise cmpeq ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%0 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %2 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise cmpne ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%2 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %4 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %5 = ascbuf.elementwise cmplt ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%4 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %6 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %7 = ascbuf.elementwise cmple ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%6 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %8 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %9 = ascbuf.elementwise cmpgt ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%8 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %10 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  %11 = ascbuf.elementwise cmpge ins(%arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>, tensor<16xi32, #asctile.local<UB>>) outs(%10 : tensor<16xi1, #asctile.local<UB>>) : tensor<16xi1, #asctile.local<UB>>
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @cmpi_predicates(%arg0: tensor<16xi32, #asctile.local<UB>>, %arg1: tensor<16xi32, #asctile.local<UB>>) {
  %0 = arith.cmpi eq, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  %1 = arith.cmpi ne, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  %2 = arith.cmpi slt, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  %3 = arith.cmpi sle, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  %4 = arith.cmpi sgt, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  %5 = arith.cmpi sge, %arg0, %arg1 : tensor<16xi32, #asctile.local<UB>>
  return
}

// CHECK-LABEL: func.func @relu(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise relu ins(%arg0 : tensor<32xf32, #asctile.local<UB>>) outs(%0 : tensor<32xf32, #asctile.local<UB>>) : tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %1 : tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @relu(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
  %0 = asctile.relu %arg0 : tensor<32xf32, #asctile.local<UB>>
  return %0 : tensor<32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @bitwise_not(%arg0: tensor<32xi32, #asctile.local<UB>>) -> tensor<32xi32, #asctile.local<UB>> {
// CHECK-NEXT:  %0 = bufferization.alloc_tensor() {memory_space = 26 : i64} : tensor<32xi32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise not ins(%arg0 : tensor<32xi32, #asctile.local<UB>>) outs(%0 : tensor<32xi32, #asctile.local<UB>>) : tensor<32xi32, #asctile.local<UB>>
// CHECK-NEXT:  return %1 : tensor<32xi32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @bitwise_not(%arg0: tensor<32xi32, #asctile.local<UB>>) -> tensor<32xi32, #asctile.local<UB>> {
  %0 = asctile.bitwise_not %arg0 : tensor<32xi32, #asctile.local<UB>>
  return %0 : tensor<32xi32, #asctile.local<UB>>
}
