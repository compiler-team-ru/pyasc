// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-lower -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @add(%arg0: memref<4xf32, 26>, %arg1: memref<4xf32, 26>) -> memref<4xf32, 26> {
// CHECK-NEXT:  %c4_i64 = arith.constant 4 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg1 : memref<4xf32, 26> to !ascendc.local_tensor<4xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<4xf32, 26> to !ascendc.local_tensor<4xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto veccalc() : <4xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<4xf32> to memref<4xf32, 26>
// CHECK-NEXT:  ascendc.add_l2 %2, %1, %0, %c4_i64 : !ascendc.local_tensor<4xf32>, !ascendc.local_tensor<4xf32>, !ascendc.local_tensor<4xf32>, i64
// CHECK-NEXT:  return %3 : memref<4xf32, 26>
// CHECK-NEXT:}
func.func @add(%arg0: memref<4xf32, 26>, %arg1: memref<4xf32, 26>) -> memref<4xf32, 26> {
  %0 = memref.alloca() : memref<4xf32, 26>
  ascbuf.elementwise add ins(%arg0, %arg1 : memref<4xf32, 26>, memref<4xf32, 26>) outs(%0 : memref<4xf32, 26>)
  return %0 : memref<4xf32, 26>
}

// CHECK-LABEL: func.func @mul_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<8xi32, 26>) {
// CHECK-NEXT:  %c8_i64 = arith.constant 8 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg2 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  ascendc.mul_l2 %0, %2, %1, %c8_i64 : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @mul_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<8xi32, 26>) {
  ascbuf.elementwise mul ins(%arg0, %arg1 : memref<8xi32, 26>, memref<8xi32, 26>) outs(%arg2 : memref<8xi32, 26>)
  return
}

// CHECK-LABEL: func.func @fill() {
// CHECK-NEXT:  %c4_i64 = arith.constant 4 : i64
// CHECK-NEXT:  %cst = arith.constant 2.500000e+00 : f32
// CHECK-NEXT:  %0 = ascendc.local_tensor_auto veccalc() : <4xf32>
// CHECK-NEXT:  ascendc.if_aiv {
// CHECK-NEXT:    ascendc.duplicate_l2 %0, %cst, %c4_i64 : !ascendc.local_tensor<4xf32>, f32, i64
// CHECK-NEXT:  }
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @fill() {
  %0 = memref.alloca() : memref<4xf32, 26>
  %cst = arith.constant 2.5 : f32
  ascbuf.fill %0, %cst : memref<4xf32, 26>, f32
  return
}

// CHECK-LABEL: func.func @log(%arg0: memref<8xf32, 26>) {
// CHECK-NEXT:  %c8_i64 = arith.constant 8 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  ascendc.ln_l2 %1, %0, %c8_i64 : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @log(%arg0: memref<8xf32, 26>) {
  %0 = memref.alloca() : memref<8xf32, 26>
  ascbuf.elementwise log ins(%arg0 : memref<8xf32, 26>) outs(%0 : memref<8xf32, 26>)
  return
}

// CHECK-LABEL: func.func @select(%arg0: memref<1xi8, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<8xf32, 26>, %arg3: memref<8xf32, 26>) {
// CHECK-NEXT:  %c0_i64 = arith.constant 0 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg3 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg2 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %arg0 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %4 = ascendc.reinterpret_cast %3 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  ascendc.select_l2 %0, %4, %2, %1, %c0_i64 {selMode = 2 : i32} : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @select(%arg0: memref<1xi8, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<8xf32, 26>, %arg3: memref<8xf32, 26>) {
  ascbuf.elementwise select ins(%arg0, %arg1, %arg2 : memref<1xi8, 26>, memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg3 : memref<8xf32, 26>)
  return
}

// CHECK-LABEL: func.func @compare_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK-NEXT:  %c0_i64 = arith.constant 0 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %3 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  ascendc.cast_l2 %3, %2, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xi32>, i64
// CHECK-NEXT:  ascendc.cast_l2 %4, %1, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xi32>, i64
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %6 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %5, %3, %4, %c0_i64, %c0_i64, %6 {cmpMode = 2 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @compare_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpeq ins(%arg0, %arg1 : memref<8xi32, 26>, memref<8xi32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @compare_and_select(%arg0: memref<8x64xf32, 26>, %arg1: memref<8x64xf32, 26>, %arg2: memref<8x64xf32, 26>, %arg3: memref<8x64xi1, 26>, %arg4: memref<8x64xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg4 : memref<8x64xf32, 26> to !ascendc.local_tensor<8x64xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg2 : memref<8x64xf32, 26> to !ascendc.local_tensor<8x64xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg3 : memref<8x64xi1, 26> to !ascendc.local_tensor<64xi8>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %arg1 : memref<8x64xf32, 26> to !ascendc.local_tensor<8x64xf32>
// CHECK-NEXT:  %4 = builtin.unrealized_conversion_cast %arg0 : memref<8x64xf32, 26> to !ascendc.local_tensor<8x64xf32>
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %2 : !ascendc.local_tensor<64xi8> to !ascendc.local_tensor<64xui8>
// CHECK-NEXT:  %6 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %5, %4, %3, %c0_i64, %c0_i64, %6 {cmpMode = 2 : i64} : !ascendc.local_tensor<64xui8>, !ascendc.local_tensor<8x64xf32>, !ascendc.local_tensor<8x64xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  ascendc.select_l2 %0, %5, %4, %1, %c0_i64 {selMode = 2 : i32} : !ascendc.local_tensor<8x64xf32>, !ascendc.local_tensor<64xui8>, !ascendc.local_tensor<8x64xf32>, !ascendc.local_tensor<8x64xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @compare_and_select(%arg0: memref<8x64xf32, 26>, %arg1: memref<8x64xf32, 26>, %arg2: memref<8x64xf32, 26>, %arg3: memref<8x64xi1, 26>, %arg4: memref<8x64xf32, 26>) {
  ascbuf.elementwise cmpeq ins(%arg0, %arg1 : memref<8x64xf32, 26>, memref<8x64xf32, 26>) outs(%arg3 : memref<8x64xi1, 26>)
  ascbuf.elementwise select ins(%arg3, %arg0, %arg2 : memref<8x64xi1, 26>, memref<8x64xf32, 26>, memref<8x64xf32, 26>) outs(%arg4 : memref<8x64xf32, 26>)
  return
}

// CHECK-LABEL: func.func @bitcast_global_memref(%arg0: memref<4xf8E5M2, 22>) -> memref<4xi8, 22> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : memref<4xf8E5M2, 22> to !ascendc.global_tensor<4xf8E5M2>
// CHECK-NEXT:  %1 = ascendc.global_tensor.reinterpret_cast %0 : !ascendc.global_tensor<4xf8E5M2> to !ascendc.global_tensor<4xi8>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.global_tensor<4xi8> to memref<4xi8, 22>
// CHECK-NEXT:  return %2 : memref<4xi8, 22>
// CHECK-NEXT:}
func.func @bitcast_global_memref(%arg0: memref<4xf8E5M2, 22>) -> memref<4xi8, 22> {
  %0 = arith.bitcast %arg0 : memref<4xf8E5M2, 22> to memref<4xi8, 22>
  return %0 : memref<4xi8, 22>
}

// CHECK-LABEL: func.func @bitcast_local_memref(%arg0: memref<4xf8E5M2, 26>) -> memref<4xi8, 26> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : memref<4xf8E5M2, 26> to !ascendc.local_tensor<4xf8E5M2>
// CHECK-NEXT:  %1 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<4xf8E5M2> to !ascendc.local_tensor<4xi8>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<4xi8> to memref<4xi8, 26>
// CHECK-NEXT:  return %2 : memref<4xi8, 26>
// CHECK-NEXT:}
func.func @bitcast_local_memref(%arg0: memref<4xf8E5M2, 26>) -> memref<4xi8, 26> {
  %0 = arith.bitcast %arg0 : memref<4xf8E5M2, 26> to memref<4xi8, 26>
  return %0 : memref<4xi8, 26>
}
