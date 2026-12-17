// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-bufferize -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @elementwise(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg1 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
// CHECK-NEXT:  %alloca = memref.alloca() : memref<32xf32, 26>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %alloca : memref<32xf32, 26> to tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  ascbuf.elementwise add ins(%1, %0 : memref<32xf32, 26>, memref<32xf32, 26>) outs(%alloca : memref<32xf32, 26>)
// CHECK-NEXT:  return %2 : tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @elementwise(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<32xf32, #asctile.local<UB>>
  %1 = ascbuf.elementwise add ins(%arg0, %arg1 : tensor<32xf32, #asctile.local<UB>>, tensor<32xf32, #asctile.local<UB>>) outs(%0 : tensor<32xf32, #asctile.local<UB>>) : tensor<32xf32, #asctile.local<UB>>
  return %1 : tensor<32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @fill() -> tensor<3xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %cst = arith.constant 8.000000e+00 : f32
// CHECK-NEXT:  %alloca = memref.alloca() : memref<3xf32, 26>
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %alloca : memref<3xf32, 26> to tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  ascbuf.fill %alloca, %cst : memref<3xf32, 26>, f32
// CHECK-NEXT:  return %0 : tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @fill() -> tensor<3xf32, #asctile.local<UB>> {
  %cst = arith.constant 8.000000e+00 : f32
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<3xf32, #asctile.local<UB>>
  %1 = ascbuf.fill %0, %cst : tensor<3xf32, #asctile.local<UB>>, f32, tensor<3xf32, #asctile.local<UB>>
  return %1 : tensor<3xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @copy_gm_to_ub
// CHECK:         %[[GB:.*]] = ascbuf.global_buffer %arg0() : memref<*xf32, 22> -> memref<64xf32, 22>
// CHECK:         %[[DST:.*]] = memref.alloca() : memref<16xf32, 26>
// CHECK:         ascbuf.copy %[[GB]][%{{.*}}], %[[DST]][%{{.*}}], %cst : memref<64xf32, 22>, memref<16xf32, 26>
func.func @copy_gm_to_ub(%arg0: memref<*xf32, 22>) -> tensor<16xf32, #asctile.local<UB>> {
  %t = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<64xf32, #asctile.global>
  %c0 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<16xf32, #asctile.local<UB>>
  %1 = ascbuf.copy %t[%c0], %0[%c0], %cst : tensor<64xf32, #asctile.global>, tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>
  return %1 : tensor<16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @copy_gm_to_ub_dynamic
// CHECK:         %[[GB:.*]] = ascbuf.global_buffer %arg0(%arg1) : memref<*xf32, 22> -> memref<?xf32, 22>
// CHECK:         %[[DST:.*]] = memref.alloca() : memref<16xf32, 26>
// CHECK:         ascbuf.copy %[[GB]][%{{.*}}], %[[DST]][%{{.*}}], %cst : memref<?xf32, 22>, memref<16xf32, 26>
func.func @copy_gm_to_ub_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32) -> tensor<16xf32, #asctile.local<UB>> {
  %t = asctile.tensor %arg0(%arg1) : memref<*xf32, 22>, tensor<?xf32, #asctile.global>
  %c0 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<16xf32, #asctile.local<UB>>
  %1 = ascbuf.copy %t[%c0], %0[%c0], %cst : tensor<?xf32, #asctile.global>, tensor<16xf32, #asctile.local<UB>>, tensor<16xf32, #asctile.local<UB>>
  return %1 : tensor<16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @copy_gm_to_ub_bitcast
// CHECK:         %[[GB:.*]] = ascbuf.global_buffer %arg0() : memref<*xf8E5M2, 22> -> memref<32xf8E5M2, 22>
// CHECK-NEXT:    %[[BC:.*]] = arith.bitcast %[[GB]] : memref<32xf8E5M2, 22> to memref<32xi8, 22>
// CHECK-NEXT:    %[[DST:.*]] = memref.alloca() : memref<32xi8, 26>
// CHECK:         ascbuf.copy %[[BC]][%{{.*}}], %[[DST]][%{{.*}}], %c0_i8 : memref<32xi8, 22>, memref<32xi8, 26>
func.func @copy_gm_to_ub_bitcast(%arg0: memref<*xf8E5M2, 22>) -> tensor<32xi8, #asctile.local<UB>> {
  %t = asctile.tensor %arg0() : memref<*xf8E5M2, 22>, tensor<32xf8E5M2, #asctile.global>
  %bc = arith.bitcast %t : tensor<32xf8E5M2, #asctile.global> to tensor<32xi8, #asctile.global>
  %c0 = arith.constant 0 : i32
  %cst = arith.constant 0 : i8
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<32xi8, #asctile.local<UB>>
  %1 = ascbuf.copy %bc[%c0], %0[%c0], %cst : tensor<32xi8, #asctile.global>, tensor<32xi8, #asctile.local<UB>>, tensor<32xi8, #asctile.local<UB>>
  return %1 : tensor<32xi8, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @store_keeps_global_tensor
// CHECK:         %[[T:.*]] = asctile.tensor %arg1() : memref<*xf32, 22>, tensor<64xf32, #asctile.global>
// CHECK:         asctile.store %{{.*}}, %[[T]][%{{.*}}] : tensor<16xf32, #asctile.local<UB>>, tensor<64xf32, #asctile.global>
func.func @store_keeps_global_tensor(%arg0: tensor<16xf32, #asctile.local<UB>>, %arg1: memref<*xf32, 22>) {
  %t = asctile.tensor %arg1() : memref<*xf32, 22>, tensor<64xf32, #asctile.global>
  %c0 = arith.constant 0 : i32
  asctile.store %arg0, %t[%c0] : tensor<16xf32, #asctile.local<UB>>, tensor<64xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @copy_and_store_share_global_tensor
// CHECK:         %[[T:.*]] = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<64xf16, #asctile.global>
// CHECK:         %[[GB:.*]] = ascbuf.global_buffer %arg0() : memref<*xf16, 22> -> memref<64xf16, 22>
// CHECK:         ascbuf.copy %[[GB]][%{{.*}}], %{{.*}}[%{{.*}}], %cst : memref<64xf16, 22>, memref<16xf16, 26>
// CHECK:         asctile.store %{{.*}}, %[[T]][%{{.*}}] : tensor<16xf16, #asctile.local<UB>>, tensor<64xf16, #asctile.global>
func.func @copy_and_store_share_global_tensor(%arg0: memref<*xf16, 22>) -> tensor<16xf16, #asctile.local<UB>> {
  %t = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<64xf16, #asctile.global>
  %c0 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %0 = bufferization.alloc_tensor() {memory_space = 26} : tensor<16xf16, #asctile.local<UB>>
  %1 = ascbuf.copy %t[%c0], %0[%c0], %cst : tensor<64xf16, #asctile.global>, tensor<16xf16, #asctile.local<UB>>, tensor<16xf16, #asctile.local<UB>>
  asctile.store %1, %t[%c0] : tensor<16xf16, #asctile.local<UB>>, tensor<64xf16, #asctile.global>
  return %1 : tensor<16xf16, #asctile.local<UB>>
}
