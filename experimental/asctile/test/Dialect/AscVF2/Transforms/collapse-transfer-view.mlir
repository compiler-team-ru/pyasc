// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-collapse-transfer-view -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @collapse_reshape_view_read(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
// CHECK: %[[BUF:.*]] = ascvf2.to_buffer %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
// CHECK-NOT: memref.reinterpret_cast
// CHECK: vector.transfer_read %[[BUF]][%arg1], %{{.+}} {in_bounds = [true]} : memref<32xf32, 26>, vector<1xf32>
// CHECK: return
func.func @collapse_reshape_view_read(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
  %0 = ascvf2.to_buffer %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
  %view = memref.reinterpret_cast %0 to offset: [0], sizes: [32, 1], strides: [1, 1] : memref<32xf32, 26> to memref<32x1xf32, 26>
  %1 = ascvf2.to_tensor %view : memref<32x1xf32, 26> to tensor<32x1xf32, #asctile.local<UB>>
  %2 = ascvf2.to_buffer %1 : tensor<32x1xf32, #asctile.local<UB>> to memref<32x1xf32, 26>
  %pad = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %v = vector.transfer_read %2[%arg1, %c0], %pad {in_bounds = [true]} : memref<32x1xf32, 26>, vector<1xf32>
  return %v : vector<1xf32>
}

// CHECK-LABEL: func.func @collapse_row_view_read(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: index) -> vector<32xf32> attributes {ascvf2.vector_func} {
// CHECK: %[[BUF:.*]] = ascvf2.to_buffer %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
// CHECK-NOT: memref.reinterpret_cast
// CHECK: vector.transfer_read %[[BUF]][%arg1], %{{.+}} {in_bounds = [true]} : memref<32xf32, 26>, vector<32xf32>
// CHECK: return
func.func @collapse_row_view_read(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: index) -> vector<32xf32> attributes {ascvf2.vector_func} {
  %0 = ascvf2.to_buffer %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, 26>
  %view = memref.reinterpret_cast %0 to offset: [0], sizes: [1, 32], strides: [32, 1] : memref<32xf32, 26> to memref<1x32xf32, 26>
  %pad = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %v = vector.transfer_read %view[%c0, %arg1], %pad {in_bounds = [true]} : memref<1x32xf32, 26>, vector<32xf32>
  return %v : vector<32xf32>
}

// CHECK-LABEL: func.func @collapse_broadcast_view_read(%arg0: tensor<1xf32, #asctile.local<UB>>) -> vector<64xf32> attributes {ascvf2.vector_func} {
// CHECK: %[[BUF:.*]] = ascvf2.to_buffer %arg0 : tensor<1xf32, #asctile.local<UB>> to memref<1xf32, 26>
// CHECK-NOT: memref.reinterpret_cast
// CHECK: vector.transfer_read %[[BUF]][%c0], %{{.+}} {in_bounds = [true], permutation_map = #map{{[0-9]*}}} : memref<1xf32, 26>, vector<64xf32>
// CHECK: return
func.func @collapse_broadcast_view_read(%arg0: tensor<1xf32, #asctile.local<UB>>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  %0 = ascvf2.to_buffer %arg0 : tensor<1xf32, #asctile.local<UB>> to memref<1xf32, 26>
  %view = memref.reinterpret_cast %0 to offset: [0], sizes: [1, 1], strides: [1, 1] : memref<1xf32, 26> to memref<1x1xf32, 26>
  %pad = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %v = vector.transfer_read %view[%c0, %c0], %pad {permutation_map = affine_map<(d0, d1) -> (0)>, in_bounds = [true]} : memref<1x1xf32, 26>, vector<64xf32>
  return %v : vector<64xf32>
}

// CHECK-LABEL: func.func @keep_coalescing_view_read(%arg0: tensor<16x16xf32, #asctile.local<UB>>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [256, 1], strides: [1, 1] : memref<16x16xf32, 26> to memref<256x1xf32, 26>
// CHECK: vector.transfer_read %[[VIEW]][%arg1, %c0], %{{.+}} {in_bounds = [true]} : memref<256x1xf32, 26>, vector<1xf32>
// CHECK: return
func.func @keep_coalescing_view_read(%arg0: tensor<16x16xf32, #asctile.local<UB>>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
  %0 = ascvf2.to_buffer %arg0 : tensor<16x16xf32, #asctile.local<UB>> to memref<16x16xf32, 26>
  %view = memref.reinterpret_cast %0 to offset: [0], sizes: [256, 1], strides: [1, 1] : memref<16x16xf32, 26> to memref<256x1xf32, 26>
  %pad = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %v = vector.transfer_read %view[%arg1, %c0], %pad {in_bounds = [true]} : memref<256x1xf32, 26>, vector<1xf32>
  return %v : vector<1xf32>
}
