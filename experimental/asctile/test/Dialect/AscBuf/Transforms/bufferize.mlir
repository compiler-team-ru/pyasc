// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-bufferize -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @elementwise(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg1 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<32xf32, #asctile.local<UB>> to memref<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  %alloca = memref.alloca() : memref<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  ascbuf.elementwise add ins(%1, %0 : memref<32xf32, #asctile.local<UB>>, memref<32xf32, #asctile.local<UB>>) outs(%alloca : memref<32xf32, #asctile.local<UB>>)
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %alloca : memref<32xf32, #asctile.local<UB>> to tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %2 : tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @elementwise(%arg0: tensor<32xf32, #asctile.local<UB>>, %arg1: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
  %0 = tensor.empty() : tensor<32xf32, #asctile.local<UB>>
  %1 = ascbuf.elementwise add ins(%arg0, %arg1 : tensor<32xf32, #asctile.local<UB>>, tensor<32xf32, #asctile.local<UB>>) outs(%0 : tensor<32xf32, #asctile.local<UB>>) : tensor<32xf32, #asctile.local<UB>>
  return %1 : tensor<32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @splat_constant() -> tensor<3xf32, #asctile.local<UB>> {
// CHECK-NEXT:  %cst = arith.constant 8.000000e+00 : f32
// CHECK-NEXT:  %alloca = memref.alloca() : memref<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  ascbuf.fill %alloca, %cst : memref<3xf32, #asctile.local<UB>>, f32
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %alloca : memref<3xf32, #asctile.local<UB>> to tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %0 : tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @splat_constant() -> tensor<3xf32, #asctile.local<UB>> {
  %0 = arith.constant dense<8.0> : tensor<3xf32, #asctile.local<UB>>
  return %0 : tensor<3xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @dense_constant() -> tensor<3xf32, #asctile.local<UB>> {
// CHECK-DAG:  %cst = arith.constant 3.000000e+01 : f32
// CHECK-DAG:  %cst_0 = arith.constant 2.000000e+00 : f32
// CHECK-DAG:  %cst_1 = arith.constant 1.500000e+00 : f32
// CHECK:       %alloca = memref.alloca() : memref<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  memref.store %cst_1, %alloca[%c0] : memref<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  memref.store %cst_0, %alloca[%c1] : memref<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  memref.store %cst, %alloca[%c2] : memref<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %alloca : memref<3xf32, #asctile.local<UB>> to tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %0 : tensor<3xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @dense_constant() -> tensor<3xf32, #asctile.local<UB>> {
  %0 = arith.constant dense<[1.500000e+00, 2.000000e+00, 3.000000e+01]> : tensor<3xf32, #asctile.local<UB>>
  return %0 : tensor<3xf32, #asctile.local<UB>>
}
