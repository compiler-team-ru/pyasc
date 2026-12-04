// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-tile-to-buf %s | FileCheck %s

// CHECK-LABEL: func.func @binary(%arg0: tensor<4xf32, #asctile.local<UB>>, %arg1: tensor<4xf32, #asctile.local<UB>>, %arg2: tensor<4xi32, #asctile.local<UB>>, %arg3: tensor<4xi32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = tensor.empty() : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise add ins(%arg0, %arg1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) outs(%0 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %2 = tensor.empty() : tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise sub ins(%arg2, %arg3 : tensor<4xi32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) outs(%2 : tensor<4xi32, #asctile.local<UB>>) : tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:  return %1, %3 : tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @binary(%arg0: tensor<4xf32, #asctile.local<UB>>, %arg1: tensor<4xf32, #asctile.local<UB>>, %arg2: tensor<4xi32, #asctile.local<UB>>, %arg3: tensor<4xi32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>) {
  %0 = arith.addf %arg0, %arg1 : tensor<4xf32, #asctile.local<UB>>
  %1 = arith.subi %arg2, %arg3 : tensor<4xi32, #asctile.local<UB>>
  return %0, %1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xi32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @unary(%arg0: tensor<4xf32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) {
// CHECK-NEXT:  %0 = tensor.empty() : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %1 = ascbuf.elementwise log ins(%arg0 : tensor<4xf32, #asctile.local<UB>>) outs(%0 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %2 = tensor.empty() : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascbuf.elementwise neg ins(%arg0 : tensor<4xf32, #asctile.local<UB>>) outs(%2 : tensor<4xf32, #asctile.local<UB>>) : tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:  return %1, %3 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @unary(%arg0: tensor<4xf32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) {
  %0 = math.log %arg0 : tensor<4xf32, #asctile.local<UB>>
  %1 = arith.negf %arg0 : tensor<4xf32, #asctile.local<UB>>
  return %0, %1 : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>
}
