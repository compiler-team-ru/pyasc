// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-legalize-vf-group %s | FileCheck %s

// CHECK-LABEL: func.func @replace_results_with_outputs(%arg0: !ascendc.local_tensor<32xf32>, %arg1: !ascendc.local_tensor<32xf32>) {
// CHECK: ascvf2.vf_group ins(%arg0 : !ascendc.local_tensor<32xf32>) outs(%arg1 : !ascendc.local_tensor<32xf32>) {
// CHECK-NEXT: ^bb0(%[[IN_ARG:.*]]: !ascendc.local_tensor<32xf32>, %[[OUT_ARG:.*]]: !ascendc.local_tensor<32xf32>):
// CHECK: ascendc.local_tensor.get_phy_addr_v2 %[[IN_ARG]]
// CHECK: return
func.func @replace_results_with_outputs(%input: !ascendc.local_tensor<32xf32>, %output: !ascendc.local_tensor<32xf32>) {
  %result = ascvf2.vf_group ins(%input : !ascendc.local_tensor<32xf32>) outs(%output : !ascendc.local_tensor<32xf32>) {
  ^bb0(%arg0: !ascendc.local_tensor<32xf32>, %arg1: !ascendc.local_tensor<32xf32>):
    %address = ascendc.local_tensor.get_phy_addr_v2 %arg0 : !ascendc.local_tensor<32xf32>, memref<32xf32, 26>
    ascvf2.yield %arg1 : !ascendc.local_tensor<32xf32>
  } : !ascendc.local_tensor<32xf32>
  return
}

// CHECK-LABEL: func.func @keep_dynamic_local_tensor_auto() {
// CHECK: ascvf2.vf_group {
// CHECK-NEXT: %[[SHAPE:.*]] = arith.constant 8 : i64
// CHECK-NEXT: %[[TENSOR:.*]] = ascendc.local_tensor_auto veccalc(%[[SHAPE]])
// CHECK: return
func.func @keep_dynamic_local_tensor_auto() {
  ascvf2.vf_group {
    %shape = arith.constant 8 : i64
    %tensor = ascendc.local_tensor_auto veccalc(%shape) : <32xf32>
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @convert_local_tensor_group(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
// CHECK-NEXT: %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32xf32, #asctile.local<UB>> to !ascendc.local_tensor<32xf32>
// CHECK-NEXT: %1 = ascendc.local_tensor_auto veccalc() : <32xf32>
// CHECK-NEXT: %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<32xf32> to tensor<32xf32, #asctile.local<UB>>
// CHECK-NEXT: ascvf2.vf_group ins(%0 : !ascendc.local_tensor<32xf32>) outs(%1 : !ascendc.local_tensor<32xf32>) {
// CHECK-NEXT: ^bb0(%arg1: !ascendc.local_tensor<32xf32>):
// CHECK: return %2 : tensor<32xf32, #asctile.local<UB>>
func.func @convert_local_tensor_group(%tensor: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
  %carrier = ascendc.local_tensor_auto veccalc() : <32xf32>
  %result = ascvf2.vf_group ins(%tensor : tensor<32xf32, #asctile.local<UB>>) outs(%carrier : !ascendc.local_tensor<32xf32>) {
  ^bb0(%arg0: tensor<32xf32, #asctile.local<UB>>):
    ascvf2.yield %arg0 : tensor<32xf32, #asctile.local<UB>>
  } : tensor<32xf32, #asctile.local<UB>>
  return %result : tensor<32xf32, #asctile.local<UB>>
}
