// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -asctile-legalize-cube-data-transfer %s | FileCheck %s

// CHECK-LABEL: func.func @transpose_l0a_basic(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x128xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l0} : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l0} : tensor<32x128xf16, #asctile.local<L1>>, tensor<128x32xf16, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l0a_basic(%arg0: tensor<32x128xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
  %copy = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
  %transpose = asctile.transpose %copy, [1 : i32, 0 : i32] : tensor<32x128xf16, #asctile.local<L0A>> to tensor<128x32xf16, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @transpose_l0b_basic(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.transpose_b_l0} : tensor<64x32xf16, #asctile.global>, tensor<64x32xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l0} : tensor<64x32xf16, #asctile.local<L1>>, tensor<32x64xf16, #asctile.local<L0B>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l0b_basic(%arg0: tensor<64x32xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xf16, #asctile.global>, tensor<64x32xf16, #asctile.local<L1>>
  %copy = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x32xf16, #asctile.local<L1>>, tensor<64x32xf16, #asctile.local<L0B>>
  %transpose = asctile.transpose %copy, [1 : i32, 0 : i32] : tensor<64x32xf16, #asctile.local<L0B>> to tensor<32x64xf16, #asctile.local<L0B>>
  return
}

// CHECK-LABEL: func.func @transpose_ub_not_transformed(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x128xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<UB>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<32x128xf16, #asctile.local<UB>>, tensor<32x128xf16, #asctile.local<UB>>
// CHECK-NEXT: %[[TRANSPOSE:.*]] = asctile.transpose %[[COPY]], [1 : i32, 0 : i32] : tensor<32x128xf16, #asctile.local<UB>> to tensor<128x32xf16, #asctile.local<UB>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_ub_not_transformed(%arg0: tensor<32x128xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<UB>>
  %copy = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<UB>>, tensor<32x128xf16, #asctile.local<UB>>
  %transpose = asctile.transpose %copy, [1: i32, 0 : i32] : tensor<32x128xf16, #asctile.local<UB>> to tensor<128x32xf16, #asctile.local<UB>>
  return
}

// CHECK-LABEL: func.func @transpose_l0a_f32(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<16x32xf32, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l0} : tensor<16x32xf32, #asctile.global>, tensor<16x32xf32, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l0} : tensor<16x32xf32, #asctile.local<L1>>, tensor<32x16xf32, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l0a_f32(%arg0: tensor<16x32xf32, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<16x32xf32, #asctile.global>, tensor<16x32xf32, #asctile.local<L1>>
  %copy = asctile.copy %load[%c0_i32, %c0_i32] : tensor<16x32xf32, #asctile.local<L1>>, tensor<16x32xf32, #asctile.local<L0A>>
  %transpose = asctile.transpose %copy, [1 : i32, 0 : i32] : tensor<16x32xf32, #asctile.local<L0A>> to tensor<32x16xf32, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @transpose_l1_a_fp32(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x64xf32, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<32x64xf32, #asctile.global>, tensor<64x32xf32, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l1} : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l1_a_fp32(%arg0: tensor<32x64xf32, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x64xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
  %transpose = asctile.transpose %load, [1 : i32, 0 : i32] : tensor<32x64xf32, #asctile.local<L1>> to tensor<64x32xf32, #asctile.local<L1>>
  %copy = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @transpose_l1_b_fp32(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xf32, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.transpose_b_l1} : tensor<64x32xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l1} : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l1_b_fp32(%arg0: tensor<64x32xf32, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xf32, #asctile.global>, tensor<64x32xf32, #asctile.local<L1>>
  %transpose = asctile.transpose %load, [1 : i32, 0 : i32] : tensor<64x32xf32, #asctile.local<L1>> to tensor<32x64xf32, #asctile.local<L1>>
  %copy = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
  return
}

// CHECK-LABEL: func.func @transpose_l1_a_multi_copy(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x64xf32, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<32x64xf32, #asctile.global>, tensor<64x32xf32, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY0:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l1} : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
// CHECK-NEXT: %[[COPY1:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l1} : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l1_a_multi_copy(%arg0: tensor<32x64xf32, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x64xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
  %transpose = asctile.transpose %load, [1 : i32, 0 : i32] : tensor<32x64xf32, #asctile.local<L1>> to tensor<64x32xf32, #asctile.local<L1>>
  %copy0 = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
  %copy1 = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<64x32xf32, #asctile.local<L1>>, tensor<64x32xf32, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @transpose_l1_b_multi_copy(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xf32, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.transpose_b_l1} : tensor<64x32xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY0:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l1} : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
// CHECK-NEXT: %[[COPY1:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l1} : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @transpose_l1_b_multi_copy(%arg0: tensor<64x32xf32, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xf32, #asctile.global>, tensor<64x32xf32, #asctile.local<L1>>
  %transpose = asctile.transpose %load, [1 : i32, 0 : i32] : tensor<64x32xf32, #asctile.local<L1>> to tensor<32x64xf32, #asctile.local<L1>>
  %copy0 = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
  %copy1 = asctile.copy %transpose[%c0_i32, %c0_i32] : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
  return
}

// CHECK-LABEL: func.func @partial_transpose_l0a_f16(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x128xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l0} : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY_T:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l0} : tensor<32x128xf16, #asctile.local<L1>>, tensor<128x32xf16, #asctile.local<L0A>>
// CHECK-NEXT: %[[COPY_N:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @partial_transpose_l0a_f16(%arg0: tensor<32x128xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
  %copy_t = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
  %transpose = asctile.transpose %copy_t, [1 : i32, 0 : i32] : tensor<32x128xf16, #asctile.local<L0A>> to tensor<128x32xf16, #asctile.local<L0A>>
  %copy_n = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @partial_transpose_l0b_f16(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.transpose_b_l0} : tensor<64x32xf16, #asctile.global>, tensor<64x32xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY_T:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l0} : tensor<64x32xf16, #asctile.local<L1>>, tensor<32x64xf16, #asctile.local<L0B>>
// CHECK-NEXT: %[[COPY_N:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<64x32xf16, #asctile.local<L1>>, tensor<64x32xf16, #asctile.local<L0B>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @partial_transpose_l0b_f16(%arg0: tensor<64x32xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xf16, #asctile.global>, tensor<64x32xf16, #asctile.local<L1>>
  %copy_t = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x32xf16, #asctile.local<L1>>, tensor<64x32xf16, #asctile.local<L0B>>
  %transpose = asctile.transpose %copy_t, [1 : i32, 0 : i32] : tensor<64x32xf16, #asctile.local<L0B>> to tensor<32x64xf16, #asctile.local<L0B>>
  %copy_n = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x32xf16, #asctile.local<L1>>, tensor<64x32xf16, #asctile.local<L0B>>
  return
}

// CHECK-LABEL: func.func @partial_transpose_l0a_bf16(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x128xbf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : bf16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a, asctile.transpose_a_l0} : tensor<32x128xbf16, #asctile.global>, tensor<32x128xbf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY_T:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_a_l0} : tensor<32x128xbf16, #asctile.local<L1>>, tensor<128x32xbf16, #asctile.local<L0A>>
// CHECK-NEXT: %[[COPY_N:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<32x128xbf16, #asctile.local<L1>>, tensor<32x128xbf16, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @partial_transpose_l0a_bf16(%arg0: tensor<32x128xbf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : bf16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x128xbf16, #asctile.global>, tensor<32x128xbf16, #asctile.local<L1>>
  %copy_t = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xbf16, #asctile.local<L1>>, tensor<32x128xbf16, #asctile.local<L0A>>
  %transpose = asctile.transpose %copy_t, [1 : i32, 0 : i32] : tensor<32x128xbf16, #asctile.local<L0A>> to tensor<128x32xbf16, #asctile.local<L0A>>
  %copy_n = asctile.copy %load[%c0_i32, %c0_i32] : tensor<32x128xbf16, #asctile.local<L1>>, tensor<32x128xbf16, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @partial_transpose_l0b_bf16(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xbf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : bf16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.transpose_b_l0} : tensor<64x32xbf16, #asctile.global>, tensor<64x32xbf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY_T:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] {asctile.transpose_b_l0} : tensor<64x32xbf16, #asctile.local<L1>>, tensor<32x64xbf16, #asctile.local<L0B>>
// CHECK-NEXT: %[[COPY_N:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<64x32xbf16, #asctile.local<L1>>, tensor<64x32xbf16, #asctile.local<L0B>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @partial_transpose_l0b_bf16(%arg0: tensor<64x32xbf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : bf16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xbf16, #asctile.global>, tensor<64x32xbf16, #asctile.local<L1>>
  %copy_t = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x32xbf16, #asctile.local<L1>>, tensor<64x32xbf16, #asctile.local<L0B>>
  %transpose = asctile.transpose %copy_t, [1 : i32, 0 : i32] : tensor<64x32xbf16, #asctile.local<L0B>> to tensor<32x64xbf16, #asctile.local<L0B>>
  %copy_n = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x32xbf16, #asctile.local<L1>>, tensor<64x32xbf16, #asctile.local<L0B>>
  return
}

// CHECK-LABEL: func.func @transpose_l1_b_loop_carried(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x32xf32, #asctile.global>
// CHECK: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%c0_i32, %c0_i32], %cst {asctile.transpose_b_l1} : tensor<64x32xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
// CHECK: scf.for
// CHECK: asctile.copy %{{.*}}[%c0_i32, %c0_i32] {asctile.transpose_b_l1} : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
func.func @transpose_l1_b_loop_carried(%arg0: tensor<64x32xf32, #asctile.global>, %lb: index, %ub: index,
                                       %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x32xf32, #asctile.global>, tensor<64x32xf32, #asctile.local<L1>>
  %transpose = asctile.transpose %load, [1 : i32, 0 : i32] : tensor<64x32xf32, #asctile.local<L1>> to tensor<32x64xf32, #asctile.local<L1>>
  %0 = scf.for %iv = %lb to %ub step %step iter_args(%k = %transpose) -> tensor<32x64xf32, #asctile.local<L1>> {
    %copy = asctile.copy %k[%c0_i32, %c0_i32] : tensor<32x64xf32, #asctile.local<L1>>, tensor<32x64xf32, #asctile.local<L0B>>
    scf.yield %k : tensor<32x64xf32, #asctile.local<L1>>
  }
  return
}

// CHECK-LABEL: func.func @mark_matrix_a(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x128xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[PAD:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]], %[[C0]]], %[[PAD]] {asctile.is_matrix_a} : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]], %[[C0]]] : tensor<64x64xf16, #asctile.local<L1>>, tensor<64x64xf16, #asctile.local<L0A>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @mark_matrix_a(%arg0: tensor<64x128xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
  %copy = asctile.copy %load[%c0_i32, %c0_i32] : tensor<64x64xf16, #asctile.local<L1>>, tensor<64x64xf16, #asctile.local<L0A>>
  return
}

// CHECK-LABEL: func.func @matrix_a_loop_carried(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<64x128xf16, #asctile.global>
// CHECK: %[[INIT:.*]] = asctile.load %[[TENSOR]][%c0_i32, %c0_i32], %cst {asctile.is_matrix_a} : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
// CHECK: scf.for
// CHECK: %[[NEW:.*]] = asctile.load %[[TENSOR]][%c0_i32, %c0_i32], %cst {asctile.is_matrix_a} : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
// CHECK: scf.yield %[[NEW]] : tensor<64x64xf16, #asctile.local<L1>>
func.func @matrix_a_loop_carried(%arg0: tensor<64x128xf16, #asctile.global>, %lb: index, %ub: index,
                                 %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %init = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
  %0 = scf.for %iv = %lb to %ub step %step iter_args(%k = %init) -> tensor<64x64xf16, #asctile.local<L1>> {
    %l0a = asctile.copy %k[%c0_i32, %c0_i32] : tensor<64x64xf16, #asctile.local<L1>>, tensor<64x64xf16, #asctile.local<L0A>>
    %new = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
    scf.yield %new : tensor<64x64xf16, #asctile.local<L1>>
  }
  return
}

// CHECK-LABEL: func.func @matrix_b_loop_carried(
// CHECK-NOT: asctile.is_matrix_a
// CHECK: return
func.func @matrix_b_loop_carried(%arg0: tensor<64x128xf16, #asctile.global>, %lb: index, %ub: index,
                                 %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %init = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
  %0 = scf.for %iv = %lb to %ub step %step iter_args(%k = %init) -> tensor<64x64xf16, #asctile.local<L1>> {
    %l0b = asctile.copy %k[%c0_i32, %c0_i32] : tensor<64x64xf16, #asctile.local<L1>>, tensor<64x64xf16, #asctile.local<L0B>>
    %new = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<L1>>
    scf.yield %new : tensor<64x64xf16, #asctile.local<L1>>
  }
  return
}

// CHECK-LABEL: func.func @matrix_a_after_loop(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<32x128xf16, #asctile.global>
// CHECK-SAME: %[[B:.*]]: tensor<128x8xf16, #asctile.local<L0B>>
// CHECK: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%c0_i32, %c0_i32], %cst {asctile.is_matrix_a} : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
// CHECK: scf.for
// CHECK: scf.yield
// CHECK: %[[COPY:.*]] = asctile.copy %{{.*}}[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
// CHECK: %{{.*}} = asctile.matmul %[[COPY]], %[[B]] : tensor<32x128xf16, #asctile.local<L0A>>, tensor<128x8xf16, #asctile.local<L0B>> -> tensor<32x8xf32, #asctile.local<L0C>>
func.func @matrix_a_after_loop(%arg0: tensor<32x128xf16, #asctile.global>, %b: tensor<128x8xf16, #asctile.local<L0B>>, %lb: index, %ub: index, %step: index) {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %load = asctile.load %arg0[%c0_i32, %c0_i32], %cst : tensor<32x128xf16, #asctile.global>, tensor<32x128xf16, #asctile.local<L1>>
  %0 = scf.for %iv = %lb to %ub step %step iter_args(%k = %load) -> tensor<32x128xf16, #asctile.local<L1>> {
    scf.yield %k : tensor<32x128xf16, #asctile.local<L1>>
  }
  %copy = asctile.copy %0[%c0_i32, %c0_i32] : tensor<32x128xf16, #asctile.local<L1>>, tensor<32x128xf16, #asctile.local<L0A>>
  %r = asctile.matmul %copy, %b : tensor<32x128xf16, #asctile.local<L0A>>, tensor<128x8xf16, #asctile.local<L0B>> -> tensor<32x8xf32, #asctile.local<L0C>>
  return
}

// CHECK-LABEL: func.func @mark_bias_basic(
// CHECK-SAME: %[[TENSOR:.*]]: tensor<128xf16, #asctile.global>)
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[LOAD:.*]] = asctile.load %[[TENSOR]][%[[C0]]] {asctile.is_bias} : tensor<128xf16, #asctile.global>, tensor<128xf16, #asctile.local<L1>>
// CHECK-NEXT: %[[COPY:.*]] = asctile.copy %[[LOAD]][%[[C0]]] : tensor<128xf16, #asctile.local<L1>>, tensor<128xf16, #asctile.local<BT>>
// CHECK-NEXT: return
// CHECK-NEXT:}
func.func @mark_bias_basic(%arg0: tensor<128xf16, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %load = asctile.load %arg0[%c0_i32] : tensor<128xf16, #asctile.global>, tensor<128xf16, #asctile.local<L1>>
  %copy = asctile.copy %load[%c0_i32] : tensor<128xf16, #asctile.local<L1>>, tensor<128xf16, #asctile.local<BT>>
  return
}

// CHECK-LABEL: func.func @mark_scale_bind_a(
// CHECK: %[[SCALE:.*]] = asctile.load %{{.*}}[%c0_i32, %c0_i32] {asctile.is_matrix_a} : tensor<32x2xf8E8M0FNU, #asctile.global>, tensor<32x2xf8E8M0FNU, #asctile.local<L1>>
// CHECK: asctile.copy %[[SCALE]][%c0_i32, %c0_i32] : tensor<32x2xf8E8M0FNU, #asctile.local<L1>>, tensor<32x2xf8E8M0FNU, #asctile.local<L0A>>
// CHECK: asctile.bind_scale
func.func @mark_scale_bind_a(%arg0: tensor<32x64xf8E5M2, #asctile.local<L1>>, %arg1: tensor<32x2xf8E8M0FNU, #asctile.global>) {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c0_i32] : tensor<32x64xf8E5M2, #asctile.local<L1>>, tensor<32x64xf8E5M2, #asctile.local<L0A>>
  %1 = asctile.load %arg1[%c0_i32, %c0_i32] : tensor<32x2xf8E8M0FNU, #asctile.global>, tensor<32x2xf8E8M0FNU, #asctile.local<L1>>
  %2 = asctile.copy %1[%c0_i32, %c0_i32] : tensor<32x2xf8E8M0FNU, #asctile.local<L1>>, tensor<32x2xf8E8M0FNU, #asctile.local<L0A>>
  %3 = asctile.bind_scale %0, %2 : tensor<32x64xf8E5M2, #asctile.local<L0A>>, tensor<32x2xf8E8M0FNU, #asctile.local<L0A>>, tensor<32x64xf8E5M2, #asctile.local<L0A>>
  return
}