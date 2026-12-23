// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-lower -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @lower_neg(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.neg_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_neg(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise neg ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_abs(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.abs_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_abs(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise abs ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_log(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.ln_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_log(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise log ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_exp(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.exp_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_exp(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise exp ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_sqrt(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.sqrt_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_sqrt(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise sqrt ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_rsqrt(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.rsqrt_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_rsqrt(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise rsqrt ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_reciprocal(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.reciprocal_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_reciprocal(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise reciprocal ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_not(%arg0: memref<777xi32, 26>, %arg1: memref<777xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xi32, 26> to !ascendc.local_tensor<777xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xi32, 26> to !ascendc.local_tensor<777xi32>
// CHECK-NEXT:  ascendc.not_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xi32>, !ascendc.local_tensor<777xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_not(%arg0: memref<777xi32, 26>, %arg1: memref<777xi32, 26>) {
  ascbuf.elementwise not ins(%arg0 : memref<777xi32, 26>) outs(%arg1 : memref<777xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_relu(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.relu_l2 %0, %1, %c777_i64 : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_relu(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise relu ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_erf(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.erf %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_erf(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise erf ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_asin(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.asin %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_asin(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise asin ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_acos(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.acos %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_acos(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise acos ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cos(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.cos %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cos(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise cos ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_sin(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.sin %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_sin(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise sin ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_tan(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.tan %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_tan(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise tan ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_sinh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.sinh %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_sinh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise sinh ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cosh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.cosh %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cosh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise cosh ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_tanh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.tanh %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_tanh(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise tanh ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_ceil(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.ceil %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_ceil(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise ceil ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_floor(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.floor %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_floor(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise floor ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_round(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.round %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_round(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise round ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_log2(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : memref<777xf32, 26> to !ascendc.local_tensor<777xf32>
// CHECK-NEXT:  ascendc.log2 %0, %1, %c777_i64, %false {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<777xf32>, !ascendc.local_tensor<777xf32>, i64, i1
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_log2(%arg0: memref<777xf32, 26>, %arg1: memref<777xf32, 26>) {
  ascbuf.elementwise log2 ins(%arg0 : memref<777xf32, 26>) outs(%arg1 : memref<777xf32, 26>)
  return
}
