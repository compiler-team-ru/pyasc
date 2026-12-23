// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascbuf-lower -canonicalize -cse -split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @lower_add_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.add_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_add_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise add ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_add_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.add_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_add_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise add ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_sub_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.sub_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_sub_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise sub ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_sub_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.sub_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_sub_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise sub ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_mul_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.mul_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_mul_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise mul ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_mul_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.mul_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_mul_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise mul ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_div_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.div_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_div_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise div ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_div_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.div_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_div_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise div ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_max_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.max_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_max_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise max ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_max_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.max_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_max_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise max ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_min_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xf32, 26> to !ascendc.local_tensor<16xf32>
// CHECK-NEXT:  ascendc.min_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, !ascendc.local_tensor<16xf32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_min_f32(%arg0: memref<16xf32, 26>, %arg1: memref<16xf32, 26>, %arg2: memref<16xf32, 26>) {
  ascbuf.elementwise min ins(%arg0, %arg1 : memref<16xf32, 26>, memref<16xf32, 26>) outs(%arg2 : memref<16xf32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_min_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.min_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_min_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise min ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_and_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.and_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_and_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise and ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_or_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<16xi32, 26> to !ascendc.local_tensor<16xi32>
// CHECK-NEXT:  ascendc.or_l2 %0, %2, %1, %c16_i64 : !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, !ascendc.local_tensor<16xi32>, i64
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_or_i32(%arg0: memref<16xi32, 26>, %arg1: memref<16xi32, 26>, %arg2: memref<16xi32, 26>) {
  ascbuf.elementwise or ins(%arg0, %arg1 : memref<16xi32, 26>, memref<16xi32, 26>) outs(%arg2 : memref<16xi32, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmpeq_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 2 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmpeq_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpeq ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmpne_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 5 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmpne_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpne ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmplt_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 0 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmplt_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmplt ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmple_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 3 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmple_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmple ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmpgt_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 1 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmpgt_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpgt ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmpge_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xf32, 26> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 4 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmpge_f32(%arg0: memref<8xf32, 26>, %arg1: memref<8xf32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpge ins(%arg0, %arg1 : memref<8xf32, 26>, memref<8xf32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmp_i16(%arg0: memref<8xi16, 26>, %arg1: memref<8xi16, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xi16, 26> to !ascendc.local_tensor<8xi16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xi16, 26> to !ascendc.local_tensor<8xi16>
// CHECK-NEXT:  %3 = ascendc.local_tensor_auto veccalc() : <8xf16>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xf16>
// CHECK-NEXT:  ascendc.cast_l2 %3, %2, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf16>, !ascendc.local_tensor<8xi16>, i64
// CHECK-NEXT:  ascendc.cast_l2 %4, %1, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf16>, !ascendc.local_tensor<8xi16>, i64
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %6 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %5, %3, %4, %c0_i64, %c0_i64, %6 {cmpMode = 0 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf16>, !ascendc.local_tensor<8xf16>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmp_i16(%arg0: memref<8xi16, 26>, %arg1: memref<8xi16, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmplt ins(%arg0, %arg1 : memref<8xi16, 26>, memref<8xi16, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// CHECK-LABEL: func.func @lower_cmp_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %3 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  ascendc.cast_l2 %3, %2, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xi32>, i64
// CHECK-NEXT:  ascendc.cast_l2 %4, %1, %c0_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xi32>, i64
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %6 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %5, %3, %4, %c0_i64, %c0_i64, %6 {cmpMode = 1 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_cmp_i32(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
  ascbuf.elementwise cmpgt ins(%arg0, %arg1 : memref<8xi32, 26>, memref<8xi32, 26>) outs(%arg2 : memref<1xi8, 26>)
  return
}

// -----

module attributes {asc.compilation_arch = "c310"} {
// CHECK-LABEL: func.func @lower_cmp_i32_c310(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg2 : memref<1xi8, 26> to !ascendc.local_tensor<1xi8>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg1 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %arg0 : memref<8xi32, 26> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %3 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<1xi8> to !ascendc.local_tensor<1xui8>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.binary_repeat_params()
// CHECK-NEXT:  ascendc.compare_l0 %3, %2, %1, %c0_i64, %c0_i64, %4 {cmpMode = 1 : i64} : !ascendc.local_tensor<1xui8>, !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i64, i64, !ascendc.binary_repeat_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
  func.func @lower_cmp_i32_c310(%arg0: memref<8xi32, 26>, %arg1: memref<8xi32, 26>, %arg2: memref<1xi8, 26>) {
    ascbuf.elementwise cmpgt ins(%arg0, %arg1 : memref<8xi32, 26>, memref<8xi32, 26>) outs(%arg2 : memref<1xi8, 26>)
    return
  }
}
