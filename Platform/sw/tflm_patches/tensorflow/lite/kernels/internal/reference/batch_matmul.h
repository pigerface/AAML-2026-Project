/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_

#include <algorithm>
#include <cstdint>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/reference/npu/npu_cmd.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/npu_eval.h"
#include "tensorflow/lite/micro/kernels/npu_plan.h"

namespace tflite {
namespace reference_ops {
namespace batch_matmul {

// Determine which dimension is the broadcast dimension.
inline int broadcast_dim(int lhs_dim, int rhs_dim) {
  if (lhs_dim == rhs_dim) return lhs_dim;
  if (lhs_dim == 1) return rhs_dim;
  TFLITE_DCHECK_EQ(rhs_dim, 1);
  return lhs_dim;
}

// Compute the "extent" for iterating on this dimension.
// If we are broadcasting, then don't advance (i.e return 0).
inline int extent(const RuntimeShape& shape, int x) {
  if (shape.Dims(x) == 1) {
    return 0;
  }
  int prod = 1;
  for (int i = x + 1; i < shape.DimensionsCount(); ++i) {
    prod *= shape.Dims(i);
  }
  return prod;
}

}  // namespace batch_matmul

template <typename Ta, typename Tb, typename Tout>
inline void BatchMatMul(const RuntimeShape& lhs_shape, const Ta* lhs_data,
                        const RuntimeShape& rhs_shape, const Tb* rhs_data,
                        const RuntimeShape& output_shape, Tout* output_data) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const Ta* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const Tb* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const Ta* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const Tb* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const Ta* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const Tb* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        Tout* out_ptr = output_data + ((b0 * batch_dim1 * batch_dim2) +
                                       b1 * batch_dim2 + b2) *
                                          lhs_rows * rhs_cols;
        for (int j = 0; j < rhs_cols; ++j) {
          for (int i = 0; i < lhs_rows; ++i) {
            Tout total = 0;
            for (int k = 0; k < accum_depth; ++k) {
              total += static_cast<Tout>(lhs_ptr2[accum_depth * i + k]) *
                       static_cast<Tout>(rhs_ptr2[j * accum_depth + k]);
            }
            int idx = lhs_rows * j + i;
            out_ptr[idx] = total;
          }
        }
      }
    }
  }
}

inline void BatchMatMul(const RuntimeShape& lhs_shape, const int8_t* lhs_data,
                        const RuntimeShape& rhs_shape, const int8_t* rhs_data,
                        const float* scaling_factors,
                        const int32_t* input_offset, int32_t* row_sums,
                        const RuntimeShape& output_shape, float* output_data,
                        bool* compute_row_sums) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  const int ioff_ext0 = rhs_ext0 == 0 ? 0 : rhs_cols;
  const int ioff_ext1 = rhs_ext1 == 0 ? 0 : rhs_cols;
  const int ioff_ext2 = rhs_ext2 == 0 ? 0 : rhs_cols;
  const int woff_ext0 = lhs_ext0 == 0 ? 0 : lhs_rows;
  const int woff_ext1 = lhs_ext1 == 0 ? 0 : lhs_rows;
  const int woff_ext2 = lhs_ext2 == 0 ? 0 : lhs_rows;

  if (!compute_row_sums || *compute_row_sums) {
    int num_weights_matrices = 1;
    for (int i = 1; i < extended_lhs_shape.DimensionsCount() - 2; ++i) {
      num_weights_matrices *= extended_lhs_shape.Dims(i);
    }
    tensor_utils::ReductionSumVector(
        lhs_data, row_sums, num_weights_matrices * lhs_rows, accum_depth);
    if (compute_row_sums) {
      *compute_row_sums = false;
    }
  }

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const int8_t* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const int8_t* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    const int32_t* ioff_ptr0 = input_offset + (b0 * ioff_ext0);
    const float* scale_ptr0 = scaling_factors + (b0 * ioff_ext0);
    const int32_t* woff_ptr0 = row_sums + (b0 * woff_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const int8_t* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const int8_t* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      const int32_t* ioff_ptr1 = ioff_ptr0 + (b1 * ioff_ext1);
      const float* scale_ptr1 = scale_ptr0 + (b1 * ioff_ext1);
      const int32_t* woff_ptr1 = woff_ptr0 + (b1 * woff_ext1);
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const int8_t* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const int8_t* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        const int32_t* ioff_ptr2 = ioff_ptr1 + (b2 * ioff_ext2);
        const float* scale_ptr2 = scale_ptr1 + (b2 * ioff_ext2);
        const int32_t* woff_ptr2 = woff_ptr1 + (b2 * woff_ext2);
        float* out_ptr = output_data + ((b0 * batch_dim1 * batch_dim2) +
                                        b1 * batch_dim2 + b2) *
                                           lhs_rows * rhs_cols;
        for (int j = 0; j < rhs_cols; ++j) {
          const float batch_scaling_factor = scale_ptr2[j];
          const float batch_offset = static_cast<float>(ioff_ptr2[j]);
          for (int i = 0; i < lhs_rows; ++i) {
            int32_t total = 0;
            for (int k = 0; k < accum_depth; ++k) {
              total +=
                  lhs_ptr2[accum_depth * i + k] * rhs_ptr2[j * accum_depth + k];
            }
            int32_t row_sum = woff_ptr2[i];
            total -= row_sum * batch_offset;
            int idx = lhs_rows * j + i;
            out_ptr[idx] += batch_scaling_factor * total;
          }
        }
      }
    }
  }
}

template <typename T, typename AccumT>
inline void BatchMatMul(const FullyConnectedParams& params,
                        const RuntimeShape& lhs_shape, const T* lhs_data,
                        const RuntimeShape& rhs_shape, const T* rhs_data,
                        const RuntimeShape& output_shape, T* output_data) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));

  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // Set params for each matrix multiply.
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);

  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    const T* lhs_ptr0 = lhs_data + (b0 * lhs_ext0);
    const T* rhs_ptr0 = rhs_data + (b0 * rhs_ext0);
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      const T* lhs_ptr1 = lhs_ptr0 + b1 * lhs_ext1;
      const T* rhs_ptr1 = rhs_ptr0 + b1 * rhs_ext1;
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const T* lhs_ptr2 = lhs_ptr1 + b2 * lhs_ext2;
        const T* rhs_ptr2 = rhs_ptr1 + b2 * rhs_ext2;
        T* out_ptr = output_data +
                     ((b0 * batch_dim1 * batch_dim2) + b1 * batch_dim2 + b2) *
                         lhs_rows * rhs_cols;

        for (int j = 0; j < rhs_cols; ++j) {
          for (int i = 0; i < lhs_rows; ++i) {
            AccumT total = 0;
            for (int k = 0; k < accum_depth; ++k) {
              AccumT lhs_val = lhs_ptr2[accum_depth * i + k];
              AccumT rhs_val = rhs_ptr2[accum_depth * j + k];
              total += (lhs_val + filter_offset) * (rhs_val + input_offset);
            }
            int32_t total_scaled = MultiplyByQuantizedMultiplier(
                total, output_multiplier, output_shift);
            total_scaled += output_offset;
            total_scaled = std::max(total_scaled, output_activation_min);
            total_scaled = std::min(total_scaled, output_activation_max);
            const int idx = lhs_rows * j + i;
            out_ptr[idx] = static_cast<T>(total_scaled);
          }
        }
      }
    }
  }
}

// AAML 2026 final project: the NPU entry point of the quantized
// BATCH_MATMUL (the course requires it in this file). The patched
// micro/kernels/batch_matmul.cc calls it with the same arguments as
// BatchMatMul<T, AccumT> above (RHS first) when the NPU plan is on.
//
// Legacy kOpBmm path: every batch runs as one kOpBmm. In the
// reference's terms one batch is
//   out[j][i] = clamp(MBQM(sum_k (lhs[i][k] + filter_offset) *
//                             (rhs[j][k] + input_offset)) + output_offset)
// with j < rhs_cols (the queries: one NPU lane each) and i < lhs_rows (the
// keys of Q.K^T, the V columns of P.V). The CPU writes rhs into F columns
// x_column..x_column+depth-1 (lane j) and lhs into S2 words 0..depth-1 (lane i) with
// STORE_WRITE, runs kOpBmm and reads the int8 results back from F columns
// x_column + OutColumn(depth) with STORE_READ. The NPU never reads DDR here
// (no memory that the CPU writes and the NPU reads on the timed path).
// Shapes the NPU cannot take (more than 125 rows or columns, a depth over
// 512, an upper clamp other than 127) stay on the reference kernel.
//
// Returns false when the NPU timed out; the output is then not valid.
namespace npu_bmm {

// The 4 entries p[0..count-1] (count 1..4; 0 past it) as one STORE_WRITE
// word, byte i = entry i. A whole aligned word is one load.
inline uint32_t PackWord(const int8_t* p, int count) {
  uint32_t word = 0;
  if (count >= 4 && (reinterpret_cast<uintptr_t>(p) & 3) == 0) {
    __builtin_memcpy(&word, __builtin_assume_aligned(p, 4), 4);
    return word;
  }
  for (int i = 0; i < count && i < 4; ++i) {
    word |= static_cast<uint32_t>(static_cast<uint8_t>(p[i])) << (8 * i);
  }
  return word;
}

// Writes `count` (1..4) bytes of one STORE_READ word to out.
inline void UnpackWord(uint32_t word, int count, int8_t* out) {
  if (count >= 4 && (reinterpret_cast<uintptr_t>(out) & 3) == 0) {
    __builtin_memcpy(__builtin_assume_aligned(out, 4), &word, 4);
    return;
  }
  for (int i = 0; i < count && i < 4; ++i) {
    out[i] = static_cast<int8_t>(word >> (8 * i));
  }
}

// The results go right after the input columns, so they never overlap
// them.
inline int OutColumn(int depth) { return (depth + 3) & ~3; }

}  // namespace npu_bmm

// Both attention contractions run on store-resident operands (QK, PV). Enter
// before the reference kernel allocates or fills its transposed RHS.
inline void NpuAttentionBatchMatMul(int node, int32_t multiplier, int shift,
                                    int out_zp, int rhs_zp) {
  const bool score = npu::LayerOffsetOf(node) == npu::kScore;
  const int weight = npu::UniformWeight(node);
  if (weight >= 0) {
    if (score) return;
    npu::SetRegs<kRegLanes>(NPU_LANES, node + 2);
    npu::SetRegs<kRegDst>(NPU_LOC(kStoreF, npu::kAttentionColumn), 0);
    npu::SetRegs<kRegMult>(multiplier, shift);
    npu::SetRegs<kRegOutZp>(out_zp, 0);
    npu::SetRegs<kRegZp2>(rhs_zp, weight);
    npu::Run<kOpContextUniform>();
    return;
  }
  // Model captures label the final softmax/context tensor of each fused op.
  npu::SetRegs<kRegLanes>(NPU_LANES, node + (score ? 4 : 2));
  if (score) {
    npu::SetRegs<kRegSrc>(NPU_LOC(kStoreF, npu::kAttentionColumn),
                            NPU_LOC(kStoreF, npu::kProbabilityColumn));
    npu::SetRegs<kRegParamAddr>(npu::DdrAddress(npu::PlanTable(node)), 0);
    npu::Run<kOpQkSoftmax>();
  } else {
    npu::SetRegs<kRegSrc>(NPU_LOC(kStoreF, npu::kProbabilityColumn),
                            NPU_LOC(kStoreF, npu::kAttentionColumn));
    npu::SetRegs<kRegMult>(multiplier, shift);
    npu::SetRegs<kRegOutZp>(out_zp, 0);
    npu::SetRegs<kRegZp2>(rhs_zp, 0);
    npu::Run<kOpPv>();
  }
}

template <typename T, typename AccumT>
inline bool NpuBatchMatMul(const FullyConnectedParams& params,
                           const RuntimeShape& lhs_shape, const T* lhs_data,
                           const RuntimeShape& rhs_shape, const T* rhs_data,
                           const RuntimeShape& output_shape, T* output_data,
                           int node_index, int x_column = 0) {
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(5, rhs_shape);
  const int lhs_rows = extended_lhs_shape.Dims(3);
  const int rhs_cols = extended_rhs_shape.Dims(4);
  const int accum_depth = extended_lhs_shape.Dims(4);
  const int32_t lhs_zero_point = -params.weights_offset;
  const bool fits =
      sizeof(T) == 1 && lhs_rows >= 1 && lhs_rows <= NPU_LANES &&
      rhs_cols >= 1 && rhs_cols <= NPU_LANES && accum_depth >= 1 &&
      accum_depth <= NPU_WORDS && x_column >= 0 && x_column % 4 == 0 &&
      x_column <= NPU_F_COLUMNS - npu_bmm::OutColumn(accum_depth) - lhs_rows &&
      lhs_zero_point >= -128 &&
      lhs_zero_point <= 127 && params.input_offset >= -32768 &&
      params.input_offset <= 32767 && params.quantized_activation_max == 127;
  if (!fits) {
    BatchMatMul<T, AccumT>(params, lhs_shape, lhs_data, rhs_shape, rhs_data,
                           output_shape, output_data);
    return true;
  }

  const int batch_dim0 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(0), extended_rhs_shape.Dims(0));
  const int batch_dim1 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(1), extended_rhs_shape.Dims(1));
  const int batch_dim2 = batch_matmul::broadcast_dim(
      extended_lhs_shape.Dims(2), extended_rhs_shape.Dims(2));
  const int lhs_ext0 = batch_matmul::extent(extended_lhs_shape, 0);
  const int lhs_ext1 = batch_matmul::extent(extended_lhs_shape, 1);
  const int lhs_ext2 = batch_matmul::extent(extended_lhs_shape, 2);
  const int rhs_ext0 = batch_matmul::extent(extended_rhs_shape, 0);
  const int rhs_ext1 = batch_matmul::extent(extended_rhs_shape, 1);
  const int rhs_ext2 = batch_matmul::extent(extended_rhs_shape, 2);

  // The registers stay the same for every batch.
  const uint32_t out_column =
      static_cast<uint32_t>(x_column + npu_bmm::OutColumn(accum_depth));
  npu::SetRegs<kRegLanes>(static_cast<uint32_t>(rhs_cols),
                          static_cast<uint32_t>(node_index));
  npu::SetRegs<kRegSrc>(NPU_LOC(kStoreF, x_column),
                        NPU_LOC(kStoreF, out_column));
  npu::SetRegs<kRegK>(static_cast<uint32_t>(accum_depth),
                      static_cast<uint32_t>(lhs_rows));
  npu::SetRegs<kRegMult>(static_cast<uint32_t>(params.output_multiplier),
                         static_cast<uint32_t>(params.output_shift));
  npu::SetRegs<kRegOutZp>(static_cast<uint32_t>(params.output_offset),
                          static_cast<uint32_t>(
                              params.quantized_activation_min));
  npu::SetRegs<kRegInOff>(static_cast<uint32_t>(params.input_offset), 0);
  npu::SetRegs<kRegZp2>(static_cast<uint32_t>(lhs_zero_point),
                        NPU_LOC(kStoreS2, 0));

  for (int b0 = 0; b0 < batch_dim0; ++b0) {
    for (int b1 = 0; b1 < batch_dim1; ++b1) {
      for (int b2 = 0; b2 < batch_dim2; ++b2) {
        const int8_t* lhs = reinterpret_cast<const int8_t*>(lhs_data) +
                            b0 * lhs_ext0 + b1 * lhs_ext1 + b2 * lhs_ext2;
        const int8_t* rhs = reinterpret_cast<const int8_t*>(rhs_data) +
                            b0 * rhs_ext0 + b1 * rhs_ext1 + b2 * rhs_ext2;
        int8_t* out = reinterpret_cast<int8_t*>(output_data) +
                      ((b0 * batch_dim1 * batch_dim2) + b1 * batch_dim2 + b2) *
                          lhs_rows * rhs_cols;
        // rhs into F: word by word, all lanes of a word back to back (F is
        // a whole-word store).
        for (int k = 0; k < accum_depth; k += 4) {
          for (int j = 0; j < rhs_cols; ++j) {
            npu::StoreWrite(kStoreF, static_cast<uint32_t>(j),
                            static_cast<uint32_t>(x_column + k),
                            npu_bmm::PackWord(rhs + j * accum_depth + k,
                                              accum_depth - k));
          }
        }
        // lhs into S2, row i in lane i (S2 has a write enable per lane).
        for (int i = 0; i < lhs_rows; ++i) {
          for (int k = 0; k < accum_depth; k += 4) {
            npu::StoreWrite(kStoreS2, static_cast<uint32_t>(i),
                            static_cast<uint32_t>(k),
                            npu_bmm::PackWord(lhs + i * accum_depth + k,
                                              accum_depth - k));
          }
        }
        npu::Run<kOpBmm>();
        if ((npu::Status() & NPU_STATUS_TIMEOUT) != 0) return false;
        // out[j][i] is F column out_column + i of lane j.
        for (int j = 0; j < rhs_cols; ++j) {
          int8_t* out_row = out + j * lhs_rows;
          for (int i = 0; i < lhs_rows; i += 4) {
            npu_bmm::UnpackWord(
                npu::StoreRead(kStoreF, static_cast<uint32_t>(j),
                               out_column + static_cast<uint32_t>(i)),
                lhs_rows - i, out_row + i);
          }
        }
      }
    }
  }
  return true;
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_BATCH_MATMUL_H_
