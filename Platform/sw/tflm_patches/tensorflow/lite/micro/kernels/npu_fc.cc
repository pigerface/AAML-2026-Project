// FULLY_CONNECTED on the NPU. See npu_fc.h.
#include "tensorflow/lite/micro/kernels/npu_fc.h"

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/reference/npu/npu_cmd.h"
#include "tensorflow/lite/micro/kernels/npu_ffn_order.h"
#include "tensorflow/lite/micro/kernels/npu_plan.h"

namespace tflite {
namespace npu {
namespace {

// Number of elements of a tensor.
int32_t FlatSize(const TfLiteTensor* tensor) {
  int32_t size = 1;
  for (int d = 0; d < tensor->dims->size; ++d) size *= tensor->dims->data[d];
  return size;
}

// Builds bias'[r] = bias[r] + input_offset * sum_j w[r][j] into a block of
// the plan's DDR area; bias may be null (no bias tensor, as in the
// classifier), which TFLM treats as 0. Returns null when a value leaves
// int32 (the NPU adds bias' to a 26-bit accumulator and requantizes 32
// bits, like TFLM) or the area is full. *max_abs_sum is the largest
// sum_j |w[r][j]| of a row.
const int32_t* FoldBias(const int8_t* weights, const int32_t* bias,
                        int32_t rows, int32_t k, int32_t input_offset,
                        int32_t* max_abs_sum) {
  int32_t* folded = PlanAllocWords(rows);
  if (folded == nullptr) return nullptr;
  *max_abs_sum = 0;
  for (int32_t r = 0; r < rows; ++r) {
    int32_t weight_sum = 0;
    int32_t abs_sum = 0;
    for (int32_t j = 0; j < k; ++j) {
      const int32_t w = weights[r * k + j];
      weight_sum += w;
      abs_sum += w < 0 ? -w : w;
    }
    if (abs_sum > *max_abs_sum) *max_abs_sum = abs_sum;
    const int64_t value = static_cast<int64_t>(bias ? bias[r] : 0) +
                          static_cast<int64_t>(input_offset) * weight_sum;
    if (value < INT32_MIN || value > INT32_MAX) return nullptr;
    folded[r] = static_cast<int32_t>(value);
  }
  return folded;
}

}  // namespace

void NpuFcPrepare(int node, const OpDataFullyConnected& data,
                  const TfLiteTensor* input, const TfLiteTensor* filter,
                  const TfLiteTensor* bias, const TfLiteTensor* output,
                  NpuFcPlan* plan) {
  plan->on_npu = false;
  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8 ||
      (bias != nullptr && bias->type != kTfLiteInt32) ||
      filter->dims->size != 2) {
    return;
  }
  const int32_t rows = filter->dims->data[0];
  const int32_t k = filter->dims->data[1];
  if (rows < 1 || k < 1 || k % 4 != 0 || k > NPU_F_COLUMNS) return;
  // B tokens, one lane each: the output is B rows of `rows` values.
  const int32_t tokens = FlatSize(output) / rows;
  if (tokens < 1 || tokens > NPU_LANES || FlatSize(output) != tokens * rows ||
      FlatSize(input) != tokens * k) {
    return;
  }
  if (rows <= 0 || rows > NPU_F_COLUMNS) return;
  if (k > NPU_WORDS && rows > NPU_WORDS && rows > NPU_F_COLUMNS - k) return;
  if (data.filter_zero_point != 0 || data.output_activation_max != 127 ||
      data.output_multiplier <= 0 || data.output_shift > 31 ||
      data.output_shift < -31) {
    return;
  }
  const int8_t* weights = filter->data.int8;
  const int32_t* bias_data = bias ? bias->data.i32 : nullptr;
  if (const uint16_t* order = FfnNeuronOrder(node)) {
    if (!ReorderFfnFc(node, order, rows, k, &weights, &bias_data)) return;
  }
  const uint32_t weight_addr = DdrAddress(weights);
  if (weight_addr % 4 != 0) return;
  // kFcLiveSumW reads the raw bias in place.
  if (bias_data != nullptr && DdrAddress(bias_data) % 4 != 0) return;
  int32_t max_abs_sum;
  const int32_t* folded = FoldBias(weights, bias_data, rows, k,
                                   -data.input_zero_point, &max_abs_sum);
  if (folded == nullptr) return;
  // The 26-bit accumulator holds sum_j x[j] * w[r][j] exactly for any int8
  // x (|x| <= 128), over every beat (dense) or any subset of them
  // (kFcSparse): 128 * max_r sum_j |w[r][j]| < 2^25.
  if (max_abs_sum >= (1 << 25) / 128) return;
  // A biasless FC reads a zero raw-bias block from the plan arena.
  const int32_t* raw_bias = bias_data ? bias_data : PlanAllocWords(rows);
  if (raw_bias == nullptr) return;

  plan->on_npu = true;
  plan->tokens = tokens;
  plan->k = k;
  plan->rows = rows;
  plan->weight_addr = weight_addr;
  plan->bias_addr = DdrAddress(folded);
  plan->raw_bias_addr = DdrAddress(raw_bias);
  plan->in_off = -data.input_zero_point;
  plan->multiplier = data.output_multiplier;
  plan->shift = data.output_shift;
  plan->out_zp = data.output_zero_point;
  plan->act_min = data.output_activation_min;
}

}  // namespace npu
}  // namespace tflite
