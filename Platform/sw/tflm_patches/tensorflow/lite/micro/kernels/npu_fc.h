// Per-node FC parameters and folded DDR biases built during Prepare.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_FC_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_FC_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"

namespace tflite {
namespace npu {

// The NPU form of one FULLY_CONNECTED node, filled in by NpuFcPrepare.
struct NpuFcPlan {
  bool on_npu;           // False: the node stays on the reference kernel.
  int32_t tokens;        // B: rows of the input, one lane each.
  int32_t k;             // Input length (F columns 0..k-1).
  int32_t rows;          // R: outputs per token.
  uint32_t weight_addr;  // DDR address of the int8 weights [rows][k].
  uint32_t bias_addr;    // DDR address of the folded int32 bias'[rows].
  // For kFcLiveSumW: the raw int32 bias (in the model, or a zero
  // block for an FC without bias) and the input offset (-input zero point).
  uint32_t raw_bias_addr;
  int32_t in_off;
  int32_t multiplier;
  int32_t shift;
  int32_t out_zp;
  int32_t act_min;
};

// Fills *plan for the int8 FULLY_CONNECTED graph node `node` whose
// OpDataFullyConnected `data` is already computed. Called only for the
// owning graph. When FfnNeuronOrder(node) gives an order, the plan uses the
// reordered copy of the weights (and of the FFN input FC's bias). Sets
// plan->on_npu when the node fits the NPU: 1..125 tokens, int8 input /
// filter / output, an int32 bias or none, filter zero point 0, k a multiple
// of 4, upper clamp 127, weights and bias 4-byte aligned, outputs fitting
// the stores, the folded bias within int32, 128 * max_r sum_j |w[r][j]|
// < 2^25 (the 26-bit accumulator, for every beat or any subset of them)
// and space in the plan's DDR area.
void NpuFcPrepare(int node, const OpDataFullyConnected& data,
                  const TfLiteTensor* input, const TfLiteTensor* filter,
                  const TfLiteTensor* bias, const TfLiteTensor* output,
                  NpuFcPlan* plan);

}  // namespace npu
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_FC_H_
