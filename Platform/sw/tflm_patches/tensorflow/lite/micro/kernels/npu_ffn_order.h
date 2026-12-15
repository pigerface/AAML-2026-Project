// Neuron order of the encoder FFNs and the reordered weight copies that the
// NPU reads in place of the model's FFN weights.
//
// An encoder layer's FFN is FC(512 -> 2048) with a fused RELU, followed
// directly by FC(2048 -> 512). Renumbering its 2048 neurons by a
// permutation `order` (new neuron i is model neuron order[i]) gives the same
// outputs for every input when the first FC's weight rows and bias entries
// and the second FC's weight columns move together: each term
// w_out[r][n] * relu(w_in[n] . x + b_in[n]) keeps its own factors, the sum
// over n is exact integer addition in any order (Prepare proves that every
// partial sum fits the NPU's accumulator), and both FCs requantize with one
// scale per tensor. The second FC's bias and its sum of weights
// per row do not change. Only the sparse FFN output FC notices: when
// neurons that are often zero together share a beat of 4 input columns, it
// skips more beats.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_FFN_ORDER_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_FFN_ORDER_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/reference/npu/npu_isa.h"

namespace tflite {
namespace npu {

constexpr int kFfnLayers = 8;
constexpr int kFfnNeurons = 2048;
constexpr int kFfnWidth = NPU_HIDDEN;

// kFfnNeuronOrder[layer][i]: the model neuron that becomes neuron i.
extern const uint16_t kFfnNeuronOrder[kFfnLayers][kFfnNeurons];

// One layer's reordered FFN, written by Prepare. Each member starts on a
// 4 KB boundary, so no weight row crosses a 4 KB page.
struct FfnCopy {
  int8_t in_weights[kFfnNeurons * kFfnWidth];   // [neuron][512]
  int32_t in_bias[kFfnNeurons];                 // [neuron]
  int8_t out_weights[kFfnWidth * kFfnNeurons];  // [512][neuron]
};

// The zero-initialized static storage of all layers' copies (.bss: cleared
// at boot, not part of the uploaded image).
const FfnCopy* FfnCopies();

// True when every row of kFfnNeuronOrder is a permutation of 0..2047.
bool FfnOrderIsPermutation();

// For the FFN input or output FC `node` of an encoder layer: writes its
// weights (and the input FC's bias, when it has one) in the neuron order
// `order` into the layer's FfnCopy and points *weights (and *bias) at the
// copy. Returns false, and changes nothing, when the shape is not the FFN's.
bool ReorderFfnFc(int node, const uint16_t* order, int32_t rows, int32_t k,
                  const int8_t** weights, const int32_t** bias);

}  // namespace npu
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_FFN_ORDER_H_
