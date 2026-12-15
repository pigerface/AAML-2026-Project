// Reordered FFN weight copies. See npu_ffn_order.h.
#include "tensorflow/lite/micro/kernels/npu_ffn_order.h"

#include <string.h>

#include "tensorflow/lite/micro/kernels/npu_eval.h"

namespace tflite {
namespace npu {
namespace {

// 8 x 2,105,344 bytes. Prepare rewrites it on every pass and publishes it
// with the plan's cache fence.
alignas(4096) FfnCopy g_ffn_copies[kFfnLayers];

}  // namespace

const FfnCopy* FfnCopies() { return g_ffn_copies; }

bool FfnOrderIsPermutation() {
  for (int layer = 0; layer < kFfnLayers; ++layer) {
    uint8_t seen[kFfnNeurons / 8];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < kFfnNeurons; ++i) {
      const int n = kFfnNeuronOrder[layer][i];
      if (n >= kFfnNeurons || (seen[n / 8] & (1 << (n % 8)))) return false;
      seen[n / 8] |= 1 << (n % 8);
    }
  }
  return true;
}

bool ReorderFfnFc(int node, const uint16_t* order, int32_t rows, int32_t k,
                  const int8_t** weights, const int32_t** bias) {
  FfnCopy& copy = g_ffn_copies[(node - kFirstLayer) / kLayerNodes];
  const int8_t* source = *weights;
  if (LayerOffsetOf(node) == kFfnIn) {
    // Row i of the copy is the model's row order[i].
    if (rows != kFfnNeurons || k != kFfnWidth) return false;
    for (int i = 0; i < kFfnNeurons; ++i) {
      memcpy(copy.in_weights + i * kFfnWidth, source + order[i] * kFfnWidth,
             kFfnWidth);
    }
    *weights = copy.in_weights;
    if (*bias != nullptr) {
      for (int i = 0; i < kFfnNeurons; ++i) copy.in_bias[i] = (*bias)[order[i]];
      *bias = copy.in_bias;
    }
    return true;
  }
  // Column i of the copy is the model's column order[i], in every row.
  if (rows != kFfnWidth || k != kFfnNeurons) return false;
  for (int r = 0; r < kFfnWidth; ++r) {
    const int8_t* row = source + r * kFfnNeurons;
    int8_t* out = copy.out_weights + r * kFfnNeurons;
    for (int i = 0; i < kFfnNeurons; ++i) out[i] = row[order[i]];
  }
  *weights = copy.out_weights;
  return true;
}

}  // namespace npu
}  // namespace tflite
