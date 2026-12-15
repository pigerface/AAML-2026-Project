// Build-time controls for the four BERT schedule optimizations. Each is
// exact for every input; define NPU_DISABLE_* to build the slower schedule.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_SWITCHES_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_SWITCHES_H_

namespace tflite {
namespace npu {
#ifdef NPU_DISABLE_SKIP_DEAD_ATTENTION
constexpr bool kSkipDeadAttention = false;
#else
constexpr bool kSkipDeadAttention = true;
#endif
#ifdef NPU_DISABLE_LAST_LAYER_CLS_ONLY
constexpr bool kLastLayerClsOnly = false;
#else
constexpr bool kLastLayerClsOnly = true;
#endif
// The FFN output FC reads only the weight beats whose input columns are not
// all zero point. Off: the dense FFN (folded bias, every beat).
#ifdef NPU_DISABLE_SPARSE_FFN_OUT
constexpr bool kSparseFfnOut = false;
#else
constexpr bool kSparseFfnOut = true;
#endif
// Prepare renumbers the FFN neurons of each encoder layer so that neurons
// that are often zero together share a weight beat, which the sparse FFN
// output FC then skips. Off: the model's own neuron order.
#ifdef NPU_DISABLE_FFN_ORDER
constexpr bool kFfnOrder = false;
#else
constexpr bool kFfnOrder = true;
#endif
}  // namespace npu
}  // namespace tflite
#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_SWITCHES_H_
