// Eval schedule of the fingerprinted 358-node BERT graph.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_EVAL_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_EVAL_H_

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/npu_plan.h"

namespace tflite {
namespace npu {
constexpr int kGatherNode = 5;
constexpr int kEmbeddingNorm = 7;
constexpr int kFirstLayer = 17;
constexpr int kLayerNodes = 42;
constexpr int kPooler = 354;
constexpr int kTanh = 355;
constexpr int kClassifier = 356;

enum LayerOffset {
  kKey = 0,
  kQuery = 3,
  kScore = 6,
  kValue = 11,
  kContext = 14,
  kAttentionOut = 17,
  kAttentionNorm = 19,
  kFfnIn = 29,
  kFfnOut = 30,
  kFfnNorm = 32
};

inline int LayerOffsetOf(int node) {
  return (node - kFirstLayer) % kLayerNodes;
}

// Define NPU_M2_0 when building npu_eval.cc for an ENABLE_BMM=1 bitstream.
bool CpuAttention();
TfLiteStatus EvalPlanNode(TfLiteContext* context, TfLiteNode* node,
                          TfLiteRegistration (*reference)());

// Keeps the kernel's Eval; its Prepare runs through PreparePlanNode. The
// resolver installs this for DEQUANTIZE, the graph's last node.
template <TfLiteRegistration (*Kernel)()>
TfLiteRegistration PlanPrepareKernel() {
  TfLiteRegistration registration = Kernel();
  registration.prepare = [](TfLiteContext* context, TfLiteNode* node) {
    return PreparePlanNode(context, node, Kernel().prepare);
  };
  return registration;
}

// Install at kernel registration, so Invoke still calls every real node.
// FC, BMM and DEQUANTIZE have their own Eval entry points.
template <TfLiteRegistration (*Kernel)()>
TfLiteRegistration PlanKernel() {
  TfLiteRegistration registration = PlanPrepareKernel<Kernel>();
  registration.invoke = [](TfLiteContext* context, TfLiteNode* node) {
    return EvalPlanNode(context, node, Kernel);
  };
  return registration;
}
}  // namespace npu
}  // namespace tflite
#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_EVAL_H_
