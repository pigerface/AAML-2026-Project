// Non-matmul kernel dispatch for the two dense, store-resident schedules.
#include "tensorflow/lite/micro/kernels/npu_eval.h"

#include "tensorflow/lite/kernels/internal/reference/npu/npu_cmd.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/npu_plan.h"

namespace tflite {
namespace npu {

bool CpuAttention() {
#ifdef NPU_M2_0
  return true;
#else
  return false;
#endif
}

namespace {
TfLiteStatus BeginInference(const int32_t* ids) {
  Reset();
  for (int lane = 0; lane < NPU_LANES; lane += 2) {
    const uint32_t low = ids[lane];
    const uint32_t high = lane + 1 < NPU_LANES ? ids[lane + 1] : 0;
    if (low >= 30522 || high >= 30522) return kTfLiteError;
    NpuInsn<kNpuIds, 0>(low | (high << 16), lane / 2);
  }
  return kTfLiteOk;
}

void Gather(TfLiteContext* context, TfLiteNode* node) {
  const auto* embedding = micro::GetEvalInput(context, node, 0);
  const auto* position =
      micro::GetEvalInput(context, &PlanNode(kGatherNode + 1), 1);
  SetRegs<kRegLanes>(NPU_LANES, kGatherNode);
  SetRegs<kRegDst>(NPU_LOC(kStoreS2, 0), NPU_HIDDEN);
  SetRegs<kRegWeightAddr>(DdrAddress(embedding->data.int8), 0);
  SetRegs<kRegParamAddr>(DdrAddress(PlanTable(kGatherNode + 1)), 0);
  SetRegs<kRegAux>(DdrAddress(position->data.int8), 0);
  Run<kOpGather>();
}

void LayerNorm(int index) {
  SetRegs<kRegLanes>(PlanLanes(index, NPU_LANES), index);
  SetRegs<kRegSrc>(NPU_LOC(kStoreS2, 0), NPU_LOC(kStoreF, 0));
  SetRegs<kRegParamAddr>(DdrAddress(PlanTable(index)), 0);
  Run<kOpLayerNorm>();
}
}  // namespace

TfLiteStatus EvalPlanNode(TfLiteContext* context, TfLiteNode* node,
                          TfLiteRegistration (*reference)()) {
  const int index = PlanNodeIndex(context, node);
  if (index < 0) return reference().invoke(context, node);
  const int offset = LayerOffsetOf(index);
  if (index == 0) {
    const auto* ids = micro::GetEvalInput(context, &PlanNode(kGatherNode), 1);
    TF_LITE_ENSURE_OK(context, BeginInference(ids->data.i32));
  }
  const bool in_layer =
      index >= kFirstLayer && index < kFirstLayer + 8 * kLayerNodes;
  const bool attention = in_layer && offset > kKey && offset < kAttentionOut;
  if (CpuAttention() && (index < kGatherNode || attention)) {
    return reference().invoke(context, node);
  }
  if (index == kGatherNode) {
    Gather(context, node);
  } else if (index == kEmbeddingNorm ||
             (in_layer && (offset == kAttentionNorm || offset == kFfnNorm))) {
    LayerNorm(index);
  } else if (index == kTanh) {
    SetRegs<kRegLanes>(1, index);
    SetRegs<kRegSrc>(NPU_LOC(kStoreS2, 0), NPU_LOC(kStoreF, NPU_HIDDEN));
    SetRegs<kRegK>(NPU_HIDDEN, 0);
    SetRegs<kRegParamAddr>(DdrAddress(PlanTable(index)), 0);
    Run<kOpMap>();
  }
  return kTfLiteOk;
}
}  // namespace npu
}  // namespace tflite
