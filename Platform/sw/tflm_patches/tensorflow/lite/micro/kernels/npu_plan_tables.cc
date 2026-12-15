// Prepare-time parameter blocks (npu_isa.h). All node offsets below describe
// the single fingerprinted BERT graph. No inference data enters the plan.
#include "tensorflow/lite/micro/kernels/npu_plan_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/tanh.h"
#include "tensorflow/lite/kernels/internal/reference/npu/npu_isa.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/npu_plan.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_allocator.h"

namespace tflite {
namespace npu {
namespace {

constexpr int kCodes = 256;
constexpr int kDepth = 512;
constexpr int kLayers = 8;
constexpr int kFirstLayer = 17;
constexpr int kNodesPerLayer = 42;

int Clamp8(int x) { return std::max(-128, std::min(127, x)); }

// Apply the same two single-input stages that WriteAdd serializes.
template <typename Add>
int ApplyAdd(const Add& p, int a, int b, bool subtract = false) {
  const int scale = 1 << p.left_shift;
  const int32_t x = MultiplyByQuantizedMultiplier(
      (a + p.input1_offset) * scale, p.input1_multiplier, p.input1_shift);
  const int32_t y = MultiplyByQuantizedMultiplier(
      (b + p.input2_offset) * scale, p.input2_multiplier, p.input2_shift);
  return Clamp8(MultiplyByQuantizedMultiplier(subtract ? x - y : x + y,
                                              p.output_multiplier,
                                              p.output_shift) +
                p.output_offset);
}

template <typename Add>
void WriteAdd(const Add& p, int32_t* block) {
  const int scale = 1 << p.left_shift;
  for (int i = 0; i < kCodes; ++i) {
    const int code = i - 128;
    block[NPU_ADD_T1 + i] = MultiplyByQuantizedMultiplier(
        (code + p.input1_offset) * scale, p.input1_multiplier, p.input1_shift);
    block[NPU_ADD_T2 + i] = MultiplyByQuantizedMultiplier(
        (code + p.input2_offset) * scale, p.input2_multiplier, p.input2_shift);
  }
  block[NPU_ADD_MULT] = p.output_multiplier;
  block[NPU_ADD_SHIFT] = p.output_shift;
  block[NPU_ADD_ZP] = p.output_offset;
}

int ApplyMul(const OpDataMul& p, int a, int b) {
  return Clamp8(MultiplyByQuantizedMultiplier(
                    (a - p.input1_zero_point) * (b - p.input2_zero_point),
                    p.output_multiplier, p.output_shift) +
                p.output_zero_point);
}

void WriteMul(const OpDataMul& p, int32_t* block) {
  block[NPU_MUL_OFF1] = -p.input1_zero_point;
  block[NPU_MUL_OFF2] = -p.input2_zero_point;
  block[NPU_MUL_MULT] = p.output_multiplier;
  block[NPU_MUL_SHIFT] = p.output_shift;
  block[NPU_MUL_ZP] = p.output_zero_point;
}

struct Quant {
  int zp;
  float scale;
};

class Graph {
 public:
  Graph(const Model& model, const NodeAndRegistration* nodes)
      : model_(model), graph_(*model.subgraphs()->Get(0)), nodes_(nodes) {}

  template <typename T>
  const T& Data(int node) const {
    return *static_cast<const T*>(nodes_[node].node.user_data);
  }

  Quant Input(int node, int port = 0) const {
    return Quantization(nodes_[node].node.inputs->data[port]);
  }
  Quant Output(int node) const {
    return Quantization(nodes_[node].node.outputs->data[0]);
  }
  const int8_t* Constant(int node, int port) const {
    const int tensor = nodes_[node].node.inputs->data[port];
    const int buffer = graph_.tensors()->Get(tensor)->buffer();
    const auto* buf = model_.buffers()->Get(buffer);
    return reinterpret_cast<const int8_t*>(buf->data()->Data());
  }

 private:
  Quant Quantization(int tensor) const {
    const auto* q = graph_.tensors()->Get(tensor)->quantization();
    return {static_cast<int>(q->zero_point()->Get(0)), q->scale()->Get(0)};
  }
  const Model& model_;
  const SubGraph& graph_;
  const NodeAndRegistration* nodes_;
};

// TFLM's reference/reduce.h QuantizedMeanOrSum float tail. Binary search
// keeps board soft-float work proportional to transitions rather than sums.
template <typename Predicate>
int LowerBound(int low, int high, Predicate reached) {
  while (low < high) {
    const int mid = low + (high - low) / 2;
    if (reached(mid)) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return low;
}

void WriteMean(Quant input, Quant output, int32_t* block) {
  const float scale = input.scale / output.scale;
  const float bias = -input.zp * scale;
  auto mean = [&](int sum) {
    const float avg = static_cast<float>(sum) / kDepth;
    return static_cast<int>(TfLiteMax(
        -128.0f,
        TfLiteMin(127.0f, TfLiteRound(avg * scale + bias) + output.zp)));
  };
  const int low = -128 * kDepth;
  const int high = 127 * kDepth;
  const int first = mean(low);
  const int count = mean(high) - first;
  block[NPU_STAIR_LOWEST] = first;
  block[NPU_STAIR_COUNT] = count;
  int32_t* thresholds = block + NPU_STAIR_THRESHOLDS;
  std::fill(thresholds, thresholds + 255, INT32_MAX);
  for (int i = 0; i < count; ++i) {
    thresholds[i] = LowerBound(
        low, high, [&](int sum) { return mean(sum) >= first + i + 1; });
  }
}

// squared_difference.cc keeps its OpData private. Recreate its documented
// int8 scaling with the same TFLM quantizer and float denominator.
void WriteSquaredDifference(const Graph& g, int node, int32_t* block) {
  const Quant a = g.Input(node), b = g.Input(node, 1), out = g.Output(node);
  ArithmeticParams p{};
  p.left_shift = 7;
  p.input1_offset = -a.zp;
  p.input2_offset = -b.zp;
  p.output_offset = out.zp;
  const double twice = 2.0 * std::max(a.scale, b.scale);
  QuantizeMultiplierSmallerThanOneExp(a.scale / twice, &p.input1_multiplier,
                                      &p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(b.scale / twice, &p.input2_multiplier,
                                      &p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp(twice * twice / ((1 << 14) * out.scale),
                                      &p.output_multiplier, &p.output_shift);
  WriteAdd(p, block);
}

// Compose ADD(epsilon) with elementwise.cc's RsqrtEvalQuantized.
bool WriteRsqrt(const Graph& g, int node, int8_t* table) {
  const Quant in = g.Input(node), out = g.Output(node);
  const int epsilon = *g.Constant(node - 1, 1);
  const auto& add = g.Data<OpDataAdd>(node - 1);
  int32_t mult;
  int shift;
  QuantizeMultiplier(1.0 / (std::sqrt(in.scale) * out.scale), &mult, &shift);
  for (int i = 0; i < kCodes; ++i) {
    const int x = ApplyAdd(add, i - 128, epsilon) - in.zp;
    if (x < 0) return false;
    table[i] = 127;
    if (x == 0) continue;
    int32_t inv_mult;
    int inv_shift;
    GetInvSqrtQuantizedMultiplierExp(x, kReverseShift, &inv_mult, &inv_shift);
    const int32_t inv =
        MultiplyByQuantizedMultiplier(int32_t{1}, inv_mult, inv_shift + 20);
    table[i] =
        Clamp8(MultiplyByQuantizedMultiplier(inv, mult, shift - 20) + out.zp);
  }
  return true;
}

bool WriteLayerNorm(const Graph& g, int n, int32_t* block) {
  WriteMean(g.Input(n), g.Output(n), block + NPU_LN_MEAN);
  WriteSquaredDifference(g, n + 1, block + NPU_LN_SQDIFF);
  WriteMean(g.Input(n + 2), g.Output(n + 2), block + NPU_LN_VARIANCE);
  if (!WriteRsqrt(g, n + 4, reinterpret_cast<int8_t*>(block + NPU_LN_RSQRT))) {
    return false;
  }
  WriteMul(g.Data<OpDataMul>(n + 5), block + NPU_LN_GAIN);
  WriteMul(g.Data<OpDataMul>(n + 6), block + NPU_LN_SCALED_X);
  WriteMul(g.Data<OpDataMul>(n + 7), block + NPU_LN_SCALED_M);
  WriteAdd(g.Data<OpDataSub>(n + 8), block + NPU_LN_SHIFT);
  WriteAdd(g.Data<OpDataAdd>(n + 9), block + NPU_LN_OUT);
  memcpy(block + NPU_LN_GAMMA, g.Constant(n + 5, 1), kDepth);
  memcpy(block + NPU_LN_BETA, g.Constant(n + 8, 0), kDepth);
  return true;
}

void WriteSoftmaxWeights(const SoftmaxParams& p, int32_t* weights) {
  int8_t input[NPU_LANES], output[NPU_LANES];
  std::fill(input, input + NPU_LANES, -5);
  const int32_t dims[] = {1, NPU_LANES};
  const RuntimeShape shape(2, dims);
  for (int count = 1; count <= NPU_LANES; ++count) {
    input[count - 1] = 3;
    reference_ops::Softmax(p, shape, input, shape, output);
    weights[count] = output[0] + 128;
  }
}

bool WriteQk(const Graph& g, int n, int32_t* block, const int32_t* first_qk) {
  const Quant q = g.Input(n), k = g.Input(n, 1), out = g.Output(n);
  block[NPU_QK_ZQ] = q.zp;
  block[NPU_QK_ZK] = k.zp;
  int32_t mult;
  int shift;
  QuantizeMultiplier((q.scale * k.scale) / static_cast<double>(out.scale),
                     &mult, &shift);
  const auto& mul = g.Data<OpDataMul>(n + 1);
  const auto& mask = g.Data<OpDataAdd>(n + 2);
  const auto& add = g.Data<OpDataAdd>(n + 3);
  const int factor = *g.Constant(n + 1, 1);
  const int zero = *g.Constant(n + 3, 1);
  int previous = -128;
  int levels = 0;
  for (int code = -128; code <= 127; ++code) {
    const int level =
        ApplyAdd(add, ApplyAdd(mask, ApplyMul(mul, code, factor), 127), zero);
    if (code > -128 && level != previous) {
      if (level < previous || levels == 3) return false;
      block[NPU_QK_THRESHOLDS + levels++] =
          LowerBound(-(1 << 25), 1 << 25, [&](int32_t acc) {
            return MultiplyByQuantizedMultiplier(acc, mult, shift) + out.zp >=
                   code;
          });
    }
    previous = level;
  }
  block[NPU_QK_LEVELS] = levels;
  const auto& softmax = g.Data<SoftmaxParams>(n + 4);
  if (softmax.diff_min != 0) return false;
  // diff_min == 0 admits only the maxima. Every admitted exp sees 0, so
  // all eight nodes use the same weight for each multiplicity.
  if (!first_qk) {
    WriteSoftmaxWeights(softmax, block + NPU_QK_WEIGHT);
  } else {
    memcpy(block + NPU_QK_WEIGHT, first_qk + NPU_QK_WEIGHT,
           (NPU_LANES + 1) * sizeof(*block));
  }
  return true;
}

void WriteTanh(Quant in, int8_t* table) {
  int shift;
  const double fraction =
      std::frexp(static_cast<double>(in.scale) * (1 << 27), &shift);
  const int32_t mult =
      static_cast<int32_t>(TfLiteRound(fraction * (1ll << 31)));
  const int radius = CalculateInputRadius(4, shift, 31);
  int8_t codes[kCodes];
  for (int i = 0; i < kCodes; ++i) codes[i] = i - 128;
  const int32_t dims[] = {kCodes};
  const RuntimeShape shape(1, dims);
  reference_integer_ops::Tanh(in.zp, radius, mult, shift, shape, codes, shape,
                              table);
}

}  // namespace

bool BuildPlanTables(const Model& model, const NodeAndRegistration* nodes,
                     const int32_t** tables) {
  const Graph g(model, nodes);
  const auto& sub = g.Data<OpDataSub>(3);
  const auto& mul = g.Data<OpDataMul>(4);
  for (int x = -128; x <= 127; ++x) {
    const int diff = ApplyAdd(sub, *g.Constant(3, 0), x, true);
    if (ApplyMul(mul, diff, *g.Constant(4, 1)) != 127) return false;
  }
  auto allocate = [&](int node, int words) {
    int32_t* block = PlanAllocWords(words);
    tables[node] = block;
    return block;
  };
  auto add = [&](int node) {
    int32_t* block = allocate(node, NPU_ADD_WORDS);
    if (!block) return false;
    WriteAdd(g.Data<OpDataAdd>(node), block);
    return true;
  };
  auto norm = [&](int node) {
    int32_t* block = allocate(node, NPU_LN_WORDS);
    return block && WriteLayerNorm(g, node, block);
  };
  if (!add(6) || !norm(7)) return false;
  for (int layer = 0; layer < kLayers; ++layer) {
    const int base = kFirstLayer + layer * kNodesPerLayer;
    if (!add(base + 18) || !add(base + 31) || !norm(base + 19) ||
        !norm(base + 32))
      return false;
    const int score = base + 6;
    int32_t* block = allocate(score, NPU_QK_WORDS);
    const int32_t* first = layer ? tables[kFirstLayer + 6] : nullptr;
    if (!block || !WriteQk(g, score, block, first)) {
      return false;
    }
  }
  int32_t* tanh = allocate(355, NPU_MAP_WORDS);
  if (!tanh) return false;
  WriteTanh(g.Input(355), reinterpret_cast<int8_t*>(tanh));
  return true;
}
}  // namespace npu
}  // namespace tflite
