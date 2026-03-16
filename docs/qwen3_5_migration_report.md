# Qwen3.5 模型从 vLLM 到 xLLM 迁移报告

> 生成日期: 2026-03-17
> 源项目: vLLM (f:\code\vllm)
> 目标项目: xLLM (f:\code\xllm)

---

## 目录

1. [迁移概述](#1-迁移概述)
2. [模型架构分析](#2-模型架构分析)
3. [迁移实现详情](#3-迁移实现详情)
4. [文件对比分析](#4-文件对比分析)
5. [发现的问题](#5-发现的问题)
6. [修复建议](#6-修复建议)
7. [测试验证清单](#7-测试验证清单)

---

## 1. 迁移概述

### 1.1 迁移目标

将 vLLM 项目中的 Qwen3.5 模型实现迁移到 xLLM 项目，支持以下特性：
- 混合注意力机制 (Hybrid Attention: Linear Attention + Full Attention)
- 多模态输入 (图像和视频)
- DeepStack 视觉特征融合

### 1.2 迁移范围

| 组件 | vLLM 源文件 | xLLM 目标文件 | 状态 |
|------|------------|--------------|------|
| GatedDeltaNet | qwen3_next.py | qwen3_5_gated_delta_net.h/cpp | ✅ 已完成 |
| DecoderLayer | qwen3_5.py | qwen3_5_decoder_layer.h/cpp | ✅ 已完成 |
| Language Model | qwen3_5.py | qwen3_5.h (Qwen3_5Model) | ✅ 已完成 |
| CausalLM | qwen3_5.py | qwen3_5.h (Qwen3_5ForCausalLM) | ✅ 已完成 |
| VLM Model | qwen3_5.py | qwen3_5.h (Qwen3_5ForConditionalGeneration) | ⚠️ 需修复 |
| VLM Base | - | vlm_model_base.h | ✅ 已创建 |
| Model Args | - | model_args.h | ✅ 已更新 |

---

## 2. 模型架构分析

### 2.1 Qwen3.5 核心特性

#### 2.1.1 混合注意力机制

Qwen3.5 采用混合注意力架构，交替使用两种注意力类型：

```
Layer 0:  linear_attention (GatedDeltaNet)
Layer 1:  linear_attention (GatedDeltaNet)
Layer 2:  linear_attention (GatedDeltaNet)
Layer 3:  full_attention
Layer 4:  linear_attention (GatedDeltaNet)
...
```

- **Linear Attention (GatedDeltaNet)**: 使用门控增量规则，支持长序列高效推理
- **Full Attention**: 标准自注意力机制，用于捕获全局依赖

#### 2.1.2 GatedDeltaNet 结构

```
Input Projection:
  - in_proj_qkvz: [hidden_size] -> [key_dim * 2 + value_dim * 2]
  - in_proj_ba: [hidden_size] -> [num_v_heads * 2]

Core Attention:
  - Query, Key, Value 投影
  - Gating 机制 (g, beta)
  - Chunk/Recurrent 模式

Output Projection:
  - RMSNorm + z-gating
  - out_proj: [value_dim] -> [hidden_size]
```

#### 2.1.3 多模态架构

```
┌─────────────────────────────────────────────────────────┐
│                    Qwen3.5 VLM                          │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────────┐    ┌─────────────────────────────┐ │
│  │ Vision Encoder  │    │     Language Model          │ │
│  │ (Qwen3_Vision)  │───▶│  (Qwen3_5ForCausalLM)       │ │
│  │                 │    │                             │ │
│  │ - PatchEmbed    │    │  - Hybrid Attention Layers  │ │
│  │ - VisionLayers  │    │  - RMSNorm                  │ │
│  │ - PatchMerger   │    │  - LM Head                  │ │
│  │ - DeepStack     │    │                             │ │
│  └─────────────────┘    └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### 2.2 关键参数

#### 2.2.1 文本模型参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| hidden_size | 5120 | 隐藏层维度 |
| intermediate_size | 17408 | FFN 中间层维度 |
| num_hidden_layers | 64 | 层数 |
| num_attention_heads | 24 | 注意力头数 |
| num_key_value_heads | - | KV 头数 (GQA) |
| head_dim | 256 | 每个头的维度 |
| rms_norm_eps | 1e-6 | RMSNorm epsilon |
| rope_theta | 10000000.0 | RoPE theta |

#### 2.2.2 混合注意力参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| layer_types | [] | 每层的注意力类型 |
| linear_conv_kernel_dim | 4 | 线性卷积核维度 |
| linear_key_head_dim | 128 | 线性注意力 key 头维度 |
| linear_value_head_dim | 128 | 线性注意力 value 头维度 |
| linear_num_key_heads | 16 | 线性注意力 key 头数 |
| linear_num_value_heads | 48 | 线性注意力 value 头数 |
| full_attention_interval | 4 | 全注意力间隔 |

#### 2.2.3 视觉模型参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| mm_hidden_size | 1152 | 视觉隐藏层维度 |
| mm_num_attention_heads | 16 | 视觉注意力头数 |
| mm_num_hidden_layers | 27 | 视觉层数 |
| mm_patch_size | 16 | Patch 大小 |
| mm_spatial_merge_size | 2 | 空间合并大小 |
| mm_projection_dim | 5120 | 视觉投影维度 |

---

## 3. 迁移实现详情

### 3.1 新增文件

#### 3.1.1 GatedDeltaNet 实现

**文件**: `xllm/core/layers/common/qwen3_5_gated_delta_net.h`

```cpp
class Qwen3_5GatedDeltaNetImpl : public torch::nn::Module {
 public:
  Qwen3_5GatedDeltaNetImpl(const ModelContext& context, int32_t layer_idx);

  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params);

 private:
  // 投影层
  ColumnParallelLinear in_proj_qkvz_{nullptr};  // Q, K, V, Z 投影
  ColumnParallelLinear in_proj_ba_{nullptr};    // B, A 投影 (gating)
  ColumnParallelLinear conv1d_{nullptr};        // 1D 卷积
  RowParallelLinear out_proj_{nullptr};         // 输出投影

  // 可学习参数
  torch::nn::Parameter A_log_{nullptr};   // A 对数参数
  torch::nn::Parameter dt_bias_{nullptr}; // dt 偏置

  RMSNorm norm_{nullptr};  // 归一化层
};
```

**关键实现点**:
- 支持 Prefill (chunk 模式) 和 Decode (recurrent 模式)
- 正确处理 Tensor Parallel
- 实现了 `fix_query_key_value_ordering` 方法

#### 3.1.2 DecoderLayer 实现

**文件**: `xllm/core/layers/qwen3_5_decoder_layer.h`

```cpp
class Qwen3_5DecoderLayerImpl : public torch::nn::Module {
 public:
  explicit Qwen3_5DecoderLayerImpl(const ModelContext& context, int32_t layer_idx);

  torch::Tensor forward(torch::Tensor& x,
                        std::optional<torch::Tensor>& residual,
                        torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params);

 private:
  std::string layer_type_;  // "linear_attention" 或 "full_attention"
  std::variant<Qwen2Attention, Qwen3_5GatedDeltaNet> attention_;
  DenseMLP mlp_{nullptr};
  RMSNorm input_norm_{nullptr};
  RMSNorm post_norm_{nullptr};
};
```

**关键实现点**:
- 使用 `std::variant` 支持两种注意力类型
- 根据 `layer_types` 配置动态选择注意力实现

#### 3.1.3 VLM 基类

**文件**: `xllm/models/vlm/vlm_model_base.h`

```cpp
template <typename VisionEncoderType, typename LanguageModelType>
class VlmForConditionalGenerationBase : public torch::nn::Module {
 public:
  VlmForConditionalGenerationBase(const ModelContext& context);

  // 多模态嵌入获取
  virtual MMDict get_multimodal_embeddings(const ModelInputParams& input_params);

  // 图像和视频处理
  std::pair<torch::Tensor, std::vector<torch::Tensor>> process_image_input(...);
  std::pair<torch::Tensor, std::vector<torch::Tensor>> process_video_input(...);

 protected:
  VisionEncoderType visual_{nullptr};
  LanguageModelType language_model_{nullptr};
};
```

**关键实现点**:
- 提供通用的 VLM 模型基类
- 支持图像和视频输入处理
- 支持 DeepStack 特征融合

### 3.2 修改文件

#### 3.2.1 ModelArgs 更新

**文件**: `xllm/core/framework/model/model_args.h`

新增属性:
```cpp
// Qwen3.5 混合注意力参数
PROPERTY(std::vector<std::string>, layer_types) = {};
PROPERTY(int32_t, linear_conv_kernel_dim) = 4;
PROPERTY(int32_t, linear_key_head_dim) = 128;
PROPERTY(int32_t, linear_value_head_dim) = 128;
PROPERTY(int32_t, linear_num_key_heads) = 16;
PROPERTY(int32_t, linear_num_value_heads) = 32;
PROPERTY(int32_t, full_attention_interval) = 4;
PROPERTY(bool, attn_output_gate) = false;
PROPERTY(std::string, mamba_ssm_dtype) = "float32";

// MTP (Multi-Token Prediction)
PROPERTY(int32_t, mtp_num_hidden_layers) = 0;
PROPERTY(bool, mtp_use_dedicated_embeddings) = false;
```

#### 3.2.2 CMakeLists.txt 更新

新增编译源文件:
```cmake
# layers
core/layers/common/qwen3_5_gated_delta_net.cpp
core/layers/qwen3_5_decoder_layer.cpp
```

---

## 4. 文件对比分析

### 4.1 Qwen3_5GatedDeltaNet 对比

| 功能 | vLLM (Qwen3_5GatedDeltaNet) | xLLM (Qwen3_5GatedDeltaNet) | 状态 |
|------|----------------------------|----------------------------|------|
| 输入投影 | in_proj_qkvz, in_proj_ba | in_proj_qkvz, in_proj_ba | ✅ |
| 核心注意力 | torch.ops.vllm.gdn_attention_core | chunk_gated_delta_rule / recurrent_decode | ✅ |
| 输出投影 | out_proj + norm | out_proj + norm | ✅ |
| 权重加载 | stacked_params_mapping | load_state_dict | ✅ |
| TP 支持 | ✅ | ✅ | ✅ |

### 4.2 Qwen3_5DecoderLayer 对比

| 功能 | vLLM | xLLM | 状态 |
|------|------|------|------|
| 注意力类型选择 | layer_type 参数 | layer_type_ 成员 | ✅ |
| Linear Attention | Qwen3_5GatedDeltaNet | Qwen3_5GatedDeltaNet | ✅ |
| Full Attention | Qwen3NextAttention | Qwen2Attention | ✅ |
| MLP | Qwen3NextMLP / SparseMoE | DenseMLP | ⚠️ 无 MoE |
| Layer Scale | ✅ 支持 | ❌ 未实现 | ⚠️ |

### 4.3 Qwen3_5ForConditionalGeneration 对比

| 功能 | vLLM | xLLM | 状态 |
|------|------|------|------|
| 继承关系 | Qwen3VLForConditionalGeneration | VlmForConditionalGenerationBase | ✅ |
| 图像处理 | ✅ | ✅ | ✅ |
| 视频处理 | ✅ | ❌ 缺失 | ❌ |
| DeepStack | ✅ | ✅ | ✅ |
| MoE 变体 | Qwen3_5MoeForConditionalGeneration | 无 | ⚠️ |

---

## 5. 发现的问题

### 5.1 严重问题

#### 问题 1: 视频处理缺失 ❌

**位置**: `xllm/models/vlm/qwen3_5.h` 第 253-283 行

**描述**: `Qwen3_5ForConditionalGenerationImpl::get_multimodal_embeddings` 方法只处理了图像输入，缺少视频输入的处理逻辑。

**当前代码**:
```cpp
MMDict get_multimodal_embeddings(const ModelInputParams& input_params) override {
  std::optional<VLImageInputs> image_input;
  std::optional<VLVideoInputs> video_input;
  prepare_encoder_input(input_params, image_input, video_input);

  MMDict multimodal_embeds;
  auto merge_size = model_args_.mm_image_merge_size();

  if (image_input) {
    // 处理图像...
  }
  // ❌ 缺少 video_input 处理

  return multimodal_embeds;
}
```

**影响**: 无法处理视频输入，视频多模态功能不可用。

### 5.2 中等问题

#### 问题 2: MoE 模型变体未实现 ⚠️

**描述**: vLLM 中有 `Qwen3_5MoeForConditionalGeneration` 类，xLLM 中没有对应实现。

**影响**: 无法加载和推理 Qwen3.5-MoE 模型。

#### 问题 3: layer_scale 参数未处理 ⚠️

**位置**: `xllm/core/layers/qwen3_5_decoder_layer.h`

**描述**: vLLM 的 DecoderLayer 支持 `layer_scale` 参数用于层缩放，xLLM 未实现。

**vLLM 代码**:
```python
self.layer_scale = getattr(config, "layer_scale", False)
if self.layer_scale:
    self.attn_layer_scale = torch.nn.Parameter(torch.zeros(1, 1, config.hidden_size))
    self.ffn_layer_scale = torch.nn.Parameter(torch.zeros(1, 1, config.hidden_size))
```

**影响**: 如果模型使用了 layer_scale，推理结果可能不正确。

### 5.3 轻微问题

#### 问题 4: 参数默认值差异

| 参数 | vLLM 默认值 | xLLM 默认值 | 影响 |
|------|------------|------------|------|
| linear_num_value_heads | 48 | 32 | 需要从配置加载 |

---

## 6. 修复建议

### 6.1 修复视频处理 (必须)

**方案 A**: 删除 `get_multimodal_embeddings` 重写，使用基类默认实现

```cpp
class Qwen3_5ForConditionalGenerationImpl
    : public VlmForConditionalGenerationBase<Qwen3_VisionTransformer,
                                              Qwen3_5ForCausalLM> {
 public:
  Qwen3_5ForConditionalGenerationImpl(const ModelContext& context)
      : VlmForConditionalGenerationBase<Qwen3_VisionTransformer,
                                         Qwen3_5ForCausalLM>(context) {}

  // 不需要重写 get_multimodal_embeddings
  // 基类已正确实现图像和视频处理
};
```

**方案 B**: 补充视频处理逻辑

```cpp
MMDict get_multimodal_embeddings(const ModelInputParams& input_params) override {
  std::optional<VLImageInputs> image_input;
  std::optional<VLVideoInputs> video_input;
  prepare_encoder_input(input_params, image_input, video_input);

  MMDict multimodal_embeds;
  auto merge_size = model_args_.mm_image_merge_size();

  if (image_input) {
    auto [image_embeds, deep_stacks] = process_image_input(*image_input, input_params);
    auto image_tokens = (image_input->image_grid_thw.prod(-1) / merge_size / merge_size)
                            .cpu().contiguous().to(torch::kLong);
    std::vector<int64_t> image_tokens_vec(
        image_tokens.data_ptr<int64_t>(),
        image_tokens.data_ptr<int64_t>() + image_tokens.numel());
    multimodal_embeds["image|embedding"] = image_embeds.split(image_tokens_vec, 0);
    for (size_t i = 0; i < deep_stacks.size(); ++i) {
      multimodal_embeds[std::string("image|embedding|deepstack_") +
                        std::to_string(i)] = deep_stacks[i].split(image_tokens_vec, 0);
    }
  }

  if (video_input) {
    auto [video_embeds, deep_stacks] = process_video_input(*video_input, input_params);
    auto video_tokens = (video_input->video_grid_thw.prod(-1) / merge_size / merge_size)
                            .cpu().contiguous().to(torch::kLong);
    std::vector<int64_t> video_tokens_vec(
        video_tokens.data_ptr<int64_t>(),
        video_tokens.data_ptr<int64_t>() + video_tokens.numel());
    multimodal_embeds["video|embedding"] = video_embeds.split(video_tokens_vec, 0);
    for (size_t i = 0; i < deep_stacks.size(); ++i) {
      multimodal_embeds[std::string("video|embedding|deepstack_") +
                        std::to_string(i)] = deep_stacks[i].split(video_tokens_vec, 0);
    }
  }

  return multimodal_embeds;
}
```

**推荐**: 方案 A 更简洁，避免代码重复。

### 6.2 添加 layer_scale 支持 (可选)

在 `Qwen3_5DecoderLayerImpl` 中添加:

```cpp
// 构造函数中
layer_scale_ = context.get_model_args().layer_scale();
if (layer_scale_) {
  attn_layer_scale_ = register_parameter(
      "attn_layer_scale",
      torch::nn::Parameter(torch::zeros({1, 1, hidden_size_})));
  ffn_layer_scale_ = register_parameter(
      "ffn_layer_scale",
      torch::nn::Parameter(torch::zeros({1, 1, hidden_size_})));
}

// forward 中应用
if (layer_scale_) {
  attn_out = attn_out * (1.0 + attn_layer_scale_);
  ffn_out = ffn_out * (1.0 + ffn_layer_scale_);
}
```

### 6.3 添加 MoE 支持 (按需)

如需支持 MoE 模型，需要:
1. 实现 `Qwen3_5SparseMoeBlock` 类
2. 修改 `Qwen3_5DecoderLayer` 支持 MoE MLP
3. 创建 `Qwen3_5MoeForConditionalGeneration` 类

---

## 7. 测试验证清单

### 7.1 单元测试

- [ ] GatedDeltaNet forward 正确性
  - [ ] Prefill 模式
  - [ ] Decode 模式
  - [ ] Tensor Parallel
- [ ] DecoderLayer 注意力类型切换
- [ ] 权重加载正确性

### 7.2 集成测试

- [ ] 纯文本推理
- [ ] 图像多模态推理
- [ ] 视频多模态推理 (修复后)
- [ ] DeepStack 特征融合
- [ ] 长序列推理

### 7.3 性能测试

- [ ] Prefill 吞吐量
- [ ] Decode 延迟
- [ ] 内存占用
- [ ] 与 vLLM 性能对比

---

## 附录

### A. 文件清单

#### 新增文件
```
xllm/
├── core/layers/common/
│   ├── qwen3_5_gated_delta_net.h
│   └── qwen3_5_gated_delta_net.cpp
├── core/layers/
│   ├── qwen3_5_decoder_layer.h
│   └── qwen3_5_decoder_layer.cpp
├── models/vlm/
│   ├── vlm_model_base.h
│   └── qwen3_5.h
```

#### 修改文件
```
xllm/
├── core/framework/model/model_args.h
├── CMakeLists.txt
└── models/CMakeLists.txt
```

### B. 参考链接

- vLLM Qwen3.5 实现: `f:\code\vllm\vllm\model_executor\models\qwen3_5.py`
- vLLM Qwen3Next 实现: `f:\code\vllm\vllm\model_executor\models\qwen3_next.py`
- vLLM Qwen3VL 实现: `f:\code\vllm\vllm\model_executor\models\qwen3_vl.py`
- xLLM Qwen3VL 实现: `f:\code\xllm\xllm\models\vlm\qwen3_vl.h`

---

*报告结束*
