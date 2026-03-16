/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "qwen3_5_decoder_layer.h"

#include <variant>

namespace xllm {
namespace layer {

Qwen3_5DecoderLayerImpl::Qwen3_5DecoderLayerImpl(const ModelContext& context,
                                                  int32_t layer_idx)
    : layer_idx_(layer_idx), parallel_args_(context.get_parallel_args()) {
  const auto& model_args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& options = context.get_tensor_options();

  const auto& layer_types = model_args.layer_types();
  if (layer_idx < static_cast<int32_t>(layer_types.size())) {
    layer_type_ = layer_types[layer_idx];
  } else {
    int32_t interval = model_args.full_attention_interval();
    if ((layer_idx + 1) % interval == 0) {
      layer_type_ = "full_attention";
    } else {
      layer_type_ = "linear_attention";
    }
  }

  if (layer_type_ == "linear_attention") {
    attention_ = register_module("linear_attn",
                                  Qwen3_5GatedDeltaNet(context, layer_idx));
  } else {
    attention_ = register_module("self_attn", Qwen2Attention(context));
  }

  input_norm_ = register_module(
      "input_layernorm",
      RMSNorm(model_args.hidden_size(), model_args.rms_norm_eps(), options));

  post_norm_ = register_module(
      "post_attention_layernorm",
      RMSNorm(model_args.hidden_size(), model_args.rms_norm_eps(), options));

  mlp_ = register_module("mlp",
                         DenseMLP(model_args.hidden_size(),
                                  model_args.intermediate_size(),
                                  true,
                                  false,
                                  model_args.hidden_act(),
                                  /*enable_result_reduction=*/true,
                                  quant_args,
                                  parallel_args_.tp_group_,
                                  options));
}

void Qwen3_5DecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  if (layer_type_ == "linear_attention") {
    std::get<Qwen3_5GatedDeltaNet>(attention_)->load_state_dict(
        state_dict.get_dict_with_prefix("linear_attn."));
  } else {
    std::get<Qwen2Attention>(attention_)->load_state_dict(
        state_dict.get_dict_with_prefix("self_attn."));
  }

  input_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("input_layernorm."));
  post_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("post_attention_layernorm."));
  mlp_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
}

void Qwen3_5DecoderLayerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  if (layer_type_ == "linear_attention") {
    std::get<Qwen3_5GatedDeltaNet>(attention_)->verify_loaded_weights(
        prefix + "linear_attn.");
  } else {
    std::get<Qwen2Attention>(attention_)->verify_loaded_weights(
        prefix + "self_attn.");
  }

  input_norm_->verify_loaded_weights(prefix + "input_layernorm.");
  post_norm_->verify_loaded_weights(prefix + "post_attention_layernorm.");
  mlp_->verify_loaded_weights(prefix + "mlp.");
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
Qwen3_5DecoderLayerImpl::apply_norm(
    RMSNorm& norm, torch::Tensor& input,
    std::optional<torch::Tensor>& residual,
    const std::optional<torch::Tensor>& fp8_scale) {
  const bool use_fp8_fusion = fp8_scale.has_value();

  if (!residual.has_value()) {
    auto new_residual = input;
    auto output = use_fp8_fusion
                      ? std::get<0>(norm->forward_fp8(input, fp8_scale.value()))
                      : std::get<0>(norm->forward(input));
    return {output, new_residual};
  }

  return use_fp8_fusion ? norm->forward_fp8(input, fp8_scale.value(), residual)
                        : norm->forward(input, residual);
}

torch::Tensor Qwen3_5DecoderLayerImpl::forward(
    torch::Tensor& x, std::optional<torch::Tensor>& residual,
    torch::Tensor& positions, const AttentionMetadata& attn_metadata,
    KVCache& kv_cache, const ModelInputParams& input_params) {
  std::optional<torch::Tensor> pre_fp8_scale;
  std::optional<torch::Tensor> post_fp8_scale;

  if (layer_type_ == "full_attention") {
    pre_fp8_scale = std::get<Qwen2Attention>(attention_)->get_fp8_input_scale();
  }
  post_fp8_scale = mlp_->get_fp8_input_scale();

  std::tie(x, residual) = apply_norm(input_norm_, x, residual, pre_fp8_scale);

  if (layer_type_ == "linear_attention") {
    x = std::get<Qwen3_5GatedDeltaNet>(attention_)->forward(
        x, positions, attn_metadata, kv_cache, input_params);
  } else {
    x = std::get<Qwen2Attention>(attention_)->forward(positions, x, attn_metadata,
                                                       kv_cache);
  }

  std::tie(x, residual) = apply_norm(post_norm_, x, residual, post_fp8_scale);

  x = mlp_->forward(x);

  return x;
}

}  // namespace layer
}  // namespace xllm
