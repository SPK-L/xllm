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

#pragma once

#include <torch/torch.h>

#include <optional>
#include <string>

#include "common/linear.h"
#include "common/rms_norm.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/model_context.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"

namespace xllm {
namespace layer {

class Qwen3_5GatedDeltaNetImpl : public torch::nn::Module {
 public:
  Qwen3_5GatedDeltaNetImpl() = default;
  Qwen3_5GatedDeltaNetImpl(const ModelContext& context, int32_t layer_idx);

  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params);

  void load_state_dict(const StateDict& state_dict);

  void verify_loaded_weights(const std::string& prefix) const;

 private:
  int64_t hidden_size_;
  int64_t num_k_heads_;
  int64_t num_v_heads_;
  int64_t head_k_dim_;
  int64_t head_v_dim_;
  int64_t key_dim_;
  int64_t value_dim_;
  int64_t conv_kernel_size_;
  int32_t layer_idx_;
  float rms_norm_eps_;
  std::string activation_;

  ParallelArgs parallel_args_;
  int64_t tp_size_;
  int64_t tp_rank_;

  ColumnParallelLinear in_proj_qkvz_{nullptr};
  ColumnParallelLinear in_proj_ba_{nullptr};
  ColumnParallelLinear conv1d_{nullptr};
  RowParallelLinear out_proj_{nullptr};

  torch::nn::Parameter A_log_{nullptr};
  torch::nn::Parameter dt_bias_{nullptr};

  RMSNorm norm_{nullptr};

  torch::Tensor rearrange_for_linear_attn(const torch::Tensor& x,
                                          int64_t num_heads,
                                          int64_t head_dim);

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
             torch::Tensor, torch::Tensor>
  fix_query_key_value_ordering(const torch::Tensor& mixed_qkvz,
                                const torch::Tensor& mixed_ba);

  torch::Tensor compute_gating(const torch::Tensor& a, const torch::Tensor& b);

  torch::Tensor chunk_gated_delta_rule(const torch::Tensor& q,
                                        const torch::Tensor& k,
                                        const torch::Tensor& v,
                                        const torch::Tensor& g,
                                        const torch::Tensor& beta,
                                        const torch::Tensor& initial_state,
                                        const torch::Tensor& cu_seqlens);

  torch::Tensor recurrent_decode(const torch::Tensor& q,
                                  const torch::Tensor& k,
                                  const torch::Tensor& v,
                                  const torch::Tensor& g,
                                  const torch::Tensor& beta,
                                  torch::Tensor& conv_state,
                                  torch::Tensor& ssm_state);
};
TORCH_MODULE(Qwen3_5GatedDeltaNet);

}  // namespace layer
}  // namespace xllm
