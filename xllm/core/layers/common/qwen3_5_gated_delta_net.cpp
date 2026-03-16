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

#include "qwen3_5_gated_delta_net.h"

#include <ATen/Functions.h>

namespace xllm {
namespace layer {

Qwen3_5GatedDeltaNetImpl::Qwen3_5GatedDeltaNetImpl(const ModelContext& context,
                                                   int32_t layer_idx)
    : layer_idx_(layer_idx), parallel_args_(context.get_parallel_args()) {
  const auto& model_args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& options = context.get_tensor_options();

  hidden_size_ = model_args.hidden_size();
  num_k_heads_ = model_args.linear_num_key_heads();
  num_v_heads_ = model_args.linear_num_value_heads();
  head_k_dim_ = model_args.linear_key_head_dim();
  head_v_dim_ = model_args.linear_value_head_dim();
  conv_kernel_size_ = model_args.linear_conv_kernel_dim();
  rms_norm_eps_ = model_args.rms_norm_eps();
  activation_ = model_args.hidden_act();

  tp_size_ = parallel_args_.tp_size_;
  tp_rank_ = parallel_args_.tp_rank_;

  key_dim_ = head_k_dim_ * num_k_heads_;
  value_dim_ = head_v_dim_ * num_v_heads_;

  conv_dim_ = key_dim_ * 2 + value_dim_;

  in_proj_qkvz_ = register_module(
      "in_proj_qkvz",
      ColumnParallelLinear(hidden_size_,
                           key_dim_ * 2 + value_dim_ * 2,
                           false,
                           quant_args,
                           parallel_args_.tp_group_,
                           options));

  in_proj_ba_ = register_module(
      "in_proj_ba",
      ColumnParallelLinear(hidden_size_,
                           num_v_heads_ * 2,
                           false,
                           quant_args,
                           parallel_args_.tp_group_,
                           options));

  conv1d_ = register_module(
      "conv1d",
      ColumnParallelLinear(conv_kernel_size_,
                           conv_dim_,
                           false,
                           quant_args,
                           parallel_args_.tp_group_,
                           options));

  conv1d_->weight.data() = conv1d_->weight.unsqueeze(1);

  A_log_ = register_parameter(
      "A_log",
      torch::empty({num_v_heads_ / tp_size_}, options.dtype(torch::kFloat32)));

  dt_bias_ = register_parameter(
      "dt_bias",
      torch::ones({num_v_heads_ / tp_size_}, options.dtype(torch::kFloat32)));

  norm_ = register_module(
      "norm",
      RMSNorm(head_v_dim_, rms_norm_eps_, options));

  out_proj_ = register_module(
      "out_proj",
      RowParallelLinear(value_dim_,
                        hidden_size_,
                        false,
                        quant_args,
                        parallel_args_.tp_group_,
                        options));
}

void Qwen3_5GatedDeltaNetImpl::load_state_dict(const StateDict& state_dict) {
  in_proj_qkvz_->load_state_dict(state_dict.get_dict_with_prefix("in_proj_qkvz."));
  in_proj_ba_->load_state_dict(state_dict.get_dict_with_prefix("in_proj_ba."));
  conv1d_->load_state_dict(state_dict.get_dict_with_prefix("conv1d."));
  out_proj_->load_state_dict(state_dict.get_dict_with_prefix("out_proj."));
  norm_->load_state_dict(state_dict.get_dict_with_prefix("norm."));

  auto A_log = state_dict.get_tensor("A_log");
  if (A_log.defined()) {
    A_log_.data().copy_(A_log);
  }

  auto dt_bias = state_dict.get_tensor("dt_bias");
  if (dt_bias.defined()) {
    dt_bias_.data().copy_(dt_bias);
  }
}

void Qwen3_5GatedDeltaNetImpl::verify_loaded_weights(
    const std::string& prefix) const {
  in_proj_qkvz_->verify_loaded_weights(prefix + "in_proj_qkvz.");
  in_proj_ba_->verify_loaded_weights(prefix + "in_proj_ba.");
  conv1d_->verify_loaded_weights(prefix + "conv1d.");
  out_proj_->verify_loaded_weights(prefix + "out_proj.");
  norm_->verify_loaded_weights(prefix + "norm.");
  CHECK(A_log_.defined()) << "A_log is not loaded for " << prefix;
  CHECK(dt_bias_.defined()) << "dt_bias is not loaded for " << prefix;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
Qwen3_5GatedDeltaNetImpl::fix_query_key_value_ordering(
    const torch::Tensor& mixed_qkvz, const torch::Tensor& mixed_ba) {
  int64_t num_tokens = mixed_qkvz.size(0);
  int64_t local_num_k_heads = num_k_heads_ / tp_size_;
  int64_t local_num_v_heads = num_v_heads_ / tp_size_;

  auto qkvz = mixed_qkvz.view({num_tokens, local_num_k_heads, -1});
  auto ba = mixed_ba.view({num_tokens, local_num_k_heads, -1});

  int64_t chunk_size = head_k_dim_ + head_k_dim_ +
                       (local_num_v_heads / local_num_k_heads) * head_v_dim_ +
                       (local_num_v_heads / local_num_k_heads) * head_v_dim_;

  auto chunks = torch::split(qkvz, {head_k_dim_, head_k_dim_,
                                    (local_num_v_heads / local_num_k_heads) * head_v_dim_,
                                    (local_num_v_heads / local_num_k_heads) * head_v_dim_}, 2);
  auto query = std::get<0>(chunks);
  auto key = std::get<1>(chunks);
  auto value = std::get<2>(chunks);
  auto z = std::get<3>(chunks);

  auto ba_chunks = torch::split(ba, {local_num_v_heads / local_num_k_heads,
                                      local_num_v_heads / local_num_k_heads}, 2);
  auto b = std::get<0>(ba_chunks);
  auto a = std::get<1>(ba_chunks);

  value = value.view({num_tokens, local_num_v_heads, head_v_dim_});
  z = z.view({num_tokens, local_num_v_heads, head_v_dim_});
  b = b.view({num_tokens, local_num_v_heads});
  a = a.view({num_tokens, local_num_v_heads});

  return {query, key, value, z, b, a};
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::compute_gating(
    const torch::Tensor& a, const torch::Tensor& b) {
  auto A = -torch::exp(A_log_.to(a.dtype()));
  auto dt = torch::sigmoid(dt_bias_.to(a.dtype()));

  auto g = torch::exp(a + A.unsqueeze(0) * dt.unsqueeze(0));
  auto beta = torch::sigmoid(b);

  return torch::stack({g, beta}, 0);
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::chunk_gated_delta_rule(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta,
    const torch::Tensor& initial_state, const torch::Tensor& cu_seqlens) {
  int64_t num_tokens = q.size(1);
  int64_t local_num_v_heads = num_v_heads_ / tp_size_;

  auto q_norm = torch::nn::functional::normalize(q, torch::nn::functional::NormalizeFuncOptions().p(2).dim(-1));
  auto k_norm = torch::nn::functional::normalize(k, torch::nn::functional::NormalizeFuncOptions().p(2).dim(-1));

  auto output = torch::zeros({1, num_tokens, local_num_v_heads, head_v_dim_},
                              q.options());

  auto state = initial_state.clone();

  int64_t chunk_size = 64;
  int64_t num_chunks = (num_tokens + chunk_size - 1) / chunk_size;

  for (int64_t c = 0; c < num_chunks; ++c) {
    int64_t start = c * chunk_size;
    int64_t end = std::min(start + chunk_size, num_tokens);
    int64_t actual_chunk_size = end - start;

    auto q_chunk = q_norm.slice(1, start, end);
    auto k_chunk = k_norm.slice(1, start, end);
    auto v_chunk = v.slice(1, start, end);
    auto g_chunk = g.slice(1, start, end);
    auto beta_chunk = beta.slice(1, start, end);

    for (int64_t t = 0; t < actual_chunk_size; ++t) {
      auto q_t = q_chunk.select(1, t);
      auto k_t = k_chunk.select(1, t);
      auto v_t = v_chunk.select(1, t);
      auto g_t = g_chunk.select(1, t);
      auto beta_t = beta_chunk.select(1, t);

      auto kv = k_t.unsqueeze(-1) * v_t.unsqueeze(-2);
      auto qkv = (q_t.unsqueeze(-1) * state).sum(-1);

      auto attn_out = qkv + beta_t.unsqueeze(-1).unsqueeze(-1) * v_t;

      output.select(1, start + t) = attn_out;

      state = g_t.unsqueeze(-1).unsqueeze(-1) * state +
              (1 - g_t.unsqueeze(-1).unsqueeze(-1)) *
                  beta_t.unsqueeze(-1).unsqueeze(-1) * kv;
    }
  }

  return output.squeeze(0);
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::recurrent_decode(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta,
    torch::Tensor& conv_state, torch::Tensor& ssm_state) {
  auto q_norm = torch::nn::functional::normalize(q, torch::nn::functional::NormalizeFuncOptions().p(2).dim(-1));
  auto k_norm = torch::nn::functional::normalize(k, torch::nn::functional::NormalizeFuncOptions().p(2).dim(-1));

  auto kv = k_norm.unsqueeze(-1) * v.unsqueeze(-2);
  auto qkv = (q_norm.unsqueeze(-1) * ssm_state).sum(-1);

  auto output = qkv + beta.unsqueeze(-1) * v;

  ssm_state = g.unsqueeze(-1).unsqueeze(-1) * ssm_state +
              (1 - g.unsqueeze(-1).unsqueeze(-1)) * beta.unsqueeze(-1).unsqueeze(-1) * kv;

  return output;
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::forward(
    const torch::Tensor& hidden_states, const torch::Tensor& positions,
    const AttentionMetadata& attn_metadata, KVCache& kv_cache,
    const ModelInputParams& input_params) {
  int64_t num_tokens = hidden_states.size(0);
  int64_t local_num_v_heads = num_v_heads_ / tp_size_;

  auto projected_qkvz = in_proj_qkvz_(hidden_states);
  auto projected_ba = in_proj_ba_(hidden_states);

  auto [query, key, value, z, b, a] =
      fix_query_key_value_ordering(projected_qkvz, projected_ba);

  auto [g, beta] = compute_gating(a, b).chunk(2, 0);
  g = g.squeeze(0);
  beta = beta.squeeze(0);

  query = query.view({1, num_tokens, num_k_heads_ / tp_size_, head_k_dim_});
  key = key.view({1, num_tokens, num_k_heads_ / tp_size_, head_k_dim_});
  value = value.view({1, num_tokens, local_num_v_heads, head_v_dim_});

  auto conv_weights = conv1d_->weight.view({conv1d_->weight.size(0), conv1d_->weight.size(2)});

  torch::Tensor core_attn_out;
  if (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) {
    auto initial_state = torch::zeros({1, local_num_v_heads, head_v_dim_, head_k_dim_},
                                       hidden_states.options().dtype(torch::kFloat32));

    auto cu_seqlens = torch::tensor({0, num_tokens}, torch::kLong).to(hidden_states.device());

    core_attn_out = chunk_gated_delta_rule(query, key, value, g, beta, initial_state, cu_seqlens);
  } else {
    auto& conv_state = kv_cache.k_cache;
    auto& ssm_state = kv_cache.v_cache;

    core_attn_out = recurrent_decode(query.squeeze(0), key.squeeze(0), value.squeeze(0),
                                      g, beta, conv_state, ssm_state);
  }

  core_attn_out = core_attn_out.view({num_tokens, local_num_v_heads, head_v_dim_});
  z = z.view({num_tokens, local_num_v_heads, head_v_dim_});

  auto norm_out = norm_->forward(core_attn_out, z);
  norm_out = norm_out.view({num_tokens, -1});

  auto output = out_proj_(norm_out);

  return output;
}

}  // namespace layer
}  // namespace xllm
