#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../layers/rotary_embedding/rope_scaling_configs.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace infinilm::models::gemma4_unified {

/// RMSNorm without a learned scale, matching HuggingFace `with_scale=False`.
class Gemma4UnifiedNoScaleRMSNorm {
public:
    Gemma4UnifiedNoScaleRMSNorm(infinilm::runtime::Runtime &runtime,
                                size_t normalized_shape,
                                double eps,
                                const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x) const;

    double eps() const { return eps_; }

private:
    double eps_{1e-6};
    infinilm::runtime::Device device_;
    infinilm::runtime::Tensor unit_weight_;
};

/// Proportional RoPE: only the first `active_pairs` frequency pairs rotate;
/// remaining pairs have zero frequency (cos=1, sin=0), matching
/// HuggingFace `_compute_proportional_rope_parameters`.
class Gemma4ProportionalRopeScaling : public infinilm::layers::RopeScalingConfig {
public:
    explicit Gemma4ProportionalRopeScaling(size_t active_pairs) : active_pairs_(active_pairs) {}

    float get_freq_scale(size_t, size_t dim_idx, float) const override {
        return dim_idx < active_pairs_ ? 1.0f : 0.0f;
    }

    float get_magnitude_scale(size_t, size_t, float) const override {
        return 1.0f;
    }

private:
    size_t active_pairs_{0};
};

class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           const layers::moe::EPConfig &ep_config,
                           const LayerAttentionSpec &layer_spec,
                           std::shared_ptr<infinilm::layers::RoPE> rope);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override;

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_key_value_heads() const { return num_key_value_heads_; }

private:
    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_paged_(const infinilm::runtime::Tensor &positions,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    project_qkv_(infinilm::runtime::Runtime &runtime,
                 const infinilm::runtime::Tensor &hidden_states,
                 size_t num_heads,
                 size_t num_kv_heads) const;

    infinilm::runtime::Tensor normalized_values_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &k_raw,
        const infinilm::runtime::Tensor &v_raw,
        const infinilm::runtime::Shape &shape) const;

    infinilm::runtime::Tensor masked_prefill_attention_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_reshaped,
        const infinilm::runtime::Tensor &k_reshaped,
        const infinilm::runtime::Tensor &v_reshaped,
        const infinilm::runtime::Tensor &attention_bias,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor build_sliding_attention_bias_(
        infinilm::runtime::Runtime &runtime,
        size_t seq_len,
        const infinilm::runtime::DataType &dtype) const;

    void update_kv_cache_for_prefill_(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &k_permuted,
                                      const infinilm::runtime::Tensor &v_permuted,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    bool can_use_masked_prefill_(const infinilm::runtime::Tensor &query,
                                 const infinilm::runtime::Tensor &positions,
                                 infinilm::global_state::ForwardContext &forward_context) const;

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> fused_qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::BaseLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::unique_ptr<Gemma4UnifiedNoScaleRMSNorm> v_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rope_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;
    LayerAttentionSpec layer_spec_;
    backends::AttentionBackend attention_backend_;
    infinilm::runtime::Device device_;
    infinilm::runtime::Runtime *construction_owner_{nullptr};
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_attention_heads_{0};
    size_t num_key_value_heads_{0};
    size_t q_out_size_{0};
    size_t kv_out_size_{0};
    bool attention_bias_{false};
};

} // namespace infinilm::models::gemma4_unified
