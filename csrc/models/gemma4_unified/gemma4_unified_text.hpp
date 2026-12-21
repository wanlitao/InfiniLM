#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"

#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedTextMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextMLP(infinilm::runtime::Runtime &runtime,
                         std::shared_ptr<infinilm::config::ModelConfig> model_config,
                         size_t layer_idx,
                         const engine::distributed::RankInfo &rank_info);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override;

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

protected:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
    size_t hidden_size_{0};
    size_t intermediate_size_{0};
};

class Gemma4UnifiedTextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextDecoderLayer(infinilm::runtime::Runtime &runtime,
                                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                  size_t layer_idx,
                                  const engine::distributed::RankInfo &rank_info,
                                  backends::AttentionBackend attention_backend,
                                  const layers::moe::EPConfig &ep_config,
                                  const LayerAttentionSpec &layer_spec,
                                  std::shared_ptr<infinilm::layers::RoPE> rope);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    size_t layer_idx() const { return layer_idx_; }
    const LayerAttentionSpec &layer_spec() const { return layer_spec_; }

protected:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4UnifiedAttention> self_attn_;
    std::shared_ptr<Gemma4UnifiedTextMLP> mlp_;
    infinilm::weights::Weight layer_scalar_;
    size_t layer_idx_{0};
    LayerAttentionSpec layer_spec_;
};

class Gemma4UnifiedTextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextModel(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens(const infinilm::runtime::Tensor &input_ids,
                                           infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &position_ids,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    size_t hidden_size() const { return hidden_size_; }
    bool is_first_stage() const { return is_first_pp_stage(); }
    size_t local_layer_begin() const { return local_layer_begin_; }
    size_t local_layer_end() const { return local_layer_end_; }
    bool has_layer(size_t layer_idx) const { return layer_idx >= local_layer_begin_ && layer_idx < local_layer_end_; }

protected:
    infinilm::runtime::Tensor forward_hidden(const infinilm::runtime::Tensor &positions,
                                             infinilm::runtime::Tensor hidden_states,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor apply_embedding_scale(const infinilm::runtime::Tensor &embeddings,
                                                    infinilm::runtime::Runtime &runtime) const;

    bool is_first_pp_stage() const { return pp_stage_ == 0; }
    bool is_last_pp_stage() const { return pp_stage_ + 1 == pp_size_; }

    infinilm::runtime::Tensor recv_pipeline_hidden(size_t batch_size,
                                                   size_t seq_len,
                                                   const infinilm::runtime::DataType &dtype_hint,
                                                   const infinilm::runtime::Device &device,
                                                   infinilm::runtime::Runtime &runtime) const;

    void send_pipeline_hidden(const infinilm::runtime::Tensor &hidden_states,
                              infinilm::runtime::Runtime &runtime) const;

    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4UnifiedTextDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<infinilm::layers::RoPE> full_rope_;
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    size_t hidden_size_{0};
    size_t pp_size_{1};
    size_t pp_stage_{0};
    size_t tp_size_{1};
    size_t tp_rank_{0};
    infinicclComm_t tp_comm_{nullptr};
    infinicclComm_t world_comm_{nullptr};
    size_t local_layer_begin_{0};
    size_t local_layer_end_{0};
    double embed_scale_{1.0};
};

} // namespace infinilm::models::gemma4_unified
