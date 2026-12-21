#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_text.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4_unified {

std::vector<infinilm::runtime::Tensor> gemma4_unified_allocate_kv_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank,
    const cache::CacheConfig *cache_config,
    const ConfigSpec &spec,
    const infinilm::runtime::DataType &kv_dtype,
    backends::AttentionBackend attention_backend);

class Gemma4UnifiedModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       const engine::distributed::RankInfo &rank,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    size_t hidden_size() const { return spec_.hidden_size; }

protected:
    void apply_image_embeddings(infinilm::runtime::Tensor &inputs_embeds,
                                const infinilm::InfinilmModel::Input &input,
                                infinilm::global_state::ForwardContext &forward_context,
                                size_t total_tokens,
                                std::vector<size_t> &visual_spans) const;

    void apply_audio_embeddings(infinilm::runtime::Tensor &inputs_embeds,
                                const infinilm::InfinilmModel::Input &input,
                                infinilm::global_state::ForwardContext &forward_context,
                                size_t total_tokens,
                                std::vector<size_t> &audio_spans) const;

    void build_visual_attention_bias(infinilm::global_state::ForwardContext &forward_context,
                                     size_t seq_len,
                                     const std::vector<size_t> &visual_spans) const;

    std::shared_ptr<Gemma4UnifiedTextModel> language_model_;
    std::shared_ptr<Gemma4UnifiedVisionPatchEmbedder> vision_patch_embedder_;
    std::shared_ptr<Gemma4UnifiedVisionProjection> vision_projection_;
    std::shared_ptr<Gemma4UnifiedAudioProjection> audio_projection_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    ConfigSpec spec_;
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    infinilm::runtime::Device device_;
};

class Gemma4UnifiedForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                          std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                          const engine::distributed::RankInfo &rank,
                                          backends::AttentionBackend attention_backend,
                                          const layers::moe::EPConfig &ep);

    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     infinilm::global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

    bool supports_kv_only_prepare() const override { return false; }

protected:
    infinilm::runtime::Tensor apply_logit_softcapping(infinilm::runtime::Runtime &runtime,
                                                      const infinilm::runtime::Tensor &logits) const;

    std::shared_ptr<Gemma4UnifiedModel> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    ConfigSpec spec_;
    infinilm::runtime::Device device_;
};

} // namespace infinilm::models::gemma4_unified
