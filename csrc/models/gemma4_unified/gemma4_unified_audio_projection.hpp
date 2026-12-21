#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"

#include <memory>

namespace infinilm::models::gemma4_unified {

/// Encoder-free raw waveform frame projection bound under `model.embed_audio.*`:
/// no-scale RMSNorm(audio_embed_dim) -> Linear(audio_embed_dim -> text hidden_size).
class Gemma4UnifiedAudioProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAudioProjection(infinilm::runtime::Runtime &runtime,
                                 const ConfigSpec &config,
                                 const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input_features) const;

protected:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    std::unique_ptr<Gemma4UnifiedNoScaleRMSNorm> pre_projection_norm_;
};

} // namespace infinilm::models::gemma4_unified
