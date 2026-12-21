#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4_unified {

/// Encoder-free raw image patch embedder: LN1 -> Dense -> LN2 ->
/// + factorized 2D positional embedding -> LN3.
/// Bound under `model.vision_embedder.*`.
class Gemma4UnifiedVisionPatchEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedVisionPatchEmbedder(infinilm::runtime::Runtime &runtime,
                                     const ConfigSpec &config,
                                     const infinilm::runtime::DataType &dtype);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    /// `pixel_values`: [num_valid_patches, patch_dim],
    /// `position_x` / `position_y`: [num_valid_patches] int64 indices.
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &position_x,
                                      const infinilm::runtime::Tensor &position_y) const;

protected:
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    infinilm::weights::Weight pos_embedding_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;
    infinilm::runtime::Tensor pos_x_table_;
    infinilm::runtime::Tensor pos_y_table_;
    size_t patch_dim_{0};
    size_t mm_embed_dim_{0};
    size_t mm_posemb_size_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
};

/// Final unified projection bound under `model.embed_vision.*`:
/// no-scale RMSNorm -> Linear(output_proj_dims -> text hidden_size).
class Gemma4UnifiedVisionProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedVisionProjection(infinilm::runtime::Runtime &runtime,
                                  const ConfigSpec &config,
                                  const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &inputs) const;

protected:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    std::unique_ptr<Gemma4UnifiedNoScaleRMSNorm> pre_projection_norm_;
};

} // namespace infinilm::models::gemma4_unified
