#pragma once

#include "../../config/model_config.hpp"
#include "../../runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

enum class LayerType {
    kSliding,
    kFull,
};

struct RopeSpec {
    size_t head_dim{256};
    /// Number of rotated dimension pairs (head_dim / 2 for full rotation).
    size_t active_pairs{128};
    std::string rope_type{"default"};
    double theta{10000.0};
    double partial_rotary_factor{1.0};
    /// Number of scalar dimensions actually rotated (2 * active_pairs).
    size_t rotary_dim{256};
    /// RoPE table length argument; equal to head_dim for proportional RoPE.
    size_t rotation_head_dim{256};
};

struct LayerAttentionSpec {
    LayerType type{LayerType::kSliding};
    size_t head_dim{256};
    size_t num_key_value_heads{8};
    bool attention_k_eq_v{false};
    size_t sliding_window{0};
    RopeSpec rope;
};

struct VisionSpec {
    bool enabled{false};
    size_t patch_size{16};
    size_t pooling_kernel_size{3};
    size_t model_patch_size{48};
    size_t in_channels{3};
    size_t patch_dim{6912};
    size_t mm_embed_dim{3840};
    size_t mm_posemb_size{1120};
    size_t output_proj_dims{3840};
    size_t num_soft_tokens{280};
    double rms_norm_eps{1e-6};
};

struct AudioSpec {
    bool enabled{false};
    size_t audio_embed_dim{640};
    size_t output_proj_dims{640};
    double rms_norm_eps{1e-6};
};

struct ConfigSpec {
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t vocab_size{0};
    size_t num_hidden_layers{0};
    size_t num_attention_heads{0};
    size_t default_head_dim{256};
    size_t default_num_key_value_heads{8};
    size_t max_position_embeddings{262144};
    size_t sliding_window{1024};
    double rms_norm_eps{1e-6};
    bool tie_word_embeddings{true};
    bool attention_bias{false};
    bool use_bidirectional_attention_vision{true};
    std::string hidden_activation{"gelu_pytorch_tanh"};
    std::optional<double> final_logit_softcapping;
    size_t image_token_id{258880};
    size_t audio_token_id{258881};
    std::vector<LayerAttentionSpec> layers;
    VisionSpec vision;
    AudioSpec audio;
};

std::shared_ptr<infinilm::config::ModelConfig>
create_gemma4_unified_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

ConfigSpec load_gemma4_unified_config(const infinilm::config::ModelConfig &model_config);

bool is_gemma4_unified_config(const infinilm::config::ModelConfig &model_config);

std::vector<int64_t> gemma4_unified_window_size(const LayerAttentionSpec &layer);

std::string gemma4_unified_canonical_weight_name(const std::string &key);

std::vector<std::string> gemma4_unified_expected_parameter_names(const ConfigSpec &spec);

void gemma4_unified_validate_checkpoint_keys(const ConfigSpec &spec,
                                             const std::vector<std::string> &keys);

void gemma4_unified_prepare_pos_tables(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &pos_embedding,
                                       size_t posemb_size,
                                       size_t embed_dim,
                                       infinilm::runtime::Tensor &pos_x_table,
                                       infinilm::runtime::Tensor &pos_y_table);

} // namespace infinilm::models::gemma4_unified
