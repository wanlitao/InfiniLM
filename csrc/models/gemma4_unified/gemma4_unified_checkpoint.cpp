#include "gemma4_unified_config.hpp"

#include "runtime/runtime.hpp"

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {

std::string gemma4_unified_canonical_weight_name(const std::string &key) {
    static const std::pair<const char *, const char *> aliases[] = {
        {"model.embed_vision.patch_ln1.", "model.vision_embedder.patch_ln1."},
        {"model.embed_vision.patch_dense.", "model.vision_embedder.patch_dense."},
        {"model.embed_vision.patch_ln2.", "model.vision_embedder.patch_ln2."},
        {"model.embed_vision.pos_norm.", "model.vision_embedder.pos_norm."},
        {"model.embed_vision.pos_embedding", "model.vision_embedder.pos_embedding"},
        {"model.embed_vision.multimodal_embedder.embedding_projection.",
         "model.embed_vision.embedding_projection."},
        {"model.vision_embedder.multimodal_embedder.embedding_projection.",
         "model.embed_vision.embedding_projection."},
    };
    for (const auto &[old_prefix, new_prefix] : aliases) {
        const std::string old_str(old_prefix);
        if (key.rfind(old_str, 0) == 0) {
            return std::string(new_prefix) + key.substr(old_str.size());
        }
    }
    return key;
}

std::vector<std::string> gemma4_unified_expected_parameter_names(const ConfigSpec &spec) {
    std::vector<std::string> keys;
    keys.push_back("model.language_model.embed_tokens.weight");
    for (size_t i = 0; i < spec.layers.size(); ++i) {
        const std::string prefix = "model.language_model.layers." + std::to_string(i) + ".";
        keys.push_back(prefix + "input_layernorm.weight");
        keys.push_back(prefix + "post_attention_layernorm.weight");
        keys.push_back(prefix + "pre_feedforward_layernorm.weight");
        keys.push_back(prefix + "post_feedforward_layernorm.weight");
        keys.push_back(prefix + "layer_scalar");
        keys.push_back(prefix + "self_attn.q_proj.weight");
        keys.push_back(prefix + "self_attn.k_proj.weight");
        if (!spec.layers[i].attention_k_eq_v) {
            keys.push_back(prefix + "self_attn.v_proj.weight");
        }
        keys.push_back(prefix + "self_attn.o_proj.weight");
        keys.push_back(prefix + "self_attn.q_norm.weight");
        keys.push_back(prefix + "self_attn.k_norm.weight");
        keys.push_back(prefix + "mlp.gate_proj.weight");
        keys.push_back(prefix + "mlp.up_proj.weight");
        keys.push_back(prefix + "mlp.down_proj.weight");
    }
    keys.push_back("model.language_model.norm.weight");
    if (spec.vision.enabled) {
        keys.push_back("model.vision_embedder.patch_ln1.weight");
        keys.push_back("model.vision_embedder.patch_ln1.bias");
        keys.push_back("model.vision_embedder.patch_dense.weight");
        keys.push_back("model.vision_embedder.patch_dense.bias");
        keys.push_back("model.vision_embedder.patch_ln2.weight");
        keys.push_back("model.vision_embedder.patch_ln2.bias");
        keys.push_back("model.vision_embedder.pos_embedding");
        keys.push_back("model.vision_embedder.pos_norm.weight");
        keys.push_back("model.vision_embedder.pos_norm.bias");
        keys.push_back("model.embed_vision.embedding_projection.weight");
    }
    if (spec.audio.enabled) {
        keys.push_back("model.embed_audio.embedding_projection.weight");
    }
    keys.push_back("lm_head.weight");
    return keys;
}

void gemma4_unified_validate_checkpoint_keys(const ConfigSpec &spec,
                                             const std::vector<std::string> &keys) {
    const auto expected_list = gemma4_unified_expected_parameter_names(spec);
    std::unordered_set<std::string> expected(expected_list.begin(), expected_list.end());
    std::vector<std::string> unexpected;
    for (const auto &raw_key : keys) {
        const std::string key = gemma4_unified_canonical_weight_name(raw_key);
        if (!expected.erase(key)) {
            unexpected.push_back(raw_key);
        }
    }
    if (!unexpected.empty()) {
        std::string message = "gemma4_unified checkpoint has unexpected keys:";
        for (const auto &key : unexpected) {
            message += " " + key;
        }
        throw std::runtime_error(message);
    }
    if (!expected.empty()) {
        std::string message = "gemma4_unified checkpoint is missing keys:";
        for (const auto &key : expected) {
            message += " " + key;
        }
        throw std::runtime_error(message);
    }
}

void gemma4_unified_prepare_pos_tables(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &pos_embedding,
                                       size_t posemb_size,
                                       size_t embed_dim,
                                       infinilm::runtime::Tensor &pos_x_table,
                                       infinilm::runtime::Tensor &pos_y_table) {
    runtime.assertOwnerThread();
    if (!pos_embedding || pos_embedding->device() != runtime.device() || pos_embedding->ndim() != 3
        || pos_embedding->size(0) != posemb_size || pos_embedding->size(1) != 2
        || pos_embedding->size(2) != embed_dim) {
        throw std::invalid_argument("gemma4_unified pos_embedding shape or device mismatch");
    }
    auto transposed = pos_embedding->permute({1, 0, 2})->contiguous(runtime);
    pos_x_table = transposed->narrow({{0, 0, 1}})->squeeze(0)->contiguous(runtime);
    pos_y_table = transposed->narrow({{0, 1, 1}})->squeeze(0)->contiguous(runtime);
}

} // namespace infinilm::models::gemma4_unified
