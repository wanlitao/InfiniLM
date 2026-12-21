#include "gemma4_unified_config.hpp"

#include "../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::gemma4_unified {
namespace {

size_t checked_positive(const nlohmann::json &json, const char *key) {
    if (!json.contains(key) || !json.at(key).is_number_integer()
        || json.at(key).is_boolean()) {
        throw std::invalid_argument(std::string("gemma4_unified requires integer config field '") + key + "'");
    }
    const int64_t value = json.at(key).get<int64_t>();
    if (value <= 0) {
        throw std::invalid_argument(std::string("gemma4_unified requires positive config field '") + key + "'");
    }
    return static_cast<size_t>(value);
}

size_t checked_nonnegative(const nlohmann::json &json, const char *key, size_t default_value) {
    if (!json.contains(key) || json.at(key).is_null()) {
        return default_value;
    }
    if (!json.at(key).is_number_integer() || json.at(key).is_boolean()) {
        throw std::invalid_argument(std::string("gemma4_unified config field '") + key + "' must be an integer");
    }
    const int64_t value = json.at(key).get<int64_t>();
    if (value < 0) {
        throw std::invalid_argument(std::string("gemma4_unified config field '") + key + "' must be nonnegative");
    }
    return static_cast<size_t>(value);
}

double checked_positive_double(const nlohmann::json &json, const char *key) {
    if (!json.contains(key) || !json.at(key).is_number()) {
        throw std::invalid_argument(std::string("gemma4_unified requires numeric config field '") + key + "'");
    }
    const double value = json.at(key).get<double>();
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string("gemma4_unified requires finite positive config field '") + key + "'");
    }
    return value;
}

bool read_bool(const nlohmann::json &json, const char *key, bool default_value) {
    if (!json.contains(key) || json.at(key).is_null()) {
        return default_value;
    }
    if (!json.at(key).is_boolean()) {
        throw std::invalid_argument(std::string("gemma4_unified config field '") + key + "' must be a boolean");
    }
    return json.at(key).get<bool>();
}

nlohmann::json normalize_rope_parameters(const nlohmann::json &text_config) {
    nlohmann::json rope_parameters;
    if (text_config.contains("rope_parameters") && text_config.at("rope_parameters").is_object()) {
        rope_parameters = text_config.at("rope_parameters");
    } else {
        rope_parameters = {
            {"sliding_attention", {{"rope_type", "default"}, {"rope_theta", 10000.0}}},
            {"full_attention",
             {{"rope_type", "proportional"}, {"partial_rotary_factor", 0.25}, {"rope_theta", 1000000.0}}},
        };
    }
    for (const char *layer_type : {"sliding_attention", "full_attention"}) {
        if (!rope_parameters.contains(layer_type) || !rope_parameters.at(layer_type).is_object()) {
            throw std::invalid_argument(std::string("gemma4_unified rope_parameters requires '") + layer_type + "'");
        }
    }
    return rope_parameters;
}

std::vector<std::string> normalize_layer_types(const nlohmann::json &text_config, size_t num_hidden_layers) {
    std::vector<std::string> layer_types;
    if (text_config.contains("layer_types") && !text_config.at("layer_types").is_null()) {
        if (!text_config.at("layer_types").is_array()) {
            throw std::invalid_argument("gemma4_unified layer_types must be an array");
        }
        layer_types = text_config.at("layer_types").get<std::vector<std::string>>();
    } else {
        layer_types.reserve(num_hidden_layers);
        for (size_t i = 0; i < num_hidden_layers; ++i) {
            layer_types.push_back((i + 1) % 6 == 0 ? "full_attention" : "sliding_attention");
        }
    }
    if (layer_types.size() != num_hidden_layers) {
        throw std::invalid_argument("gemma4_unified layer_types must match num_hidden_layers");
    }
    for (const auto &type : layer_types) {
        if (type != "sliding_attention" && type != "full_attention") {
            throw std::invalid_argument("gemma4_unified has unsupported layer_type '" + type + "'");
        }
    }
    if (!layer_types.empty() && layer_types.back() != "full_attention") {
        layer_types.back() = "full_attention";
    }
    return layer_types;
}

std::vector<std::pair<size_t, nlohmann::json>> read_per_layer_config(const nlohmann::json &text_config) {
    if (!text_config.contains("per_layer_config") || text_config.at("per_layer_config").is_null()) {
        return {};
    }
    if (!text_config.at("per_layer_config").is_object()) {
        throw std::invalid_argument("gemma4_unified per_layer_config must be an object");
    }
    std::vector<std::pair<size_t, nlohmann::json>> overrides;
    for (auto it = text_config.at("per_layer_config").begin(); it != text_config.at("per_layer_config").end(); ++it) {
        if (!it.value().is_object()) {
            throw std::invalid_argument("gemma4_unified per_layer_config entries must be objects");
        }
        size_t index = 0;
        try {
            index = static_cast<size_t>(std::stoull(it.key()));
        } catch (const std::exception &) {
            throw std::invalid_argument("gemma4_unified per_layer_config keys must be layer indices");
        }
        overrides.emplace_back(index, it.value());
    }
    return overrides;
}

RopeSpec parse_rope_spec(const nlohmann::json &rope_parameters, const std::string &layer_type, size_t head_dim) {
    const nlohmann::json &parameters = rope_parameters.at(layer_type);
    RopeSpec spec;
    spec.head_dim = head_dim;
    const std::string default_type = layer_type == "full_attention" ? "proportional" : "default";
    if (parameters.contains("rope_type") && parameters.at("rope_type").is_string()) {
        spec.rope_type = parameters.at("rope_type").get<std::string>();
    } else if (parameters.contains("type") && parameters.at("type").is_string()) {
        spec.rope_type = parameters.at("type").get<std::string>();
    } else {
        spec.rope_type = default_type;
    }
    if (spec.rope_type != "default" && spec.rope_type != "proportional") {
        throw std::invalid_argument("gemma4_unified unsupported rope_type '" + spec.rope_type + "'");
    }
    if (!parameters.contains("rope_theta") || !parameters.at("rope_theta").is_number()) {
        throw std::invalid_argument("gemma4_unified rope_parameters requires rope_theta");
    }
    spec.theta = parameters.at("rope_theta").get<double>();
    if (!std::isfinite(spec.theta) || spec.theta <= 0.0) {
        throw std::invalid_argument("gemma4_unified rope_theta must be finite and positive");
    }
    spec.partial_rotary_factor = parameters.value("partial_rotary_factor", 1.0);
    if (!std::isfinite(spec.partial_rotary_factor) || spec.partial_rotary_factor <= 0.0
        || spec.partial_rotary_factor > 1.0) {
        throw std::invalid_argument("gemma4_unified partial_rotary_factor must be in (0, 1]");
    }
    if (spec.rope_type == "proportional") {
        const double angles = spec.partial_rotary_factor * static_cast<double>(head_dim) / 2.0;
        const size_t active_pairs = static_cast<size_t>(std::floor(angles));
        if (active_pairs == 0 || active_pairs > head_dim / 2) {
            throw std::invalid_argument("gemma4_unified proportional RoPE has invalid active pair count");
        }
        spec.active_pairs = active_pairs;
        spec.rotary_dim = active_pairs * 2;
        // HF proportional RoPE builds a head_dim/2 length frequency table whose
        // trailing entries are zero, so the full head_dim participates in the
        // GPT-NeoX pair layout while only active_pairs rotate.
        spec.rotation_head_dim = head_dim;
    } else {
        spec.active_pairs = head_dim / 2;
        spec.rotary_dim = head_dim;
        spec.rotation_head_dim = head_dim;
    }
    return spec;
}

void copy_missing(const nlohmann::json &source, nlohmann::json &target, const char *key) {
    if (!target.contains(key) && source.contains(key) && !source.at(key).is_null()) {
        target[key] = source.at(key);
    }
}

} // namespace

std::shared_ptr<infinilm::config::ModelConfig>
create_gemma4_unified_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("gemma4_unified configuration is required");
    }
    nlohmann::json &config_json = model_config->get_config_json();
    if (!config_json.contains("model_type") || config_json.at("model_type") != "gemma4_unified") {
        throw std::runtime_error("infinilm::models::gemma4_unified::create_gemma4_unified_model_config: model_type is not gemma4_unified");
    }
    if (!config_json.contains("text_config") || !config_json.at("text_config").is_object()) {
        throw std::invalid_argument("gemma4_unified requires a text_config object");
    }
    const nlohmann::json &text_config = config_json.at("text_config");

    const size_t hidden_size = checked_positive(text_config, "hidden_size");
    const size_t intermediate_size = checked_positive(text_config, "intermediate_size");
    const size_t vocab_size = checked_positive(text_config, "vocab_size");
    const size_t num_hidden_layers = checked_positive(text_config, "num_hidden_layers");
    const size_t num_attention_heads = checked_positive(text_config, "num_attention_heads");
    const size_t num_key_value_heads = checked_positive(text_config, "num_key_value_heads");
    const size_t head_dim = checked_positive(text_config, "head_dim");
    const size_t max_position_embeddings = checked_positive(text_config, "max_position_embeddings");
    const double rms_norm_eps = checked_positive_double(text_config, "rms_norm_eps");
    if (num_attention_heads % num_key_value_heads != 0 || head_dim < 2 || head_dim % 2 != 0) {
        throw std::invalid_argument("gemma4_unified attention geometry is invalid");
    }
    if (checked_nonnegative(text_config, "hidden_size_per_layer_input", 0) != 0) {
        throw std::invalid_argument("gemma4_unified does not support per-layer input embeddings");
    }
    if (read_bool(text_config, "use_double_wide_mlp", false)) {
        throw std::invalid_argument("gemma4_unified does not support double-wide MLP");
    }
    if (read_bool(text_config, "enable_moe_block", false)
        || (text_config.contains("num_experts") && text_config.at("num_experts").is_number_integer()
            && text_config.at("num_experts").get<int64_t>() > 0)) {
        throw std::invalid_argument("gemma4_unified is a dense encoder-free model; MoE blocks are unsupported");
    }
    if (checked_nonnegative(text_config, "num_kv_shared_layers", 0) != 0) {
        throw std::invalid_argument("gemma4_unified KV sharing across layers is unsupported");
    }
    const bool attention_bias = read_bool(text_config, "attention_bias", false);
    if (attention_bias) {
        throw std::invalid_argument("gemma4_unified official checkpoints do not declare attention bias");
    }
    const bool attention_k_eq_v = read_bool(text_config, "attention_k_eq_v", false);
    const size_t sliding_window = checked_positive(text_config, "sliding_window");
    const std::string hidden_activation = text_config.value("hidden_activation", "gelu_pytorch_tanh");
    if (hidden_activation != "gelu_pytorch_tanh" && hidden_activation != "gelu_tanh") {
        throw std::invalid_argument("gemma4_unified requires gelu_pytorch_tanh activation");
    }
    std::optional<double> softcapping;
    if (text_config.contains("final_logit_softcapping") && !text_config.at("final_logit_softcapping").is_null()) {
        if (!text_config.at("final_logit_softcapping").is_number()) {
            throw std::invalid_argument("gemma4_unified final_logit_softcapping must be numeric");
        }
        const double value = text_config.at("final_logit_softcapping").get<double>();
        if (!std::isfinite(value) || value <= 0.0) {
            throw std::invalid_argument("gemma4_unified final_logit_softcapping must be finite and positive");
        }
        softcapping = value;
    }
    const std::string use_bidirectional_attention = text_config.value("use_bidirectional_attention", std::string("vision"));
    if (use_bidirectional_attention != "vision") {
        throw std::invalid_argument("gemma4_unified only supports use_bidirectional_attention='vision'");
    }

    if (!config_json.contains("dtype")) {
        if (config_json.contains("torch_dtype") && config_json.at("torch_dtype").is_string()) {
            config_json["dtype"] = config_json.at("torch_dtype");
        } else if (text_config.contains("dtype") && text_config.at("dtype").is_string()) {
            config_json["dtype"] = text_config.at("dtype");
        } else if (text_config.contains("torch_dtype") && text_config.at("torch_dtype").is_string()) {
            config_json["dtype"] = text_config.at("torch_dtype");
        }
    }
    if (!config_json.contains("dtype")) {
        throw std::invalid_argument("gemma4_unified config requires a dtype");
    }

    const auto layer_types = normalize_layer_types(text_config, num_hidden_layers);
    const nlohmann::json rope_parameters = normalize_rope_parameters(text_config);
    const auto per_layer_overrides = read_per_layer_config(text_config);
    const bool has_global_head_dim = text_config.contains("global_head_dim") && !text_config.at("global_head_dim").is_null();
    const bool has_global_kv_heads = text_config.contains("num_global_key_value_heads")
                                     && !text_config.at("num_global_key_value_heads").is_null();
    const size_t global_head_dim = has_global_head_dim ? checked_positive(text_config, "global_head_dim") : head_dim;
    const size_t num_global_kv_heads = has_global_kv_heads ? checked_positive(text_config, "num_global_key_value_heads") : num_key_value_heads;

    ConfigSpec spec;
    spec.hidden_size = hidden_size;
    spec.intermediate_size = intermediate_size;
    spec.vocab_size = vocab_size;
    spec.num_hidden_layers = num_hidden_layers;
    spec.num_attention_heads = num_attention_heads;
    spec.default_head_dim = head_dim;
    spec.default_num_key_value_heads = num_key_value_heads;
    spec.max_position_embeddings = max_position_embeddings;
    spec.sliding_window = sliding_window;
    spec.rms_norm_eps = rms_norm_eps;
    spec.attention_bias = attention_bias;
    spec.use_bidirectional_attention_vision = true;
    spec.hidden_activation = hidden_activation;
    spec.final_logit_softcapping = softcapping;

    const bool tie_word_embeddings =
        config_json.contains("tie_word_embeddings") && config_json.at("tie_word_embeddings").is_boolean()
            ? config_json.at("tie_word_embeddings").get<bool>()
            : read_bool(text_config, "tie_word_embeddings", true);
    spec.tie_word_embeddings = tie_word_embeddings;

    spec.image_token_id = checked_nonnegative(config_json, "image_token_id", 258880);
    spec.audio_token_id = checked_nonnegative(config_json, "audio_token_id", 258881);

    nlohmann::json normalized_layers = nlohmann::json::array();
    spec.layers.reserve(num_hidden_layers);
    for (size_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        const bool is_sliding = layer_types[layer_idx] == "sliding_attention";
        size_t layer_head_dim = is_sliding ? head_dim : (has_global_head_dim ? global_head_dim : head_dim);
        size_t layer_kv_heads = is_sliding ? num_key_value_heads
                                            : (attention_k_eq_v && has_global_kv_heads ? num_global_kv_heads : num_key_value_heads);
        for (const auto &[index, override_json] : per_layer_overrides) {
            if (index == layer_idx) {
                if (override_json.contains("head_dim")) {
                    layer_head_dim = checked_positive(override_json, "head_dim");
                }
                if (override_json.contains("num_key_value_heads")) {
                    layer_kv_heads = checked_positive(override_json, "num_key_value_heads");
                }
            }
        }
        if (layer_head_dim < 2 || layer_head_dim % 2 != 0 || layer_kv_heads == 0
            || num_attention_heads % layer_kv_heads != 0) {
            throw std::invalid_argument("gemma4_unified layer " + std::to_string(layer_idx) + " attention geometry is invalid");
        }
        LayerAttentionSpec layer;
        layer.type = is_sliding ? LayerType::kSliding : LayerType::kFull;
        layer.head_dim = layer_head_dim;
        layer.num_key_value_heads = layer_kv_heads;
        layer.attention_k_eq_v = attention_k_eq_v && !is_sliding;
        layer.sliding_window = is_sliding ? sliding_window : 0;
        layer.rope = parse_rope_spec(rope_parameters,
                                     is_sliding ? "sliding_attention" : "full_attention",
                                     layer_head_dim);
        spec.layers.push_back(layer);
        normalized_layers.push_back({
            {"layer_type", is_sliding ? "sliding_attention" : "full_attention"},
            {"head_dim", layer.head_dim},
            {"num_key_value_heads", layer.num_key_value_heads},
            {"attention_k_eq_v", layer.attention_k_eq_v},
            {"sliding_window", layer.sliding_window},
            {"rope_type", layer.rope.rope_type},
            {"rope_theta", layer.rope.theta},
            {"partial_rotary_factor", layer.rope.partial_rotary_factor},
            {"active_pairs", layer.rope.active_pairs},
            {"rotary_dim", layer.rope.rotary_dim},
            {"rotation_head_dim", layer.rope.rotation_head_dim},
        });
    }

    VisionSpec vision;
    if (config_json.contains("vision_config") && !config_json.at("vision_config").is_null()) {
        if (!config_json.at("vision_config").is_object()) {
            throw std::invalid_argument("gemma4_unified vision_config must be an object");
        }
        const nlohmann::json &vision_json = config_json.at("vision_config");
        vision.enabled = true;
        vision.patch_size = checked_nonnegative(vision_json, "patch_size", 16);
        vision.pooling_kernel_size = checked_nonnegative(vision_json, "pooling_kernel_size", 3);
        vision.model_patch_size = vision.patch_size * vision.pooling_kernel_size;
        if (vision.patch_size == 0 || vision.pooling_kernel_size == 0) {
            throw std::invalid_argument("gemma4_unified vision patch geometry must be positive");
        }
        if (vision_json.contains("model_patch_size") && !vision_json.at("model_patch_size").is_null()) {
            const size_t model_patch_size = checked_positive(vision_json, "model_patch_size");
            if (model_patch_size != vision.model_patch_size) {
                throw std::invalid_argument("gemma4_unified model_patch_size must equal patch_size * pooling_kernel_size");
            }
        }
        vision.in_channels = checked_nonnegative(vision_json, "in_channels", 3);
        if (vision.in_channels == 0) {
            throw std::invalid_argument("gemma4_unified vision requires positive in_channels");
        }
        vision.patch_dim = vision.model_patch_size * vision.model_patch_size * vision.in_channels;
        vision.mm_embed_dim = checked_nonnegative(vision_json, "mm_embed_dim", hidden_size);
        vision.mm_posemb_size = checked_positive(vision_json, "mm_posemb_size");
        vision.output_proj_dims = checked_nonnegative(vision_json, "output_proj_dims", vision.mm_embed_dim);
        vision.num_soft_tokens = checked_nonnegative(vision_json, "num_soft_tokens", 280);
        const double vision_eps = vision_json.contains("rms_norm_eps") && vision_json.at("rms_norm_eps").is_number()
                                      ? vision_json.at("rms_norm_eps").get<double>()
                                      : rms_norm_eps;
        if (!std::isfinite(vision_eps) || vision_eps <= 0.0) {
            throw std::invalid_argument("gemma4_unified vision rms_norm_eps is invalid");
        }
        vision.rms_norm_eps = vision_eps;
        if (vision.mm_embed_dim == 0 || vision.output_proj_dims != vision.mm_embed_dim) {
            throw std::invalid_argument("gemma4_unified vision projection dimensions must match mm_embed_dim");
        }
    }

    AudioSpec audio;
    if (config_json.contains("audio_config") && !config_json.at("audio_config").is_null()) {
        if (!config_json.at("audio_config").is_object()) {
            throw std::invalid_argument("gemma4_unified audio_config must be an object");
        }
        const nlohmann::json &audio_json = config_json.at("audio_config");
        audio.enabled = true;
        audio.audio_embed_dim = checked_positive(audio_json, "audio_embed_dim");
        audio.output_proj_dims = audio.audio_embed_dim;
        const double audio_eps = audio_json.contains("rms_norm_eps") && audio_json.at("rms_norm_eps").is_number()
                                     ? audio_json.at("rms_norm_eps").get<double>()
                                     : rms_norm_eps;
        if (!std::isfinite(audio_eps) || audio_eps <= 0.0) {
            throw std::invalid_argument("gemma4_unified audio rms_norm_eps is invalid");
        }
        audio.rms_norm_eps = audio_eps;
    }

    spec.vision = vision;
    spec.audio = audio;

    // Expose the text fields at top level for generic ModelConfig consumers.
    copy_missing(text_config, config_json, "hidden_size");
    copy_missing(text_config, config_json, "intermediate_size");
    copy_missing(text_config, config_json, "vocab_size");
    copy_missing(text_config, config_json, "num_hidden_layers");
    copy_missing(text_config, config_json, "num_attention_heads");
    copy_missing(text_config, config_json, "num_key_value_heads");
    copy_missing(text_config, config_json, "head_dim");
    copy_missing(text_config, config_json, "max_position_embeddings");
    copy_missing(text_config, config_json, "rms_norm_eps");
    copy_missing(text_config, config_json, "sliding_window");
    copy_missing(text_config, config_json, "attention_bias");
    copy_missing(text_config, config_json, "hidden_activation");
    config_json["infinilm_gemma4_unified_layers"] = std::move(normalized_layers);
    if (vision.enabled) {
        config_json["infinilm_gemma4_unified_vision"] = {
            {"patch_size", vision.patch_size},
            {"pooling_kernel_size", vision.pooling_kernel_size},
            {"model_patch_size", vision.model_patch_size},
            {"in_channels", vision.in_channels},
            {"patch_dim", vision.patch_dim},
            {"mm_embed_dim", vision.mm_embed_dim},
            {"mm_posemb_size", vision.mm_posemb_size},
            {"output_proj_dims", vision.output_proj_dims},
            {"num_soft_tokens", vision.num_soft_tokens},
            {"rms_norm_eps", vision.rms_norm_eps},
        };
    }
    if (audio.enabled) {
        config_json["infinilm_gemma4_unified_audio"] = {
            {"audio_embed_dim", audio.audio_embed_dim},
            {"output_proj_dims", audio.output_proj_dims},
            {"rms_norm_eps", audio.rms_norm_eps},
        };
    }
    config_json["infinilm_gemma4_unified_spec"] = {
        {"hidden_size", spec.hidden_size},
        {"intermediate_size", spec.intermediate_size},
        {"vocab_size", spec.vocab_size},
        {"num_hidden_layers", spec.num_hidden_layers},
        {"num_attention_heads", spec.num_attention_heads},
        {"max_position_embeddings", spec.max_position_embeddings},
        {"sliding_window", spec.sliding_window},
        {"rms_norm_eps", spec.rms_norm_eps},
        {"tie_word_embeddings", spec.tie_word_embeddings},
        {"use_bidirectional_attention_vision", spec.use_bidirectional_attention_vision},
        {"hidden_activation", spec.hidden_activation},
        {"image_token_id", spec.image_token_id},
        {"audio_token_id", spec.audio_token_id},
    };
    if (spec.final_logit_softcapping.has_value()) {
        config_json["infinilm_gemma4_unified_spec"]["final_logit_softcapping"] = *spec.final_logit_softcapping;
    }
    return model_config;
}

ConfigSpec load_gemma4_unified_config(const infinilm::config::ModelConfig &model_config) {
    const nlohmann::json &json = model_config.get_config_json();
    if (!json.contains("infinilm_gemma4_unified_spec")) {
        throw std::runtime_error("gemma4_unified configuration was not normalized");
    }
    const nlohmann::json &spec_json = json.at("infinilm_gemma4_unified_spec");
    ConfigSpec spec;
    spec.hidden_size = spec_json.at("hidden_size").get<size_t>();
    spec.intermediate_size = spec_json.at("intermediate_size").get<size_t>();
    spec.vocab_size = spec_json.at("vocab_size").get<size_t>();
    spec.num_hidden_layers = spec_json.at("num_hidden_layers").get<size_t>();
    spec.num_attention_heads = spec_json.at("num_attention_heads").get<size_t>();
    spec.max_position_embeddings = spec_json.at("max_position_embeddings").get<size_t>();
    spec.sliding_window = spec_json.at("sliding_window").get<size_t>();
    spec.rms_norm_eps = spec_json.at("rms_norm_eps").get<double>();
    spec.tie_word_embeddings = spec_json.at("tie_word_embeddings").get<bool>();
    spec.use_bidirectional_attention_vision = spec_json.at("use_bidirectional_attention_vision").get<bool>();
    spec.hidden_activation = spec_json.at("hidden_activation").get<std::string>();
    spec.image_token_id = spec_json.at("image_token_id").get<size_t>();
    spec.audio_token_id = spec_json.at("audio_token_id").get<size_t>();
    if (spec_json.contains("final_logit_softcapping")) {
        spec.final_logit_softcapping = spec_json.at("final_logit_softcapping").get<double>();
    }
    const nlohmann::json &layers_json = json.at("infinilm_gemma4_unified_layers");
    spec.layers.clear();
    spec.layers.reserve(layers_json.size());
    for (const auto &layer_json : layers_json) {
        LayerAttentionSpec layer;
        const std::string layer_type = layer_json.at("layer_type").get<std::string>();
        layer.type = layer_type == "sliding_attention" ? LayerType::kSliding : LayerType::kFull;
        layer.head_dim = layer_json.at("head_dim").get<size_t>();
        layer.num_key_value_heads = layer_json.at("num_key_value_heads").get<size_t>();
        layer.attention_k_eq_v = layer_json.at("attention_k_eq_v").get<bool>();
        layer.sliding_window = layer_json.at("sliding_window").get<size_t>();
        layer.rope.head_dim = layer.head_dim;
        layer.rope.rope_type = layer_json.at("rope_type").get<std::string>();
        layer.rope.theta = layer_json.at("rope_theta").get<double>();
        layer.rope.partial_rotary_factor = layer_json.at("partial_rotary_factor").get<double>();
        layer.rope.active_pairs = layer_json.at("active_pairs").get<size_t>();
        layer.rope.rotary_dim = layer_json.at("rotary_dim").get<size_t>();
        layer.rope.rotation_head_dim = layer_json.at("rotation_head_dim").get<size_t>();
        spec.layers.push_back(layer);
    }
    if (spec.layers.size() != spec.num_hidden_layers) {
        throw std::runtime_error("gemma4_unified normalized layer count mismatch");
    }
    if (json.contains("infinilm_gemma4_unified_vision")) {
        const auto &vision_json = json.at("infinilm_gemma4_unified_vision");
        spec.vision.enabled = true;
        spec.vision.patch_size = vision_json.at("patch_size").get<size_t>();
        spec.vision.pooling_kernel_size = vision_json.at("pooling_kernel_size").get<size_t>();
        spec.vision.model_patch_size = vision_json.at("model_patch_size").get<size_t>();
        spec.vision.in_channels = vision_json.at("in_channels").get<size_t>();
        spec.vision.patch_dim = vision_json.at("patch_dim").get<size_t>();
        spec.vision.mm_embed_dim = vision_json.at("mm_embed_dim").get<size_t>();
        spec.vision.mm_posemb_size = vision_json.at("mm_posemb_size").get<size_t>();
        spec.vision.output_proj_dims = vision_json.at("output_proj_dims").get<size_t>();
        spec.vision.num_soft_tokens = vision_json.at("num_soft_tokens").get<size_t>();
        spec.vision.rms_norm_eps = vision_json.at("rms_norm_eps").get<double>();
    }
    if (json.contains("infinilm_gemma4_unified_audio")) {
        const auto &audio_json = json.at("infinilm_gemma4_unified_audio");
        spec.audio.enabled = true;
        spec.audio.audio_embed_dim = audio_json.at("audio_embed_dim").get<size_t>();
        spec.audio.output_proj_dims = audio_json.at("output_proj_dims").get<size_t>();
        spec.audio.rms_norm_eps = audio_json.at("rms_norm_eps").get<double>();
    }
    return spec;
}

bool is_gemma4_unified_config(const infinilm::config::ModelConfig &model_config) {
    const auto &json = model_config.get_config_json();
    return json.contains("infinilm_gemma4_unified_spec");
}

std::vector<int64_t> gemma4_unified_window_size(const LayerAttentionSpec &layer) {
    if (layer.type == LayerType::kSliding) {
        if (layer.sliding_window == 0
            || layer.sliding_window - 1 > static_cast<size_t>(std::numeric_limits<int>::max() - 127LL)) {
            throw std::invalid_argument("gemma4_unified sliding window is out of range");
        }
        return {static_cast<int64_t>(layer.sliding_window) - 1, 0};
    }
    return {-1, -1};
}

} // namespace infinilm::models::gemma4_unified
