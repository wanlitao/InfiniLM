#include "gemma4_unified_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../models/models_registry.hpp"
#include "../../parallel/topology.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

std::vector<int64_t> read_int_metadata(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &tensor,
                                       const char *name) {
    if (!tensor || !tensor->is_contiguous()) {
        throw std::invalid_argument(std::string("gemma4_unified ") + name + " must be contiguous");
    }
    if (tensor->dtype() != infinilm::runtime::DataType::kInt32
        && tensor->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument(std::string("gemma4_unified ") + name + " must be int32 or int64");
    }
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    std::vector<uint8_t> bytes(tensor->nbytes());
    if (tensor->device() == cpu) {
        std::memcpy(bytes.data(), tensor->data(), tensor->nbytes());
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(bytes.data(), tensor->data(), tensor->nbytes());
        runtime.syncStream();
    } else {
        throw std::invalid_argument(std::string("gemma4_unified ") + name + " belongs to another device");
    }
    std::vector<int64_t> values(tensor->numel());
    if (tensor->dtype() == infinilm::runtime::DataType::kInt64) {
        std::memcpy(values.data(), bytes.data(), bytes.size());
    } else {
        const auto *narrow = reinterpret_cast<const int32_t *>(bytes.data());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<int64_t>(narrow[i]);
        }
    }
    return values;
}

void check_spans_disjoint(const std::vector<size_t> &spans, const char *name) {
    std::vector<std::pair<size_t, size_t>> pairs;
    for (size_t i = 0; i + 1 < spans.size(); i += 2) {
        if (spans[i] >= spans[i + 1]) {
            throw std::invalid_argument(std::string("gemma4_unified invalid ") + name + " span");
        }
        pairs.emplace_back(spans[i], spans[i + 1]);
    }
    std::sort(pairs.begin(), pairs.end());
    for (size_t i = 1; i < pairs.size(); ++i) {
        if (pairs[i].first < pairs[i - 1].second) {
            throw std::invalid_argument(std::string("gemma4_unified overlapping ") + name + " spans");
        }
    }
}

} // namespace

std::vector<infinilm::runtime::Tensor> gemma4_unified_allocate_kv_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank,
    const cache::CacheConfig *cache_config,
    const ConfigSpec &spec,
    const infinilm::runtime::DataType &kv_dtype,
    backends::AttentionBackend attention_backend) {
    if (cache_config == nullptr) {
        return {};
    }
    cache::validate_backend_cache_config(cache_config, attention_backend);
    cache::validate_cache_runtime(runtime, rank);
    const parallel::Topology topology(static_cast<size_t>(rank.tp_size), rank.pp_size, rank.pp_stage);
    const auto [local_begin, local_end] = topology.layer_range(spec.num_hidden_layers);
    std::vector<infinilm::runtime::Tensor> kv_cache_vec(spec.num_hidden_layers);
    try {
        if (attention_backend == backends::AttentionBackend::STATIC_ATTN) {
            const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
            if (!static_config) {
                throw std::invalid_argument("gemma4_unified static attention requires StaticKVCacheConfig");
            }
            for (size_t layer_idx = local_begin; layer_idx < local_end; ++layer_idx) {
                const auto &layer = spec.layers.at(layer_idx);
                kv_cache_vec[layer_idx] = cache::StaticKVCache::create_layer_kv_cache(
                    runtime, rank, layer.head_dim, layer.head_dim,
                    layer.num_key_value_heads, layer.num_key_value_heads,
                    spec.max_position_embeddings, kv_dtype, *static_config);
            }
        } else if (attention_backend == backends::AttentionBackend::PAGED_ATTN
                   || attention_backend == backends::AttentionBackend::FLASH_ATTN) {
            const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
            if (!paged_config) {
                throw std::invalid_argument("gemma4_unified paged attention requires PagedKVCacheConfig");
            }
            for (size_t layer_idx = local_begin; layer_idx < local_end; ++layer_idx) {
                const auto &layer = spec.layers.at(layer_idx);
                kv_cache_vec[layer_idx] = cache::PagedKVCache::create_layer_kv_cache(
                    runtime, rank, layer.head_dim, layer.head_dim,
                    layer.num_key_value_heads, layer.num_key_value_heads,
                    kv_dtype, *paged_config);
            }
            runtime.syncStream();
        } else {
            throw std::invalid_argument("gemma4_unified has unsupported attention backend");
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
    return kv_cache_vec;
}

Gemma4UnifiedModel::Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                       const engine::distributed::RankInfo &rank,
                                       backends::AttentionBackend attention_backend,
                                       const layers::moe::EPConfig &ep)
    : model_config_(model_config), device_(runtime.device()) {
    models::validate_runtime_construction(model_config, runtime, rank);
    spec_ = load_gemma4_unified_config(*model_config);
    dtype_ = model_config->get_dtype();
    try {
        const auto dtype = dtype_;
        language_model_ = std::make_shared<Gemma4UnifiedTextModel>(
            runtime, model_config, rank, attention_backend, ep);
        this->bind_child("language_model", language_model_);
        if (spec_.vision.enabled) {
            vision_patch_embedder_ = std::make_shared<Gemma4UnifiedVisionPatchEmbedder>(
                runtime, spec_, dtype);
            this->bind_child("vision_embedder", vision_patch_embedder_);
            vision_projection_ = std::make_shared<Gemma4UnifiedVisionProjection>(
                runtime, spec_, dtype);
            this->bind_child("embed_vision", vision_projection_);
        }
        if (spec_.audio.enabled) {
            audio_projection_ = std::make_shared<Gemma4UnifiedAudioProjection>(
                runtime, spec_, dtype);
            this->bind_child("embed_audio", audio_projection_);
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

void Gemma4UnifiedModel::apply_image_embeddings(
    infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    size_t total_tokens,
    std::vector<size_t> &visual_spans) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.pixel_values.has_value() || input.pixel_values->empty()) {
        return;
    }
    if (!spec_.vision.enabled || !vision_patch_embedder_ || !vision_projection_) {
        throw std::runtime_error("gemma4_unified received pixel_values without a vision config");
    }
    if (!input.image_bound.has_value() || !input.image_req_ids.has_value()
        || !input.image_position_ids.has_value()) {
        throw std::runtime_error("gemma4_unified image input requires image_bound, image_req_ids and image_position_ids");
    }
    const auto &pixel_values = input.pixel_values.value();
    const auto &image_bound = input.image_bound.value();
    const auto &image_position_ids = input.image_position_ids.value();
    const auto &image_req_ids = input.image_req_ids.value();
    if (pixel_values.size() != image_bound.size() || pixel_values.size() != image_position_ids.size()
        || pixel_values.size() != image_req_ids.size()) {
        throw std::runtime_error("gemma4_unified image metadata count mismatch");
    }
    std::vector<int64_t> offsets;
    if (input.input_offsets.has_value()) {
        offsets = read_int_metadata(runtime, input.input_offsets.value(), "input_offsets");
    } else {
        offsets = {0, static_cast<int64_t>(total_tokens)};
    }
    for (size_t image_idx = 0; image_idx < pixel_values.size(); ++image_idx) {
        const size_t req_id = image_req_ids.at(image_idx);
        if (req_id + 1 >= offsets.size()) {
            throw std::runtime_error("gemma4_unified image request id is out of range");
        }
        const auto bounds = read_int_metadata(runtime, image_bound.at(image_idx), "image_bound");
        if (bounds.size() != 2 || bounds[0] < 0 || bounds[1] <= bounds[0]) {
            throw std::runtime_error("gemma4_unified invalid image_bound");
        }
        const auto positions = image_position_ids.at(image_idx);
        if (!positions || positions->ndim() != 2 || positions->size(1) != 2
            || positions->device() != runtime.device()) {
            throw std::runtime_error("gemma4_unified image_position_ids must be [num_patches, 2] on device");
        }
        const auto pixel = pixel_values.at(image_idx);
        if (!pixel || pixel->ndim() != 2 || pixel->size(0) != positions->size(0)
            || pixel->size(1) != spec_.vision.patch_dim || pixel->device() != runtime.device()) {
            throw std::runtime_error("gemma4_unified pixel_values shape mismatch");
        }
        auto pos_x = positions->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
        auto pos_y = positions->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);
        auto encoded = vision_patch_embedder_->forward(runtime, pixel, pos_x, pos_y);
        auto features = vision_projection_->forward(runtime, encoded);
        const size_t span_len = static_cast<size_t>(bounds[1] - bounds[0]);
        if (features->size(0) != span_len) {
            throw std::runtime_error("gemma4_unified image feature count does not match image token span");
        }
        const size_t packed_start = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bounds[0]);
        const size_t packed_end = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bounds[1]);
        if (packed_end > total_tokens) {
            throw std::runtime_error("gemma4_unified image span is out of packed range");
        }
        auto destination = inputs_embeds->view({total_tokens, spec_.hidden_size})
                               ->narrow({{0, packed_start, span_len}});
        destination->copy_from(runtime, features);
        visual_spans.push_back(packed_start);
        visual_spans.push_back(packed_end);
    }
}

void Gemma4UnifiedModel::apply_audio_embeddings(
    infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    size_t total_tokens,
    std::vector<size_t> &audio_spans) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_features.has_value() || input.input_features->empty()) {
        return;
    }
    if (!spec_.audio.enabled || !audio_projection_) {
        throw std::runtime_error("gemma4_unified received audio features without an audio config");
    }
    if (!input.audio_bound.has_value() || !input.audio_req_ids.has_value()) {
        throw std::runtime_error("gemma4_unified audio input requires audio_bound and audio_req_ids");
    }
    const auto &input_features = input.input_features.value();
    const auto &audio_bound = input.audio_bound.value();
    const auto &audio_req_ids = input.audio_req_ids.value();
    if (input_features.size() != audio_bound.size() || input_features.size() != audio_req_ids.size()) {
        throw std::runtime_error("gemma4_unified audio metadata count mismatch");
    }
    std::vector<int64_t> offsets;
    if (input.input_offsets.has_value()) {
        offsets = read_int_metadata(runtime, input.input_offsets.value(), "input_offsets");
    } else {
        offsets = {0, static_cast<int64_t>(total_tokens)};
    }
    for (size_t audio_idx = 0; audio_idx < input_features.size(); ++audio_idx) {
        const size_t req_id = audio_req_ids.at(audio_idx);
        if (req_id + 1 >= offsets.size()) {
            throw std::runtime_error("gemma4_unified audio request id is out of range");
        }
        const auto bounds = read_int_metadata(runtime, audio_bound.at(audio_idx), "audio_bound");
        if (bounds.size() != 2 || bounds[0] < 0 || bounds[1] <= bounds[0]) {
            throw std::runtime_error("gemma4_unified invalid audio_bound");
        }
        const auto features_input = input_features.at(audio_idx);
        if (!features_input || features_input->ndim() != 2
            || features_input->size(1) != spec_.audio.audio_embed_dim
            || features_input->device() != runtime.device()) {
            throw std::runtime_error("gemma4_unified input_features shape mismatch");
        }
        auto features = audio_projection_->forward(runtime, features_input);
        const size_t span_len = static_cast<size_t>(bounds[1] - bounds[0]);
        if (features->size(0) != span_len) {
            throw std::runtime_error("gemma4_unified audio feature count does not match audio token span");
        }
        const size_t packed_start = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bounds[0]);
        const size_t packed_end = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bounds[1]);
        if (packed_end > total_tokens) {
            throw std::runtime_error("gemma4_unified audio span is out of packed range");
        }
        auto destination = inputs_embeds->view({total_tokens, spec_.hidden_size})
                               ->narrow({{0, packed_start, span_len}});
        destination->copy_from(runtime, features);
        audio_spans.push_back(packed_start);
        audio_spans.push_back(packed_end);
    }
}

namespace {

// HF `get_block_sequence_ids_for_mask` groups contiguous vision tokens
// (mm_token_type_ids == 1/2) into one bidirectional block. Merge adjacent
// image spans so the sliding mask matches that grouping.
std::vector<std::pair<size_t, size_t>> merge_visual_spans(const std::vector<size_t> &visual_spans) {
    std::vector<std::pair<size_t, size_t>> merged;
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t i = 0; i + 1 < visual_spans.size(); i += 2) {
        ranges.emplace_back(visual_spans[i], visual_spans[i + 1]);
    }
    std::sort(ranges.begin(), ranges.end());
    for (const auto &range : ranges) {
        if (!merged.empty() && range.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, range.second);
        } else {
            merged.push_back(range);
        }
    }
    return merged;
}

// Build the additive attention bias directly in the target dtype on host.
// Allowed positions are:
//   (i - sliding_window < j <= i) OR (i and j in the same merged visual span)
// which is HF `AND(sliding_window, OR(causal, blockwise))` for the sliding
// layers used by `create_masks_for_vision_model`. Writing the host buffer in
// the final dtype avoids the device `Cast` operator (Mars has no Cast provider).
template <typename T>
std::vector<T> build_visual_bias_values(
    size_t seq_len,
    size_t sliding_window,
    const std::vector<std::pair<size_t, size_t>> &spans,
    T blocked_value) {
    std::vector<T> mask(seq_len * seq_len, blocked_value);
    for (size_t qi = 0; qi < seq_len; ++qi) {
        T *row = mask.data() + qi * seq_len;
        const size_t first = qi + 1 > sliding_window ? qi + 1 - sliding_window : 0;
        std::fill(row + first, row + qi + 1, T{0});
        for (const auto &[start, end] : spans) {
            if (qi < start) {
                break;
            }
            if (qi < end) {
                std::fill(row + qi + 1, row + end, T{0});
                break;
            }
        }
    }
    return mask;
}

} // namespace

void Gemma4UnifiedModel::build_visual_attention_bias(
    infinilm::global_state::ForwardContext &forward_context,
    size_t seq_len,
    const std::vector<size_t> &visual_spans) const {
    auto &runtime = forward_context.require_runtime();
    if (visual_spans.empty()) {
        return;
    }
    if (!spec_.use_bidirectional_attention_vision || spec_.sliding_window == 0) {
        return;
    }
    if (seq_len == 0 || seq_len > 32768) {
        throw std::invalid_argument("gemma4_unified visual attention bias sequence length is unsupported");
    }
    const auto spans = merge_visual_spans(visual_spans);
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto device_bias = infinilm::runtime::Tensor::empty(runtime, {seq_len, seq_len}, dtype_);
    if (dtype_ == infinilm::runtime::DataType::kFloat32) {
        auto mask = build_visual_bias_values<float>(
            seq_len, spec_.sliding_window, spans, -std::numeric_limits<float>::infinity());
        auto host = infinilm::runtime::Tensor::from_blob(
            mask.data(), {seq_len, seq_len}, infinilm::runtime::DataType::kFloat32, cpu);
        device_bias->copy_from(runtime, host);
        runtime.syncStream();
    } else if (dtype_ == infinilm::runtime::DataType::kBFloat16) {
        // -inf in bfloat16 is 0xFF80; zero is 0x0000.
        auto mask = build_visual_bias_values<uint16_t>(
            seq_len, spec_.sliding_window, spans, uint16_t{0xFF80});
        auto host = infinilm::runtime::Tensor::from_blob(
            mask.data(), {seq_len, seq_len}, infinilm::runtime::DataType::kBFloat16, cpu);
        device_bias->copy_from(runtime, host);
        runtime.syncStream();
    } else if (dtype_ == infinilm::runtime::DataType::kFloat16) {
        // -inf in float16 is 0xFC00; zero is 0x0000.
        auto mask = build_visual_bias_values<uint16_t>(
            seq_len, spec_.sliding_window, spans, uint16_t{0xFC00});
        auto host = infinilm::runtime::Tensor::from_blob(
            mask.data(), {seq_len, seq_len}, infinilm::runtime::DataType::kFloat16, cpu);
        device_bias->copy_from(runtime, host);
        runtime.syncStream();
    } else {
        throw std::invalid_argument("gemma4_unified visual attention bias dtype is unsupported");
    }
    forward_context.attn_metadata.multimodal_attention_bias = std::move(device_bias);
}

infinilm::runtime::Tensor Gemma4UnifiedModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("gemma4_unified model requires input_ids and position_ids");
    }
    if (!language_model_->is_first_stage()) {
        return language_model_->forward(input, forward_context);
    }
    forward_context.attn_metadata.multimodal_attention_bias.reset();
    auto inputs_embeds = language_model_->embed_tokens(input.input_ids.value(), forward_context);
    if (inputs_embeds->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified embeddings must stay on the runtime device");
    }
    const size_t total_tokens = inputs_embeds->numel() / spec_.hidden_size;
    std::vector<size_t> visual_spans;
    std::vector<size_t> audio_spans;
    apply_image_embeddings(inputs_embeds, input, forward_context, total_tokens, visual_spans);
    apply_audio_embeddings(inputs_embeds, input, forward_context, total_tokens, audio_spans);
    check_spans_disjoint(visual_spans, "visual");
    check_spans_disjoint(audio_spans, "audio");
    if (!visual_spans.empty() && !audio_spans.empty()) {
        std::vector<size_t> combined = visual_spans;
        combined.insert(combined.end(), audio_spans.begin(), audio_spans.end());
        check_spans_disjoint(combined, "multimodal");
    }
    if (!visual_spans.empty()) {
        forward_context.mm_metadata.visual_token_ranges = visual_spans;
        const auto embeds_shape = inputs_embeds->shape();
        if (embeds_shape.size() != 3 || embeds_shape[0] != 1) {
            throw std::invalid_argument("gemma4_unified vision prefill requires packed [1, tokens, hidden] embeddings");
        }
        if (input.input_offsets.has_value()) {
            const auto offsets = read_int_metadata(runtime, input.input_offsets.value(), "input_offsets");
            if (offsets.size() != 2 || offsets[0] != 0
                || offsets[1] != static_cast<int64_t>(embeds_shape[1])) {
                throw std::invalid_argument("gemma4_unified vision prefill requires a single uncached request");
            }
        }
        build_visual_attention_bias(forward_context, embeds_shape[1], visual_spans);
    }
    return language_model_->forward_embeds(
        inputs_embeds, input.position_ids.value(), forward_context);
}

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep)
    : model_config_(model_config), device_(runtime.device()) {
    models::validate_runtime_construction(model_config, runtime, rank);
    spec_ = load_gemma4_unified_config(*model_config);
    model_config_ = model_config;
    try {
        const auto dtype = model_config->get_dtype();
        model_ = std::make_shared<Gemma4UnifiedModel>(
            runtime, model_config, rank, attention_backend, ep);
        this->bind_child("model", model_);
        lm_head_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, spec_.hidden_size, spec_.vocab_size, false, dtype);
        this->bind_child("lm_head", lm_head_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedForConditionalGeneration::apply_logit_softcapping(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &logits) const {
    if (!spec_.final_logit_softcapping.has_value()) {
        return logits;
    }
    const double cap = *spec_.final_logit_softcapping;
    const auto dtype = logits->dtype();
    // Mars/C550 has no Cast provider for device tensors; compute the same
    // bf16 softcap directly in the logits dtype (also matching HF's dtype):
    //   cap * tanh(x / cap) = (2 * cap) * sigmoid(2 * x / cap) - cap
    auto scalar_fill = [&](double value) {
        auto scalar = infinilm::runtime::Tensor::empty(runtime, {1, 1, 1}, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()), scalar, value, scalar);
        return scalar;
    };
    auto input_scale = scalar_fill(2.0 / cap);
    auto scaled = infinilm::runtime::Tensor::empty(runtime, logits->shape(), dtype);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), logits, input_scale, scaled);
    auto sigmoid = infinilm::runtime::Tensor::empty(runtime, logits->shape(), dtype);
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), scaled, sigmoid);
    auto output_scale = scalar_fill(2.0 * cap);
    auto shifted = infinilm::runtime::Tensor::empty(runtime, logits->shape(), dtype);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), sigmoid, output_scale, shifted);
    auto offset = scalar_fill(-cap);
    auto capped = infinilm::runtime::Tensor::empty(runtime, logits->shape(), dtype);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), shifted, offset, capped);
    return capped;
}

infinilm::InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto hidden_states = model_->forward(input, forward_context);
    auto logits = lm_head_->forward(runtime, hidden_states);
    logits = apply_logit_softcapping(runtime, logits);
    return {logits, hidden_states};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    cache_config_ = cache_config != nullptr ? cache_config->unique_copy() : nullptr;
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    if (cache_config == nullptr) {
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    kv_cache_vec = gemma4_unified_allocate_kv_cache_tensors(
        runtime, rank, cache_config, spec_, model_config_->get_kv_cache_dtype(), attention_backend);
}

} // namespace infinilm::models::gemma4_unified

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);
} // namespace
