#include "gemma4_unified_attention.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../models/models_registry.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include <base/add.h>
#include <base/fill.h>
#include <base/gemm.h>
#include <base/reshape_and_cache_flash.h>
#include <base/tril.h>
#include <base/triu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

std::vector<int32_t> read_i32_metadata(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &tensor,
                                       const char *name) {
    if (!tensor || !tensor->is_contiguous()) {
        throw std::invalid_argument(std::string("gemma4_unified ") + name + " must be a contiguous tensor");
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
    std::vector<int32_t> result(tensor->numel());
    if (tensor->dtype() == infinilm::runtime::DataType::kInt32) {
        std::memcpy(result.data(), bytes.data(), bytes.size());
    } else {
        const auto *wide = reinterpret_cast<const int64_t *>(bytes.data());
        for (size_t i = 0; i < result.size(); ++i) {
            if (wide[i] < std::numeric_limits<int32_t>::min() || wide[i] > std::numeric_limits<int32_t>::max()) {
                throw std::invalid_argument(std::string("gemma4_unified ") + name + " overflows int32");
            }
            result[i] = static_cast<int32_t>(wide[i]);
        }
    }
    return result;
}

infinilm::runtime::Tensor add_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    if (a->shape() != b->shape()) {
        throw std::invalid_argument("gemma4_unified Add operands must share a shape");
    }
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

} // namespace

Gemma4UnifiedNoScaleRMSNorm::Gemma4UnifiedNoScaleRMSNorm(infinilm::runtime::Runtime &runtime,
                                                         size_t normalized_shape,
                                                         double eps,
                                                         const infinilm::runtime::DataType &dtype)
    : eps_(eps), device_(runtime.device()) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified RMSNorm construction requires eager Runtime");
    }
    if (normalized_shape == 0 || !std::isfinite(eps) || eps <= 0.0) {
        throw std::invalid_argument("gemma4_unified no-scale RMSNorm requires valid geometry");
    }
    unit_weight_ = infinilm::runtime::Tensor::empty(runtime, {normalized_shape}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        unit_weight_, 1.0, unit_weight_);
}

infinilm::runtime::Tensor Gemma4UnifiedNoScaleRMSNorm::forward(infinilm::runtime::Runtime &runtime,
                                                               const infinilm::runtime::Tensor &x) const {
    runtime.assertOwnerThread();
    if (!x || x->ndim() == 0 || runtime.device() != device_ || x->device() != device_
        || unit_weight_->device() != device_ || x->size(x->ndim() - 1) != unit_weight_->size(0)
        || x->dtype() != unit_weight_->dtype()) {
        throw std::invalid_argument("gemma4_unified no-scale RMSNorm input is invalid");
    }
    // Native RmsNorm providers only accept 2-D/3-D rows; flatten leading
    // dimensions and restore the original shape afterwards.
    const auto shape = x->shape();
    const size_t dim = shape.back();
    const size_t rows = x->numel() / dim;
    auto input = x;
    if (!input->is_contiguous()) {
        input = input->contiguous(runtime);
    }
    auto flat_input = input->view({rows, dim});
    auto flat_out = infinilm::runtime::Tensor::empty(runtime, {rows, dim}, x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        flat_input, unit_weight_, static_cast<float>(eps_), flat_out);
    INFINILM_TRACE_OP(RMSNorm, flat_out);
    return flat_out->view(shape);
}

Gemma4UnifiedAttention::Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend attention_backend,
                                               const layers::moe::EPConfig &ep_config,
                                               const LayerAttentionSpec &layer_spec,
                                               std::shared_ptr<infinilm::layers::RoPE> rope)
    : layer_spec_(layer_spec), attention_backend_(attention_backend) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (ep_config.backend != layers::moe::EPBackend::Disabled) {
        throw std::invalid_argument("gemma4_unified attention does not support expert parallelism");
    }
    if (attention_backend != backends::AttentionBackend::STATIC_ATTN
        && attention_backend != backends::AttentionBackend::PAGED_ATTN
        && attention_backend != backends::AttentionBackend::FLASH_ATTN) {
        throw std::invalid_argument("gemma4_unified attention has unsupported backend");
    }
    if (!rope) {
        throw std::invalid_argument("gemma4_unified attention requires shared RoPE");
    }
    const auto cfg = load_gemma4_unified_config(*model_config);
    if (layer_idx >= cfg.layers.size()) {
        throw std::out_of_range("gemma4_unified attention layer index is out of range");
    }
    const auto &dtype = model_config->get_dtype();
    if (dtype != infinilm::runtime::DataType::kFloat32 && dtype != infinilm::runtime::DataType::kFloat16
        && dtype != infinilm::runtime::DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified attention requires floating model dtype");
    }
    const size_t tp = static_cast<size_t>(rank_info.tp_size);
    if (cfg.num_attention_heads % tp != 0
        || (layer_spec.num_key_value_heads % tp != 0 && tp % layer_spec.num_key_value_heads != 0)) {
        throw std::invalid_argument("gemma4_unified attention TP geometry is invalid");
    }
    const size_t local_kv_heads = layer_spec.num_key_value_heads < tp ? 1 : layer_spec.num_key_value_heads / tp;
    const size_t q_dim = cfg.num_attention_heads * layer_spec.head_dim;
    const size_t kv_dim = layer_spec.num_key_value_heads * layer_spec.head_dim;
    construction_owner_ = &runtime;
    device_ = runtime.device();
    layer_idx_ = layer_idx;
    hidden_size_ = cfg.hidden_size;
    head_dim_ = layer_spec.head_dim;
    num_attention_heads_ = cfg.num_attention_heads / tp;
    num_key_value_heads_ = local_kv_heads;
    q_out_size_ = num_attention_heads_ * head_dim_;
    kv_out_size_ = num_key_value_heads_ * head_dim_;
    attention_bias_ = cfg.attention_bias;
    rope_ = std::move(rope);
    try {
        auto register_fn = [this](const std::string &name, infinilm::weights::Weight parameter) {
            this->bind_weight(name, std::move(parameter));
        };
        const auto quantization_method = model_config->get_quantization_method();
        if (!layer_spec.attention_k_eq_v) {
            fused_qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size_, head_dim_, cfg.num_attention_heads, layer_spec.num_key_value_heads,
                "q_proj", "k_proj", "v_proj", register_fn, quantization_method, attention_bias_, dtype, rank_info);
        } else {
            q_proj_ = std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                runtime, hidden_size_, q_dim, quantization_method, attention_bias_, dtype,
                rank_info.tp_rank, rank_info.tp_size);
            this->bind_child("q_proj", q_proj_);
            if (layer_spec.num_key_value_heads < tp) {
                auto replicated_k = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, hidden_size_, kv_dim, quantization_method, attention_bias_, dtype);
                k_proj_ = replicated_k;
                this->bind_child("k_proj", replicated_k);
            } else {
                auto parallel_k = std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                    runtime, hidden_size_, kv_dim, quantization_method, attention_bias_, dtype,
                    rank_info.tp_rank, rank_info.tp_size);
                k_proj_ = parallel_k;
                this->bind_child("k_proj", parallel_k);
            }
        }
        o_proj_ = std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, q_dim, hidden_size_, quantization_method, attention_bias_, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("o_proj", o_proj_);
        const double rms_eps = cfg.rms_norm_eps;
        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_eps, dtype);
        this->bind_child("q_norm", q_norm_);
        k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_eps, dtype);
        this->bind_child("k_norm", k_norm_);
        v_norm_ = std::make_unique<Gemma4UnifiedNoScaleRMSNorm>(runtime, head_dim_, rms_eps, dtype);
        const auto kv_scheme = model_config->get_kv_quant_scheme();
        infinilm::layers::attention::init_kv_cache_quant_params(
            runtime, register_fn, kv_cache_k_scale_, kv_cache_v_scale_, kv_scheme);
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, 1.0f, num_key_value_heads_, layer_idx_, kv_cache_k_scale_,
            kv_cache_v_scale_, attention_backend_, kv_scheme, gemma4_unified_window_size(layer_spec));
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

std::vector<std::shared_ptr<infinilm::weights::ModelWeights>>
Gemma4UnifiedAttention::loading_children() const {
    auto result = ModelWeights::loading_children();
    if (fused_qkv_proj_) {
        result.push_back(fused_qkv_proj_);
    }
    return result;
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4UnifiedAttention::project_qkv_(infinilm::runtime::Runtime &runtime,
                                    const infinilm::runtime::Tensor &hidden_states,
                                    size_t num_heads,
                                    size_t num_kv_heads) const {
    const auto shape = hidden_states->shape();
    if (shape.size() != 3 || shape[2] != hidden_size_) {
        throw std::invalid_argument("gemma4_unified attention expects [batch, seq, hidden_size]");
    }
    auto hidden_mutable = hidden_states;
    if (fused_qkv_proj_) {
        auto [q, k, v] = fused_qkv_proj_->forward_split(runtime, hidden_mutable);
        return {q, k, v};
    }
    if (!q_proj_ || !k_proj_) {
        throw std::runtime_error("gemma4_unified attention projections are not initialized");
    }
    auto q = q_proj_->forward(runtime, hidden_mutable);
    auto k = k_proj_->forward(runtime, hidden_mutable);
    (void)num_heads;
    (void)num_kv_heads;
    return {q, k, k};
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::normalized_values_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &k_raw,
    const infinilm::runtime::Tensor &v_raw,
    const infinilm::runtime::Shape &shape) const {
    // HuggingFace Gemma4UnifiedTextAttention computes value_states from the raw
    // projection output before k_norm and RoPE: v_proj(hidden) for sliding
    // layers, or the same raw k_proj(hidden) when attention_k_eq_v is enabled
    // (value_states = v_proj(...) if v_proj is not None else key_states before
    // k_norm/rope). No-scale v_norm is then applied to that raw tensor.
    const auto &raw_value = layer_spec_.attention_k_eq_v ? k_raw : v_raw;
    return v_norm_->forward(runtime, raw_value->view(shape));
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (construction_owner_ != &runtime) {
        throw std::invalid_argument("gemma4_unified attention forward runtime differs from construction owner");
    }
    if (!positions || !hidden_states || hidden_states->device() != device_ || positions->device() != device_
        || hidden_states->shape().size() != 3) {
        throw std::invalid_argument("gemma4_unified attention inputs are invalid");
    }
    if (attention_backend_ == backends::AttentionBackend::STATIC_ATTN) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward_static_(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    auto [q_raw, k_raw, v_raw] = project_qkv_(runtime, hidden_states, num_attention_heads_, num_key_value_heads_);
    const auto &dtype = q_raw->dtype();
    auto q = q_raw->view({batch_size, seq_len, num_attention_heads_, head_dim_});
    auto k = k_raw->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
    auto v = normalized_values_(
        runtime, k_raw, v_raw, {batch_size, seq_len, num_key_value_heads_, head_dim_});
    // Native RmsNorm providers only accept 2-D/3-D rows; normalize the
    // flattened [batch * seq, heads, head_dim] view and restore 4-D after.
    q = q_norm_->forward(runtime, q->view({batch_size * seq_len, num_attention_heads_, head_dim_}));
    q = q->view({batch_size, seq_len, num_attention_heads_, head_dim_});
    k = k_norm_->forward(runtime, k->view({batch_size * seq_len, num_key_value_heads_, head_dim_}));
    k = k->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

    auto pos_shape = positions->shape();
    infinilm::runtime::Tensor pos_ids = positions;
    if (pos_shape.size() == 2) {
        ASSERT_EQ(pos_shape[0], batch_size);
        ASSERT_EQ(pos_shape[1], seq_len);
        pos_ids = positions->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        ASSERT_EQ(batch_size, 1);
        ASSERT_EQ(pos_shape[0], seq_len);
        pos_ids = positions->contiguous(runtime)->view({1, seq_len});
    } else {
        throw std::runtime_error("gemma4_unified attention: unexpected position_ids shape");
    }
    rope_->forward(runtime, q, pos_ids, true);
    rope_->forward(runtime, k, pos_ids, true);

    (void)dtype;
    const bool visual_mask = layer_spec_.type == LayerType::kSliding && seq_len > 1
                             && forward_context.attn_metadata.multimodal_attention_bias.has_value();
    if (visual_mask) {
        if (!can_use_masked_prefill_(q, positions, forward_context)) {
            throw std::invalid_argument("gemma4_unified vision prefill requires a single uncached request");
        }
        auto attn_output = masked_prefill_attention_(
            runtime, q, k, v, forward_context.attn_metadata.multimodal_attention_bias.value(),
            forward_context);
        return o_proj_->forward(runtime, attn_output);
    }
    // Flat static caches have no paged FlashAttention prefill provider for
    // finite windows on every backend (e.g. Mars). Compute the causal sliding
    // window directly with the same per-head path used for multimodal masks.
    if (attention_backend_ == backends::AttentionBackend::STATIC_ATTN
        && layer_spec_.type == LayerType::kSliding && seq_len > 1) {
        if (!can_use_masked_prefill_(q, positions, forward_context)) {
            throw std::invalid_argument("gemma4_unified sliding prefill requires a single uncached request");
        }
        auto bias = build_sliding_attention_bias_(runtime, seq_len, q_raw->dtype());
        auto attn_output = masked_prefill_attention_(runtime, q, k, v, bias, forward_context);
        return o_proj_->forward(runtime, attn_output);
    }
    auto q_mut = q;
    auto k_mut = k;
    auto v_mut = v;
    auto attn_output = attn_->forward(q_mut, k_mut, v_mut, forward_context);
    return o_proj_->forward(runtime, attn_output);
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward_paged_(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto shape = hidden_states->shape();
    ASSERT_EQ(shape[0], 1);
    const size_t seq_len = shape[1];
    auto [q_raw, k_raw, v_raw] = project_qkv_(runtime, hidden_states, num_attention_heads_, num_key_value_heads_);
    auto q = q_raw->view({seq_len, num_attention_heads_, head_dim_});
    auto k = k_raw->view({seq_len, num_key_value_heads_, head_dim_});
    auto v = normalized_values_(
        runtime, k_raw, v_raw, {seq_len, num_key_value_heads_, head_dim_});
    q = q_norm_->forward(runtime, q);
    k = k_norm_->forward(runtime, k);

    auto pos_shape = positions->shape();
    infinilm::runtime::Tensor pos_ids;
    if (pos_shape.size() == 2) {
        auto narrowed = positions->narrow({{0, 0, 1}});
        pos_ids = narrowed->view({pos_shape[1]});
    } else if (pos_shape.size() == 1) {
        pos_ids = positions;
    } else {
        throw std::runtime_error("gemma4_unified attention: unexpected position_ids shape");
    }
    rope_->forward(runtime, q, pos_ids, true);
    rope_->forward(runtime, k, pos_ids, true);

    const bool visual_mask = layer_spec_.type == LayerType::kSliding && seq_len > 1
                             && forward_context.attn_metadata.multimodal_attention_bias.has_value();
    if (visual_mask) {
        if (!can_use_masked_prefill_(q, positions, forward_context)) {
            throw std::invalid_argument("gemma4_unified vision prefill requires a single uncached request");
        }
        auto attn_output = masked_prefill_attention_(
            runtime, q, k, v, forward_context.attn_metadata.multimodal_attention_bias.value(),
            forward_context);
        return o_proj_->forward(runtime, attn_output);
    }
    auto q_mut = q;
    auto k_mut = k;
    auto v_mut = v;
    auto attn_output = attn_->forward(q_mut, k_mut, v_mut, forward_context);
    return o_proj_->forward(runtime, attn_output);
}

bool Gemma4UnifiedAttention::can_use_masked_prefill_(const infinilm::runtime::Tensor &query,
                                                     const infinilm::runtime::Tensor &positions,
                                                     infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto &metadata = forward_context.attn_metadata;
    const size_t seq_len = query->shape().size() == 4 ? query->size(1) : query->size(0);
    if (query->shape().size() == 4 && query->size(0) != 1) {
        return false;
    }
    if (!positions || positions->numel() != seq_len) {
        return false;
    }
    if (metadata.static_prefill_host.has_value()) {
        const auto &prefill = *metadata.static_prefill_host;
        return prefill.batch_size == 1 && prefill.query_length == seq_len && prefill.past == 0
               && prefill.total == seq_len;
    }
    if (metadata.past_sequence_lengths.has_value()) {
        const auto past = read_i32_metadata(runtime, *metadata.past_sequence_lengths, "past_sequence_lengths");
        if (past.size() != 1 || past[0] != 0) {
            return false;
        }
    }
    if (metadata.total_sequence_lengths.has_value()) {
        const auto total = read_i32_metadata(runtime, *metadata.total_sequence_lengths, "total_sequence_lengths");
        if (total.size() != 1 || total[0] != static_cast<int32_t>(seq_len)) {
            return false;
        }
    }
    if (metadata.input_offsets.has_value()) {
        const auto offsets = read_i32_metadata(runtime, *metadata.input_offsets, "input_offsets");
        if (offsets.size() != 2 || offsets[0] != 0 || offsets[1] != static_cast<int32_t>(seq_len)) {
            return false;
        }
    }
    return true;
}

void Gemma4UnifiedAttention::update_kv_cache_for_prefill_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &k,
    const infinilm::runtime::Tensor &v,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &kv_cache = forward_context.kv_cache_vec.at(layer_idx_);
    const auto &metadata = forward_context.attn_metadata;
    if (attention_backend_ == backends::AttentionBackend::STATIC_ATTN) {
        const size_t seq_len = k->size(1);
        size_t physical_row = 0;
        if (metadata.static_prefill_host.has_value()) {
            physical_row = metadata.static_prefill_host->physical_row;
        }
        if (physical_row >= kv_cache->size(1)) {
            throw std::invalid_argument("gemma4_unified static KV cache row is out of range");
        }
        auto cache_row = kv_cache->narrow({{1, physical_row, 1}});
        auto k_cache = cache_row->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache = cache_row->narrow({{0, 1, 1}})->squeeze(0);
        if (k_cache->size(0) != 1 || k_cache->size(1) != num_key_value_heads_ || k_cache->size(3) != head_dim_) {
            throw std::invalid_argument("gemma4_unified static KV cache geometry mismatch");
        }
        if (seq_len > k_cache->size(2)) {
            throw std::invalid_argument("gemma4_unified prefill exceeds static KV cache capacity");
        }
        auto k_permuted = k->permute({0, 2, 1, 3});
        auto v_permuted = v->permute({0, 2, 1, 3});
        auto k_dst = k_cache->narrow({{2, 0, seq_len}});
        auto v_dst = v_cache->narrow({{2, 0, seq_len}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Copy::DefaultConfig(runtime.device().type()), k_permuted, false, k_dst);
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Copy::DefaultConfig(runtime.device().type()), v_permuted, false, v_dst);
        return;
    }
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    const auto key = k->shape().size() == 4 ? k->view({k->size(1), num_key_value_heads_, head_dim_}) : k;
    const auto value = v->shape().size() == 4 ? v->view({v->size(1), num_key_value_heads_, head_dim_}) : v;
    const auto &mapping = metadata.slot_mapping;
    if (!mapping.has_value()) {
        throw std::invalid_argument("gemma4_unified paged prefill requires slot_mapping");
    }
    const auto paged_config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache_layer, v_cache_layer, key, value, mapping.value());
    if (!paged_config) {
        throw std::runtime_error("gemma4_unified paged KV cache update is unsupported for this layout");
    }
    const auto paged_tokens = mapping.value()->size(0);
    const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
    const std::string paged_mode{"auto"};
    for (infinilm::runtime::Size start = 0; start < paged_tokens;) {
        const auto count = std::min<infinilm::runtime::Size>(32768, paged_tokens - start);
        const auto paged_key = key->narrow({{0, start, count}});
        const auto paged_value = value->narrow({{0, start, count}});
        const auto paged_slots = mapping.value()->narrow({{0, start, count}});
        infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
            paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode,
            k_cache_layer, v_cache_layer);
        INFINILM_TRACE_OP(PagedCaching, k_cache_layer);
        start += count;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::build_sliding_attention_bias_(
    infinilm::runtime::Runtime &runtime,
    size_t seq_len,
    const infinilm::runtime::DataType &dtype) const {
    if (seq_len == 0 || layer_spec_.sliding_window == 0
        || layer_spec_.sliding_window > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument("gemma4_unified sliding attention bias geometry is invalid");
    }
    const auto device = runtime.device().type();
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    auto future = infinilm::runtime::Tensor::empty(runtime, {seq_len, seq_len}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, policy, infini::ops::Fill::DefaultConfig(device), future, negative_infinity, future);
    infinilm::execution::submit<infini::ops::Triu>(
        runtime, policy, infini::ops::Triu::DefaultConfig(device), future, int64_t{1}, future);
    auto past = infinilm::runtime::Tensor::empty(runtime, {seq_len, seq_len}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, policy, infini::ops::Fill::DefaultConfig(device), past, negative_infinity, past);
    infinilm::execution::submit<infini::ops::Tril>(
        runtime, policy, infini::ops::Tril::DefaultConfig(device), past,
        -static_cast<int64_t>(layer_spec_.sliding_window), past);
    auto bias = infinilm::runtime::Tensor::empty(runtime, {seq_len, seq_len}, dtype);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, policy, infini::ops::Add::DefaultConfig(device), future, past, bias);
    INFINILM_TRACE_OP(Add, bias);
    return bias;
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::masked_prefill_attention_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_reshaped,
    const infinilm::runtime::Tensor &k_reshaped,
    const infinilm::runtime::Tensor &v_reshaped,
    const infinilm::runtime::Tensor &attention_bias,
    infinilm::global_state::ForwardContext &forward_context) const {
    const auto &bias = attention_bias;
    if (!bias) {
        throw std::logic_error("gemma4_unified masked prefill requires an attention bias");
    }
    const size_t seq_len = q_reshaped->shape().size() == 4 ? q_reshaped->size(1) : q_reshaped->size(0);
    if (bias->ndim() != 2 || bias->size(0) != seq_len || bias->size(1) != seq_len
        || bias->dtype() != q_reshaped->dtype() || bias->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified multimodal attention bias shape or dtype mismatch");
    }
    update_kv_cache_for_prefill_(runtime, k_reshaped, v_reshaped, forward_context);

    auto q3 = q_reshaped->shape().size() == 4
                  ? q_reshaped->view({seq_len, num_attention_heads_, head_dim_})
                  : q_reshaped;
    auto k3 = k_reshaped->shape().size() == 4
                  ? k_reshaped->view({seq_len, num_key_value_heads_, head_dim_})
                  : k_reshaped;
    auto v3 = v_reshaped->shape().size() == 4
                  ? v_reshaped->view({seq_len, num_key_value_heads_, head_dim_})
                  : v_reshaped;
    if (q3->size(1) != num_attention_heads_ || k3->size(1) != num_key_value_heads_
        || q3->size(2) != head_dim_ || k3->size(2) != head_dim_) {
        throw std::invalid_argument("gemma4_unified masked prefill head geometry mismatch");
    }
    const size_t group_size = num_attention_heads_ / num_key_value_heads_;
    const auto device = runtime.device().type();
    auto heads_output = infinilm::runtime::Tensor::empty(
        runtime, {num_attention_heads_, seq_len, head_dim_}, q3->dtype());
    for (size_t head = 0; head < num_attention_heads_; ++head) {
        const size_t kv_head = head / group_size;
        auto q_h = q3->narrow({{1, head, 1}})->squeeze(1)->contiguous(runtime);
        auto k_h = k3->narrow({{1, kv_head, 1}})->squeeze(1)->contiguous(runtime);
        auto v_h = v3->narrow({{1, kv_head, 1}})->squeeze(1)->contiguous(runtime);
        auto k_h_t = k_h->permute({1, 0});
        auto scores = infinilm::runtime::Tensor::empty(runtime, {seq_len, seq_len}, q_h->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(device), q_h, k_h_t,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, scores);
        auto biased = add_tensors(runtime, scores, bias);
        auto probs = infinilm::runtime::Tensor::empty(runtime, biased->shape(), biased->dtype());
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Softmax::DefaultConfig(device), biased, int64_t{-1},
            std::optional<infini::ops::DataType>{}, probs);
        auto out_h = infinilm::runtime::Tensor::empty(runtime, {seq_len, head_dim_}, v_h->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(device), probs, v_h,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out_h);
        auto destination = heads_output->narrow({{0, head, 1}})->squeeze(0);
        destination->copy_from(runtime, out_h);
    }
    auto merged = heads_output->permute({1, 0, 2})->contiguous(runtime)->view({1, seq_len, q_out_size_});
    return merged;
}

} // namespace infinilm::models::gemma4_unified
