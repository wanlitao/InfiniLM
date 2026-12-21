#include "gemma4_unified_text.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../models/models_registry.hpp"
#include "../../parallel/topology.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

infinilm::runtime::Tensor add_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    if (a->shape() != b->shape() || a->dtype() != b->dtype()) {
        throw std::invalid_argument("gemma4_unified Add operands must match");
    }
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

infinilm::runtime::Tensor mul_broadcast(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Tensor &a,
                                        const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), a, b, out);
    INFINILM_TRACE_OP(Mul, out);
    return out;
}

double rounded_embedding_scale(size_t hidden_size, infinilm::runtime::DataType dtype) {
    const float raw = static_cast<float>(std::sqrt(static_cast<double>(hidden_size)));
    if (dtype == infinilm::runtime::DataType::kBFloat16) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(raw)));
    }
    if (dtype == infinilm::runtime::DataType::kFloat16) {
        return static_cast<double>(f16_to_f32(f32_to_f16(raw)));
    }
    return static_cast<double>(raw);
}

std::shared_ptr<infinilm::layers::RoPE> make_layer_rope(
    infinilm::runtime::Runtime &runtime,
    const LayerAttentionSpec &layer,
    size_t max_position_embeddings,
    const infinilm::runtime::DataType &dtype) {
    std::shared_ptr<infinilm::layers::RopeScalingConfig> scaling;
    if (layer.rope.rope_type == "proportional") {
        scaling = std::make_shared<Gemma4ProportionalRopeScaling>(layer.rope.active_pairs);
    }
    const size_t rotation_dim = layer.rope.rotation_head_dim;
    return std::make_shared<infinilm::layers::RoPE>(
        runtime, rotation_dim, rotation_dim, max_position_embeddings, layer.rope.theta,
        infinilm::layers::RoPE::Algo::GPT_NEOX, dtype, runtime.device(), scaling);
}

} // namespace

Gemma4UnifiedTextMLP::Gemma4UnifiedTextMLP(infinilm::runtime::Runtime &runtime,
                                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                           size_t layer_idx,
                                           const engine::distributed::RankInfo &rank_info) {
    (void)layer_idx;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified MLP construction requires eager Runtime");
    }
    const auto cfg = load_gemma4_unified_config(*model_config);
    hidden_size_ = cfg.hidden_size;
    intermediate_size_ = cfg.intermediate_size;
    if (hidden_size_ == 0 || intermediate_size_ == 0
        || intermediate_size_ % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("gemma4_unified MLP requires TP-divisible dimensions");
    }
    const auto dtype = model_config->get_dtype();
    const auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &name, infinilm::weights::Weight parameter) {
            this->bind_weight(name, std::move(parameter));
        };
        gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
            runtime, hidden_size_, intermediate_size_, "gate_proj", "up_proj", register_fn,
            quantization_method, false, dtype, rank_info);
        down_proj_ = std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, intermediate_size_, hidden_size_, quantization_method, false, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("down_proj", down_proj_);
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
Gemma4UnifiedTextMLP::loading_children() const {
    auto result = ModelWeights::loading_children();
    if (gate_up_proj_) {
        result.push_back(gate_up_proj_);
    }
    return result;
}

infinilm::runtime::Tensor Gemma4UnifiedTextMLP::forward(infinilm::runtime::Runtime &runtime,
                                                        const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    auto input = hidden_states;
    auto gate_up = gate_up_proj_->forward(runtime, input);
    const size_t last = gate_up->ndim() - 1;
    const size_t width = gate_up->size(last);
    if (width == 0 || width % 2 != 0) {
        throw std::runtime_error("gemma4_unified MLP gate/up width must be even");
    }
    const size_t half = width / 2;
    auto gate = gate_up->narrow({{last, 0, half}})->contiguous(runtime);
    auto up = gate_up->narrow({{last, half, half}})->contiguous(runtime);
    auto activated = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gelu::DefaultConfig(runtime.device().type()), gate, std::string{"tanh"}, activated);
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, up->shape(), up->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), activated, up, intermediate);
    INFINILM_TRACE_OP(Mul, intermediate);
    auto down_input = intermediate;
    return down_proj_->forward(runtime, down_input);
}

Gemma4UnifiedTextDecoderLayer::Gemma4UnifiedTextDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config,
    const LayerAttentionSpec &layer_spec,
    std::shared_ptr<infinilm::layers::RoPE> rope)
    : layer_idx_(layer_idx), layer_spec_(layer_spec) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        const auto cfg = load_gemma4_unified_config(*model_config);
        const auto dtype = model_config->get_dtype();
        const double eps = cfg.rms_norm_eps;
        input_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, eps, dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        post_attention_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, eps, dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
        pre_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, eps, dtype);
        this->bind_child("pre_feedforward_layernorm", pre_feedforward_layernorm_);
        post_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, cfg.hidden_size, eps, dtype);
        this->bind_child("post_feedforward_layernorm", post_feedforward_layernorm_);
        self_attn_ = std::make_shared<Gemma4UnifiedAttention>(
            runtime, model_config, layer_idx, rank_info, attention_backend, ep_config, layer_spec, std::move(rope));
        this->bind_child("self_attn", self_attn_);
        mlp_ = std::make_shared<Gemma4UnifiedTextMLP>(runtime, model_config, layer_idx, rank_info);
        this->bind_child("mlp", mlp_);
        layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
        this->bind_weight("layer_scalar", layer_scalar_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedTextDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto attn_input = input_layernorm_->forward(runtime, hidden_states);
    auto attn_output = self_attn_->forward(positions, attn_input, forward_context);
    auto post_attn = post_attention_layernorm_->forward(runtime, attn_output);
    auto residual = add_tensors(runtime, hidden_states, post_attn);
    auto ffn_input = pre_feedforward_layernorm_->forward(runtime, residual);
    auto ffn_output = mlp_->forward(runtime, ffn_input);
    auto post_ffn = post_feedforward_layernorm_->forward(runtime, ffn_output);
    auto summed = add_tensors(runtime, residual, post_ffn);
    auto scalar = layer_scalar_.tensor()->view({1, 1, 1});
    return mul_broadcast(runtime, summed, scalar);
}

Gemma4UnifiedTextModel::Gemma4UnifiedTextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        const auto cfg = load_gemma4_unified_config(*model_config);
        dtype_ = model_config->get_dtype();
        hidden_size_ = cfg.hidden_size;
        pp_size_ = static_cast<size_t>(rank_info.pp_size);
        pp_stage_ = static_cast<size_t>(rank_info.pp_stage);
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        tp_rank_ = static_cast<size_t>(rank_info.tp_rank);
        tp_comm_ = rank_info.comm;
        world_comm_ = rank_info.world_comm;
        embed_scale_ = rounded_embedding_scale(hidden_size_, dtype_);
        if (cfg.num_attention_heads % tp_size_ != 0) {
            throw std::invalid_argument("gemma4_unified attention heads must be divisible by TP size");
        }
        const auto local_layers = parallel::Topology(tp_size_, pp_size_, pp_stage_).layer_range(cfg.num_hidden_layers);
        local_layer_begin_ = local_layers.first;
        local_layer_end_ = local_layers.second;
        if (is_first_pp_stage()) {
            embed_tokens_ = std::make_shared<infinilm::layers::Embedding>(
                runtime, cfg.vocab_size, hidden_size_, std::nullopt, dtype_);
            this->bind_child("embed_tokens", embed_tokens_);
        }
        layers_.reserve(local_layer_end_ - local_layer_begin_);
        std::map<std::string, std::shared_ptr<infinilm::layers::RoPE>> rope_cache;
        for (size_t layer_idx = local_layer_begin_; layer_idx < local_layer_end_; ++layer_idx) {
            const auto &layer_spec = cfg.layers.at(layer_idx);
            const std::string key = std::to_string(static_cast<int>(layer_spec.type)) + ":"
                                    + std::to_string(layer_spec.head_dim) + ":"
                                    + layer_spec.rope.rope_type + ":"
                                    + std::to_string(layer_spec.rope.active_pairs) + ":"
                                    + std::to_string(layer_spec.rope.theta);
            auto it = rope_cache.find(key);
            if (it == rope_cache.end()) {
                auto rope = make_layer_rope(runtime, layer_spec, cfg.max_position_embeddings, dtype_);
                it = rope_cache.emplace(key, std::move(rope)).first;
            }
            auto layer = std::make_shared<Gemma4UnifiedTextDecoderLayer>(
                runtime, model_config, layer_idx, rank_info, attention_backend, ep_config,
                layer_spec, it->second);
            layers_.push_back(layer);
            this->bind_child("layers." + std::to_string(layer_idx), layer);
        }
        if (is_last_pp_stage()) {
            norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size_, cfg.rms_norm_eps, dtype_);
            this->bind_child("norm", norm_);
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

infinilm::runtime::Tensor Gemma4UnifiedTextModel::apply_embedding_scale(
    const infinilm::runtime::Tensor &embeddings,
    infinilm::runtime::Runtime &runtime) const {
    auto scale = infinilm::runtime::Tensor::empty(runtime, {1, 1, 1}, embeddings->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()), scale, embed_scale_, scale);
    return mul_broadcast(runtime, embeddings, scale);
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::embed_tokens(
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!is_first_pp_stage() || !embed_tokens_) {
        throw std::runtime_error("gemma4_unified embed_tokens called on a non-first PP stage");
    }
    if (!input_ids || input_ids->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified embedding input is invalid");
    }
    auto embeddings = embed_tokens_->forward(runtime, input_ids);
    return apply_embedding_scale(embeddings, runtime);
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &position_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!inputs_embeds || inputs_embeds->shape().size() != 3
        || inputs_embeds->size(2) != hidden_size_ || inputs_embeds->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified forward_embeds expects [batch, seq, hidden]");
    }
    auto hidden_states = inputs_embeds;
    if (!is_first_pp_stage()) {
        hidden_states = recv_pipeline_hidden(inputs_embeds->shape()[0], inputs_embeds->shape()[1],
                                             inputs_embeds->dtype(), inputs_embeds->device(), runtime);
    }
    return forward_hidden(position_ids, std::move(hidden_states), forward_context);
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("gemma4_unified text forward requires input_ids and position_ids");
    }
    infinilm::runtime::Tensor hidden_states;
    if (is_first_pp_stage()) {
        hidden_states = embed_tokens(input.input_ids.value(), forward_context);
    } else {
        const auto shape = input.input_ids.value()->shape();
        hidden_states = recv_pipeline_hidden(shape[0], shape[1], input.input_ids.value()->dtype(),
                                             input.input_ids.value()->device(), runtime);
    }
    return forward_hidden(input.position_ids.value(), std::move(hidden_states), forward_context);
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::forward_hidden(
    const infinilm::runtime::Tensor &positions,
    infinilm::runtime::Tensor hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    for (const auto &layer : layers_) {
        hidden_states = layer->forward(positions, hidden_states, forward_context);
    }
    if (!is_last_pp_stage()) {
        send_pipeline_hidden(hidden_states, runtime);
        return hidden_states;
    }
    if (!norm_) {
        throw std::runtime_error("gemma4_unified final norm is missing");
    }
    return norm_->forward(runtime, hidden_states);
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::recv_pipeline_hidden(
    size_t batch_size,
    size_t seq_len,
    const infinilm::runtime::DataType &dtype_hint,
    const infinilm::runtime::Device &device,
    infinilm::runtime::Runtime &runtime) const {
    (void)dtype_hint;
    if (hidden_size_ % tp_size_ != 0) {
        throw std::runtime_error("gemma4_unified PP recv requires hidden_size divisible by tp_size");
    }
    const size_t shard_hidden = hidden_size_ / tp_size_;
    const auto shape = infinilm::runtime::Shape{batch_size * seq_len, shard_hidden};
    const int peer = static_cast<int>((pp_stage_ - 1) * tp_size_ + tp_rank_);
    infinilm::runtime::Tensor gathered;
    if (tp_size_ > 1) {
        const auto gathered_shape = infinilm::runtime::Shape{tp_size_ * batch_size * seq_len, shard_hidden};
        gathered = infinilm::runtime::Tensor::empty(runtime, gathered_shape, dtype_);
    }
    if (runtime.device() != device) {
        throw std::invalid_argument("gemma4_unified Recv runtime and requested devices differ");
    }
    auto local_shard = infinilm::runtime::Tensor::empty(runtime, shape, dtype_);
    infinilm::engine::distributed::recv_(runtime, local_shard, peer, world_comm_);
    if (tp_size_ == 1) {
        return local_shard->view({batch_size, seq_len, hidden_size_});
    }
    infinilm::engine::distributed::allgather_(runtime, gathered, local_shard, tp_comm_);
    auto reordered = gathered->view({tp_size_, batch_size, seq_len, shard_hidden})->permute({1, 2, 0, 3});
    return reordered->contiguous(runtime)->view({batch_size, seq_len, hidden_size_});
}

void Gemma4UnifiedTextModel::send_pipeline_hidden(const infinilm::runtime::Tensor &hidden_states,
                                                  infinilm::runtime::Runtime &runtime) const {
    const auto shape = hidden_states->shape();
    if (shape.size() != 3 || shape[2] != hidden_size_) {
        throw std::runtime_error("gemma4_unified PP send expects [batch, seq, hidden]");
    }
    if (hidden_size_ % tp_size_ != 0) {
        throw std::runtime_error("gemma4_unified PP send requires hidden_size divisible by tp_size");
    }
    const size_t shard_hidden = hidden_size_ / tp_size_;
    auto shard_view = hidden_states->narrow({{2, tp_rank_ * shard_hidden, shard_hidden}});
    auto local_shard = shard_view->contiguous(runtime)->view({shape[0] * shape[1], shard_hidden});
    const int peer = static_cast<int>((pp_stage_ + 1) * tp_size_ + tp_rank_);
    infinilm::engine::distributed::send(runtime, local_shard, peer, world_comm_);
}

} // namespace infinilm::models::gemma4_unified
