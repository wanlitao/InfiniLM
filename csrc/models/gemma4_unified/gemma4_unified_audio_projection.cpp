#include "gemma4_unified_audio_projection.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

infinilm::runtime::Tensor cast_to_dtype(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Tensor &input,
                                        infinilm::runtime::DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = infinilm::runtime::Tensor::empty(runtime, input->shape(), dtype);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(runtime.device().type()), input, output);
    INFINILM_TRACE_OP(Cast, output);
    return output;
}

} // namespace

Gemma4UnifiedAudioProjection::Gemma4UnifiedAudioProjection(
    infinilm::runtime::Runtime &runtime,
    const ConfigSpec &config,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified audio projection construction requires eager Runtime");
    }
    if (!config.audio.enabled || config.audio.audio_embed_dim == 0 || config.hidden_size == 0) {
        throw std::invalid_argument("gemma4_unified audio projection requires valid audio dimensions");
    }
    try {
        embedding_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, config.audio.audio_embed_dim, config.hidden_size, false, dtype);
        this->bind_child("embedding_projection", embedding_projection_);
        pre_projection_norm_ = std::make_unique<Gemma4UnifiedNoScaleRMSNorm>(
            runtime, config.audio.audio_embed_dim, config.audio.rms_norm_eps, dtype);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedAudioProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features) const {
    runtime.assertOwnerThread();
    if (!input_features || input_features->ndim() != 2 || input_features->device() != runtime.device()
        || input_features->size(1) != embedding_projection_->in_features()) {
        throw std::invalid_argument("gemma4_unified audio projection expects [num_frames, audio_embed_dim]");
    }
    auto features = cast_to_dtype(runtime, input_features, embedding_projection_->weight()->dtype());
    auto normed = pre_projection_norm_->forward(runtime, features);
    auto input = normed;
    return embedding_projection_->forward(runtime, input);
}

} // namespace infinilm::models::gemma4_unified
