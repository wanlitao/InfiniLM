#include "gemma4_unified_image_projection.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../models/models_registry.hpp"
#include "../../weights/weights.hpp"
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

infinilm::runtime::Tensor lookup_table(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &table,
                                       const infinilm::runtime::Tensor &indices) {
    if (!table || indices->device() != runtime.device() || table->device() != runtime.device()
        || (indices->dtype() != infinilm::runtime::DataType::kInt64
            && indices->dtype() != infinilm::runtime::DataType::kInt32)) {
        throw std::invalid_argument("gemma4_unified positional lookup expects integer indices on device");
    }
    auto input = indices->contiguous(runtime);
    auto shape = input->shape();
    shape.push_back(table->size(1));
    auto output = infinilm::runtime::Tensor::empty(runtime, shape, table->dtype());
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(runtime.device().type()), input, table, output);
    INFINILM_TRACE_OP(Embedding, output);
    return output;
}

infinilm::runtime::Tensor add_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    if (a->shape() != b->shape() || a->dtype() != b->dtype()) {
        throw std::invalid_argument("gemma4_unified vision residual operands must match");
    }
    auto output = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, output);
    INFINILM_TRACE_OP(Add, output);
    return output;
}

} // namespace

Gemma4UnifiedVisionPatchEmbedder::Gemma4UnifiedVisionPatchEmbedder(
    infinilm::runtime::Runtime &runtime,
    const ConfigSpec &config,
    const infinilm::runtime::DataType &dtype)
    : patch_dim_(config.vision.patch_dim),
      mm_embed_dim_(config.vision.mm_embed_dim),
      mm_posemb_size_(config.vision.mm_posemb_size),
      dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified vision construction requires eager Runtime");
    }
    if (!config.vision.enabled || patch_dim_ == 0 || mm_embed_dim_ == 0 || mm_posemb_size_ == 0) {
        throw std::invalid_argument("gemma4_unified vision embedder requires valid vision dimensions");
    }
    try {
        // HuggingFace constructs these LayerNorms with the PyTorch default eps.
        constexpr double layer_norm_eps = 1e-5;
        patch_ln1_ = std::make_shared<infinilm::layers::LayerNorm>(
            runtime, patch_dim_, layer_norm_eps, dtype_);
        this->bind_child("patch_ln1", patch_ln1_);
        patch_dense_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, patch_dim_, mm_embed_dim_, true, dtype_);
        this->bind_child("patch_dense", patch_dense_);
        patch_ln2_ = std::make_shared<infinilm::layers::LayerNorm>(
            runtime, mm_embed_dim_, layer_norm_eps, dtype_);
        this->bind_child("patch_ln2", patch_ln2_);
        pos_embedding_ = infinilm::weights::Weight(
            runtime, {mm_posemb_size_, 2, mm_embed_dim_}, dtype_);
        this->bind_weight("pos_embedding", pos_embedding_);
        pos_norm_ = std::make_shared<infinilm::layers::LayerNorm>(
            runtime, mm_embed_dim_, layer_norm_eps, dtype_);
        this->bind_child("pos_norm", pos_norm_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

void Gemma4UnifiedVisionPatchEmbedder::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    runtime.assertOwnerThread();
    gemma4_unified_prepare_pos_tables(runtime, pos_embedding_.tensor(), mm_posemb_size_,
                                      mm_embed_dim_, pos_x_table_, pos_y_table_);
}

infinilm::runtime::Tensor Gemma4UnifiedVisionPatchEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &position_x,
    const infinilm::runtime::Tensor &position_y) const {
    runtime.assertOwnerThread();
    if (!pixel_values || pixel_values->ndim() != 2 || pixel_values->size(1) != patch_dim_
        || pixel_values->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified vision expects pixel_values [num_patches, patch_dim]");
    }
    if (position_x->ndim() != 1 || position_y->ndim() != 1 || position_x->numel() != pixel_values->size(0)
        || position_y->numel() != pixel_values->size(0)) {
        throw std::invalid_argument("gemma4_unified vision position ids shape mismatch");
    }
    if (!pos_x_table_ || !pos_y_table_) {
        throw std::runtime_error("gemma4_unified vision positional tables are not prepared");
    }
    auto pixels = cast_to_dtype(runtime, pixel_values, dtype_);
    auto hidden = patch_ln1_->forward(runtime, pixels);
    auto dense_input = hidden;
    hidden = patch_dense_->forward(runtime, dense_input);
    hidden = patch_ln2_->forward(runtime, hidden);
    auto pos_x = lookup_table(runtime, pos_x_table_, position_x);
    auto pos_y = lookup_table(runtime, pos_y_table_, position_y);
    // HF sums the factorized x/y positional embeddings first and then adds the
    // combined positional embedding to the patch hidden states; preserve that
    // bf16 addition order instead of folding x then y into the hidden state.
    auto pos = add_tensors(runtime, pos_x, pos_y);
    hidden = add_tensors(runtime, hidden, pos);
    return pos_norm_->forward(runtime, hidden);
}

Gemma4UnifiedVisionProjection::Gemma4UnifiedVisionProjection(
    infinilm::runtime::Runtime &runtime,
    const ConfigSpec &config,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("gemma4_unified vision projection construction requires eager Runtime");
    }
    if (!config.vision.enabled || config.vision.output_proj_dims == 0 || config.hidden_size == 0) {
        throw std::invalid_argument("gemma4_unified vision projection requires valid dimensions");
    }
    try {
        embedding_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, config.vision.output_proj_dims, config.hidden_size, false, dtype);
        this->bind_child("embedding_projection", embedding_projection_);
        pre_projection_norm_ = std::make_unique<Gemma4UnifiedNoScaleRMSNorm>(
            runtime, config.vision.output_proj_dims, config.vision.rms_norm_eps, dtype);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedVisionProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs) const {
    runtime.assertOwnerThread();
    if (!inputs || inputs->ndim() != 2 || inputs->device() != runtime.device()
        || inputs->size(1) != embedding_projection_->in_features()) {
        throw std::invalid_argument("gemma4_unified vision projection expects [num_patches, output_proj_dims]");
    }
    auto projected_input = cast_to_dtype(runtime, inputs, embedding_projection_->weight()->dtype());
    auto normed = pre_projection_norm_->forward(runtime, projected_input);
    auto input = normed;
    return embedding_projection_->forward(runtime, input);
}

} // namespace infinilm::models::gemma4_unified
