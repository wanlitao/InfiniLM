"""Gemma 4 unified checkpoint remap tests."""

import unittest

from infinilm.modeling_utils import _remap_gemma4_unified


def _tiny_checkpoint():
    keys = [
        "model.embed_audio.embedding_projection.weight",
        "model.embed_vision.embedding_projection.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.layer_scalar",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.post_feedforward_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.layers.0.self_attn.k_norm.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.1.input_layernorm.weight",
        "model.language_model.layers.1.layer_scalar",
        "model.language_model.layers.1.mlp.down_proj.weight",
        "model.language_model.layers.1.mlp.gate_proj.weight",
        "model.language_model.layers.1.mlp.up_proj.weight",
        "model.language_model.layers.1.post_attention_layernorm.weight",
        "model.language_model.layers.1.post_feedforward_layernorm.weight",
        "model.language_model.layers.1.pre_feedforward_layernorm.weight",
        "model.language_model.layers.1.self_attn.k_norm.weight",
        "model.language_model.layers.1.self_attn.k_proj.weight",
        "model.language_model.layers.1.self_attn.o_proj.weight",
        "model.language_model.layers.1.self_attn.q_norm.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "model.vision_embedder.patch_dense.bias",
        "model.vision_embedder.patch_dense.weight",
        "model.vision_embedder.patch_ln1.bias",
        "model.vision_embedder.patch_ln1.weight",
        "model.vision_embedder.patch_ln2.bias",
        "model.vision_embedder.patch_ln2.weight",
        "model.vision_embedder.pos_embedding",
        "model.vision_embedder.pos_norm.bias",
        "model.vision_embedder.pos_norm.weight",
    ]
    return {key: object() for key in keys}


class Gemma4UnifiedCheckpointTest(unittest.TestCase):
    def test_released_checkpoint_adds_tied_lm_head(self):
        config = {
            "model_type": "gemma4_unified",
            "tie_word_embeddings": True,
            "text_config": {
                "tie_word_embeddings": True,
                "attention_k_eq_v": True,
                "layer_types": ["sliding_attention", "full_attention"],
            },
        }
        checkpoint = _tiny_checkpoint()
        remapped = _remap_gemma4_unified(checkpoint, config)
        self.assertIs(
            remapped["lm_head.weight"],
            remapped["model.language_model.embed_tokens.weight"],
        )
        self.assertIn("model.embed_vision.embedding_projection.weight", remapped)
        self.assertIn("model.embed_audio.embedding_projection.weight", remapped)

    def test_normalizes_transformers_module_tree_names(self):
        config = {
            "model_type": "gemma4_unified",
            "tie_word_embeddings": False,
            "text_config": {"layer_types": ["sliding_attention", "full_attention"]},
        }
        state = {
            "model.embed_vision.patch_ln1.weight": 1,
            "model.embed_vision.patch_dense.bias": 2,
            "model.embed_vision.pos_embedding": 3,
            "model.embed_vision.pos_norm.weight": 4,
            "model.embed_vision.multimodal_embedder.embedding_projection.weight": 5,
            "model.embed_audio.embedding.weight": 6,
        }
        remapped = _remap_gemma4_unified(state, config)
        self.assertEqual(
            set(remapped),
            {
                "model.vision_embedder.patch_ln1.weight",
                "model.vision_embedder.patch_dense.bias",
                "model.vision_embedder.pos_embedding",
                "model.vision_embedder.pos_norm.weight",
                "model.embed_vision.embedding_projection.weight",
            },
        )

    def test_rejects_v_proj_on_full_attention_with_k_eq_v(self):
        config = {
            "model_type": "gemma4_unified",
            "text_config": {
                "attention_k_eq_v": True,
                "layer_types": ["sliding_attention", "full_attention"],
            },
        }
        state = _tiny_checkpoint()
        state["model.language_model.layers.1.self_attn.v_proj.weight"] = object()
        with self.assertRaises(ValueError):
            _remap_gemma4_unified(state, config)

    def test_remapped_keys_match_native_state_dict(self):
        try:
            import json

            from infinilm._core import device
            from infinilm.lib import _infinilm
            import pathlib
            import sys

            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from test_config import _tiny_config
        except (ImportError, OSError) as exc:
            self.skipTest(f"native InfiniLM module unavailable: {exc}")
        engine = _infinilm.InferEngine(
            json.dumps(_tiny_config()),
            _infinilm.DistConfig(1),
            device("cpu")._underlying.type,
        )
        native_keys = set(engine.state_dict_keyname())
        config = _tiny_config()
        checkpoint_keys = native_keys - {"lm_head.weight"}
        remapped = _remap_gemma4_unified(
            {key: object() for key in checkpoint_keys}, config
        )
        self.assertEqual(set(remapped), native_keys)


if __name__ == "__main__":
    unittest.main()
