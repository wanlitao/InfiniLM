"""Gemma 4 unified config validation tests."""

import json
import unittest


def _tiny_config(**overrides):
    config = {
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "model_type": "gemma4_unified",
        "dtype": "float32",
        "tie_word_embeddings": True,
        "image_token_id": 258880,
        "audio_token_id": 258881,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "hidden_activation": "gelu_pytorch_tanh",
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 32,
            "attention_bias": False,
            "attention_k_eq_v": True,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "use_double_wide_mlp": False,
            "enable_moe_block": False,
            "use_bidirectional_attention": "vision",
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
            },
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "model_patch_size": 8,
            "mm_embed_dim": 32,
            "mm_posemb_size": 16,
            "output_proj_dims": 32,
            "num_soft_tokens": 4,
            "rms_norm_eps": 1e-6,
        },
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_embed_dim": 16,
            "output_proj_dims": 16,
            "rms_norm_eps": 1e-6,
        },
    }
    config.update(overrides)
    return config


class Gemma4UnifiedConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from infinilm._core import device
            from infinilm.lib import _infinilm
        except (ImportError, OSError) as exc:
            raise unittest.SkipTest(f"native InfiniLM module unavailable: {exc}")
        cls._infinilm = _infinilm
        cls.device = device

    def _construct(self, config):
        return self._infinilm.InferEngine(
            json.dumps(config),
            self._infinilm.DistConfig(1),
            self.device("cpu")._underlying.type,
        )

    def test_tiny_config_constructs(self):
        engine = self._construct(_tiny_config())
        self.assertEqual(engine.model_type, "gemma4_unified")

    def test_default_layer_types_and_last_layer_forced_full(self):
        config = _tiny_config()
        config["text_config"].pop("layer_types")
        config["text_config"]["num_hidden_layers"] = 6
        self._construct(config)

        config = _tiny_config()
        config["text_config"]["layer_types"] = [
            "sliding_attention",
            "sliding_attention",
        ]
        self._construct(config)

    def test_256k_context_parses(self):
        config = _tiny_config()
        config["text_config"]["max_position_embeddings"] = 262144
        self._construct(config)

    def test_proportional_rope_requires_valid_factor(self):
        config = _tiny_config()
        config["text_config"]["rope_parameters"]["full_attention"][
            "partial_rotary_factor"
        ] = 0.0
        with self.assertRaises(Exception):
            self._construct(config)

    def test_rejects_gemma4_legacy_encoder_paths(self):
        for field, value in (
            ("num_kv_shared_layers", 2),
            ("use_double_wide_mlp", True),
            ("hidden_size_per_layer_input", 32),
            ("enable_moe_block", True),
        ):
            with self.subTest(field=field):
                config = _tiny_config()
                config["text_config"][field] = value
                with self.assertRaises(Exception):
                    self._construct(config)

    def test_rejects_invalid_model_type_and_layer_types(self):
        config = _tiny_config(model_type="gemma4")
        with self.assertRaises(Exception):
            self._construct(config)

        config = _tiny_config()
        config["text_config"]["layer_types"] = ["sliding_attention", "bogus"]
        with self.assertRaises(Exception):
            self._construct(config)

        config = _tiny_config()
        config["text_config"].pop("hidden_size")
        with self.assertRaises(Exception):
            self._construct(config)


if __name__ == "__main__":
    unittest.main()
