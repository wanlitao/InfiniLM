"""Unit tests for Phase 0 alignment utilities (no torch/model required)."""

import json
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from alignment_utils import (  # noqa: E402
    audit_model_files,
    compare_tensors,
    greedy_compare,
    grade_logits,
    read_safetensors_keys,
    tensor_stats,
)

TEXT_CONFIG = {
    "model_type": "gemma4_unified_text",
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "global_head_dim": 16,
    "num_global_key_value_heads": 1,
    "layer_types": ["sliding_attention", "full_attention"],
    "sliding_window": 32,
    "attention_k_eq_v": True,
    "tie_word_embeddings": True,
    "use_bidirectional_attention": "vision",
    "final_logit_softcapping": 30.0,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    },
}


def _write_safetensors(path, keys):
    header = {"__metadata__": {"format": "pt"}}
    for index, key in enumerate(keys):
        header[key] = {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [index * 2, index * 2 + 2],
        }
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)


def _expected_keys():
    keys = ["model.language_model.embed_tokens.weight"]
    for index in range(2):
        prefix = f"model.language_model.layers.{index}."
        keys.append(prefix + "layer_scalar")
        keys.append(prefix + "self_attn.k_proj.weight")
        keys.append(prefix + "self_attn.q_proj.weight")
        keys.append(prefix + "self_attn.o_proj.weight")
    keys.append("model.language_model.layers.0.self_attn.v_proj.weight")
    keys.extend(
        [
            "model.vision_embedder.patch_ln1.weight",
            "model.vision_embedder.patch_dense.weight",
            "model.vision_embedder.patch_dense.bias",
            "model.vision_embedder.patch_ln2.weight",
            "model.vision_embedder.pos_embedding",
            "model.vision_embedder.pos_norm.weight",
            "model.embed_vision.embedding_projection.weight",
            "model.embed_audio.embedding_projection.weight",
        ]
    )
    return keys


class AlignmentUtilsTest(unittest.TestCase):
    def test_tensor_stats_nested_lists(self):
        stats = tensor_stats([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(stats["shape"], [2, 2])
        self.assertEqual(stats["numel"], 4)
        self.assertAlmostEqual(stats["mean"], 2.5)
        self.assertAlmostEqual(stats["min"], 1.0)
        self.assertAlmostEqual(stats["max"], 4.0)

    def test_compare_tensors_and_top1(self):
        left = [[1.0, 3.0, 2.0], [0.0, 1.0, 5.0]]
        right = [[1.0, 2.9, 3.05], [0.0, 1.0, 5.0]]
        metrics = compare_tensors(left, right, with_top1=True, label="logits")
        self.assertEqual(metrics["shape"], [2, 3])
        self.assertAlmostEqual(metrics["max_abs"], 1.05, places=5)
        self.assertEqual(metrics["top1_mismatch_count"], 1)
        self.assertAlmostEqual(metrics["top1_agreement"], 0.5)
        self.assertEqual(grade_logits(metrics), "FAIL")

    def test_compare_tensors_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare_tensors([[1.0]], [[1.0, 2.0]])

    def test_greedy_compare(self):
        result = greedy_compare([1, 2, 3, 4], [1, 2, 9, 4])
        self.assertFalse(result["exact_match"])
        self.assertFalse(result["prefix_match"])
        self.assertEqual(result["common_prefix"], 2)
        self.assertEqual(result["first_mismatch_index"], 2)
        self.assertEqual(result["first_mismatch_expected"], 3)
        self.assertEqual(result["first_mismatch_actual"], 9)
        shorter = greedy_compare([1, 2, 3, 4], [1, 2, 3])
        self.assertTrue(shorter["prefix_match"])
        self.assertFalse(shorter["exact_match"])

    def test_read_safetensors_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.safetensors"
            _write_safetensors(path, ["a", "b"])
            self.assertEqual(read_safetensors_keys(directory), ["a", "b"])

    def test_audit_model_files_ok_and_mismatch(self):
        config = {
            "model_type": "gemma4_unified",
            "tie_word_embeddings": True,
            "text_config": TEXT_CONFIG,
            "vision_config": {"model_type": "gemma4_unified_vision"},
            "audio_config": {"model_type": "gemma4_unified_audio"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)
            (path / "config.json").write_text(
                json.dumps(config), encoding="utf-8"
            )
            _write_safetensors(path / "model.safetensors", _expected_keys())
            audit = audit_model_files(directory)
            self.assertTrue(audit["all_ok"], msg=json.dumps(audit["checks"]))

            # Removing the sliding layer v_proj must be detected.
            bad_keys = [
                key
                for key in _expected_keys()
                if key != "model.language_model.layers.0.self_attn.v_proj.weight"
            ]
            _write_safetensors(path / "model.safetensors", bad_keys)
            audit_bad = audit_model_files(directory)
            self.assertFalse(audit_bad["all_ok"])


if __name__ == "__main__":
    unittest.main()
