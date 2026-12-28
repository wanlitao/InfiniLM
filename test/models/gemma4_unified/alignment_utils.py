"""Shared utilities for Gemma4-Unified HuggingFace alignment tooling.

Phase 0 tooling: deterministic reference capture and staged error reports.
No production code is imported or modified here.
"""

import json
import math
import os
import struct
from datetime import datetime, timezone

# Provisional Phase 0 observation thresholds. These are baseline guides for
# triage, not final acceptance gates; Phase 1 records the measured floor.
LOGIT_MAX_ABS_PASS = 0.05
LOGIT_MAX_ABS_WARN = 0.5
LOGIT_MEAN_ABS_PASS = 0.005
LOGIT_MEAN_ABS_WARN = 0.05
HIDDEN_MAX_ABS_PASS = 0.05
HIDDEN_MAX_ABS_WARN = 0.5
TOP1_AGREEMENT_PASS = 0.99
TOP1_AGREEMENT_WARN = 0.9

DEFAULT_SEED = 0


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def _is_torch_tensor(value):
    return hasattr(value, "detach") and hasattr(value, "float") and hasattr(value, "shape")


def _nested_shape(value):
    shape = []
    current = value
    while isinstance(current, (list, tuple)):
        shape.append(len(current))
        if not current:
            break
        current = current[0]
    return tuple(shape)


def _nested_flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _nested_flatten(item)
    else:
        yield float(value)


def tensor_stats(value):
    """Return dtype-agnostic summary stats for a tensor or nested sequence."""
    if _is_torch_tensor(value):
        import torch

        tensor = value.detach().to("cpu", torch.float32)
        numel = int(tensor.numel())
        shape = [int(dim) for dim in tensor.shape]
        if numel == 0:
            return {"shape": shape, "dtype": str(value.dtype), "numel": 0}
        mean = float(tensor.mean())
        std = float(tensor.std(unbiased=False))
        min_value = float(tensor.min())
        max_value = float(tensor.max())
        l2 = float(torch.sqrt((tensor * tensor).sum()))
        return {
            "shape": shape,
            "dtype": str(value.dtype),
            "numel": numel,
            "mean": mean,
            "std": std,
            "min": min_value,
            "max": max_value,
            "l2": l2,
        }
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    shape = _nested_shape(value)
    flat = list(_nested_flatten(value))
    if not flat:
        return {"shape": list(shape), "dtype": "unknown", "numel": 0}
    mean = sum(flat) / len(flat)
    variance = sum((x - mean) ** 2 for x in flat) / len(flat)
    return {
        "shape": list(shape),
        "dtype": "list",
        "numel": len(flat),
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(flat),
        "max": max(flat),
        "l2": math.sqrt(sum(x * x for x in flat)),
    }


def _top1_stats_from_rows(a_rows, b_rows):
    rows = len(a_rows)
    if rows == 0:
        return {"top1_rows": 0, "top1_mismatch_count": 0}
    mismatch = 0
    for row_a, row_b in zip(a_rows, b_rows):
        if not row_a:
            continue
        index_a = max(range(len(row_a)), key=row_a.__getitem__)
        index_b = max(range(len(row_b)), key=row_b.__getitem__)
        if index_a != index_b:
            mismatch += 1
    return {"top1_rows": rows, "top1_mismatch_count": mismatch}


def compare_tensors(expected, actual, with_top1=False, label="tensor"):
    """Compare two tensors (torch or nested lists) and return error metrics."""
    if _is_torch_tensor(expected) and _is_torch_tensor(actual):
        import torch

        left = expected.detach().to("cpu", torch.float32)
        right = actual.detach().to("cpu", torch.float32)
        if tuple(left.shape) != tuple(right.shape):
            raise ValueError(
                f"{label} shape mismatch: {tuple(left.shape)} vs {tuple(right.shape)}"
            )
        if left.numel() == 0:
            result = {
                "shape": [int(dim) for dim in left.shape],
                "max_abs": 0.0,
                "mean_abs": 0.0,
                "rms_abs": 0.0,
                "cosine": 1.0,
            }
        else:
            diff = (left - right).abs()
            max_abs = float(diff.max())
            mean_abs = float(diff.mean())
            rms_abs = float(torch.sqrt((diff * diff).mean()))
            left_norm = float(torch.linalg.vector_norm(left.reshape(-1)))
            right_norm = float(torch.linalg.vector_norm(right.reshape(-1)))
            if left_norm == 0.0 and right_norm == 0.0:
                cosine = 1.0
            elif left_norm == 0.0 or right_norm == 0.0:
                cosine = 0.0
            else:
                cosine = float((left * right).sum()) / (left_norm * right_norm)
            result = {
                "shape": [int(dim) for dim in left.shape],
                "max_abs": max_abs,
                "mean_abs": mean_abs,
                "rms_abs": rms_abs,
                "cosine": cosine,
            }
        if with_top1 and left.ndim >= 1 and left.size(-1) > 0:
            left_rows = left.reshape(-1, left.size(-1)).argmax(dim=-1)
            right_rows = right.reshape(-1, right.size(-1)).argmax(dim=-1)
            rows = int(left_rows.numel())
            mismatch = int((left_rows != right_rows).sum())
            result.update(
                {
                    "top1_rows": rows,
                    "top1_mismatch_count": mismatch,
                    "top1_agreement": 1.0 - mismatch / rows if rows else 1.0,
                }
            )
        return result

    left = expected.tolist() if hasattr(expected, "tolist") else expected
    right = actual.tolist() if hasattr(actual, "tolist") else actual
    left_shape = _nested_shape(left)
    right_shape = _nested_shape(right)
    if left_shape != right_shape:
        raise ValueError(f"{label} shape mismatch: {left_shape} vs {right_shape}")
    left_flat = list(_nested_flatten(left))
    right_flat = list(_nested_flatten(right))
    count = len(left_flat)
    if count == 0:
        result = {
            "shape": list(left_shape),
            "max_abs": 0.0,
            "mean_abs": 0.0,
            "rms_abs": 0.0,
            "cosine": 1.0,
        }
    else:
        diffs = [abs(a - b) for a, b in zip(left_flat, right_flat)]
        max_abs = max(diffs)
        mean_abs = sum(diffs) / count
        rms_abs = math.sqrt(sum(d * d for d in diffs) / count)
        left_norm = math.sqrt(sum(v * v for v in left_flat))
        right_norm = math.sqrt(sum(v * v for v in right_flat))
        if left_norm == 0.0 and right_norm == 0.0:
            cosine = 1.0
        elif left_norm == 0.0 or right_norm == 0.0:
            cosine = 0.0
        else:
            cosine = sum(a * b for a, b in zip(left_flat, right_flat)) / (
                left_norm * right_norm
            )
        result = {
            "shape": list(left_shape),
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "rms_abs": rms_abs,
            "cosine": cosine,
        }
    if with_top1 and left_shape:
        last = left_shape[-1]
        if last > 0:
            left_rows = [
                left_flat[start : start + last]
                for start in range(0, count, last)
            ]
            right_rows = [
                right_flat[start : start + last]
                for start in range(0, count, last)
            ]
            top1 = _top1_stats_from_rows(left_rows, right_rows)
            rows = top1["top1_rows"]
            result.update(top1)
            result["top1_agreement"] = (
                1.0 - top1["top1_mismatch_count"] / rows if rows else 1.0
            )
    return result


def greedy_compare(expected, actual):
    expected = list(expected)
    actual = list(actual)
    common = 0
    for left, right in zip(expected, actual):
        if left != right:
            break
        common += 1
    length = min(len(expected), len(actual))
    return {
        "expected": expected,
        "actual": actual,
        "expected_len": len(expected),
        "actual_len": len(actual),
        "common_prefix": common,
        "compared_len": length,
        "exact_match": expected == actual,
        "prefix_match": common == length,
        "first_mismatch_index": common if common < length else None,
        "first_mismatch_expected": (
            expected[common] if common < length else None
        ),
        "first_mismatch_actual": actual[common] if common < length else None,
    }


def grade_logits(metrics):
    max_abs = metrics.get("max_abs", 0.0)
    mean_abs = metrics.get("mean_abs", 0.0)
    if max_abs <= LOGIT_MAX_ABS_PASS and mean_abs <= LOGIT_MEAN_ABS_PASS:
        return "PASS"
    if max_abs <= LOGIT_MAX_ABS_WARN and mean_abs <= LOGIT_MEAN_ABS_WARN:
        return "WARN"
    return "FAIL"


def grade_hidden(metrics):
    max_abs = metrics.get("max_abs", 0.0)
    if max_abs <= HIDDEN_MAX_ABS_PASS:
        return "PASS"
    if max_abs <= HIDDEN_MAX_ABS_WARN:
        return "WARN"
    return "FAIL"


def grade_top1(metrics):
    agreement = metrics.get("top1_agreement", 1.0)
    if agreement >= TOP1_AGREEMENT_PASS:
        return "PASS"
    if agreement >= TOP1_AGREEMENT_WARN:
        return "WARN"
    return "FAIL"


def read_safetensors_keys(model_path):
    """Read tensor names from a checkpoint without loading any tensors."""
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        payload = read_json(index_path)
        return sorted(payload.get("weight_map", {}).keys())
    keys = []
    for name in sorted(os.listdir(model_path)):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(model_path, name)
        with open(path, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                continue
            header_len = struct.unpack("<Q", raw)[0]
            if header_len <= 0 or header_len > 512 * 1024 * 1024:
                raise ValueError(f"unexpected safetensors header size in {path}")
            header = json.loads(handle.read(header_len).decode("utf-8"))
        keys.extend(key for key in header if key != "__metadata__")
    return sorted(keys)


def audit_model_files(model_path):
    """Audit config.json and checkpoint keys against HF Gemma4 semantics."""
    config = read_json(os.path.join(model_path, "config.json"))
    text_config = config.get("text_config", config)
    keys = set(read_safetensors_keys(model_path))

    layer_types = text_config.get("layer_types", [])
    num_layers = int(text_config.get("num_hidden_layers", len(layer_types)))
    attention_k_eq_v = bool(text_config.get("attention_k_eq_v", False))
    tie_word_embeddings = bool(
        config.get("tie_word_embeddings", text_config.get("tie_word_embeddings", True))
    )

    checks = []

    def add_check(name, expected, actual, ok=None):
        checks.append(
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                "ok": bool(ok) if ok is not None else expected == actual,
            }
        )

    add_check("model_type", "gemma4_unified", config.get("model_type"))
    add_check(
        "num_hidden_layers",
        num_layers,
        len(layer_types) or num_layers,
    )
    full_layers = [
        index for index, kind in enumerate(layer_types) if kind == "full_attention"
    ]
    sliding_layers = [
        index for index, kind in enumerate(layer_types) if kind == "sliding_attention"
    ]
    add_check(
        "layer_type_split",
        "full+sliding partition num_layers",
        {
            "full": len(full_layers),
            "sliding": len(sliding_layers),
            "last_layer": layer_types[-1] if layer_types else None,
        },
        len(full_layers) + len(sliding_layers) == num_layers
        and (not layer_types or layer_types[-1] == "full_attention"),
    )

    missing_scalar = [
        index
        for index in range(num_layers)
        if f"model.language_model.layers.{index}.layer_scalar" not in keys
    ]
    add_check(
        "layer_scalar_keys",
        "present for every layer",
        {"missing": missing_scalar[:8], "missing_count": len(missing_scalar)},
        not missing_scalar,
    )

    if attention_k_eq_v and layer_types:
        full_with_v_proj = [
            index
            for index in full_layers
            if f"model.language_model.layers.{index}.self_attn.v_proj.weight" in keys
        ]
        sliding_without_v_proj = [
            index
            for index in sliding_layers
            if f"model.language_model.layers.{index}.self_attn.v_proj.weight"
            not in keys
        ]
        add_check(
            "attention_k_eq_v_projection_layout",
            "full layers omit v_proj; sliding layers keep v_proj",
            {
                "full_with_v_proj": full_with_v_proj,
                "sliding_without_v_proj": sliding_without_v_proj,
            },
            not full_with_v_proj and not sliding_without_v_proj,
        )

    add_check(
        "tied_lm_head",
        "absent when tie_word_embeddings" if tie_word_embeddings else "present",
        "model.language_model.lm_head.weight" in keys
        or "lm_head.weight" in keys,
        (
            "lm_head.weight" not in keys
            and "model.language_model.lm_head.weight" not in keys
        )
        if tie_word_embeddings
        else ("lm_head.weight" in keys),
    )

    embedding_present = (
        "model.language_model.embed_tokens.weight" in keys
        or "embed_tokens.weight" in keys
    )
    add_check("embedding_scale_present", True, embedding_present)

    vision_config = config.get("vision_config")
    audio_config = config.get("audio_config")
    if isinstance(vision_config, dict):
        required_vision = [
            "model.vision_embedder.patch_ln1.weight",
            "model.vision_embedder.patch_dense.weight",
            "model.vision_embedder.patch_dense.bias",
            "model.vision_embedder.patch_ln2.weight",
            "model.vision_embedder.pos_embedding",
            "model.vision_embedder.pos_norm.weight",
            "model.embed_vision.embedding_projection.weight",
        ]
        missing = [key for key in required_vision if key not in keys]
        add_check("vision_keys", "present", {"missing": missing}, not missing)
    if isinstance(audio_config, dict):
        required_audio = ["model.embed_audio.embedding_projection.weight"]
        missing = [key for key in required_audio if key not in keys]
        add_check("audio_keys", "present", {"missing": missing}, not missing)

    rope_parameters = text_config.get("rope_parameters", {})
    hf_semantics = {
        "attention_scaling": 1.0,
        "v_norm_with_scale": False,
        "v_norm_source_for_k_eq_v": "raw_k_proj_before_k_norm_and_rope",
        "sliding_window": text_config.get("sliding_window"),
        "full_attention_rope": rope_parameters.get("full_attention"),
        "sliding_attention_rope": rope_parameters.get("sliding_attention"),
        "final_logit_softcapping": text_config.get("final_logit_softcapping"),
        "use_bidirectional_attention": text_config.get(
            "use_bidirectional_attention"
        ),
        "hidden_size": text_config.get("hidden_size"),
        "num_attention_heads": text_config.get("num_attention_heads"),
        "head_dim": text_config.get("head_dim"),
        "global_head_dim": text_config.get("global_head_dim"),
        "num_key_value_heads": text_config.get("num_key_value_heads"),
        "num_global_key_value_heads": text_config.get(
            "num_global_key_value_heads"
        ),
        "num_kv_shared_layers": text_config.get("num_kv_shared_layers", 0),
        "use_double_wide_mlp": text_config.get("use_double_wide_mlp", False),
    }
    return {
        "model_path": os.path.abspath(model_path),
        "config": {
            "model_type": config.get("model_type"),
            "text_model_type": text_config.get("model_type"),
            "num_layers": num_layers,
            "full_layer_indices": full_layers,
            "sliding_layer_indices": sliding_layers,
            "attention_k_eq_v": attention_k_eq_v,
            "tie_word_embeddings": tie_word_embeddings,
        },
        "checkpoint": {
            "tensor_count": len(keys),
            "safetensors_keys_sample": sorted(keys)[:12],
        },
        "hf_semantics": hf_semantics,
        "checks": checks,
        "all_ok": all(check["ok"] for check in checks),
    }


def repo_revision(repo_root=None):
    """Return git HEAD if available; never fail when git is missing."""
    import subprocess

    cwd = repo_root or os.getcwd()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return result.stdout.strip()
    except Exception:
        return None


def format_metric(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        if abs(value) < 0.001 or abs(value) >= 1000:
            return f"{value:.3e}"
        return f"{value:.6f}"
    return str(value)
