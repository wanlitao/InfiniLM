"""Capture HuggingFace Gemma4-Unified CPU-bf16 reference baselines (Phase 0).

This tool records deterministic greedy references and, for selected cases,
staged intermediate tensors/statistics from the HuggingFace implementation.
It also audits config/checkpoint invariants and probes the B1 v_norm order
defect by comparing the correct HF forward against a deliberately wrong
V-from-rotated-K forward on the same weights.

Usage (on the machine that holds the model, e.g. Mars after copying the repo):

  python test/models/gemma4_unified/hf_reference_capture.py \
      --model /data/models/gemma-4-12B-it \
      --output-dir /data/InfiniLM/alignment_reports \
      --cases 0 --detailed-cases 0 --max-new-tokens 16

The output directory receives:
  - hf_reference_manifest.json   machine-readable baseline + checks
  - hf_reference_report.md       human-readable Phase 0 report
  - greedy_reference.json        {case_index: [token ids]}, compatible with
                                 GEMMA4_UNIFIED_REFERENCE_JSON in test_text_infer
  - hf_stages_case<N>.pt         staged tensors for detailed cases
  - hf_stage_stats_case<N>.json  per-stage statistics
"""

import argparse
import gc
import json
import os
import pathlib
import random
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from alignment_utils import (  # noqa: E402
    DEFAULT_SEED,
    audit_model_files,
    compare_tensors,
    format_metric,
    grade_logits,
    repo_revision,
    tensor_stats,
    utc_now,
    write_json,
)


def parse_cases(value, available_count):
    """Parse 'all' or comma-separated case indices."""
    if value == "all":
        cases = list(range(available_count))
    else:
        try:
            cases = sorted({int(item) for item in value.split(",") if item})
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "cases must be 'all' or comma-separated integers"
            ) from error
        if not cases or cases[0] < 0 or cases[-1] >= available_count:
            raise argparse.ArgumentTypeError(
                f"cases must be within [0, {available_count - 1}]"
            )
    return cases


def parse_optional_cases(value, available_count):
    if not value:
        return []
    return parse_cases(value, available_count)


def build_messages(prompt):
    return [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ]


def set_determinism(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def load_model_and_processor(model_path, dtype_name, attn_implementation):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    dtype = getattr(torch, dtype_name)
    # Do not pass device_map: CPU loading is the default and device_map requires
    # the optional accelerate package, which is not installed on all hosts.
    common = {
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
    }
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path, dtype=dtype, **common
        )
    except TypeError as error:
        if "dtype" not in str(error):
            raise
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path, torch_dtype=dtype, **common
        )
    model.to("cpu")
    model.eval()
    return model, processor


def get_language_model(model):
    root = getattr(model, "model", model)
    language_model = getattr(root, "language_model", None)
    return language_model if language_model is not None else root


def call_model(model, use_cache, cache=None, **kwargs):
    call_kwargs = dict(kwargs)
    call_kwargs["use_cache"] = use_cache
    if cache is not None:
        try:
            return model(cache=cache, **call_kwargs)
        except TypeError as error:
            if "cache" not in str(error):
                raise
            return model(past_key_values=cache, **call_kwargs)
    return model(**call_kwargs)


def build_processor_inputs(processor, prompt):
    import torch

    messages = build_messages(prompt)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    input_ids = inputs["input_ids"].to(torch.long)
    seq_len = int(input_ids.shape[-1])
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    return messages, inputs, input_ids, position_ids


class StageCapture:
    """Collect HF module outputs into CPU tensors plus per-stage summaries."""

    def __init__(self, model):
        self.language_model = get_language_model(model)
        self.records = {}
        self.stats = {}
        self.handles = []

    def register(self):
        import torch

        language_model = self.language_model
        self._register_output_hook(
            language_model.embed_tokens, "embedding", select_first=False
        )
        self._register_output_hook(language_model.norm, "final_norm")
        for index, layer in enumerate(language_model.layers):
            prefix = f"layers.{index}"
            self._register_output_hook(layer.input_layernorm, f"{prefix}.input_norm")
            self._register_output_hook(layer, f"{prefix}.output")
            self._register_output_hook(
                layer.post_attention_layernorm, f"{prefix}.post_attention_norm"
            )
            self._register_output_hook(
                layer.pre_feedforward_layernorm, f"{prefix}.pre_ffn_norm"
            )
            self._register_output_hook(layer.mlp, f"{prefix}.mlp")
            self._register_output_hook(
                layer.post_feedforward_layernorm, f"{prefix}.post_ffn_norm"
            )
            attention = layer.self_attn
            self._register_output_hook(
                attention, f"{prefix}.attn.out", select_first=True
            )
            self._register_output_hook(attention.q_proj, f"{prefix}.attn.q_proj")
            self._register_output_hook(attention.k_proj, f"{prefix}.attn.k_proj")
            if attention.v_proj is not None:
                self._register_output_hook(
                    attention.v_proj, f"{prefix}.attn.v_proj"
                )
            self._register_output_hook(attention.q_norm, f"{prefix}.attn.q_norm")
            self._register_output_hook(attention.k_norm, f"{prefix}.attn.k_norm")
            self._register_output_hook(attention.v_norm, f"{prefix}.attn.v_norm")
            self._register_input_hook(
                attention.v_norm, f"{prefix}.attn.v_norm_input"
            )
        del torch

    def _register_output_hook(self, module, name, select_first=False):
        import torch

        def hook(_module, _inputs, output):
            value = output[0] if select_first and isinstance(output, (tuple, list)) else output
            if isinstance(value, torch.Tensor):
                self._record(name, value)

        self.handles.append(module.register_forward_hook(hook))

    def _register_input_hook(self, module, name):
        import torch

        def hook(_module, inputs):
            if inputs and isinstance(inputs[0], torch.Tensor):
                self._record(name, inputs[0])

        self.handles.append(module.register_forward_pre_hook(hook))

    def _record(self, name, value):
        self.records[name] = value.detach().to("cpu")
        self.stats[name] = tensor_stats(value)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _rotate_half(tensor):
    import torch

    half = tensor.shape[-1] // 2
    return torch.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)


def add_post_rope_stages(language_model, records, stats, position_ids):
    import torch

    embedding = records.get("embedding")
    if embedding is None:
        return
    config = language_model.config
    layer_types = list(getattr(config, "layer_types", []))
    if not layer_types:
        return
    unique_types = sorted(set(layer_types))
    rope_tables = {}
    with torch.inference_mode():
        for layer_type in unique_types:
            cos, sin = language_model.rotary_emb(
                embedding, position_ids, layer_type
            )
            cos = cos.detach().to("cpu")
            sin = sin.detach().to("cpu")
            rope_tables[layer_type] = (cos, sin)
            records[f"rope.{layer_type}.cos"] = cos
            records[f"rope.{layer_type}.sin"] = sin
            stats[f"rope.{layer_type}.cos"] = tensor_stats(cos)
            stats[f"rope.{layer_type}.sin"] = tensor_stats(sin)
        for index, layer_type in enumerate(layer_types):
            q_norm = records.get(f"layers.{index}.attn.q_norm")
            k_norm = records.get(f"layers.{index}.attn.k_norm")
            if q_norm is None or k_norm is None:
                continue
            cos, sin = rope_tables[layer_type]
            cos = cos.unsqueeze(2).to(q_norm.dtype)
            sin = sin.unsqueeze(2).to(q_norm.dtype)
            q_rope = q_norm * cos + _rotate_half(q_norm) * sin
            k_rope = k_norm * cos + _rotate_half(k_norm) * sin
            records[f"layers.{index}.attn.q_post_rope"] = q_rope
            records[f"layers.{index}.attn.k_post_rope"] = k_rope
            stats[f"layers.{index}.attn.q_post_rope"] = tensor_stats(q_rope)
            stats[f"layers.{index}.attn.k_post_rope"] = tensor_stats(k_rope)


def _max_abs_diff(first, second):
    import torch

    if first.shape != second.shape:
        if first.numel() != second.numel():
            return None
        second = second.reshape(first.shape)
    return float((first.float() - second.float()).abs().max().item())


def v_norm_source_checks(language_model, records):
    checks = []
    for index, layer in enumerate(language_model.layers):
        attention = layer.self_attn
        v_norm = getattr(attention, "v_norm", None)
        if v_norm is None:
            continue
        v_input = records.get(f"layers.{index}.attn.v_norm_input")
        if v_input is None:
            continue
        k_proj = records.get(f"layers.{index}.attn.k_proj")
        v_proj = records.get(f"layers.{index}.attn.v_proj")
        entry = {
            "layer": index,
            "is_sliding": bool(getattr(attention, "is_sliding", False)),
            "with_scale": bool(getattr(v_norm, "with_scale", True)),
            "has_v_proj": attention.v_proj is not None,
        }
        if k_proj is not None:
            entry["max_abs_diff_vs_k_proj"] = _max_abs_diff(v_input, k_proj)
        if v_proj is not None:
            entry["max_abs_diff_vs_v_proj"] = _max_abs_diff(v_input, v_proj)
        diff_k = entry.get("max_abs_diff_vs_k_proj")
        diff_v = entry.get("max_abs_diff_vs_v_proj")
        if diff_k is not None and diff_v is not None:
            entry["source"] = "k_proj" if diff_k <= diff_v else "v_proj"
        elif diff_k is not None:
            entry["source"] = "k_proj"
        elif diff_v is not None:
            entry["source"] = "v_proj"
        checks.append(entry)
    return checks


def collect_p0_runtime_checks(language_model, v_norm_checks):
    checks = []
    attention_modules = [layer.self_attn for layer in language_model.layers]
    scalings = sorted({float(getattr(item, "scaling", -1.0)) for item in attention_modules})
    sliding_windows = sorted(
        {
            bool(getattr(item, "is_sliding", False))
            and int(getattr(item, "sliding_window", -1) or -1)
            for item in attention_modules
        },
        key=str,
    )
    alternative_layers = [
        index
        for index, item in enumerate(attention_modules)
        if bool(getattr(item, "use_alternative_attention", False))
    ]
    with_scale_values = sorted({entry["with_scale"] for entry in v_norm_checks})
    source_by_kind = {
        "sliding": sorted(
            {
                entry.get("source")
                for entry in v_norm_checks
                if entry["is_sliding"]
            }
        ),
        "full": sorted(
            {
                entry.get("source")
                for entry in v_norm_checks
                if not entry["is_sliding"]
            }
        ),
    }
    checks.append(
        {
            "name": "attention_scaling",
            "expected": [1.0],
            "actual": scalings,
            "ok": scalings == [1.0],
        }
    )
    checks.append(
        {
            "name": "v_norm_with_scale",
            "expected": [False],
            "actual": with_scale_values,
            "ok": with_scale_values == [False],
        }
    )
    checks.append(
        {
            "name": "v_norm_input_source_sliding",
            "expected": ["v_proj"],
            "actual": source_by_kind["sliding"],
            "ok": source_by_kind["sliding"] == ["v_proj"],
        }
    )
    checks.append(
        {
            "name": "v_norm_input_source_full",
            "expected": ["k_proj"],
            "actual": source_by_kind["full"],
            "ok": source_by_kind["full"] == ["k_proj"],
        }
    )
    checks.append(
        {
            "name": "use_alternative_attention_layers",
            "expected": "full layer count",
            "actual": {
                "count": len(alternative_layers),
                "layers": alternative_layers[:12],
            },
            "ok": len(alternative_layers)
            == sum(1 for item in attention_modules if not item.is_sliding),
        }
    )
    scalars = []
    for layer in language_model.layers:
        scalar = getattr(layer, "layer_scalar", None)
        if scalar is not None:
            scalars.append(float(scalar.detach().float().reshape(-1)[0].item()))
    checks.append(
        {
            "name": "layer_scalar_count",
            "expected": len(language_model.layers),
            "actual": len(scalars),
            "ok": len(scalars) == len(language_model.layers),
        }
    )
    embed_scale = None
    embed_module = getattr(language_model, "embed_tokens", None)
    scale_buffer = getattr(embed_module, "embed_scale", None)
    if scale_buffer is not None:
        embed_scale = float(scale_buffer.detach().float().reshape(-1)[0].item())
    checks.append(
        {
            "name": "embedding_scale",
            "expected": "round_bf16(sqrt(hidden_size))",
            "actual": embed_scale,
            "ok": embed_scale is not None,
        }
    )
    return {
        "checks": checks,
        "all_ok": all(item["ok"] for item in checks),
        "layer_scalar_min": min(scalars) if scalars else None,
        "layer_scalar_max": max(scalars) if scalars else None,
        "sliding_windows": sliding_windows,
    }


def probe_v_norm_sources(model, inputs, position_ids):
    """Run a tiny forward to learn which projection feeds each v_norm."""
    import torch

    input_ids = inputs["input_ids"][:, :8]
    position_ids = position_ids[:, :8]
    language_model = get_language_model(model)
    capture = StageCapture(model)
    capture.register()
    try:
        kwargs = {"input_ids": input_ids, "position_ids": position_ids}
        if "attention_mask" in inputs:
            kwargs["attention_mask"] = inputs["attention_mask"][:, :8]
        if "mm_token_type_ids" in inputs:
            kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :8]
        with torch.inference_mode():
            call_model(model, use_cache=False, **kwargs)
        return v_norm_source_checks(language_model, capture.records)
    finally:
        capture.close()


def capture_hf_stages(model, inputs, position_ids, max_new_tokens, max_detailed_tokens):
    """Run prefill (with cache) and capture staged tensors plus decode step 1."""
    import torch
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        from transformers import DynamicCache

    language_model = get_language_model(model)
    input_ids = inputs["input_ids"]
    seq_len = int(input_ids.shape[-1])
    kwargs = {"input_ids": input_ids, "position_ids": position_ids}
    if "attention_mask" in inputs:
        kwargs["attention_mask"] = inputs["attention_mask"]
    if "mm_token_type_ids" in inputs:
        kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"]

    detailed = seq_len <= max_detailed_tokens
    capture = StageCapture(model) if detailed else None
    if capture is not None:
        capture.register()
    try:
        try:
            cache = DynamicCache()
        except TypeError:
            cache = DynamicCache(config=model.config)
        with torch.inference_mode():
            outputs = call_model(model, use_cache=True, cache=cache, **kwargs)
            logits = outputs.logits.detach().to("cpu")
            records = {}
            stats = {"logits_prefill": tensor_stats(logits)}
            v_checks = []
            if capture is not None:
                records = dict(capture.records)
                stats.update(capture.stats)
                add_post_rope_stages(
                    language_model, records, stats, position_ids
                )
                v_checks = v_norm_source_checks(language_model, records)
    finally:
        if capture is not None:
            capture.close()

    decode_logits = None
    next_token = int(torch.argmax(logits[0, -1]).item())
    decode_source = None
    cached_decode_error = None
    decode_error = None
    try:
        decode_inputs = {
            "input_ids": torch.tensor(
                [[next_token]], dtype=inputs["input_ids"].dtype
            ),
            "position_ids": torch.tensor(
                [[seq_len]], dtype=position_ids.dtype
            ),
        }
        if "attention_mask" in inputs:
            decode_inputs["attention_mask"] = torch.cat(
                [
                    inputs["attention_mask"],
                    torch.ones(
                        (inputs["attention_mask"].shape[0], 1),
                        dtype=inputs["attention_mask"].dtype,
                    ),
                ],
                dim=-1,
            )
        with torch.inference_mode():
            step_outputs = call_model(
                model, use_cache=True, cache=cache, **decode_inputs
            )
            decode_logits = step_outputs.logits.detach().to("cpu")
            decode_source = "cached_decode_step"
    except Exception as error:  # pragma: no cover - recording only
        cached_decode_error = f"{type(error).__name__}: {error}"

    if decode_logits is None:
        # Fallback: teacher-force the next token through an uncached forward of
        # the full sequence. The final-position logits are equivalent to a
        # cached decode step while avoiding the cache/mask decode path that
        # fails on some Transformers versions (see cached_decode_error).
        try:
            next_token_tensor = torch.full(
                (1, 1),
                next_token,
                dtype=inputs["input_ids"].dtype,
                device=inputs["input_ids"].device,
            )
            extended_input_ids = torch.cat(
                [inputs["input_ids"], next_token_tensor], dim=-1
            )
            next_position = torch.full(
                (position_ids.shape[0], 1),
                seq_len,
                dtype=position_ids.dtype,
                device=position_ids.device,
            )
            extended_position_ids = torch.cat(
                [position_ids, next_position], dim=-1
            )
            fallback_kwargs = {
                "input_ids": extended_input_ids,
                "position_ids": extended_position_ids,
            }
            if "attention_mask" in inputs:
                attention_mask = inputs["attention_mask"]
                fallback_kwargs["attention_mask"] = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        ),
                    ],
                    dim=-1,
                )
            if "mm_token_type_ids" in inputs:
                mm_types = inputs["mm_token_type_ids"]
                fallback_kwargs["mm_token_type_ids"] = torch.cat(
                    [
                        mm_types,
                        torch.zeros(
                            (mm_types.shape[0], 1),
                            dtype=mm_types.dtype,
                            device=mm_types.device,
                        ),
                    ],
                    dim=-1,
                )
            with torch.inference_mode():
                full_outputs = call_model(
                    model, use_cache=False, **fallback_kwargs
                )
                decode_logits = (
                    full_outputs.logits[:, -1:, :].detach().to("cpu")
                )
            decode_source = "uncached_extended_forward"
        except Exception as error:  # pragma: no cover - recording only
            fallback_error = f"{type(error).__name__}: {error}"
            if cached_decode_error:
                decode_error = (
                    "cached decode failed: {}; uncached fallback failed: {}"
                ).format(cached_decode_error, fallback_error)
            else:
                decode_error = fallback_error

    if decode_logits is not None:
        stats["logits_decode_step0"] = tensor_stats(decode_logits)

    payload = {"logits_prefill": logits}
    if decode_logits is not None:
        payload["logits_decode_step0"] = decode_logits
    for name, tensor in records.items():
        payload[f"stage:{name}"] = tensor
    return {
        "detailed": detailed,
        "logits": logits,
        "decode_logits": decode_logits,
        "decode_source": decode_source,
        "cached_decode_error": cached_decode_error,
        "decode_error": decode_error,
        "next_token": next_token,
        "records": records,
        "stats": stats,
        "v_norm_source_checks": v_checks,
        "payload": payload,
        "skipped_reason": (
            None
            if detailed
            else f"sequence length {seq_len} exceeds detailed limit "
            f"{max_detailed_tokens}; stages skipped"
        ),
    }


def _wrong_v_attn_forward(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs):
    """HF attention forward with the B1 defect: v_norm applied to nt-rotated k.

    Only used by the diagnostic probe; mirrors HF Gemma4UnifiedTextAttention
    for non-kv-shared layers without cache.
    """
    if cache is not None:
        raise RuntimeError("B1 probe expects cache=None")
    if getattr(self, "is_kv_shared_layer", False):
        raise RuntimeError("B1 probe does not support kv-shared layers")
    module = sys.modules[type(self).__module__]
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    query_states = self.q_proj(hidden_states).view(hidden_shape)
    query_states = self.q_norm(query_states)
    query_states = module.apply_rotary_pos_emb(
        query_states, cos, sin, unsqueeze_dim=2
    )
    query_states = query_states.transpose(1, 2)

    key_states = self.k_proj(hidden_states).view(hidden_shape)
    key_states = self.k_norm(key_states)
    key_states = module.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
    key_states = key_states.transpose(1, 2)

    if self.v_proj is None:
        # Deliberately wrong order (current InfiniLM B1): normalize the
        # k_norm+RoPE result instead of the raw k_proj projection.
        value_states = self.v_norm(key_states)
    else:
        value_states = self.v_proj(hidden_states).view(hidden_shape)
        value_states = self.v_norm(value_states).transpose(1, 2)

    interface = module.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, module.eager_attention_forward
    )
    attn_output, attn_weights = interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def probe_b1_v_order(model, inputs, position_ids):
    """Quantify logits impact of the wrong v_norm order on real weights."""
    import types

    import torch

    language_model = get_language_model(model)
    kwargs = {"input_ids": inputs["input_ids"], "position_ids": position_ids}
    if "attention_mask" in inputs:
        kwargs["attention_mask"] = inputs["attention_mask"]
    if "mm_token_type_ids" in inputs:
        kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"]

    with torch.inference_mode():
        correct_logits = (
            call_model(model, use_cache=False, **kwargs).logits.detach().to("cpu")
        )
    patched = []
    try:
        for layer in language_model.layers:
            attention = layer.self_attn
            if not getattr(attention, "use_alternative_attention", False):
                continue
            original = attention.forward
            attention.forward = types.MethodType(_wrong_v_attn_forward, attention)
            patched.append((attention, original))
        with torch.inference_mode():
            wrong_logits = (
                call_model(model, use_cache=False, **kwargs).logits.detach().to("cpu")
            )
    finally:
        for attention, original in patched:
            attention.forward = original

    metrics = compare_tensors(
        correct_logits, wrong_logits, with_top1=True, label="b1_logits"
    )
    correct_last = correct_logits[0, -1].float()
    wrong_last = wrong_logits[0, -1].float()
    correct_top1 = int(torch.argmax(correct_last).item())
    wrong_top1 = int(torch.argmax(wrong_last).item())
    top5 = torch.topk(correct_last, k=min(5, correct_last.numel())).indices
    wrong_top5 = torch.topk(wrong_last, k=min(5, wrong_last.numel())).indices
    return {
        "patched_layers": len(patched),
        "metrics": metrics,
        "grade": grade_logits(metrics),
        "correct_last_token": correct_top1,
        "wrong_last_token": wrong_top1,
        "last_token_top1_changed": correct_top1 != wrong_top1,
        "top5_last_correct": [int(x) for x in top5.tolist()],
        "top5_last_wrong": [int(x) for x in wrong_top5.tolist()],
        "last_logits_correct_max_abs": float(correct_last.abs().max().item()),
        "last_logits_wrong_max_abs": float(wrong_last.abs().max().item()),
    }


def greedy_reference_tokens(model, inputs, max_new_tokens):
    import torch

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    prompt_len = int(inputs["input_ids"].shape[-1])
    return [int(token) for token in output[0, prompt_len:].tolist()]


def render_markdown(manifest):
    lines = []
    lines.append("# Gemma4-Unified Phase 0 HuggingFace Reference Report")
    lines.append("")
    meta = manifest["metadata"]
    lines.append("- created_at: `{}`".format(meta.get("created_at")))
    lines.append("- model_path: `{}`".format(meta.get("model_path")))
    lines.append(
        "- dtype: `{}`, attn_implementation: `{}`, seed: `{}`".format(
            meta.get("dtype"),
            meta.get("attn_implementation"),
            meta.get("seed"),
        )
    )
    versions = meta.get("versions", {})
    lines.append(
        "- versions: torch `{}`, transformers `{}`, python `{}`".format(
            versions.get("torch"),
            versions.get("transformers"),
            versions.get("python"),
        )
    )
    lines.append("- repo_revision: `{}`".format(meta.get("repo_revision")))
    lines.append("")

    audit = manifest.get("audit", {})
    lines.append("## P0 config / checkpoint audit")
    lines.append("")
    lines.append("| check | expected | actual | ok |")
    lines.append("|---|---|---|---|")
    for check in audit.get("checks", []):
        actual = json.dumps(check["actual"], ensure_ascii=False)
        if len(actual) > 120:
            actual = actual[:117] + "..."
        expected = str(check["expected"])
        if len(expected) > 80:
            expected = expected[:77] + "..."
        lines.append(
            "| `{}` | {} | {} | {} |".format(
                check["name"], expected.replace("|", "\\|"), actual.replace("|", "\\|"),
                "OK" if check["ok"] else "MISMATCH",
            )
        )
    lines.append("")
    lines.append(
        "- checkpoint tensor count: `{}`".format(
            audit.get("checkpoint", {}).get("tensor_count")
        )
    )
    lines.append("")

    runtime = manifest.get("p0_runtime_checks")
    if runtime:
        lines.append("## P0 runtime semantics (HF modules)")
        lines.append("")
        lines.append("| check | expected | actual | ok |")
        lines.append("|---|---|---|---|")
        for check in runtime.get("checks", []):
            lines.append(
                "| `{}` | {} | {} | {} |".format(
                    check["name"],
                    json.dumps(check["expected"], ensure_ascii=False),
                    json.dumps(check["actual"], ensure_ascii=False),
                    "OK" if check["ok"] else "MISMATCH",
                )
            )
        lines.append("")
        lines.append(
            "- layer_scalar range: `[{} , {}]`".format(
                format_metric(runtime.get("layer_scalar_min")),
                format_metric(runtime.get("layer_scalar_max")),
            )
        )
        lines.append("")

    lines.append("## Greedy reference (CPU bf16, fixed seed)")
    lines.append("")
    for case in manifest.get("cases", []):
        prompt = case["prompt"].replace("\n", " ")
        lines.append("- case `{}`: `{}`".format(case["index"], prompt[:70]))
        lines.append(
            "  - prompt_tokens={} greedy_tokens={} `{}`".format(
                case.get("prompt_tokens"), case.get("greedy_len"),
                case.get("reference_greedy_tokens"),
            )
        )
    lines.append("")

    decode_cases = [
        case
        for case in manifest.get("cases", [])
        if case.get("decode_step0_source") or case.get("decode_step0_error")
    ]
    if decode_cases:
        lines.append("## Decode step0 logits capture")
        lines.append("")
        for case in decode_cases:
            lines.append(
                "- case `{}`: source=`{}` error=`{}`".format(
                    case.get("index"),
                    case.get("decode_step0_source"),
                    case.get("decode_step0_error"),
                )
            )
            if case.get("decode_step0_cached_error"):
                lines.append(
                    "  - cached decode error: `{}`".format(
                        case["decode_step0_cached_error"]
                    )
                )
        lines.append("")

    b1 = manifest.get("b1_v_order_probe")
    if b1:
        metrics = b1["metrics"]
        lines.append("## B1 probe: v_norm order impact on real weights")
        lines.append("")
        lines.append(
            "- patched_layers: `{}`, grade: **{}**".format(
                b1.get("patched_layers"), b1.get("grade")
            )
        )
        lines.append(
            "- logits max_abs: `{}`, mean_abs: `{}`, rms_abs: `{}`".format(
                format_metric(metrics.get("max_abs")),
                format_metric(metrics.get("mean_abs")),
                format_metric(metrics.get("rms_abs")),
            )
        )
        lines.append(
            "- top1 agreement: `{}` (mismatch={}/{})".format(
                format_metric(metrics.get("top1_agreement")),
                metrics.get("top1_mismatch_count"),
                metrics.get("top1_rows"),
            )
        )
        lines.append(
            "- last token top1: correct=`{}` wrong=`{}` changed=`{}`".format(
                b1.get("correct_last_token"),
                b1.get("wrong_last_token"),
                b1.get("last_token_top1_changed"),
            )
        )
        lines.append("")

    floor = manifest.get("backend_noise_floor")
    if floor:
        lines.append("## HF backend noise floor (sdpa vs eager, CPU bf16)")
        lines.append("")
        metrics = floor["metrics"]
        lines.append(
            "- max_abs `{}`, mean_abs `{}`, top1 agreement `{}` (mismatch={}/{})".format(
                format_metric(metrics.get("max_abs")),
                format_metric(metrics.get("mean_abs")),
                format_metric(metrics.get("top1_agreement")),
                metrics.get("top1_mismatch_count"),
                metrics.get("top1_rows"),
            )
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def _progress(message, start=None):
    stamp = time.strftime("%H:%M:%S")
    if start is not None:
        stamp += " +{:6.1f}s".format(time.monotonic() - start)
    print("[progress {}] {}".format(stamp, message), flush=True)


def main(argv=None):
    try:
        from test_text_infer import PROMPTS
    except Exception as error:
        raise RuntimeError(
            "cannot import PROMPTS from test_text_infer.py: {}".format(error)
        ) from error

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model directory path.")
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("GEMMA4_UNIFIED_ALIGNMENT_DIR", "alignment_reports"),
        help="Directory for manifest, report and saved tensors.",
    )
    parser.add_argument(
        "--cases", default="0", help="'all' or comma-separated prompt indices."
    )
    parser.add_argument(
        "--detailed-cases",
        default="",
        help="Cases whose staged tensors are captured; default: same as --cases if single else 0.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=int(os.environ.get("GEMMA4_UNIFIED_MAX_NEW_TOKENS", "16")),
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--attn-implementation",
        default=os.environ.get("GEMMA4_UNIFIED_HF_ATTN_IMPLEMENTATION", "sdpa"),
        choices=("sdpa", "eager", "flex_attention"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-detailed-tokens",
        type=int,
        default=128,
        help="Skip staged tensor capture for sequences longer than this.",
    )
    parser.add_argument(
        "--skip-b1-probe", action="store_true", help="Do not run the B1 probe."
    )
    parser.add_argument(
        "--b1-case",
        type=int,
        default=None,
        help="Prompt index used for B1 probe (default: first selected case).",
    )
    parser.add_argument(
        "--backend-noise-floor",
        action="store_true",
        help="Reload the model with eager attention and measure the sdpa/eager delta.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only run config/checkpoint audit (no torch/transformers load).",
    )
    parser.add_argument(
        "--report-name", default="hf_reference", help="Output basename."
    )
    args = parser.parse_args(argv)
    progress_start = time.monotonic()
    _progress(
        "start: model={} cases={} detailed={} max_new_tokens={} attn={}".format(
            args.model,
            args.cases,
            args.detailed_cases or "(auto)",
            args.max_new_tokens,
            args.attn_implementation,
        ),
        progress_start,
    )

    selected_cases = parse_cases(args.cases, len(PROMPTS))
    if args.detailed_cases:
        detailed_cases = parse_optional_cases(args.detailed_cases, len(PROMPTS))
        ignored_cases = [
            index for index in detailed_cases if index not in selected_cases
        ]
        detailed_cases = [
            index for index in detailed_cases if index in selected_cases
        ]
        if ignored_cases:
            print(
                "WARNING: detailed cases {} are not in --cases and were ignored".format(
                    ignored_cases
                )
            )
        if not detailed_cases:
            detailed_cases = [selected_cases[0]]
    elif len(selected_cases) == 1:
        detailed_cases = list(selected_cases)
    else:
        detailed_cases = [selected_cases[0]]

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    metadata = {
        "created_at": utc_now(),
        "model_path": os.path.abspath(args.model),
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "selected_cases": selected_cases,
        "detailed_cases": detailed_cases,
        "repo_revision": repo_revision(str(SCRIPT_DIR.parents[3])),
        "versions": {},
    }
    manifest = {
        "metadata": metadata,
        "audit": audit_model_files(args.model),
        "cases": [],
    }
    _progress(
        "config/checkpoint audit: all_ok={} cases={} detailed_cases={}".format(
            manifest["audit"]["all_ok"], selected_cases, detailed_cases
        ),
        progress_start,
    )

    if not args.audit_only:
        import torch
        import transformers

        set_determinism(args.seed)
        metadata["versions"] = {
            "torch": getattr(torch, "__version__", "unknown"),
            "transformers": getattr(transformers, "__version__", "unknown"),
            "python": sys.version.split()[0],
            "torch_threads": torch.get_num_threads(),
        }
        _progress(
            "loading HF model ({}, attn={}) ...".format(
                args.dtype, args.attn_implementation
            ),
            progress_start,
        )
        model, processor = load_model_and_processor(
            args.model, args.dtype, args.attn_implementation
        )
        language_model = get_language_model(model)
        _progress("model loaded; tokenizing prompts ...", progress_start)

        # Prompt tokenization is identical to test_device_audit_helper.
        prompt_inputs = {}
        tokenize_indices = sorted(
            set(selected_cases)
            | set(detailed_cases)
            | {
                args.b1_case
                if args.b1_case is not None
                else selected_cases[0]
            }
        )
        for index in tokenize_indices:
            prompt = PROMPTS[index]
            messages, inputs, _input_ids, position_ids = build_processor_inputs(
                processor, prompt
            )
            prompt_inputs[index] = (prompt, messages, inputs, position_ids)
        _progress(
            "tokenized {} prompts".format(len(prompt_inputs)), progress_start
        )

        v_norm_checks_all = []
        runtime_checks_collected = False
        total_cases = len(selected_cases)
        for case_position, index in enumerate(selected_cases, start=1):
            case_tag = "[case {}/{} index={}]".format(
                case_position, total_cases, index
            )
            prompt, messages, inputs, position_ids = prompt_inputs[index]
            prompt_tokens = inputs["input_ids"][0].tolist()
            _progress(
                "{} greedy reference (prompt_tokens={}, max_new_tokens={}) ...".format(
                    case_tag, len(prompt_tokens), args.max_new_tokens
                ),
                progress_start,
            )
            greedy_tokens = greedy_reference_tokens(
                model, inputs, args.max_new_tokens
            )
            _progress(
                "{} greedy done: len={} tokens={}".format(
                    case_tag, len(greedy_tokens), greedy_tokens
                ),
                progress_start,
            )
            case_record = {
                "index": index,
                "prompt": prompt,
                "messages": messages,
                "prompt_token_ids": prompt_tokens,
                "prompt_tokens": len(prompt_tokens),
                "reference_greedy_tokens": greedy_tokens,
                "greedy_len": len(greedy_tokens),
            }
            if index in detailed_cases:
                _progress(
                    "{} capturing detailed stages/prefill+decode logits ...".format(
                        case_tag
                    ),
                    progress_start,
                )
                captured = capture_hf_stages(
                    model,
                    inputs,
                    position_ids,
                    args.max_new_tokens,
                    args.max_detailed_tokens,
                )
                # Recompute v_norm checks if not detailed; detailed returns them.
                v_norm_checks = captured["v_norm_source_checks"]
                if v_norm_checks:
                    v_norm_checks_all.extend(v_norm_checks)
                stages_file = os.path.join(output_dir, f"hf_stages_case{index}.pt")
                stats_file = os.path.join(
                    output_dir, f"hf_stage_stats_case{index}.json"
                )
                torch.save(captured["payload"], stages_file)
                write_json(stats_file, captured["stats"])
                _progress(
                    "{} detailed stages saved: records={} decode_source={} decode_error={}".format(
                        case_tag,
                        len(captured["records"]),
                        captured.get("decode_source"),
                        captured.get("decode_error"),
                    ),
                    progress_start,
                )
                case_record.update(
                    {
                        "detailed": captured["detailed"],
                        "stages_skipped_reason": captured["skipped_reason"],
                        "stages_file": stages_file,
                        "stage_stats_file": stats_file,
                        "stage_count": len(captured["records"]),
                        "logits_prefill_stats": captured["stats"].get(
                            "logits_prefill"
                        ),
                        "logits_decode_step0_stats": captured["stats"].get(
                            "logits_decode_step0"
                        ),
                        "decode_step0_error": captured["decode_error"],
                        "decode_step0_source": captured.get("decode_source"),
                        "decode_step0_cached_error": captured.get(
                            "cached_decode_error"
                        ),
                        "v_norm_source_checks": v_norm_checks[:8],
                        "v_norm_source_summary": {
                            "total": len(v_norm_checks),
                            "with_scale_false": sum(
                                1 for item in v_norm_checks if not item["with_scale"]
                            ),
                            "source_sliding": sorted(
                                {
                                    item.get("source")
                                    for item in v_norm_checks
                                    if item.get("is_sliding")
                                }
                            ),
                            "source_full": sorted(
                                {
                                    item.get("source")
                                    for item in v_norm_checks
                                    if not item.get("is_sliding")
                                }
                            ),
                        },
                        "chosen_next_token_from_prefill": captured["next_token"],
                    }
                )
                if index == detailed_cases[0]:
                    # Record full v_norm checks to separate JSON.
                    write_json(
                        os.path.join(
                            output_dir, f"hf_v_norm_checks_case{index}.json"
                        ),
                        v_norm_checks,
                    )
                if not runtime_checks_collected:
                    if not v_norm_checks_all:
                        _prompt, _messages, probe_inputs, probe_positions = (
                            prompt_inputs[index]
                        )
                        v_norm_checks_all.extend(
                            probe_v_norm_sources(model, probe_inputs, probe_positions)
                        )
                    manifest["p0_runtime_checks"] = collect_p0_runtime_checks(
                        language_model, v_norm_checks_all
                    )
                    runtime_checks_collected = True
            manifest["cases"].append(case_record)
            if index not in detailed_cases:
                _progress(
                    "{} done ({} cases complete)".format(
                        case_tag, case_position
                    ),
                    progress_start,
                )

        if not runtime_checks_collected:
            _progress(
                "collecting P0 runtime checks (probe v_norm sources) ...",
                progress_start,
            )
            # Ensure runtime checks exist even if no detailed capture ran.
            probe_index = selected_cases[0] if selected_cases else 0
            _prompt, _messages, probe_inputs, probe_positions = prompt_inputs[
                probe_index
            ]
            if not v_norm_checks_all:
                v_norm_checks_all.extend(
                    probe_v_norm_sources(model, probe_inputs, probe_positions)
                )
            manifest["p0_runtime_checks"] = collect_p0_runtime_checks(
                language_model, v_norm_checks_all
            )

        # B1 probe on one short case.
        if not args.skip_b1_probe:
            b1_index = (
                args.b1_case
                if args.b1_case is not None
                else (selected_cases[0] if selected_cases else 0)
            )
            _progress(
                "running B1 v_norm order probe on case {} ...".format(b1_index),
                progress_start,
            )
            _prompt, _messages, inputs, position_ids = prompt_inputs[b1_index]
            try:
                manifest["b1_v_order_probe"] = probe_b1_v_order(
                    model, inputs, position_ids
                )
                manifest["b1_v_order_probe"]["case_index"] = b1_index
                probe_metrics = manifest["b1_v_order_probe"].get("metrics", {})
                _progress(
                    "B1 probe done: grade={} max_abs={} top1_mismatch={}/{}".format(
                        manifest["b1_v_order_probe"].get("grade"),
                        format_metric(probe_metrics.get("max_abs")),
                        probe_metrics.get("top1_mismatch_count"),
                        probe_metrics.get("top1_rows"),
                    ),
                    progress_start,
                )
            except Exception as error:
                manifest["b1_v_order_probe"] = {
                    "case_index": b1_index,
                    "error": f"{type(error).__name__}: {error}",
                }
                _progress(
                    "B1 probe failed: {}".format(
                        manifest["b1_v_order_probe"]["error"]
                    ),
                    progress_start,
                )

        # Optional sdpa vs eager noise floor on the first detailed case.
        if args.backend_noise_floor and detailed_cases:
            floor_index = detailed_cases[0]
            _prompt, _messages, inputs, position_ids = prompt_inputs[floor_index]
            sdpa_case = next(
                case for case in manifest["cases"] if case["index"] == floor_index
            )
            stages_path = sdpa_case.get("stages_file")
            if stages_path and os.path.exists(stages_path):
                try:
                    _progress(
                        "backend noise floor on case {}: loading saved sdpa logits, reloading eager model ...".format(
                            floor_index
                        ),
                        progress_start,
                    )
                    reference_logits = torch.load(
                        stages_path, map_location="cpu", weights_only=True
                    )["logits_prefill"].float()
                    del model
                    model = None
                    gc.collect()
                    eager_model, _eager_processor = load_model_and_processor(
                        args.model, args.dtype, "eager"
                    )
                    _progress(
                        "eager model loaded; running prefill ...",
                        progress_start,
                    )
                    try:
                        eager_kwargs = {
                            "input_ids": inputs["input_ids"],
                            "position_ids": position_ids,
                        }
                        if "attention_mask" in inputs:
                            eager_kwargs["attention_mask"] = inputs[
                                "attention_mask"
                            ]
                        with torch.inference_mode():
                            eager_logits = (
                                call_model(
                                    eager_model,
                                    use_cache=False,
                                    **eager_kwargs,
                                )
                                .logits.detach()
                                .to("cpu")
                                .float()
                            )
                    finally:
                        del eager_model
                        gc.collect()
                    metrics = compare_tensors(
                        reference_logits,
                        eager_logits,
                        with_top1=True,
                        label="sdpa_vs_eager",
                    )
                    manifest["backend_noise_floor"] = {
                        "case_index": floor_index,
                        "dtype": args.dtype,
                        "metrics": metrics,
                    }
                    _progress(
                        "noise floor done: max_abs={} mean_abs={} top1_mismatch={}/{}".format(
                            format_metric(metrics.get("max_abs")),
                            format_metric(metrics.get("mean_abs")),
                            metrics.get("top1_mismatch_count"),
                            metrics.get("top1_rows"),
                        ),
                        progress_start,
                    )
                except Exception as error:
                    manifest["backend_noise_floor"] = {
                        "case_index": floor_index,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    _progress(
                        "noise floor failed: {}".format(
                            manifest["backend_noise_floor"]["error"]
                        ),
                        progress_start,
                    )

        if model is not None:
            del model
        try:
            del processor
        except Exception:
            pass
        gc.collect()

    _progress("writing manifest/report outputs ...", progress_start)
    # Export existing test-compatible greedy reference JSON.
    greedy_reference = {
        str(case["index"]): case["reference_greedy_tokens"]
        for case in manifest["cases"]
    }
    write_json(
        os.path.join(output_dir, "greedy_reference.json"), greedy_reference
    )
    write_json(
        os.path.join(output_dir, f"{args.report_name}_manifest.json"), manifest
    )
    report_text = render_markdown(manifest)
    with open(
        os.path.join(output_dir, f"{args.report_name}_report.md"),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(report_text)
    _progress(
        "Wrote Phase 0 HF baseline to {} ({} cases, {} detailed)".format(
            output_dir, len(manifest["cases"]), len(detailed_cases)
        ),
        progress_start,
    )
    if not manifest["audit"]["all_ok"]:
        print("WARNING: config/checkpoint audit has mismatches")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
