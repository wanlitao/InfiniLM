"""Compare InfiniLM Gemma4-Unified outputs against HF Phase 0 reference.

Reads the manifest produced by hf_reference_capture.py, runs the same prompts
through InfiniLM (Mars/C550 by default), and writes staged error reports:

  - prefill logits vs HF logits_prefill (all positions + last-token top1)
  - final hidden states vs HF final norm output
  - first decode-step logits vs HF logits_decode_step0 (when available)
  - greedy token sequences vs HF greedy_reference
  - device residency of KV cache (no operator-level CPU fallback check)

Intermediate per-layer stages are captured on the HF side in Phase 0; matching
InfiniLM per-layer dumps require a test-only capture hook (Phase 1 scope).

Usage:
  python test/models/gemma4_unified/infinilm_alignment_compare.py \
      --manifest alignment_reports/hf_reference_manifest.json \
      --output-dir alignment_reports \
      --device mars
"""

import argparse
import os
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from alignment_utils import (  # noqa: E402
    compare_tensors,
    format_metric,
    grade_hidden,
    grade_logits,
    grade_top1,
    greedy_compare,
    read_json,
    repo_revision,
    utc_now,
    write_json,
)


def resolve_device(requested):
    from infinilm.base_config import BaseConfig

    config = object.__new__(BaseConfig)
    config.backend = "cpp"
    config._auto_detected_device = None
    return config.get_device_str(requested)


def build_llm(manifest, device, attn_backend, max_cache_len):
    from infinilm.llm.llm import LLM

    metadata = manifest["metadata"]
    return LLM(
        model_path=metadata["model_path"],
        device=device,
        dtype=metadata.get("dtype", "bfloat16"),
        cache_type="static",
        static_cache_capacity=1,
        max_cache_len=max_cache_len,
        max_tokens=metadata.get("max_new_tokens", 16),
        max_batch_size=1,
        enable_prefix_caching=False,
        attn_backend=attn_backend,
        enable_graph=False,
    )


def _engine(llm):
    return llm.engine.model_runner.model_engine


def reset_cache(model_engine):
    cache_config = model_engine.get_cache_config()
    model_engine.reset_cache(cache_config)


def tensor_to_torch(llm, tensor):
    import torch

    numpy_array = llm.engine._logits_to_numpy(tensor)
    return torch.from_numpy(numpy_array.astype("float32", copy=False))


def make_input_list(ids, past_len=0):
    from infinilm import _core as infinicore

    seq_len = len(ids)
    return {
        "input_ids": infinicore.from_list([list(ids)], dtype=infinicore.int64),
        "position_ids": infinicore.from_list(
            [list(range(past_len, past_len + seq_len))], dtype=infinicore.int64
        ),
        "past_kv_lengths": infinicore.from_list([past_len], dtype=infinicore.int32),
        "total_kv_lengths": infinicore.from_list(
            [past_len + seq_len], dtype=infinicore.int32
        ),
        "input_offsets": infinicore.from_list([0, seq_len], dtype=infinicore.int32),
        "cu_seqlens": infinicore.from_list(
            [0, past_len + seq_len], dtype=infinicore.int32
        ),
    }


def run_prefill(model_engine, ids):
    kwargs = make_input_list(ids, past_len=0)
    return model_engine.forward_raw(
        kwargs["input_ids"],
        position_ids=kwargs["position_ids"],
        past_kv_lengths=kwargs["past_kv_lengths"],
        total_kv_lengths=kwargs["total_kv_lengths"],
        input_offsets=kwargs["input_offsets"],
        cu_seqlens=kwargs["cu_seqlens"],
        sample_all_positions=True,
    )


def run_decode(model_engine, next_token, past_len):
    """Run one static-cache decode step; metadata layout is validated eagerly."""
    from infinilm import _core as infinicore

    errors = []
    attempts = [
        {},
        {
            "block_tables": infinicore.from_list([[0]], dtype=infinicore.int32),
            "slot_mapping": infinicore.from_list(
                [past_len], dtype=infinicore.int64
            ),
        },
    ]
    for extra in attempts:
        kwargs = make_input_list([next_token], past_len=past_len)
        try:
            return model_engine.forward_raw(
                kwargs["input_ids"],
                position_ids=kwargs["position_ids"],
                past_kv_lengths=kwargs["past_kv_lengths"],
                total_kv_lengths=kwargs["total_kv_lengths"],
                input_offsets=kwargs["input_offsets"],
                cu_seqlens=kwargs["cu_seqlens"],
                sample_all_positions=True,
                **extra,
            )
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
    raise RuntimeError("; ".join(errors))


def kv_cache_device_summary(model_engine):
    try:
        caches = model_engine.get_kv_cache()
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}
    types = set()
    count = 0
    for rank_caches in caches:
        for cache in rank_caches:
            if cache is None:
                continue
            count += 1
            device = getattr(cache, "device", None)
            type_name = getattr(device, "type", str(device))
            types.add(str(type_name))
    return {
        "tensor_count": count,
        "device_types": sorted(types),
        "any_cpu": any(item.lower() in ("cpu", "kCpu") for item in types),
    }


def compare_prefill(llm, model_engine, case, stages, seq_len):
    import torch

    reset_cache(model_engine)
    result = run_prefill(model_engine, case["prompt_token_ids"])
    im_logits = tensor_to_torch(llm, result["logits"])
    hf_logits = stages["logits_prefill"].float()
    if im_logits.ndim == 2:
        im_logits = im_logits.unsqueeze(0)
    if im_logits.ndim > 3:
        im_logits = im_logits.reshape(im_logits.shape[0], -1, im_logits.shape[-1])
    metrics = compare_tensors(
        hf_logits, im_logits, with_top1=True, label=f"case{case['index']}_logits"
    )
    hf_last_top1 = int(torch.argmax(hf_logits[0, -1]).item())
    im_last_top1 = int(torch.argmax(im_logits[0, -1]).item())
    report = {
        "prefill_logits": metrics,
        "prefill_logits_grade": grade_logits(metrics),
        "prefill_top1_grade": grade_top1(metrics),
        "hf_last_top1": hf_last_top1,
        "infini_last_top1": im_last_top1,
        "last_top1_agree": hf_last_top1 == im_last_top1,
        "im_logits_shape": list(im_logits.shape),
        "hf_logits_shape": list(hf_logits.shape),
    }
    # Final hidden states (Gemma4Unified forward returns post final norm).
    if "hidden_states" in result and result["hidden_states"] is not None:
        im_hidden = tensor_to_torch(llm, result["hidden_states"])
        hf_hidden = stages.get("stage:final_norm")
        if hf_hidden is not None:
            hf_hidden = hf_hidden.float()
            if im_hidden.shape != hf_hidden.shape and im_hidden.numel() == hf_hidden.numel():
                im_hidden = im_hidden.reshape(hf_hidden.shape)
            if im_hidden.shape == hf_hidden.shape:
                hidden_metrics = compare_tensors(
                    hf_hidden,
                    im_hidden,
                    with_top1=False,
                    label=f"case{case['index']}_hidden",
                )
                report["final_hidden"] = hidden_metrics
                report["final_hidden_grade"] = grade_hidden(hidden_metrics)
            else:
                report["final_hidden_error"] = (
                    f"shape mismatch: hf={tuple(hf_hidden.shape)} "
                    f"infini={tuple(im_hidden.shape)}"
                )
        else:
            report["final_hidden_error"] = "HF final_norm stage not saved"
    else:
        report["final_hidden_error"] = "InfiniLM forward_raw returned no hidden_states"

    # First decode step logits using HF's next token token as teacher forcing.
    hf_decode_logits = stages.get("logits_decode_step0")
    if hf_decode_logits is not None:
        next_token = int(case["reference_greedy_tokens"][0]) if case.get(
            "reference_greedy_tokens"
        ) else hf_last_top1
        try:
            decode_result = run_decode(model_engine, next_token, seq_len)
            im_decode_logits = tensor_to_torch(llm, decode_result["logits"])
            while im_decode_logits.ndim > 2 and im_decode_logits.shape[0] == 1:
                im_decode_logits = im_decode_logits.squeeze(0)
            if im_decode_logits.ndim == 1:
                im_decode_logits = im_decode_logits.unsqueeze(0)
            hf_decode = hf_decode_logits.float()
            while hf_decode.ndim > 2 and hf_decode.shape[0] == 1:
                hf_decode = hf_decode.squeeze(0)
            if hf_decode.ndim == 1:
                hf_decode = hf_decode.unsqueeze(0)
            if im_decode_logits.shape != hf_decode.shape:
                if im_decode_logits.reshape(-1).numel() == hf_decode.reshape(-1).numel():
                    im_decode_logits = im_decode_logits.reshape(hf_decode.shape)
            decode_metrics = compare_tensors(
                hf_decode,
                im_decode_logits,
                with_top1=True,
                label=f"case{case['index']}_decode",
            )
            report["decode_step0_logits"] = decode_metrics
            report["decode_step0_grade"] = grade_logits(decode_metrics)
            report["decode_step0_top1_grade"] = grade_top1(decode_metrics)
            report["decode_step0_next_token"] = next_token
            report["decode_step0_shape"] = list(im_decode_logits.shape)
        except Exception as error:
            report["decode_step0_error"] = f"{type(error).__name__}: {error}"
    else:
        report["decode_step0_error"] = "HF decode step logits not saved"
    reset_cache(model_engine)
    return report


def run_greedy(llm, case, max_new_tokens):
    from infinilm.llm.sampling_params import SamplingParams

    sampling = SamplingParams(
        temperature=0.0,
        top_p=0.0,
        top_k=1,
        max_tokens=max_new_tokens,
    )
    outputs = llm.chat(
        messages=case["messages"],
        sampling_params=sampling,
        use_tqdm=False,
    )
    tokens = []
    if outputs and getattr(outputs[0], "outputs", None):
        tokens = [int(token) for token in outputs[0].outputs[0].token_ids]
    return tokens


def evaluate_thresholds(results):
    """Collect provisional PASS/WARN/FAIL grades for quick triage."""
    grades = []
    for item in results:
        for key in (
            "prefill_logits_grade",
            "prefill_top1_grade",
            "final_hidden_grade",
            "decode_step0_grade",
            "decode_step0_top1_grade",
        ):
            if key in item:
                grades.append((f"case{item['index']}.{key}", item[key]))
    if any(level == "FAIL" for _, level in grades):
        overall = "FAIL"
    elif any(level == "WARN" for _, level in grades):
        overall = "WARN"
    else:
        overall = "PASS"
    return {"overall": overall, "items": dict(grades)}


def render_markdown(report):
    lines = []
    lines.append("# Gemma4-Unified Phase 0 InfiniLM vs HF Alignment Report")
    lines.append("")
    meta = report["metadata"]
    lines.append("- created_at: `{}`".format(meta.get("created_at")))
    lines.append("- model_path: `{}`".format(meta.get("model_path")))
    lines.append("- device: `{}`".format(meta.get("device")))
    lines.append("- attn_backend: `{}`".format(meta.get("attn_backend")))
    lines.append(
        "- manifest: `{}`".format(report.get("source_manifest"))
    )
    lines.append("- repo_revision: `{}`".format(meta.get("repo_revision")))
    lines.append("")
    greedy = report.get("greedy_results", [])
    if greedy:
        lines.append("## Greedy token comparison")
        lines.append("")
        lines.append("| case | hf_len | im_len | common_prefix | exact | first_mismatch |")
        lines.append("|---|---|---|---|---|---|")
        for item in greedy:
            lines.append(
                "| {} | {} | {} | {}/{} | {} | {} |".format(
                    item["index"],
                    item["expected_len"],
                    item["actual_len"],
                    item["common_prefix"],
                    item["compared_len"],
                    "YES" if item["exact_match"] else "NO",
                    item.get("first_mismatch_index"),
                )
            )
        lines.append("")
    detailed = report.get("detailed_results", [])
    if detailed:
        lines.append("## Staged output errors")
        lines.append("")
        for item in detailed:
            lines.append("### case `{}`".format(item["index"]))
            lines.append("")
            if item.get("error"):
                lines.append("- error: `{}`".format(item["error"]))
                lines.append("")
                continue
            prefill = item.get("prefill_logits")
            if prefill:
                lines.append(
                    "- prefill logits: max_abs `{}`, mean_abs `{}`, rms `{}`, "
                    "cosine `{}`, top1 agreement `{}` -> **{}** / top1 **{}**".format(
                        format_metric(prefill.get("max_abs")),
                        format_metric(prefill.get("mean_abs")),
                        format_metric(prefill.get("rms_abs")),
                        format_metric(prefill.get("cosine")),
                        format_metric(prefill.get("top1_agreement")),
                        item.get("prefill_logits_grade"),
                        item.get("prefill_top1_grade"),
                    )
                )
                lines.append(
                    "- last top1: hf=`{}` infini=`{}` agree=`{}`".format(
                        item.get("hf_last_top1"),
                        item.get("infini_last_top1"),
                        item.get("last_top1_agree"),
                    )
                )
            if item.get("final_hidden"):
                hidden = item["final_hidden"]
                lines.append(
                    "- final hidden: max_abs `{}`, mean_abs `{}`, cosine `{}` -> **{}**".format(
                        format_metric(hidden.get("max_abs")),
                        format_metric(hidden.get("mean_abs")),
                        format_metric(hidden.get("cosine")),
                        item.get("final_hidden_grade"),
                    )
                )
            else:
                lines.append(
                    "- final hidden: `{}`".format(
                        item.get("final_hidden_error", "not compared")
                    )
                )
            if item.get("decode_step0_logits"):
                decode = item["decode_step0_logits"]
                lines.append(
                    "- decode step0 logits: max_abs `{}`, mean_abs `{}`, top1 agreement `{}` -> **{}**".format(
                        format_metric(decode.get("max_abs")),
                        format_metric(decode.get("mean_abs")),
                        format_metric(decode.get("top1_agreement")),
                        item.get("decode_step0_grade"),
                    )
                )
            elif item.get("decode_step0_error"):
                lines.append(
                    "- decode step0: `{}`".format(item["decode_step0_error"])
                )
            lines.append("")
    stages = report.get("stage_coverage", {})
    lines.append("## Stage coverage")
    lines.append("")
    lines.append(
        "- compared: `{}`".format(", ".join(stages.get("compared", [])))
    )
    lines.append(
        "- pending Phase 1 InfiniLM dump hook: `{}`".format(
            ", ".join(stages.get("pending", []))
        )
    )
    lines.append("")
    summary = report.get("summary", {})
    lines.append("## Provisional summary")
    lines.append("")
    lines.append("- overall: **{}**".format(summary.get("overall")))
    lines.append(
        "- note: PASS/WARN/FAIL thresholds are Phase 0 triage guides, "
        "not final acceptance gates."
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="HF reference manifest JSON.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for reports (default: manifest directory).",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax"),
        help="InfiniLM device name/alias (default: env or metax).",
    )
    parser.add_argument(
        "--attn-backend",
        default=os.environ.get("GEMMA4_UNIFIED_ATTN_BACKEND", "default"),
        help="InfiniLM attention backend (default: default/static).",
    )
    parser.add_argument(
        "--skip-greedy", action="store_true", help="Skip greedy generation comparison."
    )
    parser.add_argument(
        "--detailed-cases",
        default="",
        help="Override which detailed cases to compare (default: all available).",
    )
    parser.add_argument("--report-name", default="infinilm_alignment")
    args = parser.parse_args(argv)

    import numpy as np  # noqa: F401
    import torch

    manifest = read_json(args.manifest)
    output_dir = os.path.abspath(
        args.output_dir or os.path.dirname(os.path.abspath(args.manifest))
    )
    os.makedirs(output_dir, exist_ok=True)
    metadata = dict(manifest["metadata"])
    device_label = resolve_device(args.device)
    max_prompt = 0
    for case in manifest.get("cases", []):
        max_prompt = max(max_prompt, int(case.get("prompt_tokens", 0)))
    max_new_tokens = int(metadata.get("max_new_tokens", 16))
    max_cache_len = max(4096, max_prompt + max_new_tokens + 8)

    report = {
        "created_at": utc_now(),
        "source_manifest": os.path.abspath(args.manifest),
        "metadata": {
            "created_at": utc_now(),
            "model_path": metadata.get("model_path"),
            "device": device_label,
            "requested_device": args.device,
            "attn_backend": args.attn_backend,
            "dtype": metadata.get("dtype"),
            "max_cache_len": max_cache_len,
            "seed": metadata.get("seed"),
            "repo_revision": repo_revision(str(SCRIPT_DIR.parents[3])),
            "torch_version": getattr(torch, "__version__", "unknown"),
        },
        "p0_audit": manifest.get("audit"),
        "b1_v_order_probe": manifest.get("b1_v_order_probe"),
        "hf_backend_noise_floor": manifest.get("backend_noise_floor"),
        "detailed_results": [],
        "greedy_results": [],
    }

    llm = None
    fatal_error = None
    try:
        llm = build_llm(
            manifest, device_label, args.attn_backend, max_cache_len
        )
        model_engine = _engine(llm)
        report["kv_cache_residency"] = kv_cache_device_summary(model_engine)

        cases = manifest.get("cases", [])
        if args.detailed_cases:
            requested = {int(item) for item in args.detailed_cases.split(",") if item}
            detailed_cases = [case for case in cases if case["index"] in requested]
        else:
            detailed_cases = [
                case for case in cases if case.get("stages_file")
            ]
        for case in detailed_cases:
            stages_path = case.get("stages_file")
            if not stages_path or not os.path.exists(stages_path):
                continue
            try:
                stages = torch.load(
                    stages_path, map_location="cpu", weights_only=True
                )
                result = compare_prefill(
                    llm,
                    model_engine,
                    case,
                    stages,
                    len(case["prompt_token_ids"]),
                )
                result["index"] = case["index"]
                result["prompt"] = case["prompt"]
                result["stage_file"] = stages_path
                report["detailed_results"].append(result)
            except Exception as error:
                report["detailed_results"].append(
                    {
                        "index": case["index"],
                        "prompt": case["prompt"],
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

        if not args.skip_greedy:
            reset_cache(model_engine)
            for case in cases:
                try:
                    actual = run_greedy(llm, case, max_new_tokens)
                    comparison = greedy_compare(
                        case["reference_greedy_tokens"], actual
                    )
                    comparison["index"] = case["index"]
                    comparison["prompt"] = case["prompt"]
                    report["greedy_results"].append(comparison)
                except Exception as error:
                    report["greedy_results"].append(
                        {
                            "index": case["index"],
                            "prompt": case["prompt"],
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
    except Exception as error:
        fatal_error = f"{type(error).__name__}: {error}"
        report["fatal_error"] = fatal_error
    finally:
        if llm is not None:
            try:
                llm.close()
            except Exception:
                pass

    report["stage_coverage"] = {
        "compared": [
            "prefill logits (HF logits_prefill)",
            "final hidden states (HF final_norm)",
            "first decode-step logits (HF logits_decode_step0, teacher-forced next token)",
            "greedy token sequence (HF greedy_reference)",
            "config/checkpoint audit and B1 probe (from HF manifest)",
        ],
        "pending": [
            "per-layer embedding/input_norm/q_norm/k_norm/v_norm/q_post_rope/k_post_rope/attention_out/mlp/layer_out",
            "visual/audio embedding stage tensors",
        ],
    }
    report["summary"] = evaluate_thresholds(report["detailed_results"])
    write_json(
        os.path.join(output_dir, f"{args.report_name}_report.json"), report
    )
    with open(
        os.path.join(output_dir, f"{args.report_name}_report.md"),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(render_markdown(report))
    print(
        "Wrote InfiniLM alignment report to {} (detailed={}, greedy={})".format(
            output_dir,
            len(report["detailed_results"]),
            len(report["greedy_results"]),
        )
    )
    if fatal_error:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
