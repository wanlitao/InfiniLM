"""Device audit helpers shared by Gemma 4 unified inference tests."""

import os
import unittest


def model_path():
    path = os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
    if not path:
        raise unittest.SkipTest("GEMMA4_UNIFIED_MODEL_PATH is required for inference tests")
    return path


def device_name():
    from infinilm.base_config import BaseConfig

    config = object.__new__(BaseConfig)
    config.backend = "cpp"
    config._auto_detected_device = None
    requested = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax").strip() or "metax"
    return config.get_device_str(requested)


def max_new_tokens():
    return int(os.environ.get("GEMMA4_UNIFIED_MAX_NEW_TOKENS", "16"))


def build_llm(path, device, max_tokens):
    from infinilm.llm.llm import LLM

    return LLM(
        model_path=path,
        device=device,
        dtype=os.environ.get("GEMMA4_UNIFIED_DTYPE", "bfloat16"),
        cache_type="static",
        static_cache_capacity=1,
        max_cache_len=int(os.environ.get("GEMMA4_UNIFIED_MAX_CACHE_LEN", "4096")),
        max_tokens=max_tokens,
        max_batch_size=1,
        enable_prefix_caching=False,
        attn_backend=os.environ.get("GEMMA4_UNIFIED_ATTN_BACKEND", "default"),
    )


def assert_device_resident(testcase, llm, expected_device):
    """Confirm KV cache tensors stay on the target accelerator device."""
    if expected_device == "cpu":
        return
    kv_caches = llm.model_runner.model_engine.get_kv_cache()
    testcase.assertTrue(kv_caches, "model produced no KV caches")
    for rank_caches in kv_caches:
        for cache in rank_caches:
            device = cache.device
            type_name = getattr(device, "type", str(device))
            testcase.assertNotEqual(
                type_name,
                "cpu",
                "KV cache unexpectedly resides on CPU (operator-level fallback)",
            )


def require_transformers_gemma4_unified(testcase):
    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except (ImportError, AttributeError) as exc:
        testcase.skipTest(f"transformers does not expose Gemma 4 unified: {exc}")
    return AutoModelForMultimodalLM, AutoProcessor


def greedy_reference(model_path_value, messages, max_tokens):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_path_value, trust_remote_code=True
    )
    # CPU is the default placement and avoids the optional accelerate package
    # required by device_map="cpu".
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path_value, dtype="auto", trust_remote_code=True
    )
    model.to("cpu")
    model.eval()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    return output[0, prompt_len:].tolist()
