"""Gemma 4 unified text-only greedy alignment tests."""

import json
import os
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from test_device_audit_helper import (
    assert_device_resident,
    build_llm,
    device_name,
    greedy_reference,
    max_new_tokens,
    model_path,
    require_transformers_gemma4_unified,
)

PROMPTS = [
    "The capital of France is",
    "Write one sentence about the ocean.",
    "1 + 1 =",
    "List two primary colors.",
    "Explain what a neural network is in one sentence.",
    "Complete the sequence: 2, 4, 6, 8,",
    "What is the boiling point of water in Celsius?",
    "Translate 'good morning' into French.",
    "Name one planet in the solar system.",
    "Summarize: The cat sat on the mat.",
    "What language is spoken in Brazil?",
    "Give a synonym for happy.",
    "How many days are in a week?",
    "Who wrote Romeo and Juliet?",
    "What is the chemical symbol for gold?",
    "Say hello in Japanese.",
    "Describe snow in one word.",
    "What is 7 multiplied by 8?",
    "Name a musical instrument with strings.",
    "Why is the sky blue? Give one short reason.",
]


class Gemma4UnifiedTextInferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = model_path()
        cls.device = device_name()
        cls.tokens = max_new_tokens()
        cls.llm = build_llm(cls.path, cls.device, cls.tokens)

    @classmethod
    def tearDownClass(cls):
        cls.llm.close()

    def _messages(self, prompt):
        return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    def test_greedy_outputs_match_hf_reference(self):
        require_transformers_gemma4_unified(self)
        expected_path = os.environ.get("GEMMA4_UNIFIED_REFERENCE_JSON")
        expected = None
        if expected_path and os.path.exists(expected_path):
            with open(expected_path, "r") as handle:
                expected = json.load(handle)
        skip_reference = os.environ.get("GEMMA4_UNIFIED_SKIP_HF_REFERENCE") == "1"
        for index, prompt in enumerate(PROMPTS):
            messages = self._messages(prompt)
            output = self.llm.chat(messages=messages, use_tqdm=False)[0]
            generated = output.outputs[0].token_ids
            self.assertTrue(generated, f"empty generation for prompt: {prompt}")
            assert_device_resident(self, self.llm, self.device)
            if expected is not None and str(index) in expected:
                self.assertEqual(generated[: len(expected[str(index)])], expected[str(index)][: len(generated)])
            elif not skip_reference:
                reference = greedy_reference(
                    self.path, messages, self.tokens
                )
                length = min(len(generated), len(reference))
                self.assertEqual(
                    generated[:length],
                    reference[:length],
                    f"greedy tokens differ for prompt: {prompt}",
                )


if __name__ == "__main__":
    unittest.main()
