"""Gemma 4 unified image + text greedy alignment tests."""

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


class Gemma4UnifiedImageInferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = model_path()
        cls.device = device_name()
        cls.tokens = max_new_tokens()
        cls.llm = build_llm(cls.path, cls.device, cls.tokens)
        cls.image_path = os.environ.get("GEMMA4_UNIFIED_IMAGE_PATH")
        if cls.image_path is None:
            from PIL import Image

            image = Image.new("RGB", (64, 64), color=(120, 160, 200))
            cls.tmp_image = os.path.join(
                os.environ.get("TMPDIR", "/tmp"), "infinilm_gemma4_unified_test.png"
            )
            image.save(cls.tmp_image)
            cls.image_path = cls.tmp_image

    @classmethod
    def tearDownClass(cls):
        cls.llm.close()

    def _messages(self, prompt):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self.image_path}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def test_image_text_matches_hf_reference(self):
        require_transformers_gemma4_unified(self)
        prompt = "Describe the image briefly."
        messages = self._messages(prompt)
        output = self.llm.chat(messages=messages, use_tqdm=False)[0]
        generated = output.outputs[0].token_ids
        self.assertTrue(generated)
        assert_device_resident(self, self.llm, self.device)
        if os.environ.get("GEMMA4_UNIFIED_SKIP_HF_REFERENCE") != "1":
            reference = greedy_reference(self.path, messages, self.tokens)
            length = min(len(generated), len(reference))
            self.assertEqual(generated[:length], reference[:length])


if __name__ == "__main__":
    unittest.main()
