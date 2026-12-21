"""Gemma 4 unified audio + text greedy alignment tests."""

import os
import pathlib
import sys
import unittest
import wave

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


class Gemma4UnifiedAudioInferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = model_path()
        cls.device = device_name()
        cls.tokens = max_new_tokens()
        cls.llm = build_llm(cls.path, cls.device, cls.tokens)
        cls.audio_path = os.environ.get("GEMMA4_UNIFIED_AUDIO_PATH")
        if cls.audio_path is None:
            import math
            import struct

            path = os.path.join(
                os.environ.get("TMPDIR", "/tmp"), "infinilm_gemma4_unified_test.wav"
            )
            sample_rate = 16000
            samples = [
                int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
                for i in range(sample_rate // 2)
            ]
            with wave.open(path, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sample_rate)
                handle.writeframes(b"".join(struct.pack("<h", s) for s in samples))
            cls.audio_path = path

    @classmethod
    def tearDownClass(cls):
        cls.llm.close()

    def _messages(self, prompt):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": self.audio_path}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def test_audio_text_matches_hf_reference(self):
        require_transformers_gemma4_unified(self)
        prompt = "What do you hear in this audio?"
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
