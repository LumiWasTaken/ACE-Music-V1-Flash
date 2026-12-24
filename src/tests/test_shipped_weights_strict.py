"""Unit tests verifying that shipped Hugging Face filenames load with `strict=True` via Studio loaders."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from acemusic.studio.cli import (
    STUDIO_HF_FILES,
    doctor_studio_environment,
    lazy_load_semantic_tokenizer,
    lazy_load_spec_encoder,
    lazy_load_universal_refiner,
)


class ShippedWeightsStrictLoadTest(unittest.TestCase):
    def test_expected_hf_file_list(self) -> None:
        self.assertEqual(
            STUDIO_HF_FILES,
            (
                "spec_encoder_4096.safetensors",
                "spec_encoder_config.json",
                "spec_refiner_4096.safetensors",
                "refiner_config.json",
                "semantic_tokenizer_25hz.safetensors",
                "semantic_tokenizer_config.json",
            ),
        )

    def test_strict_load_shipped_hf_directory_if_present(self) -> None:
        hf_dir_env = os.environ.get("ACE_TEST_HF_MODELS_DIR", "").strip()
        if not hf_dir_env:
            return
        hf_dir = Path(hf_dir_env)
        for fname in STUDIO_HF_FILES:
            self.assertTrue((hf_dir / fname).is_file(), f"Missing shipped file: {fname}")

        with patch.dict(os.environ, {"ACEMUSIC_STUDIO_MODELS_DIR": str(hf_dir)}):
            rep = doctor_studio_environment(strict_load=True)
            self.assertTrue(rep["studio_weights_ready"])
            self.assertGreater(rep["components"]["spec_encoder_4096"]["strict_loaded_params"], 80_000_000)
            self.assertGreater(rep["components"]["spec_refiner_4096"]["strict_loaded_params"], 20_000_000)
            self.assertGreater(rep["components"]["semantic_tokenizer_25hz"]["strict_loaded_params"], 110_000_000)

            enc, enc_name = lazy_load_spec_encoder(device="cpu")
            self.assertEqual(enc_name, "AceSpecEncoderV2")
            z = enc.encode(torch.randn(1, 2, 48000))
            self.assertEqual(tuple(z.shape), (1, 128, 25))

            ref, ref_name = lazy_load_universal_refiner(device="cpu")
            self.assertEqual(ref_name, "SpecRefinerUniversal4096")
            y = ref.refine_waveform(torch.randn(1, 2, 48000))
            self.assertEqual(tuple(y.shape), (1, 2, 48000))


if __name__ == "__main__":
    unittest.main()
