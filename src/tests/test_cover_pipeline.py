"""CPU unit tests for `cover_pipeline`, `VoiceBankV2`, and Studio CLI defaults."""

from __future__ import annotations

import unittest
import numpy as np

from acemusic.studio.cli import build_studio_parser
from acemusic.studio.cover_pipeline import compute_cover_pitch_plan
from acemusic.studio.voicebank_v2 import VoiceProfileV2, classify_delivery_and_tessitura


def _dummy_profile(name: str, med_f0: float, tgt_f0: float, gender: str, reg: str) -> VoiceProfileV2:
    return VoiceProfileV2(
        voice_name=name,
        profile_dir="/tmp",
        vocalref_safetensors="/tmp/x.safetensors",
        clean_ref_48k_wav="/tmp/x.wav",
        source_paths=["/tmp/x.wav"],
        subtitle_files=[],
        num_input_files=1,
        num_selected_segments=4,
        total_voiced_duration_sec=25.0,
        delivery_mode="spoken",
        median_f0_hz=med_f0,
        p10_f0_hz=med_f0 * 0.8,
        p90_f0_hz=med_f0 * 1.4,
        f0_span_semitones=10.0,
        f0_std_semitones=3.5,
        tessitura_shift_semitones=7.5,
        target_singing_f0_hz=tgt_f0,
        recommended_keyscale="D minor",
        recommended_keyscale_minor="D minor",
        recommended_keyscale_major="F major",
        vocal_register=reg,
        ace_vocal_prompt="studio vocals",
        encoder_status="rvc_v2_only",
        voice_gender=gender,
    )


class TestCoverPipelineV7(unittest.TestCase):
    def test_1_female_spoken_never_mislabeled_as_male_tenor(self) -> None:
        # Expressive anime speech spanning 98..313 Hz with median 220 Hz and low sustained plateau ratio (0.11)
        rng = np.random.default_rng(42)
        f0_alto_ref = np.clip(220.0 * (2.0 ** (rng.normal(0.0, 4.2, size=400) / 12.0)), 98.0, 315.0).astype(np.float32)
        res = classify_delivery_and_tessitura(f0_alto_ref, sustained_override=0.11)
        self.assertEqual(res["delivery_mode"], "spoken")
        self.assertEqual(res["voice_gender"], "female")
        self.assertNotIn(res["vocal_register"], ("tenor", "bass_baritone"))
        self.assertIn("female", res["ace_vocal_prompt"])
        self.assertGreater(res["target_singing_f0_hz"], 300.0)

    def test_2_male_baritone_spoken_classified_cleanly(self) -> None:
        rng = np.random.default_rng(7)
        f0_baritone_ref = np.clip(128.0 * (2.0 ** (rng.normal(0.0, 4.5, size=400) / 12.0)), 95.0, 260.0).astype(np.float32)
        res = classify_delivery_and_tessitura(f0_baritone_ref, sustained_override=0.04)
        self.assertEqual(res["delivery_mode"], "spoken")
        self.assertEqual(res["voice_gender"], "male")
        self.assertEqual(res["vocal_register"], "bass_baritone")
        self.assertIn("male baritone", res["ace_vocal_prompt"])

    def test_3_auto_octave_prevents_artifact_and_preserves_key(self) -> None:
        alto_ref = _dummy_profile("alto_ref", 220.1, 339.5, "female", "alto_mezzo")
        soprano_ref = _dummy_profile("soprano_ref", 373.3, 373.3, "female", "soprano")
        baritone_ref = _dummy_profile("baritone_ref", 127.1, 195.9, "male", "bass_baritone")

        # Male 145 Hz vocal -> Female alto_ref MUST shift +12 st (290 Hz) with 0 st inst shift
        p1 = compute_cover_pitch_plan(np.full(120, 145.0, dtype=np.float32), alto_ref, pitch_mode="auto_octave")
        self.assertEqual(p1["vocal_semitone_shift"], 12)
        self.assertEqual(p1["inst_semitone_shift"], 0)
        self.assertGreaterEqual(p1["expected_median_f0_hz"], 280.0)

        # 336.2 Hz lead -> soprano profile (373.3 Hz) stays at 0 st in original key
        p2 = compute_cover_pitch_plan(np.full(120, 336.2, dtype=np.float32), soprano_ref, pitch_mode="auto_octave")
        self.assertEqual(p2["vocal_semitone_shift"], 0)
        self.assertEqual(p2["inst_semitone_shift"], 0)

        # Female 350 Hz vocal -> Male Baritone baritone_ref shifts -12 st (175 Hz)
        p3 = compute_cover_pitch_plan(np.full(120, 350.0, dtype=np.float32), baritone_ref, pitch_mode="auto_octave")
        self.assertEqual(p3["vocal_semitone_shift"], -12)
        self.assertEqual(p3["inst_semitone_shift"], 0)

    def test_4_sweetspot_key_keeps_vocal_and_inst_in_exact_octave_harmony(self) -> None:
        baritone_ref = _dummy_profile("baritone_ref", 127.1, 195.9, "male", "bass_baritone")
        f0_rock = np.linspace(220.0, 390.0, 200, dtype=np.float32)
        ps = compute_cover_pitch_plan(f0_rock, baritone_ref, pitch_mode="sweetspot_key")
        # Vocal and instrumental shifts MUST differ by an exact multiple of 12 semitones!
        self.assertEqual((ps["vocal_semitone_shift"] - ps["inst_semitone_shift"]) % 12, 0)
        self.assertLessEqual(ps["expected_p90_f0_hz"], 335.0)

    def test_5_cli_defaults_use_svc_3stem_and_stock_decoder(self) -> None:
        ap = build_studio_parser()
        g = ap.parse_args(["generate", "--prompt", "rock", "--out-dir", "/tmp/g"])
        self.assertEqual(g.voice_mode, "svc_3stem")
        self.assertFalse(g.refiner)

        for mode in ("stem_svc", "sweetspot_key", "ace_reimagine", "faithful_remix"):
            c = ap.parse_args(["cover", "--source", "/tmp/input_song.flac", "--mode", mode, "--voice", "soprano_ref", "--out-dir", "/tmp/c"])
            self.assertEqual(c.mode, mode)
            self.assertEqual(c.voice_mode, "svc_3stem")
            self.assertFalse(c.refiner)


if __name__ == "__main__":
    unittest.main()
