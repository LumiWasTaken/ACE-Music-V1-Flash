"""Tests for volume-invariant static quality gating, auto-retry pipeline, RVC strict load, RMVPE, and GDN CPU parity."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from acemusic.lm.contract import prepare_user_prompt
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.quality_gate import measure_static_quality
from acemusic.session import Session
from acemusic.studio.refiner.gpu_lease import GPULease
from acemusic.timeline import SAMPLES_PER_FRAME


class QualityGateAndAuditTests(unittest.TestCase):
    def test_static_gate_is_volume_invariant_and_catches_white_noise(self):
        sr = 48000
        t = np.arange(sr * 6, dtype=np.float32) / sr
        # Clean harmonic chord with natural transient envelope
        env = (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)) ** 2
        clean = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 440.0, 660.0, 880.0, 1760.0)) * env * 0.1
        clean_st = np.stack([clean, clean * 0.98], axis=-1).astype(np.float32)

        res_loud = measure_static_quality(clean_st * 4.0, static_gate=0.70)
        res_quiet = measure_static_quality(clean_st * 0.01, static_gate=0.70)
        self.assertTrue(res_loud["passed"])
        self.assertTrue(res_quiet["passed"])
        self.assertAlmostEqual(float(res_loud["flatness_p80"]), float(res_quiet["flatness_p80"]), places=4)
        self.assertAlmostEqual(float(res_loud["floor25_db"]), float(res_quiet["floor25_db"]), places=2)

        # Broadband static collapse fails regardless of volume
        rng = np.random.default_rng(7)
        noisy = rng.normal(0.0, 0.02, size=(sr * 6, 2)).astype(np.float32)
        res_noisy = measure_static_quality(noisy, static_gate=0.70)
        self.assertFalse(res_noisy["passed"])
        self.assertIn("static", str(res_noisy["reason"]))

        # Sustained dense bright wide-stereo harmonics are not penalized vs sparse mono
        dense_l = sum(np.sin(2 * np.pi * f * t) for f in (110.0, 220.0, 440.0, 1760.0, 3520.0, 7040.0)) * 0.1
        dense_r = sum(np.sin(2 * np.pi * f * t + 0.8) for f in (110.0, 220.0, 440.0, 1760.0, 3520.0, 7040.0)) * 0.1
        res_dense = measure_static_quality(np.stack([dense_l, dense_r], axis=-1).astype(np.float32), static_gate=0.70)
        self.assertTrue(res_dense["passed"])
        self.assertGreaterEqual(res_dense["quality"], 0.90)

        # Tilted pink-like static wall (1/f spectrum, mono-correlated) is still caught via slope detrending
        freqs = np.fft.rfftfreq(sr * 6, d=1.0 / sr)
        pink_spec = (rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs))) / np.maximum(freqs, 20.0) ** 0.75
        pink_mono = np.fft.irfft(pink_spec, n=sr * 6).astype(np.float32)
        res_pink = measure_static_quality(np.stack([pink_mono, pink_mono], axis=-1), static_gate=0.70)
        self.assertFalse(res_pink["passed"])
        self.assertIn("static", str(res_pink["reason"]))

    def test_pipeline_whole_song_auto_retries_when_static_gate_fails(self):
        sr = 48000
        frames = 100  # 4.0 s
        n_samp = frames * SAMPLES_PER_FRAME
        rng = np.random.default_rng(11)
        bad_pcm = rng.normal(0.0, 0.05, size=(n_samp, 2)).astype(np.float32)

        t = np.arange(n_samp, dtype=np.float32) / sr
        env = (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)) ** 2
        good_mono = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 440.0, 880.0)) * env * 0.1
        good_pcm = np.stack([good_mono, good_mono], axis=-1).astype(np.float32)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = validate_options(
                {
                    "caption": "Acoustic guitar",
                    "streaming": False,
                    "seed": 100,
                    "static_gate": 0.70,
                    "qc_retries": 2,
                }
            )
            sess = Session(root, opts)
            sess.state = {
                "stage": "music",
                "music_tokens": [1] * frames,
                "condition": {"caption": "Acoustic guitar"},
            }
            pipe = Pipeline({}, root / "logs")
            dit_worker = Mock()
            dec_worker = Mock()
            dec_worker.wait_ready.return_value = None
            pipe.workers = {"dit": dit_worker, "decoder": dec_worker}

            seen_seeds: list[int] = []

            def fake_call(name, req):
                if name == "dit":
                    seen_seeds.append(int(req["seed"]))
                    np.save(req["out"], np.zeros((frames, 128), dtype=np.float32), allow_pickle=False)
                    return {"frames": frames, "steps": 16, "seconds": 0.1}
                pcm_out = bad_pcm if len(seen_seeds) == 1 else good_pcm
                np.save(req["out"], pcm_out, allow_pickle=False)
                return {"samples": n_samp, "seconds": 0.05, "pcm_start": 0, "codec_tail": 0}

            with patch.object(pipe, "call_audio", side_effect=fake_call):
                pipe.render_whole(sess)

            self.assertEqual(len(seen_seeds), 2)
            self.assertNotEqual(seen_seeds[0], seen_seeds[1])
            committed = np.fromfile(sess.pcm, dtype="<f4").reshape(-1, 2)
            np.testing.assert_allclose(committed, good_pcm, atol=1e-6)

    def test_options_and_prompt_parity_defaults(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACEMUSIC_UNLIMITED_TEXT", None)
            os.environ.pop("ACEMUSIC_APPEND_SECTIONS", None)
            opts = validate_options({"caption": "Piano trio"})
            self.assertNotIn("language", opts)
            self.assertNotIn("shift", opts)
            self.assertNotIn("static_gate", opts)
            with self.assertRaises(ValueError):
                validate_options({"caption": "x" * 4097})
            prompt = prepare_user_prompt("Jazz", "[Intro]\n[Verse]")
            self.assertNotIn("Sections:", prompt)

        with patch.dict(os.environ, {"ACEMUSIC_UNLIMITED_TEXT": "1", "ACEMUSIC_APPEND_SECTIONS": "1"}):
            long_opts = validate_options({"caption": "Jazz", "lyrics": "la " * 2000, "static_gate": 0.70})
            self.assertEqual(long_opts["static_gate"], 0.70)
            prompt_sec = prepare_user_prompt("Jazz", "[Intro]\n[Verse]")
            self.assertIn("Sections:", prompt_sec)

    def test_reentrant_gpu_lease_does_not_deadlock(self):
        with TemporaryDirectory() as tmp:
            lock_f = Path(tmp) / "gpu.lock"
            with patch.dict(os.environ, {"ACEMUSIC_GPU_LOCK_FILE": str(lock_f), "ACEMUSIC_SKIP_GPU_LOCK": "0"}):
                with GPULease(holder="outer", min_free_mib=0, timeout_s=1.0) as outer:
                    self.assertTrue(outer.acquired)
                    self.assertTrue(lock_f.is_file())
                    with GPULease(holder="inner", min_free_mib=0, timeout_s=0.5) as inner:
                        self.assertFalse(inner.acquired)
                        self.assertTrue(lock_f.is_file())
                    self.assertTrue(lock_f.is_file())
                self.assertFalse(lock_f.exists())

    def test_rvc_v2_enc_q_dropped_weights_strict_load_and_rmvpe_vendor(self):
        import torch
        from acemusic.studio.rmvpe import E2E
        from acemusic.studio.rvc_v2_48k import SynthesizerTrnMs768NSFsid

        net_train = SynthesizerTrnMs768NSFsid(segment_size=36, sr=48000)
        infer_sd = {k: v.half() for k, v in net_train.state_dict().items() if not k.startswith("enc_q.")}

        net_infer = SynthesizerTrnMs768NSFsid(segment_size=36, sr=48000)
        if not any(k.startswith("enc_q.") for k in infer_sd) and hasattr(net_infer, "enc_q"):
            del net_infer.enc_q
        net_infer.load_state_dict({k: v.float() for k, v in infer_sd.items()}, strict=True)

        e2e = E2E(4, 1, (2, 2)).eval()
        with torch.no_grad():
            out = e2e(torch.randn(1, 128, 32))
        self.assertEqual(tuple(out.shape), (1, 32, 360))

    def test_cpu_gdn_numerical_equivalence(self):
        import torch
        from transformers import Qwen3_5TextConfig
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from acemusic.backend.pytorch.dit_tower import _cpu_gdn_mixer_and_query

        torch.manual_seed(42)
        cfg = Qwen3_5TextConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
        )
        layer = qwen.Qwen3_5DecoderLayer(cfg, 0).eval()
        gdn = layer.linear_attn
        gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=cfg.rms_norm_eps)

        orig_chunk = qwen.torch_chunk_gated_delta_rule
        orig_conv = qwen.causal_conv1d_fn
        try:
            qwen.torch_chunk_gated_delta_rule = inspect.getclosurevars(orig_chunk).nonlocals["torch_function"]
            qwen.causal_conv1d_fn = inspect.getclosurevars(orig_conv).nonlocals["torch_function"]
            x = torch.randn(2, 45, 128)
            mask = torch.ones(2, 45, dtype=torch.bool)
            mask[1, 36:] = False
            with torch.no_grad():
                ref_out = gdn(x, attention_mask=mask)
                cpu_out, _ = _cpu_gdn_mixer_and_query(gdn, x, mask=mask)
            torch.testing.assert_close(cpu_out, ref_out, rtol=1e-4, atol=1e-5)
        finally:
            qwen.torch_chunk_gated_delta_rule = orig_chunk
            qwen.causal_conv1d_fn = orig_conv

    def test_fireflow_inversion_returns_consistent_implied_noise(self):
        import torch
        from acemusic.studio.cli import fireflow_midpoint_invert

        z0 = torch.ones((4, 8), dtype=torch.float32) * 2.0
        eps_true = torch.full((4, 8), -1.0, dtype=torch.float32)
        v_const = eps_true - z0  # linear flow velocity dz/dt = eps - z0
        eps_est = fireflow_midpoint_invert(lambda z, t: v_const, z0, steps=8, t_max=0.72)
        torch.testing.assert_close(eps_est, eps_true, rtol=1e-4, atol=1e-5)

    def test_midpoint_flow_sample_marks_half_steps_and_defaults_haar_off(self):
        import torch
        from acemusic.backend.pytorch.dit_sampling import flow_sample

        flags: list[bool] = []

        def predict(x0, eps, raw_t):
            flags.append(bool(getattr(predict, "is_midpoint", False)))
            return eps - x0

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACEMUSIC_HAAR_DCW", None)
            noise = torch.randn(8, 4, dtype=torch.float32)
            out = flow_sample("midpoint", predict, noise, steps=6, shift=1.0)
        self.assertEqual(flags, [False, True, False, True, False, True])
        torch.testing.assert_close(out, torch.zeros_like(noise), atol=1e-6, rtol=1e-6)

    def test_keep_caption_aligns_plan_cot_with_dit_condition_and_languages_filter(self):
        from acemusic.lm.conditions import TRAINING_LANGUAGES, dit_language
        from acemusic.lm.stages import LMStages

        self.assertEqual(dit_language("en", "hello world"), "en")
        self.assertEqual(dit_language("bs", "dobar dan"), "hr")
        self.assertIn(dit_language("yue", "hello world"), TRAINING_LANGUAGES)
        self.assertEqual(dit_language("en", "[Instrumental]"), "zxx")

        class DummyLM(LMStages):
            first = 248077
            last = 280844
            think_id = 999
            weight_precision = "BF16"

            class _Tok:
                def encode(self, text, add_special_tokens=False):
                    return [ord(c) for c in text]

                def decode(self, ids, skip_special_tokens=False):
                    return "".join(chr(i) for i in ids)

            tokenizer = _Tok()

            def sample(self, state, *, seed, limit, cancel, emit):
                if state["stage"] == "plan":
                    txt = (
                        "<think>\nbpm: 120\ncaption: Rewritten generic caption\nduration: 12\n"
                        "keyscale: C major\nlanguage: en\ntimesignature: 4\n</think>"
                    )
                    ids = self.encode(txt)
                    state["ids"].extend(ids)
                    emit("delta", stage="plan", ids=ids, text=txt)
                    return "stop", "</think>"
                state["ids"].append(self.first)
                state["music_tokens"].append(0)
                emit("delta", stage="music", ids=[self.first], music_tokens=[0])
                return "stop", None

        lm_inst = DummyLM()
        events = []
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"ACEMUSIC_KEEP_CAPTION": "1"}):
            opts = validate_options({"caption": "Custom crisp acoustic fingerstyle guitar", "abc": False, "seed": 7})
            lm_inst.run({"options": opts, "cancel": str(Path(tmp) / "cancel")}, lambda ev, **kw: events.append((ev, kw)))

        meta_ev = next(kw for ev, kw in events if ev == "metadata")
        self.assertEqual(meta_ev["metadata"]["caption"], "Custom crisp acoustic fingerstyle guitar")
        self.assertEqual(meta_ev["condition"]["caption"], "Custom crisp acoustic fingerstyle guitar")
        self.assertEqual(meta_ev["condition"]["caption_source"], "given")


if __name__ == "__main__":
    unittest.main()
