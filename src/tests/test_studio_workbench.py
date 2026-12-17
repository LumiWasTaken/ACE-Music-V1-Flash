"""CPU unit tests for `rvc_v2_48k`, `sanitize_singing_f0_hz`, vocal mix bus, stem mixer, and Studio UI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

try:
    import faiss  # noqa: F401
    import librosa  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"Optional [studio] dependencies not installed: {exc}") from exc

from acemusic.studio.cli import build_studio_parser
from acemusic.studio.cover_pipeline import (
    _assess_backing_stem_quality,
    apply_studio_vocal_bus_48k,
    compute_cover_pitch_plan,
    mix_project_stems_fast,
    mix_stems_studio_bus_48k,
)
from acemusic.studio.rvc_v2_48k import (
    f0_to_coarse_rvc,
    f0_to_continuous_pitch_emb,
    is_reference_already_studio_clean,
    sanitize_singing_f0_hz,
)
from acemusic.studio.voicebank_v2 import VoiceProfileV2


def _dummy_prof(name: str, gender: str, reg: str, med: float, tgt: float) -> VoiceProfileV2:
    return VoiceProfileV2(
        voice_name=name,
        profile_dir="/tmp",
        vocalref_safetensors="/tmp/x.safetensors",
        clean_ref_48k_wav="/tmp/x.wav",
        source_paths=["/tmp/x.wav"],
        subtitle_files=[],
        num_input_files=1,
        num_selected_segments=4,
        total_voiced_duration_sec=30.0,
        delivery_mode="spoken",
        median_f0_hz=med,
        p10_f0_hz=med * 0.8,
        p90_f0_hz=med * 1.3,
        f0_span_semitones=8.0,
        f0_std_semitones=3.0,
        tessitura_shift_semitones=5.0,
        target_singing_f0_hz=tgt,
        recommended_keyscale="C# minor",
        recommended_keyscale_minor="C# minor",
        recommended_keyscale_major="C major",
        vocal_register=reg,
        ace_vocal_prompt="studio vocals",
        encoder_status="ok",
        voice_gender=gender,
    )


def test_1_f0_sanitizer_kills_octave_and_fifth_spikes_without_averaging() -> None:
    # Sustained 440 Hz A4 vowel ("booooo") with a 6-frame 701 Hz harmonic glitch & a 4-frame dropout
    f0 = np.full(120, 440.0, dtype=np.float32)
    f0[40:46] = 701.0  # 2:05-style spike!
    f0[75:79] = 0.0  # brief breathy dropout while energy stays high
    wav16 = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(120 * 160) / 16000.0).astype(np.float32)
    clean = sanitize_singing_f0_hz(f0, wav_16k=wav16)
    assert np.all((clean[20:100] > 425.0) & (clean[20:100] < 455.0)), f"Spike/dropout survived: min={clean[20:100].min()}, max={clean[20:100].max()}"


def test_2_continuous_pitch_embedding_is_smooth_between_bins() -> None:
    emb = torch.nn.Embedding(256, 16)
    torch.manual_seed(0)
    f0_ramp = torch.linspace(220.0, 233.08, 50).unsqueeze(0)  # 1 semitone glide
    e_cont = f0_to_continuous_pitch_emb(f0_ramp, emb)[0]
    step_diffs = torch.norm(e_cont[1:] - e_cont[:-1], dim=-1)
    # Continuous interpolation changes smoothly on every frame (zero step-plateaus followed by jumps)
    assert int((step_diffs > 1e-5).sum().item()) >= 45
    coarse = f0_to_coarse_rvc(f0_ramp)
    assert coarse.min().item() >= 1 and coarse.max().item() <= 255


def test_3_smart_deadzone_and_clean_reference_detector() -> None:
    baritone_ref = _dummy_prof("baritone_ref", "male", "bass_baritone", 127.1, 164.8)
    # 1) High female song (336 Hz med, 618 Hz p90): -12st octave drop lands at 168 Hz med / 309 -> pulled to <=260 Hz comfort
    f0_high_female = np.linspace(260.0, 620.0, 200, dtype=np.float32)
    plan = compute_cover_pitch_plan(f0_high_female, baritone_ref, pitch_mode="smart_deadzone")
    assert plan["expected_p90_f0_hz"] <= 265.0
    assert plan["expected_median_f0_hz"] >= 112.0

    # Clean mono-centered dry speech with silence pauses should be flagged studio-clean (bypassing 350 Hz notch!)
    sr = 48000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    dry = np.zeros_like(t)
    dry[sr : 3 * sr] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t[sr : 3 * sr])
    clean_flag, stats = is_reference_already_studio_clean(np.stack([dry, dry], axis=0))
    assert clean_flag is True, f"Expected clean dry voice, got {stats}"


def test_4_studio_vocal_bus_and_sub_quarter_second_stem_mixer() -> None:
    sr = 48000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    # Loud -11 dBFS brickwall instrumental + quiet -24 dBFS lead vocal
    inst = torch.from_numpy(np.stack([0.28 * np.sin(2 * np.pi * 180 * t), 0.28 * np.cos(2 * np.pi * 180 * t)]).astype(np.float32))
    lead = torch.from_numpy(np.stack([0.06 * np.sin(2 * np.pi * 340 * t), 0.06 * np.sin(2 * np.pi * 340 * t)]).astype(np.float32))
    zero = torch.zeros_like(inst)

    mix, tel = mix_stems_studio_bus_48k(inst, lead, zero, zero, harmony_mode="auto")
    assert tel["applied_auto_vocal_boost_db"] > 6.0, f"Expected automatic vocal lift on quiet vocal, got {tel}"
    assert mix.shape == inst.shape

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        mc = pdir / "_mix_cache"
        mc.mkdir(parents=True)
        sf.write(str(mc / "inst_48k.flac"), inst.T.numpy(), sr, subtype="PCM_24")
        sf.write(str(mc / "conv_lead_48k.flac"), lead.T.numpy(), sr, subtype="PCM_24")
        sf.write(str(mc / "conv_back_48k.flac"), zero.T.numpy(), sr, subtype="PCM_24")
        sf.write(str(mc / "orig_back_48k.flac"), zero.T.numpy(), sr, subtype="PCM_24")
        (mc / "mix_state.json").write_text(json.dumps({"recommended_harmony_mode": "lead_only"}), encoding="utf-8")

        res = mix_project_stems_fast(pdir, harmony_mode="lead_only", lead_gain_db=1.5)
        assert Path(res["outputs"]["flac"]).is_file()
        assert res["mix_bus"]["lead_gain_db"] == 1.5


def test_5_cli_subcommands_and_zero_autoplay_workbench_ui() -> None:
    ap = build_studio_parser()
    ns = ap.parse_args(["audition", "--source", "song.flac", "--voice", "baritone_ref", "--out-dir", "/tmp/aud"])
    assert ns.subcommand == "audition" and ns.voice == "baritone_ref"

    try:
        from acemusic.studio.gradio_app import build_studio_app
    except ImportError:
        return
    app = build_studio_app()
    cfg = app.get_config_file()
    for comp in cfg.get("components", []):
        if comp.get("type") == "audio":
            assert comp.get("props", {}).get("autoplay") is False, f"Audio component missing autoplay=False: {comp}"


def test_6_rvc_engine_v2_pitch_clamp_and_silence_valley_cuts() -> None:
    from acemusic.studio.rvc_v2_48k import RVC_ENGINE_VERSION, _find_silence_valley_cuts_48k

    assert RVC_ENGINE_VERSION >= 2
    # Dead bins 0 and 226..255 must NEVER be indexed: unvoiced -> 1, ultra-high -> <= 225
    extreme_f0 = torch.tensor([[0.0, 40.0, 440.0, 1080.0, 1500.0]])
    coarse = f0_to_coarse_rvc(extreme_f0)
    assert int(coarse[0, 0].item()) == 1
    assert int(coarse.max().item()) <= 225

    emb = torch.nn.Embedding(256, 8)
    # Poison rows 0 and 226..255 with NaNs to prove continuous pitch emb never touches them!
    with torch.no_grad():
        emb.weight[0].fill_(float("nan"))
        emb.weight[226:].fill_(float("nan"))
    out_emb = f0_to_continuous_pitch_emb(extreme_f0, emb)
    assert torch.isfinite(out_emb).all(), "Continuous pitch embedding touched poisoned dead rows!"

    # Silence-valley splitter must cut inside the quiet gap around 23.0s rather than mid-vowel at 24.0s
    sr = 48000
    t = np.arange(sr * 42, dtype=np.float32) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    sig[int(22.6 * sr) : int(23.4 * sr)] = 0.0  # breath pause at 23.0s
    spans = _find_silence_valley_cuts_48k(sig, target_chunk_sec=24.0, search_sec=6.0)
    assert len(spans) == 2
    cut_sec = spans[0][1] / float(sr)
    assert 22.55 <= cut_sec <= 23.45, f"Expected silence-valley cut inside [22.6, 23.4]s, got {cut_sec:.3f}s"


def test_7_whistle_bleed_router_and_duck_quack_mapper() -> None:
    from acemusic.studio.cli import _INST_INTENT_RE, _RAP_INTENT_RE, _map_lyrics_to_duck_quacks
    from acemusic.studio.cover_pipeline import _route_nonvocal_whistle_bleed_to_inst

    # 1:08 tin-whistle bleed simulation: pure 700 Hz sine with zero <380 Hz chest energy must route back to inst!
    sr_inst, sr_voc = 48000, 44100
    inst = torch.zeros(2, sr_inst * 4, dtype=torch.float32)
    t44 = torch.arange(sr_voc * 4, dtype=torch.float32) / sr_voc
    whistle = torch.zeros(sr_voc * 4, dtype=torch.float32)
    whistle[sr_voc : 3 * sr_voc] = 0.22 * torch.sin(2.0 * torch.pi * 700.0 * t44[sr_voc : 3 * sr_voc])
    lead = torch.stack([whistle, whistle], dim=0)

    inst_out, lead_out = _route_nonvocal_whistle_bleed_to_inst(inst, lead)
    mid_rms_before = float(lead[:, int(1.3 * sr_voc) : int(2.7 * sr_voc)].pow(2).mean().sqrt().item())
    mid_rms_after = float(lead_out[:, int(1.3 * sr_voc) : int(2.7 * sr_voc)].pow(2).mean().sqrt().item())
    inst_rms_after = float(inst_out[:, int(1.3 * sr_inst) : int(2.7 * sr_inst)].pow(2).mean().sqrt().item())
    assert mid_rms_after < 0.15 * mid_rms_before
    assert inst_rms_after > 0.10

    # Duck lyric mapper & smart intent regexes
    mapped = _map_lyrics_to_duck_quacks("[Chorus]\nDancing in the moonlight tonight!")
    assert "[Chorus]" in mapped
    assert "quack" in mapped.lower() and "moonlight" not in mapped.lower()
    assert _RAP_INTENT_RE.search("90s East Coast boom-bap rap beat")
    assert _INST_INTENT_RE.search("Cozy winter jazz trio, pure instrumental, no vocals")


def test_8_post_gen_advisories_detect_muffle_cymbal_wash_and_octave_snap() -> None:
    from acemusic.studio.cli import analyze_post_gen_advisories

    sr = 48000
    rng = np.random.default_rng(123)
    t = np.arange(sr * 6, dtype=np.float32) / sr
    # Raw track has strong 6 kHz presence + 200 Hz body; final track loses 6 kHz at 2..4s (muffle) + smeared noise
    raw = 0.20 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 6000 * t)
    fin = 0.20 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        p_raw = Path(td) / "raw.flac"
        p_fin = Path(td) / "fin.flac"
        sf.write(str(p_raw), np.stack([raw, raw], axis=1), sr)
        sf.write(str(p_fin), np.stack([fin, fin], axis=1), sr)
        fake_svc = {
            "delivery_style": "rap",
            "pitch_plan": {"vocal_semitone_shift": -12, "expected_median_f0_hz": 106.0},
            "variants_scored": [{"converted_median_f0_hz": 106.0, "campplus_speaker_cos": 0.72}],
        }
        adv = analyze_post_gen_advisories(p_fin, raw_flac=p_raw, svc_meta=fake_svc)
        codes = {a["code"] for a in adv}
        assert "muffle_or_backing_drop" in codes, f"Expected muffle_or_backing_drop in {adv}"
        assert "extreme_octave_snap" in codes, f"Expected extreme_octave_snap in {adv}"


