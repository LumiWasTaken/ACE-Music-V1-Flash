"""Post-generation stem separation, 48 kHz RVC v2 vocal conversion, and remix pipeline (`cover_pipeline.py`).

Supports local audio files across four modes:
  - `stem_svc`:      Separates lead/backing vocals from the instrumental (`MelBandRoFormer`, or `HDemucs` fallback),
                     converts dry vocals via 48 kHz RVC v2 (`ContentVec` + `RMVPE`), and remixes with the instrumental.
  - `sweetspot_key`: Shifts both the instrumental (`ffmpeg` rubberband) and the RVC vocal stem into the target voice's
                     preferred pitch range.
  - `ace_reimagine`: Extracts structure reference tokens (`AceSemanticTokenizerV2`) and lyrics, generates a new ACE
                     arrangement, and applies post-generation 48 kHz RVC v2 vocal conversion.
  - `faithful_remix`: Encodes the source track with `AceSpecEncoderV2`, restyles the instrumental via `FlowEdit`,
                     and mixes converted vocals on top.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.machinery
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torch.nn.functional as F

from .paths import outputs_root, studio_models_dir
from .refiner.gpu_lease import GPULease
from .voicebank_v2 import VoiceBankV2, VoiceProfileV2, decode_audio_48k_stereo, estimate_f0_and_hnr

SAMPLE_RATE = 48_000
SVC_SR = 44_100

AUX_MODELS_ROOT = (
    Path(env_aux).expanduser()
    if (env_aux := os.environ.get("ACEMUSIC_AUX_MODELS_DIR", "").strip())
    else studio_models_dir()
)
SEP_DIR = (
    studio_models_dir() / "separator"
    if (studio_models_dir() / "separator").is_dir()
    else (AUX_MODELS_ROOT / "models" / "separator" if (AUX_MODELS_ROOT / "models" / "separator").is_dir() else studio_models_dir() / "separator")
)
SEED_VC_DIR = studio_models_dir() / "seed_vc"
SEED_VC_CKPT_DIR = SEED_VC_DIR / "checkpoints"
APOLLO_DIR = studio_models_dir() / "apollo"
APOLLO_CKPT = APOLLO_DIR / "apollo.bin"
HF_CACHE_DIR = Path(
    os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))
)

YING_ROOT = studio_models_dir() / "yingmusic_svc"
YING_REPO = YING_ROOT / "repo"
YING_BASE_CKPT = YING_ROOT / "weights" / "YingMusic-SVC-full.pt"
YING_CFG_YAML = YING_REPO / "configs" / "YingMusic-SVC.yml"
YING_BS_ROFORMER = YING_ROOT / "weights" / "bs_roformer.ckpt"
YING_BS_CFG = YING_REPO / "accom_separation" / "ckpt" / "bs_roformer" / "config_bd_roformer.yaml"
COMFY_ROFORMER_DIR = (
    Path(env_rf).expanduser()
    if (env_rf := os.environ.get("ACEMUSIC_ROFORMER_PKG", "").strip())
    else studio_models_dir() / "roformer_pkg"
)

ROFORMER_1STEM_CFG = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "num_bands": 60,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0,
    "ff_dropout": 0,
    "flash_attn": True,
    "dim_freqs_in": 1025,
    "sample_rate": 44100,
    "stft_n_fft": 2048,
    "stft_hop_length": 441,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
    "multi_stft_resolution_loss_weight": 1.0,
    "multi_stft_resolutions_window_sizes": (4096, 2048, 1024, 512, 256),
    "multi_stft_hop_size": 147,
    "multi_stft_normalized": False,
}


def _has_inproc_svc_deps() -> bool:
    try:
        import librosa  # noqa: F401
        import torchfcpe  # noqa: F401
        import torchaudio  # noqa: F401
        import yaml  # noqa: F401

        return True
    except Exception:
        return False


def _resolve_ying_checkpoints() -> dict[str, Path]:
    return {
        "rmvpe": studio_models_dir() / "rvc_v2_48k" / "rmvpe.pt",
        "campplus": next(SEED_VC_CKPT_DIR.rglob("campplus_cn_common.bin")),
        "se_db": next(SEED_VC_CKPT_DIR.rglob("se_db.pt")),
        "openvoice_ckpt": next((SEED_VC_CKPT_DIR / "models--myshell-ai--OpenVoiceV2").rglob("checkpoint.pth")),
        "openvoice_cfg": next((SEED_VC_CKPT_DIR / "models--myshell-ai--OpenVoiceV2").rglob("config.json")),
        "whisper": next((HF_CACHE_DIR / "models--openai--whisper-small" / "snapshots").iterdir()),
        "bigvgan": next((HF_CACHE_DIR / "models--nvidia--bigvgan_v2_44khz_128band_512x" / "snapshots").iterdir()),
    }


@contextlib.contextmanager
def _scoped_ying_env(*extra_sys_paths: Path | str):
    """Temporarily scope YingMusic/RoFormer sys.path, stub modules, env vars, and torchaudio I/O."""
    import torchaudio

    saved_sys_path = list(sys.path)
    saved_env = {k: os.environ.get(k) for k in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    saved_ta_load = torchaudio.load
    saved_ta_save = torchaudio.save
    added_modules: list[str] = []

    try:
        for m_name in ("tensorboard", "torch.utils.tensorboard"):
            if m_name not in sys.modules:
                mod = types.ModuleType(m_name)
                mod.__spec__ = importlib.machinery.ModuleSpec(m_name, None)
                mod.SummaryWriter = object  # type: ignore[attr-defined]
                mod.FileWriter = object  # type: ignore[attr-defined]
                sys.modules[m_name] = mod
                added_modules.append(m_name)
        for r_name in ("Remix", "Remix.auger"):
            if r_name not in sys.modules:
                rmod = types.ModuleType(r_name)
                rmod.__spec__ = importlib.machinery.ModuleSpec(r_name, None)
                rmod.echo_then_reverb_save = lambda *a, **k: None  # type: ignore[attr-defined]
                sys.modules[r_name] = rmod
                added_modules.append(r_name)

        os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        torchaudio.load = lambda p, *a, **k: (  # type: ignore[assignment]
            lambda d, r: (torch.from_numpy(d.T.copy()), r)
        )(*sf.read(str(p), dtype="float32", always_2d=True))
        torchaudio.save = lambda p, t, r, *a, **k: sf.write(  # type: ignore[assignment]
            str(p), t.detach().cpu().numpy().T, int(r), subtype="PCM_24"
        )

        for sp in reversed(extra_sys_paths):
            sp_s = str(sp)
            if sp_s not in sys.path:
                sys.path.insert(0, sp_s)

        yield _resolve_ying_checkpoints()
    finally:
        sys.path[:] = saved_sys_path
        torchaudio.load = saved_ta_load
        torchaudio.save = saved_ta_save
        for m_name in added_modules:
            sys.modules.pop(m_name, None)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _scoped_sys_path(*paths: Path | str):
    saved = list(sys.path)
    try:
        for sp in reversed(paths):
            sp_s = str(sp)
            if sp_s not in sys.path:
                sys.path.insert(0, sp_s)
        yield
    finally:
        sys.path[:] = saved


def ingest_cover_source(
    source_path: str | Path,
    cache_dir: Path | None = None,
    trim_end_silence_db: float = -62.0,
) -> tuple[Path, dict[str, Any]]:
    """Ingest a local audio file (WAV/FLAC/MP3/M4A), trimming trailing dead silence. Remote URLs are disabled."""
    s_raw = str(source_path).strip()
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s_raw):
        raise ValueError("Only local audio files are supported; remote URL downloading is disabled.")

    c_root = cache_dir if cache_dir is not None else (outputs_root() / "_ingested_sources")
    c_root.mkdir(parents=True, exist_ok=True)

    src_p = Path(s_raw).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Source audio not found: {src_p}")
    meta: dict[str, Any] = {"raw_source": s_raw, "is_url": False, "title": src_p.stem}

    wav_48k = decode_audio_48k_stereo(src_p)
    orig_samples = wav_48k.shape[-1]
    orig_dur = orig_samples / float(SAMPLE_RATE)

    # Trim trailing dead end-card silence (common in music videos), keeping 1.2s natural decay tail
    hop = SAMPLE_RATE // 4
    last_active = orig_samples
    while last_active > hop * 8:
        seg = wav_48k[:, last_active - hop : last_active]
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-16)))
        if rms_db > trim_end_silence_db:
            break
        last_active -= hop

    end_samples = min(orig_samples, last_active + int(1.2 * SAMPLE_RATE))
    trimmed_dur = end_samples / float(SAMPLE_RATE)
    meta["original_duration_sec"] = round(orig_dur, 2)
    meta["trimmed_duration_sec"] = round(trimmed_dur, 2)
    meta["trimmed_end_silence_sec"] = round(orig_dur - trimmed_dur, 2)

    if orig_samples - end_samples >= int(1.5 * SAMPLE_RATE):
        h_key = hashlib.sha1(f"{src_p}:{orig_samples}:{end_samples}".encode("utf-8")).hexdigest()[:10]
        clean_p = c_root / f"{src_p.stem}_{h_key}_trimmed48k.flac"
        if not clean_p.is_file():
            sf.write(str(clean_p), wav_48k[:, :end_samples].T, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
        return clean_p, meta
    return src_p, meta


def compute_cover_pitch_plan(
    src_f0_hz: np.ndarray,
    v_prof: VoiceProfileV2,
    *,
    pitch_mode: str = "auto_octave",
    manual_semitone_shift: int = 0,
    manual_inst_shift: int = 0,
    delivery_style: str = "sung",
) -> dict[str, Any]:
    """Compute gender-, archetype-, & harmony-safe `(vocal_semitone_shift, inst_semitone_shift)`."""
    voiced = src_f0_hz[(src_f0_hz >= 55.0) & (src_f0_hz <= 900.0)]
    if len(voiced) < 8:
        return {
            "pitch_mode": pitch_mode,
            "src_median_f0_hz": 0.0,
            "src_p90_f0_hz": 0.0,
            "target_singing_f0_hz": v_prof.target_singing_f0_hz,
            "vocal_semitone_shift": int(manual_semitone_shift),
            "inst_semitone_shift": int(manual_inst_shift),
            "expected_median_f0_hz": 0.0,
            "expected_p90_f0_hz": 0.0,
        }

    src_med = float(np.median(voiced))
    src_p10 = float(np.percentile(voiced, 10))
    src_p90 = float(np.percentile(voiced, 90))
    src_p95 = float(np.percentile(voiced, 95))
    archetype = getattr(v_prof, "voice_archetype", "human")
    tgt_f0 = float(v_prof.median_f0_hz if delivery_style == "rap" else v_prof.target_singing_f0_hz)
    gender = getattr(v_prof, "voice_gender", "auto")
    if gender not in ("female", "male"):
        gender = "female" if (v_prof.median_f0_hz >= 172.0 or tgt_f0 >= 255.0) else "male"

    pm = pitch_mode.strip().lower()
    if delivery_style == "rap" and pm != "manual":
        # Rap / spoken flow: NEVER transpose 808s/drums (`i_st = 0`), lock vocal to natural chest speech F0!
        raw_rap = int(round(12.0 * math.log2(max(v_prof.median_f0_hz, 65.0) / max(src_med, 65.0))))
        oct_rap = int(max(-12, min(12, 12 * round(raw_rap / 12.0))))
        v_st = oct_rap + int(manual_semitone_shift)
        i_st = 0
    elif pm == "manual":
        v_st = int(manual_semitone_shift)
        i_st = int(manual_inst_shift)
    elif pm == "auto_octave":
        raw_st = 12.0 * math.log2(max(tgt_f0, 60.0) / max(src_med, 60.0))
        oct_st = int(max(-12, min(12, 12 * round(raw_st / 12.0))))
        if archetype == "creature_phonetic" and src_med * (2.0 ** (oct_st / 12.0)) < 285.0 and oct_st < 12:
            oct_st += 12
        elif gender == "female" and src_med * (2.0 ** (oct_st / 12.0)) < 185.0 and oct_st < 12:
            oct_st += 12
        if gender == "male" and tgt_f0 < 225.0 and src_med * (2.0 ** (oct_st / 12.0)) > 275.0 and oct_st > -12:
            oct_st -= 12
        v_st = oct_st + int(12 * round(manual_semitone_shift / 12.0))
        i_st = 0
    elif pm in ("sweetspot_key", "auto_comfort", "smart_deadzone"):
        raw_st = int(round(12.0 * math.log2(max(tgt_f0, 60.0) / max(src_med, 60.0))))
        if archetype == "creature_phonetic":
            # Keep tiny alien-kitten / chibi voices in their authentic 310..650 Hz register!
            p90_ceiling = 650.0
            p95_ceiling = 700.0
            med_floor = 310.0
        elif archetype == "animal_nonphonetic":
            p90_ceiling = 560.0
            p95_ceiling = 620.0
            med_floor = 210.0
        elif gender == "female":
            if v_prof.vocal_register == "soprano":
                p90_ceiling = 485.0 if v_prof.delivery_mode == "spoken" else 590.0
            else:
                p90_ceiling = 435.0 if v_prof.delivery_mode == "spoken" else 455.0
            p95_ceiling = min(p90_ceiling * 1.07, max(425.0, float(v_prof.p90_f0_hz or 300.0) * (2.0 ** (8.5 / 12.0)))) if v_prof.delivery_mode == "spoken" else p90_ceiling * 1.12
            med_floor = 210.0
        else:
            p90_ceiling = 225.0 if v_prof.vocal_register == "bass_baritone" else 375.0
            p95_ceiling = p90_ceiling * 1.10
            med_floor = 110.0 if v_prof.vocal_register == "bass_baritone" else 135.0

        if pm in ("auto_comfort", "smart_deadzone"):
            max_inst_adj = 4 if pm == "smart_deadzone" else 6
            best_cost = 1e9
            best_pair = (0, 0)
            for oct_c in (-12, 0, 12):
                for adj_c in range(-max_inst_adj, max_inst_adj + 1):
                    v_c = oct_c + adj_c
                    m_c = src_med * (2.0 ** (v_c / 12.0))
                    p_c = src_p90 * (2.0 ** (v_c / 12.0))
                    p95_c = src_p95 * (2.0 ** (v_c / 12.0))
                    if archetype == "creature_phonetic" and m_c < 260.0:
                        continue
                    if gender == "female" and m_c < 185.0:
                        continue
                    if gender == "male" and tgt_f0 < 225.0 and m_c > 250.0:
                        continue
                    strain_st = max(
                        0.0,
                        12.0 * math.log2(max(p_c, 1.0) / p90_ceiling),
                        12.0 * math.log2(max(p95_c, 1.0) / p95_ceiling),
                    )
                    under_st = max(0.0, 12.0 * math.log2(med_floor / max(m_c, 30.0)))
                    med_dist_st = abs(12.0 * math.log2(max(m_c, 30.0) / max(tgt_f0, 30.0)))
                    cost = 8.0 * (strain_st + under_st) + 0.55 * med_dist_st + 0.85 * abs(adj_c)
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (v_c, adj_c)
            # Manual semitone shift moves key synchronously (vocal + instrumental together) so vocals NEVER go out of key!
            key_offset = int(manual_semitone_shift)
            v_st = best_pair[0] + key_offset
            i_st = best_pair[1] + key_offset + int(manual_inst_shift)
        else:
            while (src_p90 * (2.0 ** (raw_st / 12.0)) > p90_ceiling or src_p95 * (2.0 ** (raw_st / 12.0)) > p95_ceiling) and src_med * (2.0 ** ((raw_st - 1) / 12.0)) >= med_floor:
                raw_st -= 1
            oct_st = int(max(-12, min(12, 12 * round(raw_st / 12.0))))
            rem_st = int(max(-5, min(5, raw_st - oct_st)))
            key_offset = int(manual_semitone_shift)
            v_st = oct_st + rem_st + key_offset
            i_st = rem_st + key_offset + int(manual_inst_shift)
    else:
        raise ValueError(f"Unknown pitch_mode: {pitch_mode}")

    exp_med = src_med * (2.0 ** (v_st / 12.0))
    exp_p90 = src_p90 * (2.0 ** (v_st / 12.0))
    return {
        "pitch_mode": pm,
        "voice_gender": gender,
        "src_p10_f0_hz": round(src_p10, 2),
        "src_median_f0_hz": round(src_med, 2),
        "src_p90_f0_hz": round(src_p90, 2),
        "target_singing_f0_hz": round(tgt_f0, 2),
        "vocal_semitone_shift": int(v_st),
        "inst_semitone_shift": int(i_st),
        "expected_median_f0_hz": round(exp_med, 2),
        "expected_p90_f0_hz": round(exp_p90, 2),
    }


def pitch_shift_instrumental_rubberband_48k(inst_48k: np.ndarray | torch.Tensor, semitones: int, work_dir: Path) -> torch.Tensor:
    """High-precision stereo phase-laminar instrumental transposition via `ffmpeg rubberband`."""
    t_in = inst_48k if isinstance(inst_48k, torch.Tensor) else torch.from_numpy(inst_48k)
    if int(semitones) == 0:
        return t_in.float()
    work_dir.mkdir(parents=True, exist_ok=True)
    in_wav = work_dir / f"_rb_in_{semitones:+d}st.wav"
    out_wav = work_dir / f"_rb_out_{semitones:+d}st.wav"
    n_orig = t_in.shape[-1]
    sf.write(str(in_wav), t_in.detach().cpu().float().numpy().T, SAMPLE_RATE, subtype="FLOAT")
    ratio = 2.0 ** (float(semitones) / 12.0)
    af = f"rubberband=pitch={ratio:.8f}:pitchq=quality:channels=together:phase=laminar:transients=crisp:smoothing=on"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(in_wav), "-af", af, "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_f32le", str(out_wav)],
        check=True,
    )
    arr, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)
    in_wav.unlink(missing_ok=True)
    out_wav.unlink(missing_ok=True)
    out_t = torch.from_numpy(arr.T.copy())
    if out_t.shape[-1] < n_orig:
        out_t = F.pad(out_t, (0, n_orig - out_t.shape[-1]))
    return out_t[:, :n_orig]


def apply_stereo_studio_reverb_48k(dry_st_48k: torch.Tensor, wet_db: float = -18.5, haas_ms: float = 0.0) -> torch.Tensor:
    sr = SAMPLE_RATE
    n = dry_st_48k.shape[-1]
    x = dry_st_48k.clone().float()
    if haas_ms > 0.1:
        d = int(round(haas_ms * 0.001 * sr))
        x[1] = F.pad(x[1, :-d], (d, 0))

    mono = 0.5 * (x[0] + x[1]).cpu().numpy()
    ir_len = int(1.05 * sr)
    pre = int(0.022 * sr)
    t = np.arange(ir_len, dtype=np.float64) / sr
    sos_bp = scipy.signal.butter(2, [240.0, 3800.0], btype="bandpass", fs=sr, output="sos")
    sos_hi = scipy.signal.butter(2, [3800.0, 6200.0], btype="bandpass", fs=sr, output="sos")
    shared = np.random.default_rng(77).standard_normal(ir_len)
    wets = []
    for seed in (101, 202):
        # 42% shared early-reflection core + steep >3.8kHz air absorption (warm plate, zero uncorrelated HF hiss!)
        raw = 0.42 * shared + 0.58 * np.random.default_rng(seed).standard_normal(ir_len)
        ir_b = scipy.signal.sosfilt(sos_bp, raw) * np.exp(-t / 0.32) + scipy.signal.sosfilt(sos_hi, raw) * np.exp(-t / 0.085) * 0.16
        ir = np.zeros(pre + ir_len, dtype=np.float32)
        ir[pre:] = ir_b.astype(np.float32)
        ir /= math.sqrt(float(np.sum(ir * ir)) + 1e-12)
        wets.append(scipy.signal.fftconvolve(mono, ir, mode="full")[:n])
    wet_st = torch.from_numpy(np.stack(wets, axis=0).astype(np.float32))
    return x + wet_st * (10.0 ** (wet_db / 20.0))


@torch.inference_mode()
def _run_mel_roformer_ckpt(wav_44k: torch.Tensor, ckpt_path: Path, device: torch.device) -> torch.Tensor:
    with _scoped_sys_path(COMFY_ROFORMER_DIR):
        from model.mel_band_roformer import MelBandRoformer

    cfg = dict(ROFORMER_1STEM_CFG)
    if device.type != "cuda":
        cfg["flash_attn"] = False
    model = MelBandRoformer(**cfg).eval()
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    model.load_state_dict(sd.get("state_dict", sd), strict=True)
    model = model.to(device)

    length = wav_44k.shape[-1]
    c_win = 352800
    step = c_win // 2
    fade = c_win // 10
    border = c_win - step
    x_in = F.pad(wav_44k, (border, border), mode="reflect") if length > 2 * border else wav_44k
    base_w = torch.ones(c_win, device=device)
    base_w[:fade] *= torch.linspace(0.0, 1.0, fade, device=device)
    base_w[-fade:] *= torch.linspace(1.0, 0.0, fade, device=device)

    x_in = x_in.to(device)
    out_acc = torch.zeros_like(x_in)
    cnt_acc = torch.zeros_like(x_in)
    tot = x_in.shape[-1]
    for i in range(0, tot, step):
        part = x_in[:, i : i + c_win]
        plen = part.shape[-1]
        if plen < c_win:
            part = F.pad(part, (0, c_win - plen), mode="reflect" if plen > c_win // 2 + 1 else "constant")
        pred = model(part.unsqueeze(0))[0]
        w = base_w.clone()
        if i == 0:
            w[:fade] = 1.0
        elif i + c_win >= tot:
            w[-fade:] = 1.0
        out_acc[:, i : i + plen] += pred[:, :plen] * w[:plen]
        cnt_acc[:, i : i + plen] += w[:plen]

    est = (out_acc / cnt_acc.clamp_min(1e-8)).cpu()
    if length > 2 * border:
        est = est[:, border:-border]
    del model, sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return est[:, :length]


@torch.inference_mode()
def _run_bs_roformer_3stem(wav_44k: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sep_pkg = str(YING_REPO / "accom_separation")
    with _scoped_sys_path(sep_pkg):
        from utils.model_utils import demix, load_start_checkpoint
        from utils.settings import get_model_from_config

    class _SArgs:
        lora_checkpoint = None
        start_check_point = str(YING_BS_ROFORMER)
        model_type = "bs_roformer"

    n = wav_44k.shape[-1]
    model, cfg = get_model_from_config("bs_roformer", str(YING_BS_CFG))
    ck = torch.load(str(YING_BS_ROFORMER), map_location="cpu", weights_only=True)
    load_start_checkpoint(_SArgs(), model, ck, type_="inference")
    model = model.eval().to(device)
    stems = demix(cfg, model, wav_44k.cpu().numpy(), device, model_type="bs_roformer", pbar=False)
    lead = torch.from_numpy(stems["vocals"].astype(np.float32)[:, :n].copy())
    back = torch.from_numpy(stems["backing_vocal"].astype(np.float32)[:, :n].copy())
    inst = torch.from_numpy(stems["instrumental"].astype(np.float32)[:, :n].copy())
    del model, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return lead, back, inst


def _route_nonvocal_whistle_bleed_to_inst(
    inst_48k: torch.Tensor,
    dry_lead_44k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route pure sine/flute/tin-whistle solo bleed (e.g. 03A 1:08 653Hz flute with zero <380Hz chest energy) back to instrumental."""
    import torchaudio.functional as TAF

    lead_np = dry_lead_44k.detach().cpu().numpy()
    mono = 0.5 * (lead_np[0] + lead_np[1])
    hop = int(0.04 * SVC_SR)  # 40ms frames
    win = int(0.08 * SVC_SR)
    if len(mono) < win * 4:
        return inst_48k, dry_lead_44k

    n_f = (len(mono) - win) // hop + 1
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, d=1.0 / SVC_SR)
    lo_m = (freqs >= 85.0) & (freqs <= 380.0)
    hi_m = (freqs >= 440.0) & (freqs <= 1650.0)
    air_m = (freqs >= 2200.0) & (freqs <= 6500.0)

    is_whistle = np.zeros(n_f, dtype=bool)
    rms_all = np.sqrt(np.mean(mono * mono) + 1e-12)
    for fi in range(n_f):
        seg = mono[fi * hop : fi * hop + win] * hann
        r_seg = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        if r_seg < 0.04 * rms_all:
            continue
        p_spec = (np.abs(np.fft.rfft(seg)) ** 2) + 1e-18
        e_lo = float(np.sum(p_spec[lo_m])) + 1e-18
        e_hi = float(np.sum(p_spec[hi_m])) + 1e-18
        e_air = float(np.sum(p_spec[air_m])) + 1e-18
        hi_lo_db = 10.0 * math.log10(e_hi / e_lo)
        hi_air_db = 10.0 * math.log10(e_hi / e_air)
        hi_sub = p_spec[hi_m]
        sfm_hi = float(np.exp(np.mean(np.log(hi_sub))) / np.mean(hi_sub))
        # Pure tin-whistle / flute solo: zero <380Hz glottal fundamental (+32dB hi/lo), narrow tonal peak (SFM < 0.09), weak vowel formants!
        if hi_lo_db > 32.0 and hi_air_db > 14.0 and sfm_hi < 0.095:
            is_whistle[fi] = True

    # Require >= 5 contiguous frames (>= 200ms) so fast female head-voice attacks are never touched
    is_whistle = scipy.ndimage.binary_opening(is_whistle, structure=np.ones(5, dtype=bool))
    if not np.any(is_whistle):
        return inst_48k, dry_lead_44k

    mask_1d = np.zeros(len(mono), dtype=np.float32)
    for fi in np.flatnonzero(is_whistle):
        mask_1d[fi * hop : min(len(mono), fi * hop + win)] = 1.0
    fade_s = int(0.025 * SVC_SR)
    mask_1d = scipy.ndimage.gaussian_filter1d(mask_1d, sigma=max(1, fade_s // 2))
    mask_1d = np.clip(mask_1d, 0.0, 1.0)
    mask_t = torch.from_numpy(mask_1d).to(dry_lead_44k.dtype)

    whistle_44k = dry_lead_44k * mask_t.unsqueeze(0)
    clean_lead_44k = dry_lead_44k * (1.0 - mask_t).unsqueeze(0)
    whistle_48k = TAF.resample(whistle_44k, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)
    n48 = inst_48k.shape[-1]
    whistle_48k = F.pad(whistle_48k, (0, max(0, n48 - whistle_48k.shape[-1])))[:, :n48]
    return inst_48k + whistle_48k, clean_lead_44k


def separate_or_load_stems_48k(
    mix_path: Path,
    device: torch.device,
    cache_root: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Path]:
    """3-Stage MVSEP + `aufr33-viperx` Karaoke De-Harmony + Non-Vocal Whistle Stem Router."""
    import torchaudio.functional as TAF

    karaoke_ckpt = studio_models_dir() / "karaoke" / "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    sep_tag = "v2k" if karaoke_ckpt.is_file() else "v1"
    st = mix_path.stat()
    key = hashlib.sha1(f"{mix_path.resolve()}:{st.st_size}:{int(st.st_mtime)}:{sep_tag}".encode("utf-8")).hexdigest()[:12]
    c_dir = (cache_root or (outputs_root() / "_stem_cache")) / f"{mix_path.stem}_{key}"

    # Local Chorus Audition slice fast-path (`_chorus_slice_<key>/stems_cache`)
    alt_dir = mix_path.parent / "stems_cache"
    if mix_path.parent.name.startswith("_chorus_slice") and (
        (alt_dir / "inst_exact_48k.wav").is_file() or (alt_dir / "inst_exact_48k.flac").is_file()
    ):
        c_dir = alt_dir

    p_inst = c_dir / "inst_exact_48k.wav"
    p_lead = c_dir / "dry_lead_44k.wav"
    p_back = c_dir / "dry_back_44k.wav"
    p_inst_leg = c_dir / "inst_exact_48k.flac"
    p_lead_leg = c_dir / "dry_lead_44k.flac"
    p_back_leg = c_dir / "dry_back_44k.flac"

    if p_inst.is_file() and p_lead.is_file() and p_back.is_file():
        inst = torch.from_numpy(sf.read(str(p_inst), dtype="float32", always_2d=True)[0].T.copy())
        lead = torch.from_numpy(sf.read(str(p_lead), dtype="float32", always_2d=True)[0].T.copy())
        back = torch.from_numpy(sf.read(str(p_back), dtype="float32", always_2d=True)[0].T.copy())
        return inst, lead, back, c_dir
    if p_inst_leg.is_file() and p_lead_leg.is_file() and p_back_leg.is_file():
        inst = torch.from_numpy(sf.read(str(p_inst_leg), dtype="float32", always_2d=True)[0].T.copy())
        lead = torch.from_numpy(sf.read(str(p_lead_leg), dtype="float32", always_2d=True)[0].T.copy())
        back = torch.from_numpy(sf.read(str(p_back_leg), dtype="float32", always_2d=True)[0].T.copy())
        return inst, lead, back, c_dir

    c_dir.mkdir(parents=True, exist_ok=True)
    mix_48k = torch.from_numpy(decode_audio_48k_stereo(mix_path))
    n_48 = mix_48k.shape[-1]
    mix_44k = TAF.resample(mix_48k, SAMPLE_RATE, SVC_SR, lowpass_filter_width=64, rolloff=0.99)

    voc_2stem_ckpt = SEP_DIR / "mel_band_roformer_kim_ft2_unwa.ckpt"
    derev_ckpt = SEP_DIR / "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"

    if not voc_2stem_ckpt.is_file():
        import warnings
        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

        warnings.warn(
            f"MelBandRoFormer checkpoint not found at {voc_2stem_ckpt}; using torchaudio HDEMUCS_HIGH_MUSDB_PLUS fallback. "
            "Run `python -m acemusic.studio.cli download --with-rvc-base` for RoFormer separation.",
            RuntimeWarning,
            stacklevel=2,
        )
        bundle = HDEMUCS_HIGH_MUSDB_PLUS
        hdemucs = bundle.get_model().to(device).eval()
        with torch.inference_mode():
            ref = mix_44k.mean(0)
            norm_m, norm_s = ref.mean(), ref.std().clamp_min(1e-5)
            sources = hdemucs(((mix_44k - norm_m) / norm_s).unsqueeze(0).to(device))[0]
            sources = (sources * norm_s + norm_m).cpu()
        # HDemucs sources order: [drums, bass, other, vocals]
        voc_idx = list(hdemucs.sources).index("vocals")
        all_voc_44k = sources[voc_idx][:, : mix_44k.shape[-1]]
        all_voc_48k = TAF.resample(all_voc_44k, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)
        all_voc_48k = F.pad(all_voc_48k, (0, max(0, n_48 - all_voc_48k.shape[-1])))[:, :n_48]
        inst_exact_48k = mix_48k - all_voc_48k
        dry_lead_44k = all_voc_44k
        dry_back_44k = torch.zeros_like(all_voc_44k)
        inst_exact_48k, dry_lead_44k = _route_nonvocal_whistle_bleed_to_inst(inst_exact_48k, dry_lead_44k)
        sf.write(str(p_inst), inst_exact_48k.T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
        sf.write(str(p_lead), dry_lead_44k.T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")
        sf.write(str(p_back), dry_back_44k.T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")
        return inst_exact_48k, dry_lead_44k, dry_back_44k, c_dir

    all_voc_44k = _run_mel_roformer_ckpt(mix_44k, voc_2stem_ckpt, device)
    all_voc_48k = TAF.resample(all_voc_44k, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)
    all_voc_48k = F.pad(all_voc_48k, (0, max(0, n_48 - all_voc_48k.shape[-1])))[:, :n_48]
    inst_exact_48k = mix_48k - all_voc_48k

    if karaoke_ckpt.is_file():
        # Lead-Only Karaoke MelBandRoFormer strips overlapping duet/choir harmonies cleanly!
        lead_raw_44k = _run_mel_roformer_ckpt(all_voc_44k, karaoke_ckpt, device)
        n44 = all_voc_44k.shape[-1]
        lead_raw_44k = F.pad(lead_raw_44k, (0, max(0, n44 - lead_raw_44k.shape[-1])))[:, :n44]
        back_raw_44k = all_voc_44k - lead_raw_44k
    else:
        lead_raw_44k, back_raw_44k, _ = _run_bs_roformer_3stem(all_voc_44k, device)

    dry_lead_44k = _run_mel_roformer_ckpt(lead_raw_44k, derev_ckpt, device)
    back_rms = float(torch.sqrt(back_raw_44k.pow(2).mean() + 1e-12).item())
    dry_back_44k = _run_mel_roformer_ckpt(back_raw_44k, derev_ckpt, device) if back_rms >= 0.003 else torch.zeros_like(lead_raw_44k)

    # Route any pure non-glottal whistle/flute solo bleed back into `inst_exact_48k`!
    inst_exact_48k, dry_lead_44k = _route_nonvocal_whistle_bleed_to_inst(inst_exact_48k, dry_lead_44k)

    sf.write(str(p_inst), inst_exact_48k.T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    sf.write(str(p_lead), dry_lead_44k.T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")
    sf.write(str(p_back), dry_back_44k.T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")
    return inst_exact_48k, dry_lead_44k, dry_back_44k, c_dir


@torch.inference_mode()
def _restore_mp3_highband_apollo_44k(dry_mono_44k: np.ndarray, device: torch.device, crossover_hz: float = 11500.0) -> np.ndarray:
    if not APOLLO_CKPT.is_file():
        return dry_mono_44k
    with _scoped_sys_path(APOLLO_DIR):
        import inference as apollo_inf
        import look2hear.models

    stereo_t = torch.from_numpy(np.stack([dry_mono_44k, dry_mono_44k], axis=0)).unsqueeze(0)
    chunk_s, ov_s, pad_s = apollo_inf.resolve_chunking(12.0, 1.0, 0.5)
    model = look2hear.models.BaseModel.from_pretrain(str(APOLLO_CKPT), sr=SVC_SR, win=20, feature_dim=256, layer=6).to(device).eval()
    restored_t = apollo_inf.run_model(
        model, stereo_t, device, chunk_samples=chunk_s, overlap_samples=ov_s, chunk_batch_size=2, chunk_pad_samples=pad_s
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    apollo_mono = restored_t[0].mean(dim=0).cpu().numpy()[: len(dry_mono_44k)]
    sos_lp = scipy.signal.butter(4, crossover_hz, btype="lowpass", fs=SVC_SR, output="sos")
    sos_hp = scipy.signal.butter(4, crossover_hz, btype="highpass", fs=SVC_SR, output="sos")
    return (scipy.signal.sosfiltfilt(sos_lp, dry_mono_44k) + scipy.signal.sosfiltfilt(sos_hp, apollo_mono)).astype(np.float32)


def ensure_svc_voice_ready(
    v_prof: VoiceProfileV2,
    device: torch.device,
    *,
    ft_steps: int = 400,
    force_restore: bool = False,
    force_train: bool = False,
) -> dict[str, Any]:
    with _scoped_ying_env(YING_REPO, SEED_VC_DIR):
        return _ensure_svc_voice_ready_impl(
            v_prof,
            device,
            ft_steps=ft_steps,
            force_restore=force_restore,
            force_train=force_train,
        )


def _ensure_svc_voice_ready_impl(
    v_prof: VoiceProfileV2,
    device: torch.device,
    *,
    ft_steps: int = 400,
    force_restore: bool = False,
    force_train: bool = False,
) -> dict[str, Any]:
    """Restore `1..N` character reference files into a clean 44.1 kHz dataset + `studio_prompt_22s.wav` + `yingmusic_ft.pt`."""
    import librosa
    import torchaudio.compliance.kaldi as kaldi
    import torchaudio.functional as TAF
    import yaml

    ckpts = _resolve_ying_checkpoints()

    def _resolve_hf(repo_id: str, model_filename: str = "pytorch_model.bin", config_filename: str | None = None):
        if "rmvpe.pt" in model_filename:
            m = str(ckpts["rmvpe"])
        elif "campplus" in repo_id or "campplus" in model_filename:
            m = str(ckpts["campplus"])
        elif "se_db.pt" in model_filename:
            m = str(ckpts["se_db"])
        elif "OpenVoiceV2" in repo_id:
            return str(ckpts["openvoice_ckpt"]), str(ckpts["openvoice_cfg"])
        else:
            from huggingface_hub import hf_hub_download

            m = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir=str(HF_CACHE_DIR), local_files_only=True)
        if config_filename is None:
            return m
        from huggingface_hub import hf_hub_download

        c = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir=str(HF_CACHE_DIR), local_files_only=True)
        return m, c

    v_root = studio_models_dir() / "custom_voices" / v_prof.voice_name
    ds_dir = v_root / "dataset_44k"
    meta_json = v_root / "dataset_meta.json"
    prompt_path = v_root / "studio_prompt_22s.wav"

    src_files = [Path(p) for p in v_prof.source_paths if Path(p).is_file()] or [Path(v_prof.clean_ref_48k_wav)]

    if not (meta_json.is_file() and prompt_path.is_file() and len(list(ds_dir.glob("*.wav"))) >= 1 and not force_restore):
        shutil.rmtree(ds_dir, ignore_errors=True)
        ds_dir.mkdir(parents=True, exist_ok=True)
        denoise_ckpt = SEP_DIR / "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
        derev_ckpt = SEP_DIR / "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"

        from .rvc_v2_48k import is_reference_already_studio_clean

        restored_chunks: list[np.ndarray] = []
        for sf_p in src_files[:32]:
            w48_chk = decode_audio_48k_stereo(sf_p)
            already_clean, _ = is_reference_already_studio_clean(w48_chk)
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(sf_p), "-ac", "2", "-ar", str(SVC_SR), "-f", "f32le", "-"])
            wav_44k = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy())
            if already_clean:
                # Clean dry studio reference: skip 350 Hz chest notch and multi-stage dereverb
                dry_mono = (0.5 * (wav_44k[0] + wav_44k[1])).numpy()
                sos_hp = scipy.signal.butter(2, 50.0, btype="highpass", fs=SVC_SR, output="sos")
                restored_chunks.append(scipy.signal.sosfiltfilt(sos_hp, dry_mono).astype(np.float32))
                continue
            chunk_len = 90 * SVC_SR
            parts = []
            for s in range(0, wav_44k.shape[-1], chunk_len):
                part = wav_44k[:, s : s + chunk_len]
                if part.shape[-1] < SVC_SR // 2:
                    continue
                lead_p, _, _ = _run_bs_roformer_3stem(part, device)
                dn_p = _run_mel_roformer_ckpt(lead_p, denoise_ckpt, device)
                parts.append(0.5 * (dn_p[0] + dn_p[1]))
            if not parts:
                continue
            dry_mono = torch.cat(parts, dim=0).numpy()
            sos_hp = scipy.signal.butter(2, 60.0, btype="highpass", fs=SVC_SR, output="sos")
            dry_mono = scipy.signal.sosfiltfilt(sos_hp, dry_mono).astype(np.float32)
            restored_chunks.append(dry_mono)

        restored_mono = np.concatenate(restored_chunks) if restored_chunks else np.zeros(SVC_SR * 2, dtype=np.float32)

        import hf_utils as _hfu
        from modules.campplus.DTDNN import CAMPPlus

        _hfu.load_custom_model_from_hf = _resolve_hf
        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(str(ckpts["campplus"]), map_location="cpu", weights_only=True))
        camp.eval().to(device)

        intervals = librosa.effects.split(restored_mono, top_db=26, frame_length=2048, hop_length=512)
        raw_merged: list[list[int]] = []
        for a, b in intervals:
            a_i, b_i = int(a), int(b)
            if raw_merged and (a_i - raw_merged[-1][1]) < int(0.45 * SVC_SR) and (b_i - raw_merged[-1][0]) <= int(8.5 * SVC_SR):
                raw_merged[-1][1] = b_i
            elif (
                raw_merged
                and (raw_merged[-1][1] - raw_merged[-1][0]) < int(2.5 * SVC_SR)
                and (a_i - raw_merged[-1][1]) < int(1.0 * SVC_SR)
                and (b_i - raw_merged[-1][0]) <= int(8.5 * SVC_SR)
            ):
                raw_merged[-1][1] = b_i
            else:
                cur = a_i
                while (b_i - cur) > int(9.0 * SVC_SR):
                    raw_merged.append([cur, cur + int(7.5 * SVC_SR)])
                    cur += int(7.5 * SVC_SR)
                raw_merged.append([cur, b_i])
        merged = [m for m in raw_merged if (m[1] - m[0]) >= int(1.6 * SVC_SR)]
        if not merged and len(restored_mono) >= SVC_SR:
            merged = [[0, min(len(restored_mono), int(8.5 * SVC_SR))]]

        candidates: list[np.ndarray] = []
        embs: list[torch.Tensor] = []
        with torch.inference_mode():
            for a, b in merged:
                seg = restored_mono[a:b].copy()
                rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                peak = float(np.max(np.abs(seg)))
                if rms < 0.006:
                    continue
                seg = seg * min(0.14 / rms, 0.88 / (peak + 1e-8))
                fade = min(int(0.015 * SVC_SR), len(seg) // 8)
                seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                w16 = TAF.resample(torch.from_numpy(seg).unsqueeze(0).to(device), SVC_SR, 16000)
                fb = kaldi.fbank(w16, num_mel_bins=80, dither=0.0, sample_frequency=16000)
                fb = fb - fb.mean(dim=0, keepdim=True)
                embs.append(camp(fb.unsqueeze(0)).cpu()[0])
                candidates.append(seg)
        del camp
        if device.type == "cuda":
            torch.cuda.empty_cache()

        emb_mat = F.normalize(torch.stack(embs, dim=0), dim=-1)
        centroid = F.normalize(emb_mat.mean(dim=0, keepdim=True), dim=-1)
        sims = (emb_mat @ centroid.T).squeeze(-1).numpy()
        if sims.ndim == 0:
            sims = np.array([float(sims)], dtype=np.float32)
        sim_floor = max(0.75, float(np.percentile(sims, 15))) if len(sims) >= 12 else 0.65

        kept_segs: list[tuple[float, np.ndarray]] = []
        total_dur = 0.0
        for idx, (seg, sim) in enumerate(zip(candidates, sims)):
            if float(sim) < sim_floor and len(candidates) > 1:
                continue
            sf.write(str(ds_dir / f"seg_{idx:03d}.wav"), seg, SVC_SR, subtype="PCM_24")
            kept_segs.append((float(sim), seg))
            total_dur += len(seg) / SVC_SR

        kept_segs.sort(key=lambda x: x[0], reverse=True)
        prompt_pieces: list[np.ndarray] = []
        acc = 0
        gap = np.zeros(int(0.08 * SVC_SR), dtype=np.float32)
        for _, seg in kept_segs:
            prompt_pieces.extend([seg, gap])
            acc += len(seg) + len(gap)
            if acc >= int(22.0 * SVC_SR):
                break
        sf.write(str(prompt_path), np.concatenate(prompt_pieces)[: int(22.0 * SVC_SR)], SVC_SR, subtype="PCM_24")
        meta_json.write_text(
            json.dumps(
                {
                    "voice_name": v_prof.voice_name,
                    "sources": [str(x) for x in src_files],
                    "num_segments": len(kept_segs),
                    "clean_duration_sec": round(total_dur, 2),
                    "prompt_wav": str(prompt_path),
                    "dataset_dir": str(ds_dir),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    ds_meta = json.loads(meta_json.read_text(encoding="utf-8"))
    clean_dur = float(ds_meta.get("clean_duration_sec", 0.0))
    ft_ckpt = v_root / "yingmusic_ft.pt"

    if clean_dur >= 12.0 and ft_steps > 0 and (force_train or not ft_ckpt.is_file()):
        import data as _ying_data
        import hf_utils as _hfu
        import modules as _ying_modules

        _hfu.load_custom_model_from_hf = _resolve_hf
        if str(SEED_VC_DIR / "modules") not in _ying_modules.__path__:
            _ying_modules.__path__.append(str(SEED_VC_DIR / "modules"))
        if str(SEED_VC_DIR / "data") not in _ying_data.__path__:
            _ying_data.__path__.append(str(SEED_VC_DIR / "data"))

        from data.ft_dataset import build_ft_dataloader
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.openvoice.api import ToneColorConverter
        from modules.rmvpe import RMVPE
        from transformers import AutoFeatureExtractor, WhisperModel

        cfg = yaml.safe_load(YING_CFG_YAML.read_text(encoding="utf-8"))
        sr = int(cfg["preprocess_params"]["sr"])
        batch_size = min(4, max(1, len(list(ds_dir.glob("*.wav")))))
        loader = build_ft_dataloader(str(ds_dir), cfg["preprocess_params"]["spect_params"], sr, batch_size=batch_size, num_workers=2)

        model_params = recursive_munch(cfg["model_params"])
        model_params.dit_type = "DiT"
        model = build_model(model_params, stage="DiT")
        model, _, _, _ = load_checkpoint(model, None, str(YING_BASE_CKPT), load_only_params=True, ignore_modules=[], is_distributed=False)
        for k in model:
            model[k].to(device)
        model.cfm.estimator.setup_caches(max_batch_size=batch_size, max_seq_length=8192)

        for name, p in model.length_regulator.named_parameters():
            if any(tag in name for tag in ("f0_embedding", "f0_to_style_proj", "f02style_mlp")):
                p.requires_grad_(False)
        trainable_params = [p for k in model for p in model[k].parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=1.0e-5, betas=(0.9, 0.98), weight_decay=0.01)

        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(str(ckpts["campplus"]), map_location="cpu", weights_only=True))
        camp.eval().to(device)
        rmvpe = RMVPE(str(ckpts["rmvpe"]), is_half=False, device=device)
        tcc = ToneColorConverter(str(ckpts["openvoice_cfg"]), device=str(device))
        tcc.load_ckpt(str(ckpts["openvoice_ckpt"]))
        tcc.model.eval()
        se_db = torch.load(str(ckpts["se_db"]), map_location="cpu", weights_only=True)
        whisper = WhisperModel.from_pretrained(str(ckpts["whisper"]), torch_dtype=torch.float16, local_files_only=True).to(device)
        del whisper.decoder
        whisper.eval()
        w_fe = AutoFeatureExtractor.from_pretrained(str(ckpts["whisper"]), local_files_only=True)

        model.cfm.train()
        model.length_regulator.eval()
        step = 0
        while step < ft_steps:
            for batch in loader:
                if step >= ft_steps:
                    break
                waves, mels, wave_lengths, mel_lengths = [b.to(device) for b in batch]
                bsz = waves.size(0)
                target_size = mels.size(2)
                with torch.no_grad():
                    waves_22k = TAF.resample(waves, sr, 22050)
                    wlen_22k = (wave_lengths.float() * 22050 / sr).long().clamp_min(4096)
                    se_b = tcc.extract_se(waves_22k, wlen_22k)
                    ref_se = se_db[torch.randint(0, len(se_db), (bsz,))].to(device)
                    conv_22k = tcc.convert(waves_22k, wlen_22k, se_b, ref_se).squeeze(1)
                    waves_16k = TAF.resample(waves, sr, 16000)
                    wlen_16k = (wave_lengths.float() * 16000 / sr).long().clamp_min(3200)
                    conv_16k = TAF.resample(conv_22k, 22050, 16000)

                    def _sem(w16: torch.Tensor) -> torch.Tensor:
                        inp = w_fe([w.cpu().numpy() for w in w16], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
                        feats = whisper._mask_input_features(inp.input_features, attention_mask=inp.attention_mask).to(device)
                        return whisper.encoder(feats.to(whisper.encoder.dtype), return_dict=True).last_hidden_state.float()[:, : w16.size(-1) // 320 + 1]

                    s_ori = _sem(waves_16k)
                    s_alt = _sem(conv_16k)
                    f0_ori = rmvpe.infer_from_audio_batch(waves_16k)
                    y_list = []
                    for bi in range(bsz):
                        fb = kaldi.fbank(waves_16k[bi : bi + 1, : wlen_16k[bi]], num_mel_bins=80, dither=0.0, sample_frequency=16000)
                        fb = fb - fb.mean(dim=0, keepdim=True)
                        y_list.append(camp(fb.unsqueeze(0)))
                    style_y = torch.cat(y_list, dim=0)

                alt_cond, _, _, _, _, style_r_alt = model.length_regulator(s_alt, ylens=mel_lengths, f0=f0_ori, style=style_y, return_style_residual=True)
                ori_cond, _, _, _, _, style_r_ori = model.length_regulator(s_ori, ylens=mel_lengths, f0=f0_ori, style=style_y, return_style_residual=True)
                prompt_max = (mel_lengths - 1).clamp_min(1)
                prompt_len = (torch.rand([bsz], device=device) * prompt_max.float()).floor().long()
                prompt_len[torch.rand([bsz], device=device) < 0.15] = 0
                cond = alt_cond.clone()
                style_r = style_r_alt.clone() if style_r_alt is not None else None
                for bi in range(bsz):
                    pl = int(prompt_len[bi].item())
                    if pl > 0:
                        cond[bi, :pl] = ori_cond[bi, :pl]
                        if style_r is not None and style_r_ori is not None:
                            style_r[bi, :pl] = style_r_ori[bi, :pl]
                c_len = min(target_size, cond.size(1))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model.cfm(
                        mels[:, :, :c_len],
                        torch.clamp(mel_lengths, max=c_len),
                        prompt_len,
                        cond[:, :c_len],
                        style_y,
                        style_r=(style_r[:, :c_len] if style_r is not None else None),
                        balance_loss=True,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                opt.step()
                step += 1

        torch.save({"net": {k: model[k].state_dict() for k in model}}, ft_ckpt)
        del model, opt, camp, rmvpe, tcc, whisper
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "voice_root": str(v_root),
        "prompt_wav": str(prompt_path),
        "ft_ckpt": str(ft_ckpt) if ft_ckpt.is_file() else None,
        "clean_duration_sec": clean_dur,
    }


def _patch_ying_continuous_f0_regulator(reg_mod: torch.nn.Module) -> None:
    """Upgrade `InterpolateRegulator` in-memory to continuous log-F0 linear interpolation (kills 256-bin autotune stair-stepping)."""
    if getattr(reg_mod, "_continuous_f0_patched", False):
        return
    from modules.commons import sequence_mask as _seq_mask
    from .rvc_v2_48k import f0_to_continuous_pitch_emb

    orig_fwd = reg_mod.forward

    def _cont_forward(x, ylens=None, n_quantizers=None, f0=None, style=None, return_style_residual: bool = False):
        if reg_mod.training or reg_mod.is_discrete or hasattr(reg_mod, "vq") or not reg_mod.f0_condition or f0 is None:
            return orig_fwd(x, ylens=ylens, n_quantizers=n_quantizers, f0=f0, style=style, return_style_residual=return_style_residual)
        x = reg_mod.content_in_proj(x)
        mask = _seq_mask(ylens).unsqueeze(-1)
        t_out = int(ylens.max().item())
        x = F.interpolate(x.transpose(1, 2).contiguous(), size=t_out, mode="linear", align_corners=False)
        f0_emb_raw = f0_to_continuous_pitch_emb(f0, reg_mod.f0_embedding)
        f0_emb = F.interpolate(f0_emb_raw.transpose(1, 2).contiguous(), size=t_out, mode="linear", align_corners=False)
        x = x + f0_emb

        style_residual = None
        reg_mod.latest_style_residual = None
        if reg_mod.use_style_residual and style is not None and ylens is not None:
            b = style.size(0)
            mask_bt = _seq_mask(ylens).unsqueeze(-1).float()
            if mask_bt.size(1) != t_out:
                mask_bt = F.interpolate(mask_bt.transpose(1, 2), size=t_out, mode="nearest").transpose(1, 2)
            voiced = F.interpolate((f0 > 0).float().unsqueeze(1), size=t_out, mode="linear", align_corners=False).squeeze(1).unsqueeze(-1)
            f0s = reg_mod.f0_to_style_proj(f0_emb.transpose(1, 2).contiguous())
            style_seq = style[:, None, :].repeat(1, t_out, 1)
            res = torch.tanh(reg_mod.f02style_mlp(torch.cat([style_seq, f0s], dim=-1)))
            s_ref = reg_mod._rms(style, dim=-1, keepdim=True)
            if reg_mod.detach_style_scale:
                s_ref = s_ref.detach()
            res_rms_t = reg_mod._rms(res * mask_bt, dim=-1)
            res_rms = res_rms_t.sum(1, keepdim=True) / mask_bt.sum(1, keepdim=True).clamp_min(1e-6)
            scale = ((reg_mod.residual_alpha * s_ref[:, None, :]) / res_rms.clamp_min(1e-6)).clamp(max=1.0)
            style_residual = res * scale * voiced * mask_bt
            reg_mod.latest_style_residual = style_residual

        out = reg_mod.model(x).transpose(1, 2).contiguous()
        if return_style_residual:
            return out * mask, ylens, None, None, None, style_residual
        return out * mask, ylens, None, None, None

    reg_mod.forward = _cont_forward  # type: ignore[method-assign]
    reg_mod._continuous_f0_patched = True  # type: ignore[attr-defined]


def _convert_stems_with_ying(
    dry_lead_44k: torch.Tensor,
    dry_back_44k: torch.Tensor,
    prompt_wav: Path,
    ckpt_path: Path,
    semitone_shift: int,
    work_dir: Path,
    device: torch.device,
    tag_prefix: str = "svc",
    diffusion_steps: int = 80,
    ft_blend_alpha: float = 1.0,
    convert_backing: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    with _scoped_ying_env(YING_REPO):
        return _convert_stems_with_ying_impl(
            dry_lead_44k,
            dry_back_44k,
            prompt_wav=prompt_wav,
            ckpt_path=ckpt_path,
            semitone_shift=semitone_shift,
            work_dir=work_dir,
            device=device,
            tag_prefix=tag_prefix,
            diffusion_steps=diffusion_steps,
            ft_blend_alpha=ft_blend_alpha,
            convert_backing=convert_backing,
        )


def _convert_stems_with_ying_impl(
    dry_lead_44k: torch.Tensor,
    dry_back_44k: torch.Tensor,
    prompt_wav: Path,
    ckpt_path: Path,
    semitone_shift: int,
    work_dir: Path,
    device: torch.device,
    tag_prefix: str = "svc",
    diffusion_steps: int = 80,
    ft_blend_alpha: float = 1.0,
    convert_backing: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torchfcpe
    from .rvc_v2_48k import sanitize_singing_f0_hz

    ckpts = _resolve_ying_checkpoints()

    def _resolve_hf(repo_id: str, model_filename: str = "pytorch_model.bin", config_filename: str | None = None):
        if "rmvpe.pt" in model_filename:
            m = str(ckpts["rmvpe"])
        elif "campplus" in repo_id or "campplus" in model_filename:
            m = str(ckpts["campplus"])
        elif "OpenVoiceV2" in repo_id:
            return str(ckpts["openvoice_ckpt"]), str(ckpts["openvoice_cfg"])
        else:
            from huggingface_hub import hf_hub_download

            m = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir=str(HF_CACHE_DIR), local_files_only=True)
        if config_filename is None:
            return m
        from huggingface_hub import hf_hub_download

        c = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir=str(HF_CACHE_DIR), local_files_only=True)
        return m, c

    import hf_utils as _hfu
    from modules.bigvgan import bigvgan as _bvg

    _orig_fp = getattr(_bvg.BigVGAN._from_pretrained, "__func__", _bvg.BigVGAN._from_pretrained)
    _bvg.BigVGAN._from_pretrained = classmethod(
        lambda cls, **kw: _orig_fp(
            cls,
            model_id=str(ckpts["bigvgan"]) if "bigvgan_v2_44khz_128band_512x" in str(kw.get("model_id", "")) else kw.get("model_id"),
            proxies=kw.pop("proxies", None),
            resume_download=kw.pop("resume_download", False),
            **{k: v for k, v in kw.items() if k != "model_id"},
        )
    )
    try:
        _hfu.load_custom_model_from_hf = _resolve_hf
        import modules.commons as _mcomm
        import my_inference as _mi

        _mcomm.load_custom_model_from_hf = _resolve_hf
        _mi.load_custom_model_from_hf = _resolve_hf

        class _LoadArgs:
            checkpoint = str(YING_BASE_CKPT if ft_blend_alpha < 0.999 else ckpt_path)
            config = str(YING_CFG_YAML)

        bundle = list(_mi.load_models_api(_LoadArgs, device=device))
        if 0.01 < ft_blend_alpha < 0.999 and ckpt_path.resolve() != YING_BASE_CKPT.resolve():
            ft_net = torch.load(str(ckpt_path), map_location="cpu", weights_only=True).get("net", {})
            model_dict = bundle[0]
            for sub_k, sub_sd in ft_net.items():
                if sub_k in model_dict:
                    cur_sd = model_dict[sub_k].state_dict()
                    for pk, pv in sub_sd.items():
                        if pk in cur_sd and cur_sd[pk].shape == pv.shape and cur_sd[pk].is_floating_point():
                            cur_sd[pk].copy_((1.0 - ft_blend_alpha) * cur_sd[pk] + ft_blend_alpha * pv.to(cur_sd[pk].device, dtype=cur_sd[pk].dtype))

        _patch_ying_continuous_f0_regulator(bundle[0]["length_regulator"])
        orig_rmvpe_fn = bundle[2]
        fcpe_model = torchfcpe.spawn_bundled_infer_model(device=str(device))

        def _single_authority_rmvpe(wav_16k: torch.Tensor, thred: float = 0.03) -> np.ndarray:
            f0_r = np.asarray(orig_rmvpe_fn(wav_16k, thred=thred), dtype=np.float32)
            w_t = wav_16k.detach().float().to(device).view(1, -1, 1)
            with torch.inference_mode():
                f0_f = (
                    fcpe_model.infer(
                        w_t,
                        sr=16000,
                        decoder_mode="local_argmax",
                        threshold=0.006,
                        f0_min=50.0,
                        f0_max=1100.0,
                        interp_uv=False,
                        output_interp_target_length=len(f0_r),
                    )[0, :, 0]
                    .cpu()
                    .numpy()
                )
            return sanitize_singing_f0_hz(f0_r, f0_fcpe_fallback=f0_f, wav_16k=wav_16k.detach().cpu().numpy())

        bundle[2] = _single_authority_rmvpe
        bundle_t = tuple(bundle)

        def _run_one(stem_44k: torch.Tensor, tag: str, cfg_rate: float) -> torch.Tensor:
            work_dir.mkdir(parents=True, exist_ok=True)
            mono_in = (0.5 * (stem_44k[0] + stem_44k[1])).numpy()
            if float(np.sqrt(np.mean(mono_in * mono_in))) < 0.002:
                return torch.zeros_like(stem_44k)
            src_p = work_dir / f"{tag}_in.wav"
            sf.write(str(src_p), mono_in, SVC_SR, subtype="PCM_24")
            exp_dir = work_dir / f"out_{tag}"
            shutil.rmtree(exp_dir, ignore_errors=True)

            class _InfArgs:
                source = str(src_p)
                target = str(prompt_wav)
                diffusion_steps = 80
                checkpoint = ""
                config = str(YING_CFG_YAML)
                expname = f"out_{tag}"
                output = str(work_dir)
                fp16 = True
                length_adjust = 1.0
                inference_cfg_rate = 0.70
                f0_condition = True
                semi_tone_shift = 0

            _InfArgs.diffusion_steps = int(diffusion_steps)
            _InfArgs.inference_cfg_rate = float(cfg_rate)
            _InfArgs.semi_tone_shift = int(semitone_shift)

            out_wav = _mi.run_inference(_InfArgs, bundle_t, device=device)
            conv_np, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)
            conv_m = torch.from_numpy(conv_np.mean(axis=1).astype(np.float32))
            n = stem_44k.shape[-1]
            conv_m = F.pad(conv_m, (0, max(0, n - conv_m.shape[0])))[:n]

            orig_m = torch.from_numpy(mono_in)
            rms_in = float(torch.sqrt(orig_m.pow(2).mean() + 1e-12).item())
            active = orig_m.pow(2) > (1e-3 * rms_in * rms_in)
            if active.any():
                ro = torch.sqrt(orig_m[active].pow(2).mean() + 1e-12)
                rc = torch.sqrt(conv_m[active].pow(2).mean() + 1e-12)
                conv_m = conv_m * (0.98 * ro / rc)
            env = torch.sqrt(F.avg_pool1d(orig_m.pow(2)[None, None], kernel_size=2205, stride=441, padding=1102) + 1e-12)
            gate = F.interpolate(torch.clamp(env / max(rms_in * 0.05, 1e-5), 0.0, 1.0), size=n, mode="linear", align_corners=False)[0, 0]
            conv_m = conv_m * gate
            return torch.stack([conv_m, conv_m], dim=0)

        conv_lead = _run_one(dry_lead_44k, f"{tag_prefix}_lead", cfg_rate=0.68)
        conv_back = _run_one(dry_back_44k, f"{tag_prefix}_back", cfg_rate=0.62) if convert_backing else torch.zeros_like(dry_back_44k)
        del bundle_t, bundle, fcpe_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return conv_lead, conv_back
    finally:
        _bvg.BigVGAN._from_pretrained = classmethod(_orig_fp)


@torch.inference_mode()
def compute_campplus_speaker_similarity(vocal_44k_or_48k: np.ndarray | torch.Tensor, sr_in: int, prompt_wav_44k: Path, device: torch.device) -> float:
    """Measure objective `CAMPPlus` speaker cosine similarity between converted dry vocal and target reference."""
    import torchaudio.compliance.kaldi as kaldi
    import torchaudio.functional as TAF

    with _scoped_ying_env(YING_REPO) as ckpts:
        from modules.campplus.DTDNN import CAMPPlus

        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(str(ckpts["campplus"]), map_location="cpu", weights_only=True))
        camp.eval().to(device)

    def _emb(arr_1d: np.ndarray, sr_a: int) -> torch.Tensor:
        # Pool top active voiced 4-second windows so silence between verses never dilutes speaker embedding
        win = 4 * sr_a
        hop = 2 * sr_a
        segs = []
        for s in range(0, max(1, len(arr_1d) - win + 1), hop):
            ch = arr_1d[s : s + win]
            if len(ch) < sr_a:
                continue
            r = float(np.sqrt(np.mean(ch * ch) + 1e-12))
            if r > 0.012:
                segs.append((r, ch))
        if not segs:
            segs = [(1.0, arr_1d[: min(len(arr_1d), 10 * sr_a)])]
        segs.sort(key=lambda x: x[0], reverse=True)
        vecs = []
        for _, ch in segs[:12]:
            w16 = TAF.resample(torch.from_numpy(ch.astype(np.float32)).unsqueeze(0).to(device), sr_a, 16000)
            fb = kaldi.fbank(w16, num_mel_bins=80, dither=0.0, sample_frequency=16000)
            fb = fb - fb.mean(dim=0, keepdim=True)
            vecs.append(F.normalize(camp(fb.unsqueeze(0))[0], dim=-1))
        return F.normalize(torch.stack(vecs, dim=0).mean(dim=0), dim=-1)

    v_t = vocal_44k_or_48k.detach().cpu().numpy() if isinstance(vocal_44k_or_48k, torch.Tensor) else np.asarray(vocal_44k_or_48k)
    v_mono = 0.5 * (v_t[0] + v_t[1]) if v_t.ndim == 2 else v_t
    ref_np, ref_sr = sf.read(str(prompt_wav_44k), dtype="float32", always_2d=True)
    e_voc = _emb(v_mono, sr_in)
    e_ref = _emb(ref_np.mean(axis=1), ref_sr)
    sim = float(torch.sum(e_voc * e_ref).item())
    del camp
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round(sim, 4)


def transcribe_vocal_lyrics_sections(vocal_path: Path, device_str: str = "cuda") -> str:
    """Offline lyric transcription with `[Verse]` / `[Chorus]` section tags using local Whisper."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from .semantic_inverter_v2 import DEFAULT_WHISPER_REPO, resolve_hf_snapshot_offline

    wav, sr = sf.read(str(vocal_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if float(np.sqrt(np.mean(mono * mono) + 1e-12)) < 0.003:
        return "[Instrumental]"
    if sr != 16000:
        g = math.gcd(sr, 16000)
        mono = scipy.signal.resample_poly(mono, 16000 // g, sr // g).astype(np.float32)

    snap: Path | None = None
    small_snaps = HF_CACHE_DIR / "models--openai--whisper-small" / "snapshots"
    if small_snaps.is_dir():
        cands = sorted(d for d in small_snaps.iterdir() if d.is_dir())
        if cands:
            snap = cands[-1]
    if snap is None:
        snap = resolve_hf_snapshot_offline(DEFAULT_WHISPER_REPO)

    use_gpu = device_str == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    dt = torch.float16 if use_gpu else torch.float32

    proc = WhisperProcessor.from_pretrained(str(snap), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(str(snap), torch_dtype=dt, local_files_only=True).to(dev).eval()

    win = 26 * 16000
    sections: list[str] = []
    sec_idx = 1
    with torch.inference_mode():
        for s in range(0, len(mono), win):
            ch = mono[s : s + win]
            if len(ch) < 16000:
                continue
            rms = float(np.sqrt(np.mean(ch * ch) + 1e-12))
            if rms < 0.005:
                continue
            inp = proc(ch, sampling_rate=16000, return_tensors="pt").input_features.to(dev, dtype=dt)
            ids = model.generate(inp, language="en", task="transcribe", max_new_tokens=96)
            txt = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if txt and len(txt) >= 4:
                tag = "[Chorus]" if (sec_idx % 2 == 0) else f"[Verse {(sec_idx + 1) // 2}]"
                words = txt.split()
                chunk_lines = [" ".join(words[i : i + 8]) for i in range(0, len(words), 8)]
                sections.append(f"{tag}\n" + "\n".join(chunk_lines))
                sec_idx += 1

    del model, proc
    if use_gpu:
        torch.cuda.empty_cache()
    return "\n\n".join(sections).strip() if sections else "[Instrumental]"


def _assess_backing_stem_quality(dry_lead_44k: torch.Tensor, dry_back_44k: torch.Tensor) -> dict[str, Any]:
    """Classify `dry_back_44k` and detect duet/harmony overlap windows without ever mixing raw original singer by default!"""
    back_np = dry_back_44k.detach().cpu().numpy()
    lead_np = dry_lead_44k.detach().cpu().numpy()
    rms = float(np.sqrt(np.mean(back_np * back_np) + 1e-12))
    rms_db = 20.0 * math.log10(rms)

    # Detect 2s windows where dense duet/backing vocals overlap the lead singer
    win = 2 * SVC_SR
    overlap_spans: list[list[float]] = []
    for s in range(0, max(0, back_np.shape[-1] - win), win):
        rb = float(np.sqrt(np.mean(back_np[:, s : s + win] ** 2) + 1e-12))
        rl = float(np.sqrt(np.mean(lead_np[:, s : s + win] ** 2) + 1e-12))
        if rb > 0.008 and rb > 0.28 * rl:
            t0, t1 = round(s / SVC_SR, 1), round((s + win) / SVC_SR, 1)
            if overlap_spans and overlap_spans[-1][1] >= t0 - 0.1:
                overlap_spans[-1][1] = t1
            else:
                overlap_spans.append([t0, t1])

    if rms_db < -42.0:
        return {
            "rms_db": round(rms_db, 2),
            "hnr_db": 0.0,
            "voiced_ratio": 0.0,
            "overlap_windows_sec": overlap_spans[:8],
            "recommended_harmony_mode": "lead_only",
        }
    f0_b, hnr_b, vr_b = estimate_f0_and_hnr(back_np, sr=SVC_SR)
    # Default character covers to `lead_only` unless backing stem is super-clean monophonic unison (`HNR >= 13.8 dB`)!
    if hnr_b >= 13.8 and vr_b >= 0.14 and len(overlap_spans) <= 2:
        rec = "converted_doubles"
    else:
        rec = "lead_only"
    return {
        "rms_db": round(rms_db, 2),
        "hnr_db": round(float(hnr_b), 2),
        "voiced_ratio": round(float(vr_b), 3),
        "overlap_windows_sec": overlap_spans[:8],
        "recommended_harmony_mode": rec,
    }


def apply_studio_vocal_bus_48k(
    vocal_st_48k: torch.Tensor | np.ndarray,
    *,
    comp_amount: float = 0.65,
    presence_db: float = 1.8,
) -> torch.Tensor:
    """Deterministic studio lead-vocal chain: 85 Hz rumble cut, dynamic de-esser, +1.8 dB presence air, & 3.5:1 optical levelling."""
    x_np = vocal_st_48k.detach().cpu().float().numpy() if isinstance(vocal_st_48k, torch.Tensor) else np.asarray(vocal_st_48k, dtype=np.float32)
    mono = (0.5 * (x_np[0] + x_np[1])).astype(np.float64)
    peak_in = float(np.max(np.abs(mono)))
    if peak_in < 1e-5:
        return torch.zeros((2, x_np.shape[-1]), dtype=torch.float32)

    # 1. Clean sub-80Hz rumble without thinning male baritone chest (110-250 Hz)
    sos_hp = scipy.signal.butter(2, 75.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    y = scipy.signal.sosfiltfilt(sos_hp, mono)

    # 2. Gentle dynamic de-esser on 6.8-11.5 kHz sibilance spikes
    sos_sib = scipy.signal.butter(2, [6800.0, 11500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    sib = scipy.signal.sosfiltfilt(sos_sib, y)
    env_sib = np.sqrt(scipy.ndimage.uniform_filter1d(sib * sib, size=int(0.008 * SAMPLE_RATE)) + 1e-12)
    env_body = np.sqrt(scipy.ndimage.uniform_filter1d(y * y, size=int(0.025 * SAMPLE_RATE)) + 1e-12)
    sib_excess = np.maximum(1.0, env_sib / np.maximum(0.55 * env_body, 1e-4))
    deess_atten = 1.0 - np.clip(1.0 - (1.0 / np.power(sib_excess, 0.65)), 0.0, 0.55)
    y = (y - sib) + sib * deess_atten

    # 3. Smooth presence lift (2.5-6.0 kHz) so words cut cleanly through dense synths/guitars
    if abs(presence_db) > 0.05:
        sos_pres = scipy.signal.butter(2, [2500.0, 6000.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        pres_band = scipy.signal.sosfiltfilt(sos_pres, y)
        y = y + (10.0 ** (float(presence_db) / 20.0) - 1.0) * pres_band

    # 4. Fast vectorized LA-2A-style optical levelling compressor (evens quiet verses vs loud chorus belts!)
    amt = float(np.clip(comp_amount, 0.0, 1.0))
    if amt > 0.02:
        hop = 240  # 5ms blocks
        n_b = max(1, len(y) // hop)
        blk = y[: n_b * hop].reshape(n_b, hop)
        blk_rms = np.sqrt(np.mean(blk * blk, axis=1) + 1e-12)
        active = blk_rms[blk_rms > 0.08 * float(np.max(blk_rms))]
        thr = float(np.percentile(active, 35)) if len(active) >= 4 else float(np.max(blk_rms)) * 0.35
        thr = max(thr, 1e-4)
        ratio = 1.0 + 3.0 * amt  # 0.65 -> ~3.0:1 optical compression
        over_db = np.maximum(0.0, 20.0 * np.log10(blk_rms / thr))
        gr_db = -over_db * (1.0 - 1.0 / ratio)
        # Smooth attack (~15ms = 3 blocks) & musical release (~140ms = 28 blocks)
        gr_smooth = scipy.ndimage.gaussian_filter1d(gr_db, sigma=6.0, mode="nearest")
        gain_lin = 10.0 ** (gr_smooth / 20.0)
        gain_up = np.interp(np.arange(len(y)), np.arange(n_b) * hop + hop * 0.5, gain_lin)
        y = y * gain_up

    y32 = y.astype(np.float32)
    return torch.from_numpy(np.stack([y32, y32], axis=0))


def mix_stems_studio_bus_48k(
    inst_48k: torch.Tensor,
    conv_lead_48k: torch.Tensor,
    conv_back_48k: torch.Tensor,
    orig_back_48k: torch.Tensor,
    *,
    harmony_mode: str = "auto",
    recommended_harmony: str = "lead_only",
    lead_gain_db: float = 0.0,
    back_gain_db: float = -4.5,
    reverb_wet_db: float = -18.0,
    comp_amount: float = 0.65,
    duck_db: float = 1.8,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Mix `inst + lead + backing` with active-singing loudness lock & dynamic 1-4.2 kHz instrumental pocket ducking."""
    n = inst_48k.shape[-1]
    inst = inst_48k[:, :n].clone().float()
    lead_raw = F.pad(conv_lead_48k.float(), (0, max(0, n - conv_lead_48k.shape[-1])))[:, :n]
    c_back = F.pad(conv_back_48k.float(), (0, max(0, n - conv_back_48k.shape[-1])))[:, :n]
    o_back = F.pad(orig_back_48k.float(), (0, max(0, n - orig_back_48k.shape[-1])))[:, :n]

    lead_bus = apply_studio_vocal_bus_48k(lead_raw, comp_amount=comp_amount, presence_db=1.8)

    # Active-singing Vocal-to-Instrumental Loudness Lock (fixes 01A quiet vocals against -12 dBFS commercial masters!)
    hop = int(0.05 * SAMPLE_RATE)  # 50ms windows
    n_w = n // hop
    applied_auto_vocal_boost_db = 0.0
    singing_env_w = np.zeros(max(1, n_w), dtype=np.float32)
    if n_w >= 8:
        l_mono = 0.5 * (lead_bus[0] + lead_bus[1]).numpy()[: n_w * hop].reshape(n_w, hop)
        i_mono = 0.5 * (inst[0] + inst[1]).numpy()[: n_w * hop].reshape(n_w, hop)
        l_rms = np.sqrt(np.mean(l_mono * l_mono, axis=1) + 1e-12)
        i_rms = np.sqrt(np.mean(i_mono * i_mono, axis=1) + 1e-12)
        l_peak_rms = float(np.percentile(l_rms, 95)) if len(l_rms) else 0.0
        sing_mask = (l_rms > max(0.008, 0.18 * l_peak_rms)) & (i_rms > 0.005)
        if int(np.sum(sing_mask)) >= 6:
            voc_act_db = 20.0 * math.log10(float(np.median(l_rms[sing_mask])) + 1e-12)
            inst_act_db = 20.0 * math.log10(float(np.median(i_rms[sing_mask])) + 1e-12)
            # Target lead vocal ~0.8 dB below full-spectrum active instrumental (commercial pop/rock vocal pocket!)
            target_voc_db = inst_act_db - 0.8 + float(lead_gain_db)
            applied_auto_vocal_boost_db = float(np.clip(target_voc_db - voc_act_db, -6.0, 12.5))
            lead_bus = lead_bus * (10.0 ** (applied_auto_vocal_boost_db / 20.0))
            singing_env_w = np.clip(l_rms / max(float(np.percentile(l_rms[sing_mask], 75)), 1e-4), 0.0, 1.0).astype(np.float32)
        elif abs(lead_gain_db) > 0.01:
            lead_bus = lead_bus * (10.0 ** (float(lead_gain_db) / 20.0))

    # Dynamic 1.0-4.2 kHz midrange pocket ducking on instrumental strictly while singer is singing!
    if duck_db > 0.1 and n_w >= 8 and float(np.max(singing_env_w)) > 0.05:
        env_s = scipy.ndimage.gaussian_filter1d(singing_env_w, sigma=1.8, mode="nearest")
        env_full = np.interp(np.arange(n), np.arange(n_w) * hop + hop * 0.5, env_s).astype(np.float32)
        sos_mid = scipy.signal.butter(2, [1000.0, 4200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        inst_np = inst.numpy()
        mid_l = scipy.signal.sosfiltfilt(sos_mid, inst_np[0]).astype(np.float32)
        mid_r = scipy.signal.sosfiltfilt(sos_mid, inst_np[1]).astype(np.float32)
        atten = (1.0 - (10.0 ** (-float(duck_db) * env_full / 20.0))).astype(np.float32)
        inst[0] -= torch.from_numpy(mid_l * atten)
        inst[1] -= torch.from_numpy(mid_r * atten)

    lead_wet = apply_stereo_studio_reverb_48k(lead_bus, wet_db=float(reverb_wet_db), haas_ms=0.0)

    hm = harmony_mode.strip().lower()
    eff_hm = recommended_harmony if hm == "auto" else hm
    back_scale = 10.0 ** (float(back_gain_db) / 20.0)
    if eff_hm == "converted_doubles" and float(c_back.abs().max().item()) > 1e-4:
        back_bus = apply_studio_vocal_bus_48k(c_back, comp_amount=0.5, presence_db=0.8) * back_scale
        # Match backing relative to lead_bus so harmonies sit naturally behind the lead
        l_r = float(torch.sqrt(lead_bus.pow(2).mean() + 1e-12).item())
        b_r = float(torch.sqrt(back_bus.pow(2).mean() + 1e-12).item())
        if b_r > 0.48 * l_r:
            back_bus = back_bus * (0.48 * l_r / b_r)
        back_wet = apply_stereo_studio_reverb_48k(back_bus, wet_db=float(reverb_wet_db) + 3.5, haas_ms=7.5)
    elif eff_hm == "original_harmonies" and float(o_back.abs().max().item()) > 1e-4:
        back_wet = apply_stereo_studio_reverb_48k(o_back * back_scale, wet_db=float(reverb_wet_db) + 4.0, haas_ms=6.0)
    else:
        eff_hm = "lead_only"
        back_wet = torch.zeros_like(inst)

    mix = inst + lead_wet + back_wet
    return mix, {
        "effective_harmony_mode": eff_hm,
        "applied_auto_vocal_boost_db": round(applied_auto_vocal_boost_db, 2),
        "lead_gain_db": round(float(lead_gain_db), 2),
        "reverb_wet_db": round(float(reverb_wet_db), 2),
        "comp_amount": round(float(comp_amount), 2),
        "duck_db": round(float(duck_db), 2),
    }


def mix_project_stems_fast(
    project_dir: str | Path,
    *,
    harmony_mode: str = "auto",
    lead_gain_db: float = 0.0,
    back_gain_db: float = -4.5,
    reverb_wet_db: float = -18.0,
    comp_amount: float = 0.65,
    duck_db: float = 1.8,
) -> dict[str, Any]:
    """Re-mix cached `_mix_cache` stems in `<0.25s` on CPU with ZERO GPU re-rendering!"""
    from .cli import export_lufs14_24bit_flac

    t0 = time.monotonic()
    pdir = Path(project_dir).expanduser().resolve()
    mc = pdir / "_mix_cache"
    if not (mc / "inst_48k.flac").is_file() or not (mc / "conv_lead_48k.flac").is_file():
        raise FileNotFoundError(f"No cached stems found in {mc}; render a cover/song first.")
    state = json.loads((mc / "mix_state.json").read_text(encoding="utf-8")) if (mc / "mix_state.json").is_file() else {}

    inst = torch.from_numpy(sf.read(str(mc / "inst_48k.flac"), dtype="float32", always_2d=True)[0].T.copy())
    c_lead = torch.from_numpy(sf.read(str(mc / "conv_lead_48k.flac"), dtype="float32", always_2d=True)[0].T.copy())
    c_back = (
        torch.from_numpy(sf.read(str(mc / "conv_back_48k.flac"), dtype="float32", always_2d=True)[0].T.copy())
        if (mc / "conv_back_48k.flac").is_file()
        else torch.zeros_like(inst)
    )
    o_back = (
        torch.from_numpy(sf.read(str(mc / "orig_back_48k.flac"), dtype="float32", always_2d=True)[0].T.copy())
        if (mc / "orig_back_48k.flac").is_file()
        else torch.zeros_like(inst)
    )

    mix_48k, mix_tel = mix_stems_studio_bus_48k(
        inst,
        c_lead,
        c_back,
        o_back,
        harmony_mode=harmony_mode,
        recommended_harmony=state.get("recommended_harmony_mode", "lead_only"),
        lead_gain_db=lead_gain_db,
        back_gain_db=back_gain_db,
        reverb_wet_db=reverb_wet_db,
        comp_amount=comp_amount,
        duck_db=duck_db,
    )
    out_flac = pdir / "cover_master_24bit_48k.flac"
    out_mp3 = pdir / "cover_master_320k.mp3"
    lufs_info = export_lufs14_24bit_flac(mix_48k.numpy(), out_flac, out_mp3)
    return {
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "mix_bus": mix_tel,
        "mastering": lufs_info,
        "outputs": {"flac": str(out_flac), "mp3": str(out_mp3)},
    }


def find_peak_chorus_window(dry_lead_44k: torch.Tensor | np.ndarray, window_sec: float = 18.0) -> tuple[float, float]:
    """Locate the highest-energy voiced chorus window (`window_sec`) for fast 15-20s auditioning."""
    arr = dry_lead_44k.detach().cpu().numpy() if isinstance(dry_lead_44k, torch.Tensor) else np.asarray(dry_lead_44k)
    mono = 0.5 * (arr[0] + arr[1]) if arr.ndim == 2 else arr
    total_sec = len(mono) / float(SVC_SR)
    if total_sec <= window_sec + 2.0:
        return 0.0, round(total_sec, 2)
    hop = SVC_SR  # 1s steps
    win = int(round(window_sec * SVC_SR))
    best_s = int(0.15 * len(mono))
    best_score = -1.0
    # Prefer chorus sections after the first 12% and before the final 10% outro
    s_min = int(0.10 * len(mono))
    s_max = max(s_min + hop, int(0.90 * len(mono)) - win)
    for s in range(s_min, s_max, hop):
        seg = mono[s : s + win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        # Favor sustained loud singing (high median 0.5s block energy, not a single transient scream)
        b_len = SVC_SR // 2
        nb = len(seg) // b_len
        med_e = float(np.median(np.sqrt(np.mean(seg[: nb * b_len].reshape(nb, b_len) ** 2, axis=1)))) if nb >= 4 else rms
        sc = 0.65 * med_e + 0.35 * rms
        if sc > best_score:
            best_score = sc
            best_s = s
    t0 = round(best_s / float(SVC_SR), 2)
    return t0, round(min(total_sec, t0 + window_sec), 2)


def analyze_cover_and_recommend(
    source: str | Path,
    voice: str,
    *,
    voicebank_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Step 1 of Staged Studio Loop: Analyze song vs target singer & output plain-English recommended presets."""
    src_path, ingest_meta = ingest_cover_source(source)
    vb = VoiceBankV2(root_dir=voicebank_dir)
    v_prof = vb.resolve_or_enroll(voice, device="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, dry_lead_44k, dry_back_44k, stem_cache_dir = separate_or_load_stems_48k(src_path, device=dev)

    f0_src, src_hnr, src_vr = estimate_f0_and_hnr(dry_lead_44k.numpy(), sr=SVC_SR)
    back_info = _assess_backing_stem_quality(dry_lead_44k, dry_back_44k)
    chorus_t0, chorus_t1 = find_peak_chorus_window(dry_lead_44k, window_sec=18.0)

    plan_orig = compute_cover_pitch_plan(f0_src, v_prof, pitch_mode="auto_octave")
    plan_deadzone = compute_cover_pitch_plan(f0_src, v_prof, pitch_mode="smart_deadzone")
    plan_sweet = compute_cover_pitch_plan(f0_src, v_prof, pitch_mode="sweetspot_key")

    rvc_ckpt = studio_models_dir() / "rvc_voices" / v_prof.voice_name / "rvc_v2_48k.pt"
    pref_engine = "rvc_v2"

    presets: list[dict[str, Any]] = []
    presets.append(
        {
            "id": "preset_smart_recommended",
            "label": (
                f"(Recommended) Original Key ({plan_deadzone['vocal_semitone_shift']:+d}st vocal) • 48 kHz RVC v2"
                if plan_deadzone["inst_semitone_shift"] == 0
                else f"(Recommended) Comfort Key ({plan_deadzone['inst_semitone_shift']:+d}st key / {plan_deadzone['vocal_semitone_shift']:+d}st vocal) • 48 kHz RVC v2"
            ),
            "pitch_mode": "smart_deadzone",
            "svc_variant": "rvc_v2",
            "harmony_mode": back_info["recommended_harmony_mode"],
            "expected_median_f0_hz": plan_deadzone["expected_median_f0_hz"],
            "expected_p90_f0_hz": plan_deadzone["expected_p90_f0_hz"],
        }
    )
    presets.append(
        {
            "id": "preset_strict_orig_key",
            "label": f"Strict Original Key (0st inst / {plan_orig['vocal_semitone_shift']:+d}st vocal) • 48 kHz RVC v2",
            "pitch_mode": "auto_octave",
            "svc_variant": "rvc_v2",
            "harmony_mode": back_info["recommended_harmony_mode"],
            "expected_median_f0_hz": plan_orig["expected_median_f0_hz"],
            "expected_p90_f0_hz": plan_orig["expected_p90_f0_hz"],
        }
    )
    if plan_sweet["inst_semitone_shift"] != plan_deadzone["inst_semitone_shift"]:
        presets.append(
            {
                "id": "preset_sweetspot_key",
                "label": f"Sweet-Spot Key ({plan_sweet['inst_semitone_shift']:+d}st key / {plan_sweet['vocal_semitone_shift']:+d}st vocal) • 48 kHz RVC v2",
                "pitch_mode": "sweetspot_key",
                "svc_variant": "rvc_v2",
                "harmony_mode": back_info["recommended_harmony_mode"],
                "expected_median_f0_hz": plan_sweet["expected_median_f0_hz"],
                "expected_p90_f0_hz": plan_sweet["expected_p90_f0_hz"],
            }
        )

    ov_note = ""
    if back_info.get("overlap_windows_sec"):
        sp0 = back_info["overlap_windows_sec"][0]
        ov_note = f" Overlap Guard active ({sp0[0]:.0f}s-{sp0[1]:.0f}s duet/backing vocals isolated via Karaoke MelBandRoFormer)."

    advice = (
        f"Source song lead sits at {plan_orig['src_median_f0_hz']:.0f} Hz (chorus peaks {plan_orig['src_p90_f0_hz']:.0f} Hz). "
        f"{v_prof.voice_name} ({v_prof.voice_gender} {v_prof.vocal_register}, natural target {v_prof.target_singing_f0_hz:.0f} Hz) "
        + (
            f"fits the original key cleanly at {plan_deadzone['vocal_semitone_shift']:+d} semitones."
            if plan_deadzone["inst_semitone_shift"] == 0
            else f"will strain at 0st ({plan_orig['expected_p90_f0_hz']:.0f} Hz chorus peak), so shifting the song {plan_deadzone['inst_semitone_shift']:+d} semitones lands effortlessly at {plan_deadzone['expected_p90_f0_hz']:.0f} Hz."
        )
        + ov_note
    )
    return {
        "source_path": str(src_path),
        "ingest": ingest_meta,
        "stem_cache_dir": str(stem_cache_dir),
        "chorus_window_sec": [chorus_t0, chorus_t1],
        "source_vocal": {
            "median_f0_hz": plan_orig["src_median_f0_hz"],
            "p90_f0_hz": plan_orig["src_p90_f0_hz"],
            "hnr_db": round(float(src_hnr), 2),
            "voiced_ratio": round(float(src_vr), 3),
        },
        "backing_stem": back_info,
        "voice_profile": v_prof.to_dict(),
        "rvc_v2_trained": rvc_ckpt.is_file(),
        "summary_advice": advice,
        "recommended_presets": presets,
    }


def audition_chorus_takes(
    source: str | Path,
    voice: str,
    out_dir: str | Path,
    *,
    start_sec: float | None = None,
    duration_sec: float = 18.0,
    presets: list[dict[str, Any]] | None = None,
    voicebank_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Step 2 of Staged Studio Loop: Render 2-3 fast 18-second Chorus Audition takes in seconds!"""
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    analysis = analyze_cover_and_recommend(source, voice, voicebank_dir=voicebank_dir)
    src_path = Path(analysis["source_path"])
    vb = VoiceBankV2(root_dir=voicebank_dir)
    v_prof = vb.resolve_or_enroll(voice, device="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inst_48k, dry_lead_44k, dry_back_44k, _ = separate_or_load_stems_48k(src_path, device=dev)

    t0 = float(analysis["chorus_window_sec"][0]) if start_sec is None else max(0.0, float(start_sec))
    t1 = min(inst_48k.shape[-1] / float(SAMPLE_RATE), t0 + float(duration_sec))

    slice_key = hashlib.sha1(f"{src_path.resolve()}:{t0:.3f}:{t1:.3f}".encode("utf-8")).hexdigest()[:10]
    slice_dir = out_root / f"_chorus_slice_{slice_key}"
    sc_dir = slice_dir / "stems_cache"
    sc_dir.mkdir(parents=True, exist_ok=True)
    s48_0, s48_1 = int(round(t0 * SAMPLE_RATE)), int(round(t1 * SAMPLE_RATE))
    s44_0, s44_1 = int(round(t0 * SVC_SR)), int(round(t1 * SVC_SR))
    slice_mix = slice_dir / "chorus_slice_48k.wav"
    sf.write(str(slice_mix), (inst_48k[:, s48_0:s48_1]).T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    sf.write(str(sc_dir / "inst_exact_48k.wav"), inst_48k[:, s48_0:s48_1].T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    sf.write(str(sc_dir / "dry_lead_44k.wav"), dry_lead_44k[:, s44_0:s44_1].T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")
    sf.write(str(sc_dir / "dry_back_44k.wav"), dry_back_44k[:, s44_0:s44_1].T.numpy(), SVC_SR, format="WAV", subtype="FLOAT")

    use_presets = presets or analysis["recommended_presets"][:3]
    takes: list[dict[str, Any]] = []
    for idx, pr in enumerate(use_presets):
        take_dir = out_root / f"take_{idx+1}_{pr['id']}"
        res = run_stem_svc_engine(
            source_mix_path=slice_mix,
            v_prof=v_prof,
            out_dir=take_dir,
            pitch_mode=pr.get("pitch_mode", "smart_deadzone"),
            svc_variant=pr.get("svc_variant", "auto"),
            harmony_mode=pr.get("harmony_mode", "auto"),
            full_song_f0_plan_override=compute_cover_pitch_plan(
                estimate_f0_and_hnr(dry_lead_44k.numpy(), sr=SVC_SR)[0],
                v_prof,
                pitch_mode=pr.get("pitch_mode", "smart_deadzone"),
            ),
        )
        takes.append(
            {
                "take_index": idx + 1,
                "preset": pr,
                "chosen_svc_variant": res["chosen_svc_variant"],
                "pitch_plan": res["pitch_plan"],
                "flac": res["outputs"]["flac"],
                "mp3": res["outputs"]["mp3"],
            }
        )
    shutil.rmtree(slice_dir, ignore_errors=True)
    rep = {"window_sec": [t0, round(t1, 2)], "analysis": analysis, "takes": takes}
    (out_root / "audition_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def reroll_vocal_region_fast(
    project_dir: str | Path,
    *,
    start_sec: float,
    end_sec: float,
    svc_variant: str = "rvc_v2",
    extra_semitone_shift: int = 0,
    voicebank_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Step 3 Region Fix: Re-convert ONLY `[start_sec..end_sec]` of the vocal stem in ~3s & crossfade seamlessly!"""
    import torchaudio.functional as TAF
    from .rvc_v2_48k import convert_vocal_stem_rvc_v2_48k

    pdir = Path(project_dir).expanduser().resolve()
    mc = pdir / "_mix_cache"
    state = json.loads((mc / "mix_state.json").read_text(encoding="utf-8"))
    vb = VoiceBankV2(root_dir=voicebank_dir)
    v_prof = vb.resolve_or_enroll(state["voice_name"], device="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stem_c = Path(state["stem_cache_dir"])
    lead_stem_p = stem_c / "dry_lead_44k.wav"
    if not lead_stem_p.is_file():
        lead_stem_p = stem_c / "dry_lead_44k.flac"
    dry_lead_44k = torch.from_numpy(sf.read(str(lead_stem_p), dtype="float32", always_2d=True)[0].T.copy())
    conv_lead_48k = torch.from_numpy(sf.read(str(mc / "conv_lead_48k.flac"), dtype="float32", always_2d=True)[0].T.copy())
    tot_s = conv_lead_48k.shape[-1] / float(SAMPLE_RATE)

    t_a = max(0.0, float(start_sec))
    t_b = min(tot_s, float(end_sec))
    pad_s = 0.8
    w_t0 = max(0.0, t_a - pad_s)
    w_t1 = min(tot_s, t_b + pad_s)
    i44_0, i44_1 = int(round(w_t0 * SVC_SR)), int(round(w_t1 * SVC_SR))
    sub_in_44k = dry_lead_44k[:, i44_0:i44_1]
    v_shift = int(state["vocal_semitone_shift"]) + int(extra_semitone_shift)

    if svc_variant == "rvc_v2":
        sub_conv_48k = convert_vocal_stem_rvc_v2_48k(sub_in_44k, SVC_SR, v_prof, v_shift, dev)
    else:
        v_ready = ensure_svc_voice_ready(v_prof, device=dev, ft_steps=0)
        ck = Path(v_ready["ft_ckpt"]) if (svc_variant != "ying_zeroshot" and v_ready["ft_ckpt"]) else YING_BASE_CKPT
        alpha = 0.35 if svc_variant == "ying_blend" else (0.0 if svc_variant == "ying_zeroshot" else 1.0)
        c44, _ = _convert_stems_with_ying(
            sub_in_44k,
            torch.zeros_like(sub_in_44k),
            prompt_wav=Path(v_ready["prompt_wav"]),
            ckpt_path=ck,
            semitone_shift=v_shift,
            work_dir=pdir / "_reroll_tmp",
            device=dev,
            ft_blend_alpha=alpha,
            convert_backing=False,
        )
        shutil.rmtree(pdir / "_reroll_tmp", ignore_errors=True)
        sub_conv_48k = TAF.resample(c44, SVC_SR, SAMPLE_RATE)

    # Splice [t_a..t_b] into conv_lead_48k with an 80 ms raised-cosine vocal crossfade while instrumental stays untouched!
    s48_w0 = int(round(w_t0 * SAMPLE_RATE))
    s48_a = int(round(t_a * SAMPLE_RATE))
    s48_b = int(round(t_b * SAMPLE_RATE))
    fade = min(int(0.08 * SAMPLE_RATE), max(1, (s48_b - s48_a) // 4))
    rel_a = max(0, s48_a - s48_w0)
    rel_b = min(sub_conv_48k.shape[-1], rel_a + (s48_b - s48_a))
    seg_new = sub_conv_48k[:, rel_a:rel_b]
    if seg_new.shape[-1] < (s48_b - s48_a):
        seg_new = F.pad(seg_new, (0, (s48_b - s48_a) - seg_new.shape[-1]))

    # Level-match new vocal take to surrounding converted lead stem
    old_seg = conv_lead_48k[:, s48_a:s48_b]
    r_old = float(torch.sqrt(old_seg.pow(2).mean() + 1e-12).item())
    r_new = float(torch.sqrt(seg_new.pow(2).mean() + 1e-12).item())
    if r_old > 0.003 and r_new > 0.003:
        seg_new = seg_new * float(np.clip(r_old / r_new, 0.5, 1.8))

    updated = conv_lead_48k.clone()
    w = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, fade)))
    updated[:, s48_a : s48_a + fade] = (1.0 - w) * conv_lead_48k[:, s48_a : s48_a + fade] + w * seg_new[:, :fade]
    updated[:, s48_a + fade : s48_b - fade] = seg_new[:, fade : seg_new.shape[-1] - fade]
    updated[:, s48_b - fade : s48_b] = w * conv_lead_48k[:, s48_b - fade : s48_b] + (1.0 - w) * seg_new[:, -fade:]
    sf.write(str(mc / "conv_lead_48k.flac"), updated.T.numpy(), SAMPLE_RATE, subtype="PCM_24")

    mix_cfg = state.get("last_mix_params", {})
    return mix_project_stems_fast(
        pdir,
        harmony_mode=mix_cfg.get("harmony_mode", "auto"),
        lead_gain_db=float(mix_cfg.get("lead_gain_db", 0.0)),
        reverb_wet_db=float(mix_cfg.get("reverb_wet_db", -18.0)),
        comp_amount=float(mix_cfg.get("comp_amount", 0.65)),
        duck_db=float(mix_cfg.get("duck_db", 1.8)),
    )


def run_stem_svc_engine(
    *,
    source_mix_path: Path,
    v_prof: VoiceProfileV2,
    out_dir: Path,
    pitch_mode: str = "smart_deadzone",
    manual_semitone_shift: int = 0,
    manual_inst_shift: int = 0,
    svc_variant: str = "auto",  # "auto" | "rvc_v2" | "ying_blend" | "ying_zeroshot" | "finetuned" | "zeroshot" | "best_of_both"
    harmony_mode: str = "auto",  # "auto" | "converted_doubles" | "original_harmonies" | "lead_only"
    lead_gain_db: float = 0.0,
    reverb_wet_db: float = -18.0,
    comp_amount: float = 0.65,
    duck_db: float = 1.8,
    ft_steps: int = 400,
    diffusion_steps: int = 80,
    override_instrumental_48k_path: Path | None = None,
    full_song_f0_plan_override: dict[str, Any] | None = None,
    delivery_style: str = "sung",
    skip_mastering: bool = False,
) -> dict[str, Any]:
    """Execute 3-Stage MVSEP + Karaoke De-Harmony + 48 kHz RVC v2 + Studio Vocal Mix Bus."""
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not _has_inproc_svc_deps() and COMFY_PY.is_file() and Path(sys.executable).resolve() != COMFY_PY.resolve():
        req_json = out_dir / "_svc_worker_req.json"
        res_json = out_dir / "_svc_worker_res.json"
        req_json.write_text(
            json.dumps(
                {
                    "source_mix_path": str(source_mix_path),
                    "voice_name": v_prof.voice_name,
                    "voicebank_dir": str(Path(v_prof.profile_dir).parent),
                    "out_dir": str(out_dir),
                    "pitch_mode": pitch_mode,
                    "manual_semitone_shift": int(manual_semitone_shift),
                    "manual_inst_shift": int(manual_inst_shift),
                    "svc_variant": svc_variant,
                    "harmony_mode": harmony_mode,
                    "lead_gain_db": float(lead_gain_db),
                    "reverb_wet_db": float(reverb_wet_db),
                    "comp_amount": float(comp_amount),
                    "duck_db": float(duck_db),
                    "ft_steps": int(ft_steps),
                    "diffusion_steps": int(diffusion_steps),
                    "override_instrumental_48k_path": str(override_instrumental_48k_path) if override_instrumental_48k_path else None,
                    "delivery_style": delivery_style,
                    "skip_mastering": bool(skip_mastering),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        fork_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = f"{fork_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["ACEMUSIC_SKIP_GPU_LOCK"] = "1"
        subprocess.run(
            [str(COMFY_PY), "-m", "acemusic.studio.cover_pipeline", "--worker-json", str(req_json), "--worker-out", str(res_json)],
            env=env,
            check=True,
        )
        return json.loads(res_json.read_text(encoding="utf-8"))

    import torchaudio.functional as TAF
    from .cli import export_lufs14_24bit_flac
    from .rvc_v2_48k import convert_vocal_stem_rvc_v2_48k

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = out_dir / "_svc_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Separate (or hit stem cache!)
    inst_48k, dry_lead_44k, dry_back_44k, stem_cache_dir = separate_or_load_stems_48k(source_mix_path, device=device)
    if override_instrumental_48k_path is not None and Path(override_instrumental_48k_path).is_file():
        inst_48k = torch.from_numpy(decode_audio_48k_stereo(override_instrumental_48k_path))
    n_48 = inst_48k.shape[-1]

    # Auto-detect rap delivery from source vocal stem if caller passed "auto" or "sung"
    eff_delivery = delivery_style
    f0_src, src_hnr_db, src_vr = estimate_f0_and_hnr(dry_lead_44k.numpy(), sr=SVC_SR)
    if eff_delivery == "auto" and len(f0_src) >= 16:
        st_s = 12.0 * np.log2(np.maximum(f0_src, 40.0) / max(float(np.median(f0_src)), 40.0))
        sust_s = float(np.mean(scipy.ndimage.binary_opening(np.abs(np.diff(st_s)) <= 0.32, structure=np.ones(7, dtype=bool))))
        span_s = float(np.percentile(st_s, 90) - np.percentile(st_s, 10))
        if sust_s < 0.14 and span_s < 7.2:
            eff_delivery = "rap"
    if eff_delivery == "auto":
        eff_delivery = "sung"

    # 2. Assess backing vocal stem & compute pitch plan
    back_info = _assess_backing_stem_quality(dry_lead_44k, dry_back_44k)
    pitch_plan = full_song_f0_plan_override or compute_cover_pitch_plan(
        f0_src,
        v_prof,
        pitch_mode=pitch_mode,
        manual_semitone_shift=manual_semitone_shift,
        manual_inst_shift=manual_inst_shift,
        delivery_style=eff_delivery,
    )
    v_shift = int(pitch_plan["vocal_semitone_shift"])
    i_shift = int(pitch_plan["inst_semitone_shift"])

    # 3. Transpose stereo instrumental cleanly via ffmpeg rubberband when i_shift != 0
    orig_back_48k = TAF.resample(dry_back_44k, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)
    orig_back_48k = F.pad(orig_back_48k, (0, max(0, n_48 - orig_back_48k.shape[-1])))[:, :n_48]
    if i_shift != 0:
        inst_48k = pitch_shift_instrumental_rubberband_48k(inst_48k, semitones=i_shift, work_dir=work_dir)
        if float(orig_back_48k.abs().max().item()) > 1e-4:
            orig_back_48k = pitch_shift_instrumental_rubberband_48k(orig_back_48k, semitones=i_shift, work_dir=work_dir)

    hm_req = harmony_mode.strip().lower()
    need_conv_back = (hm_req == "converted_doubles") or (hm_req == "auto" and back_info["recommended_harmony_mode"] == "converted_doubles")

    # 4. 48 kHz RVC v2 vocal stem engine
    variant = svc_variant.strip().lower()
    ft_ckpt_cand = studio_models_dir() / "custom_voices" / v_prof.voice_name / "yingmusic_ft.pt"
    ft_ckpt = ft_ckpt_cand if ft_ckpt_cand.is_file() else None
    if variant in ("zeroshot", "ying_zeroshot"):
        engines_to_run = ["ying_zeroshot"]
    elif variant == "ying_blend":
        engines_to_run = ["ying_blend" if ft_ckpt is not None else "ying_zeroshot"]
    elif variant == "finetuned":
        engines_to_run = ["ying_blend" if (ft_ckpt is not None and v_prof.delivery_mode == "spoken") else ("finetuned" if ft_ckpt else "ying_zeroshot")]
    else:
        # Both `"auto"`, `"rvc_v2"`, and `"best_of_both"` lock to native 48 kHz RVC v2 (auto-trained on first use!)
        engines_to_run = ["rvc_v2"]

    v_ready: dict[str, Any] = {"engine": "rvc_v2_48k", "clean_ref_48k_wav": v_prof.clean_ref_48k_wav}
    ref_for_sim = Path(v_prof.source_paths[0]) if (v_prof.source_paths and Path(v_prof.source_paths[0]).is_file()) else Path(v_prof.clean_ref_48k_wav)
    prompt_wav = ref_for_sim
    if any(e != "rvc_v2" for e in engines_to_run):
        v_ready = ensure_svc_voice_ready(v_prof, device=device, ft_steps=0)
        prompt_wav = Path(v_ready["prompt_wav"])

    scored_variants: list[dict[str, Any]] = []
    best_lead_48k: torch.Tensor | None = None
    best_back_48k: torch.Tensor | None = None
    best_score = -1e9
    chosen_variant = "none"

    for eng_name in engines_to_run:
        if eng_name == "rvc_v2":
            c_lead_48k = convert_vocal_stem_rvc_v2_48k(
                dry_lead_44k, SVC_SR, v_prof, v_shift, device, delivery_style=eff_delivery
            )
            c_back_48k = (
                convert_vocal_stem_rvc_v2_48k(
                    dry_back_44k, SVC_SR, v_prof, v_shift, device, index_rate=0.35, delivery_style=eff_delivery
                )
                if need_conv_back
                else torch.zeros((2, n_48), dtype=torch.float32)
            )
        else:
            if eng_name == "ying_zeroshot":
                ck_p, alpha = YING_BASE_CKPT, 0.0
            elif eng_name == "ying_blend" and ft_ckpt is not None:
                ck_p, alpha = ft_ckpt, 0.35
            else:
                v_ft = ensure_svc_voice_ready(v_prof, device=device, ft_steps=ft_steps)
                ck_p = Path(v_ft["ft_ckpt"]) if v_ft["ft_ckpt"] else YING_BASE_CKPT
                alpha = 0.35 if v_prof.delivery_mode == "spoken" else 0.85
            c_l44, c_b44 = _convert_stems_with_ying(
                dry_lead_44k,
                dry_back_44k,
                prompt_wav=prompt_wav,
                ckpt_path=ck_p,
                semitone_shift=v_shift,
                work_dir=work_dir,
                device=device,
                tag_prefix=eng_name,
                diffusion_steps=diffusion_steps,
                ft_blend_alpha=alpha,
                convert_backing=need_conv_back,
            )
            c_lead_48k = TAF.resample(c_l44, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)
            c_back_48k = TAF.resample(c_b44, SVC_SR, SAMPLE_RATE, lowpass_filter_width=64, rolloff=0.99)

        c_lead_48k = F.pad(c_lead_48k, (0, max(0, n_48 - c_lead_48k.shape[-1])))[:, :n_48]
        c_back_48k = F.pad(c_back_48k, (0, max(0, n_48 - c_back_48k.shape[-1])))[:, :n_48]

        spk_sim = compute_campplus_speaker_similarity(c_lead_48k, SAMPLE_RATE, ref_for_sim, device=device)
        c_f0, c_hnr, c_vr = estimate_f0_and_hnr(c_lead_48k.numpy(), sr=SAMPLE_RATE)
        c_med_f0 = float(np.median(c_f0)) if len(c_f0) else 0.0
        c_p90_f0 = float(np.percentile(c_f0, 90)) if len(c_f0) else 0.0
        comp = 0.65 * spk_sim + 0.018 * min(c_hnr, 24.0) + (0.04 if eng_name == "rvc_v2" else 0.0)
        v_entry = {
            "variant": eng_name,
            "campplus_speaker_cos": spk_sim,
            "converted_median_f0_hz": round(c_med_f0, 2),
            "converted_p90_f0_hz": round(c_p90_f0, 2),
            "converted_hnr_db": round(c_hnr, 2),
            "voiced_ratio": round(c_vr, 3),
            "composite_score": round(comp, 4),
        }
        scored_variants.append(v_entry)
        if comp > best_score:
            best_score = comp
            best_lead_48k = c_lead_48k
            best_back_48k = c_back_48k
            chosen_variant = eng_name

    assert best_lead_48k is not None and best_back_48k is not None
    dry_conv_lead_path = out_dir / "converted_lead_dry_48k.flac"
    sf.write(str(dry_conv_lead_path), best_lead_48k.T.numpy(), SAMPLE_RATE, subtype="PCM_24")

    eff_reverb_db = -25.0 if (eff_delivery == "rap" and abs(reverb_wet_db - (-18.0)) < 0.5) else reverb_wet_db

    # Save `_mix_cache` stems so live vocal volume/compression/reverb/harmony edits run in <0.25s without GPU!
    mc_dir = out_dir / "_mix_cache"
    mc_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(mc_dir / "inst_48k.flac"), inst_48k[:, :n_48].T.numpy(), SAMPLE_RATE, subtype="PCM_24")
    sf.write(str(mc_dir / "conv_lead_48k.flac"), best_lead_48k.T.numpy(), SAMPLE_RATE, subtype="PCM_24")
    sf.write(str(mc_dir / "conv_back_48k.flac"), best_back_48k.T.numpy(), SAMPLE_RATE, subtype="PCM_24")
    sf.write(str(mc_dir / "orig_back_48k.flac"), orig_back_48k.T.numpy(), SAMPLE_RATE, subtype="PCM_24")
    (mc_dir / "mix_state.json").write_text(
        json.dumps(
            {
                "voice_name": v_prof.voice_name,
                "stem_cache_dir": str(stem_cache_dir),
                "vocal_semitone_shift": v_shift,
                "inst_semitone_shift": i_shift,
                "delivery_style": eff_delivery,
                "recommended_harmony_mode": back_info["recommended_harmony_mode"],
                "last_mix_params": {
                    "harmony_mode": harmony_mode,
                    "lead_gain_db": lead_gain_db,
                    "reverb_wet_db": eff_reverb_db,
                    "comp_amount": comp_amount,
                    "duck_db": duck_db,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    raw_mix_48k, mix_bus_tel = mix_stems_studio_bus_48k(
        inst_48k[:, :n_48],
        best_lead_48k,
        best_back_48k,
        orig_back_48k,
        harmony_mode=harmony_mode,
        recommended_harmony=back_info["recommended_harmony_mode"],
        lead_gain_db=lead_gain_db,
        reverb_wet_db=eff_reverb_db,
        comp_amount=comp_amount,
        duck_db=duck_db,
    )

    unmastered_flac = out_dir / "cover_unmastered_float_48k.wav"
    sf.write(str(unmastered_flac), raw_mix_48k.T.numpy(), SAMPLE_RATE, subtype="FLOAT")

    out_flac = out_dir / "cover_master_24bit_48k.flac"
    out_mp3 = out_dir / "cover_master_320k.mp3"
    if skip_mastering:
        sf.write(str(out_flac), np.clip(raw_mix_48k.T.numpy(), -0.999, 0.999), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
        lufs_info = {"skipped_for_downstream_single_master": True}
    else:
        lufs_info = export_lufs14_24bit_flac(raw_mix_48k.numpy(), out_flac, out_mp3)
    shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "chosen_svc_variant": chosen_variant,
        "delivery_style": eff_delivery,
        "variants_scored": scored_variants,
        "pitch_plan": pitch_plan,
        "backing_stem": back_info,
        "mix_bus": mix_bus_tel,
        "stem_cache_dir": str(stem_cache_dir),
        "mix_cache_dir": str(mc_dir),
        "voice_ready": v_ready,
        "source_vocal_hnr_db": round(src_hnr_db, 2),
        "source_vocal_voiced_ratio": round(src_vr, 3),
        "mastering": lufs_info,
        "outputs": {
            "flac": str(out_flac),
            "mp3": str(out_mp3),
            "unmastered_wav": str(unmastered_flac),
            "converted_lead_dry_48k_flac": str(dry_conv_lead_path),
        },
    }


def _worker_cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", required=True)
    ap.add_argument("--worker-out", required=True)
    ns = ap.parse_args()
    req = json.loads(Path(ns.worker_json).read_text(encoding="utf-8"))
    vb = VoiceBankV2(root_dir=req.get("voicebank_dir"))
    v_prof = vb.resolve_or_enroll(req["voice_name"], device="cpu")
    ov_inst = Path(req["override_instrumental_48k_path"]) if req.get("override_instrumental_48k_path") else None
    res = run_stem_svc_engine(
        source_mix_path=Path(req["source_mix_path"]),
        v_prof=v_prof,
        out_dir=Path(req["out_dir"]),
        pitch_mode=req["pitch_mode"],
        manual_semitone_shift=int(req["manual_semitone_shift"]),
        manual_inst_shift=int(req["manual_inst_shift"]),
        svc_variant=req["svc_variant"],
        harmony_mode=req.get("harmony_mode", "auto"),
        lead_gain_db=float(req.get("lead_gain_db", 0.0)),
        reverb_wet_db=float(req.get("reverb_wet_db", -18.0)),
        comp_amount=float(req.get("comp_amount", 0.65)),
        duck_db=float(req.get("duck_db", 1.8)),
        ft_steps=int(req["ft_steps"]),
        diffusion_steps=int(req["diffusion_steps"]),
        override_instrumental_48k_path=ov_inst,
        delivery_style=req.get("delivery_style", "sung"),
        skip_mastering=bool(req.get("skip_mastering", False)),
    )
    Path(ns.worker_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _worker_cli()
