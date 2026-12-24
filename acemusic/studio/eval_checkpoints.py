"""Reproducible held-out evaluation script for SpecEncoder-4096 and SpecRefiner-4096.

Usage:
  python -m acemusic.studio.eval_checkpoints --audio-dir ./eval_flacs --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from .ace_spec_encoder_v2 import AceSpecEncoderV2
from .paths import models_root, studio_models_dir
from .refiner.stft import HOP_LENGTH, N_FFT, SAMPLE_RATE, stft_exact_4096
from .spec_refiner_universal import SpecRefinerUniversal4096


def _load_stereo_48k(path: Path, max_sec: float = 30.0) -> torch.Tensor:
    wav_np, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav_np.T)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    max_len = int(max_sec * SAMPLE_RATE)
    if wav.shape[-1] > max_len:
        wav = wav[:, :max_len]
    rem = wav.shape[-1] % 1920
    if rem:
        wav = wav[:, :-rem]
    return wav.contiguous()


def multi_res_stft_l1(x: torch.Tensor, y: torch.Tensor) -> float:
    """Multi-resolution log-magnitude STFT L1 distance across (512, 1024, 2048, 4096) windows."""
    n = min(x.shape[-1], y.shape[-1])
    xf = x[..., :n].reshape(-1, n).float()
    yf = y[..., :n].reshape(-1, n).float()
    errs: list[float] = []
    for n_fft in (512, 1024, 2048, 4096):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=xf.device)
        sx = torch.stft(xf, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs().clamp_min(1e-5).log()
        sy = torch.stft(yf, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs().clamp_min(1e-5).log()
        errs.append(float(F.l1_loss(sx, sy).item()))
    return float(np.mean(errs))


def si_sdr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    n = min(ref.shape[-1], est.shape[-1])
    r = ref[..., :n].reshape(-1).float()
    e = est[..., :n].reshape(-1).float()
    r = r - r.mean()
    e = e - e.mean()
    alpha = torch.dot(e, r) / (torch.dot(r, r) + 1e-12)
    proj = alpha * r
    noise = e - proj
    return float(10.0 * torch.log10((torch.dot(proj, proj) + 1e-12) / (torch.dot(noise, noise) + 1e-12)).item())


@torch.inference_mode()
def evaluate_directory(audio_dir: Path, device: str = "cpu", max_sec: float = 30.0) -> dict[str, Any]:
    dev = torch.device(device)
    s_dir = studio_models_dir()
    enc_ckpt = next(
        (p for p in (s_dir / "spec_encoder_4096.safetensors", s_dir / "ace_spec_encoder_v2.safetensors") if p.is_file()),
        None,
    )
    if enc_ckpt is None:
        raise FileNotFoundError(
            f"SpecEncoder-4096 weights not found in {s_dir}; run `python -m acemusic.studio.cli download`."
        )
    ref_ckpt = next(
        (p for p in (s_dir / "spec_refiner_4096.safetensors", s_dir / "refiner.safetensors") if p.is_file()),
        None,
    )
    if ref_ckpt is None:
        raise FileNotFoundError(
            f"SpecRefiner-4096 weights not found in {s_dir}; run `python -m acemusic.studio.cli download`."
        )

    enc = AceSpecEncoderV2.from_pretrained(enc_ckpt, device=dev)
    ref = SpecRefinerUniversal4096.from_export(ref_ckpt, device=dev)

    dec = None
    dec_dir = models_root() / "decoder"
    if (dec_dir / "config.json").is_file():
        from ..backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

        dec = AceMusicFlashAudioDecoder(dec_dir, dev)

    files = sorted([p for p in audio_dir.iterdir() if p.suffix.lower() in (".flac", ".wav", ".mp3")])
    rows: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    for f in files:
        try:
            wav = _load_stereo_48k(f, max_sec=max_sec).to(dev)
        except Exception as exc:
            skipped_errors.append({"file": f.name, "error": str(exc)})
            continue
        if wav.shape[-1] < 1920:
            skipped_errors.append({"file": f.name, "error": "audio shorter than one 25 Hz frame"})
            continue
        z0 = enc.encode(wav.unsqueeze(0))
        wav_ref = ref.refine_waveform(wav)

        # Verify <4.5 kHz STFT bin invariance of SpecRefiner-4096
        sp_in = stft_exact_4096(wav.unsqueeze(0))[:, :, :385, :]
        sp_out = stft_exact_4096(wav_ref.unsqueeze(0))[:, :, :385, :]
        lowband_max_db = float(
            20.0 * torch.log10((sp_out.abs() + 1e-9) / (sp_in.abs() + 1e-9)).abs().max().item()
        )
        hi_in = stft_exact_4096(wav.unsqueeze(0))[:, :, 385:2048, :].abs().pow(2).mean()
        hi_out = stft_exact_4096(wav_ref.unsqueeze(0))[:, :, 385:2048, :].abs().pow(2).mean()
        hi_delta_db = float(10.0 * torch.log10((hi_out + 1e-12) / (hi_in + 1e-12)).item())

        item: dict[str, Any] = {
            "file": f.name,
            "duration_sec": round(wav.shape[-1] / SAMPLE_RATE, 2),
            "latent_shape": list(z0.shape),
            "refiner_lowband_below_4500hz_max_diff_db": round(lowband_max_db, 5),
            "refiner_highband_above_4500hz_power_delta_db": round(hi_delta_db, 3),
        }
        if dec is not None:
            dec_z0 = dec.decode(z0[0].T).T[..., : wav.shape[-1]].float()
            item["roundtrip_z0_mr_stft_l1"] = round(multi_res_stft_l1(wav, dec_z0), 4)
            item["roundtrip_z0_si_sdr_db"] = round(si_sdr_db(wav, dec_z0), 3)
            if enc.residual_corrector is not None:
                z1 = enc.encode(wav.unsqueeze(0), spec_decoder=dec.model)
                dec_z1 = dec.decode(z1[0].T).T[..., : wav.shape[-1]].float()
                item["roundtrip_z1_closed_loop_mr_stft_l1"] = round(multi_res_stft_l1(wav, dec_z1), 4)
                item["roundtrip_z1_closed_loop_si_sdr_db"] = round(si_sdr_db(wav, dec_z1), 3)
        rows.append(item)

    summary: dict[str, Any] = {
        "num_files": len(rows),
        "skipped_files": skipped_errors,
        "device": str(dev),
        "tracks": rows,
    }
    if rows:
        summary["mean_refiner_lowband_max_diff_db"] = round(
            float(np.mean([r["refiner_lowband_below_4500hz_max_diff_db"] for r in rows])), 5
        )
        if "roundtrip_z0_mr_stft_l1" in rows[0]:
            summary["mean_roundtrip_z0_mr_stft_l1"] = round(
                float(np.mean([r["roundtrip_z0_mr_stft_l1"] for r in rows])), 4
            )
            summary["mean_roundtrip_z0_si_sdr_db"] = round(
                float(np.mean([r["roundtrip_z0_si_sdr_db"] for r in rows])), 3
            )
        if "roundtrip_z1_closed_loop_mr_stft_l1" in rows[0]:
            summary["mean_roundtrip_z1_closed_loop_mr_stft_l1"] = round(
                float(np.mean([r["roundtrip_z1_closed_loop_mr_stft_l1"] for r in rows])), 4
            )
            summary["mean_roundtrip_z1_closed_loop_si_sdr_db"] = round(
                float(np.mean([r["roundtrip_z1_closed_loop_si_sdr_db"] for r in rows])), 3
            )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SpecEncoder-4096 and SpecRefiner-4096 on held-out audio.")
    ap.add_argument("--audio-dir", required=True, type=Path, help="Folder of WAV/FLAC/MP3 files to evaluate")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-sec", type=float, default=30.0)
    args = ap.parse_args()
    print(json.dumps(evaluate_directory(args.audio_dir, device=args.device, max_sec=args.max_sec), indent=2))


if __name__ == "__main__":
    main()
