"""Post-render CUDA high-band restoration: >4.5 kHz STFT Stereo-Side coherence & HPSS shaper + optional Apollo air.

Leaves <4.5 kHz 48 kHz sub/kick/vocal body untouched, strips 6-15 kHz anti-phase Side fizz,
suppresses isotropic HPSS speckle and deconvolution comb spikes, and restores crisp 5 ms drum/cymbal attacks.
Zero hardcoded paths; runs standalone or via `acemusic.studio.restore.restore_file`.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


def _decode_audio(path: Path, sr: int) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def _resample_44_to_48(pcm44: np.ndarray) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "2", "-i", "-",
            "-ar", "48000", "-ac", "2", "-f", "f32le", "-",
        ],
        input=pcm44.astype(np.float32, copy=False).tobytes(),
    )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def _write_flac_24bit(pcm48: np.ndarray, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp.flac")
    sf.write(str(tmp), np.clip(pcm48, -1.0, 1.0), 48000, format="FLAC", subtype="PCM_24")
    os.replace(tmp, dst)


def _load_apollo(apollo_dir: Path, apollo_ckpt: Path, device: torch.device):
    class _Dummy:
        def __init__(self, *_a, **_k):
            pass

        def __setstate__(self, _s):
            pass

    if str(apollo_dir) not in sys.path:
        sys.path.insert(0, str(apollo_dir))
    import inference as ap
    import look2hear.models

    conf = torch.load(str(apollo_ckpt), map_location="cpu", weights_only=True)
    model = look2hear.models.get(conf["model_name"])(sr=44100, win=20, feature_dim=256, layer=6)
    model.load_state_dict(conf["state_dict"])
    model.to(device).eval()
    return model, ap


def _median_1d(x: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    pad = k // 2
    if dim == 0:
        p = F.pad(x.unsqueeze(0).unsqueeze(0), (0, 0, pad, pad), mode="reflect").squeeze(0).squeeze(0)
        return p.unfold(0, k, 1).median(dim=-1).values
    p = F.pad(x.unsqueeze(0).unsqueeze(0), (pad, pad, 0, 0), mode="reflect").squeeze(0).squeeze(0)
    return p.unfold(1, k, 1).median(dim=-1).values


def coherence_hpss_shaper(
    x48: np.ndarray,
    ap48: np.ndarray | None = None,
    device: torch.device | str = "cuda",
) -> np.ndarray:
    """Vectorized >4.5 kHz Coherence Gate + 3-Way HPSS De-Fizzer + optional Apollo >8.5 kHz Air Blend."""
    dev = torch.device(device)
    n_fft, hop, sr = 2048, 256, 48000
    win = torch.hann_window(n_fft, device=dev)
    sig_t = torch.from_numpy(x48.T).to(device=dev, dtype=torch.float32)  # [2, N]
    n_samples = sig_t.shape[1]

    z = torch.stft(sig_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    zl, zr = z[0], z[1]
    zm = 0.5 * (zl + zr)
    zs = 0.5 * (zl - zr)

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=dev)
    b0 = int(torch.searchsorted(freqs, torch.tensor(4200.0, device=dev)).item())

    wh_lin = torch.clamp((freqs[b0:] - 4500.0) / 2000.0, 0.0, 1.0)
    wh = (0.5 - 0.5 * torch.cos(torch.pi * wh_lin))[:, None]
    wu = torch.clamp((freqs[b0:] - 8000.0) / 4000.0, 0.0, 1.0)[:, None]

    mag_m_raw = zm[b0:].abs() + 1e-12
    h2_raw = _median_1d(mag_m_raw, 15, dim=1).square()
    p2_raw = _median_1d(mag_m_raw, 15, dim=0).square()
    spray_2d = _median_1d(_median_1d(mag_m_raw, 13, dim=0), 25, dim=1).square() + 1e-24
    struct_gate = torch.clamp((h2_raw + p2_raw) / (2.5 * spray_2d) - 0.65, 0.0, 1.0)

    if ap48 is not None:
        l_ap = min(len(ap48), n_samples)
        ap_t = torch.zeros_like(sig_t)
        ap_t[:, :l_ap] = torch.from_numpy(ap48[:l_ap].T).to(device=dev, dtype=torch.float32)
        z_ap = torch.stft(ap_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
        zm_ap = 0.5 * (z_ap[0, b0:] + z_ap[1, b0:])
        zs_ap = 0.5 * (z_ap[0, b0:] - z_ap[1, b0:]) * 0.55
        w_ap = (0.42 * torch.clamp((freqs[b0:] - 8500.0) / 3500.0, 0.0, 1.0))[:, None] * struct_gate
        zm_h = (1.0 - w_ap) * zm[b0:] + w_ap * zm_ap
        zs_h = (1.0 - w_ap) * zs[b0:] + w_ap * zs_ap
    else:
        zm_h = zm[b0:].clone()
        zs_h = zs[b0:].clone()

    zl_h = zm_h + zs_h
    zr_h = zm_h - zs_h

    ltas_log = 10.0 * torch.log10(torch.mean(zm_h.abs().square(), dim=1) + 1e-24)
    smooth_log = _median_1d(ltas_log[:, None], 15, dim=0).squeeze(1)
    spike_db = torch.clamp(ltas_log - smooth_log - 1.5, 0.0, 8.0)
    decomb = torch.pow(10.0, -0.65 * spike_db / 20.0)[:, None]
    zm_h = zm_h * ((1.0 - wh) + wh * decomb)
    zs_h = zs_h * ((1.0 - wh) + wh * decomb)

    def _box5(m: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(m[None, None], (2, 2, 2, 2), mode="reflect"), 5, stride=1)[0, 0]

    p_ll = _box5(zl_h.abs().square()) + 1e-24
    p_rr = _box5(zr_h.abs().square()) + 1e-24
    p_lr = _box5((zl_h * torch.conj(zr_h)).real)
    ic_norm = p_lr / torch.sqrt(p_ll * p_rr)

    mag_m = zm_h.abs() + 1e-12
    mag_s = zs_h.abs() + 1e-12
    frame_em = torch.mean(mag_m.square(), dim=0, keepdim=True)
    p80 = torch.quantile(frame_em.flatten(), 0.80) + 1e-24
    onset_protect = torch.clamp(frame_em / p80, 0.0, 1.0)

    coh_mask = torch.clamp((ic_norm + 0.1) / 0.55, 0.0, 1.0)
    floor_s = 0.35 - 0.17 * wu + 0.25 * onset_protect
    gain_s_coh = floor_s + (1.0 - floor_s) * coh_mask

    h2 = _median_1d(mag_m, 15, dim=1).square()
    p2 = _median_1d(mag_m, 15, dim=0).square()
    perc_prom = p2 / (h2 + p2 + 1e-24)

    # Chunked sliding 18th-percentile valley noise floor (<200 MiB VRAM even on 10-minute songs)
    pad_t = 60
    mm_pad = F.pad(mag_m[None, None], (pad_t, pad_t, 0, 0), mode="reflect")[0, 0]
    ms_pad = F.pad(mag_s[None, None], (pad_t, pad_t, 0, 0), mode="reflect")[0, 0]
    nf_m_chunks, nf_s_chunks = [], []
    for f0 in range(0, mm_pad.shape[0], 128):
        f1 = min(f0 + 128, mm_pad.shape[0])
        nf_m_chunks.append(torch.quantile(mm_pad[f0:f1].unfold(1, 121, 1)[..., ::3], 0.18, dim=-1))
        nf_s_chunks.append(torch.quantile(ms_pad[f0:f1].unfold(1, 121, 1)[..., ::3], 0.18, dim=-1))
    nf_m = torch.cat(nf_m_chunks, dim=0) + 1e-12
    nf_s = torch.cat(nf_s_chunks, dim=0) + 1e-12

    snr_m = torch.clamp((mag_m / nf_m - 1.15) / 1.5, 0.0, 1.0)
    snr_s = torch.clamp((mag_s / nf_s - 1.25) / 1.8, 0.0, 1.0)
    harm_prom = h2 / (h2 + spray_2d)
    active_struct = torch.maximum(snr_m, torch.maximum(perc_prom * 0.85, harm_prom * 0.75))
    gain_m_denoise = 0.24 + 0.76 * active_struct
    gain_s_denoise = 0.22 + 0.78 * snr_s

    hi_env = torch.sqrt(torch.mean(mag_m.square(), dim=0))[None, None]
    fast_env = F.avg_pool1d(F.pad(hi_env, (1, 0), mode="replicate"), 2, stride=1)[0, 0]
    slow_env = F.avg_pool1d(F.pad(hi_env, (5, 4), mode="replicate"), 10, stride=1)[0, 0]
    tr = torch.clamp(fast_env / (slow_env + 1e-12) - 1.0, -0.35, 0.65)
    trans_db = torch.where(tr > 0, tr * 3.5, tr * 2.5)
    trans_gain = 1.0 + perc_prom * (torch.pow(10.0, trans_db / 20.0)[None, :] - 1.0)

    zm_out = zm.clone()
    zs_out = zs.clone()
    zm_out[b0:] = zm_h * ((1.0 - wh) + wh * (gain_m_denoise * trans_gain))
    zs_out[b0:] = zs_h * ((1.0 - wh) + wh * torch.minimum(gain_s_coh, gain_s_denoise))

    u_taper = 1.0 - torch.clamp((freqs - 20500.0) / 2000.0, 0.0, 1.0)[:, None]
    u_taper = 0.5 - 0.5 * torch.cos(torch.pi * u_taper)
    zm_out *= u_taper
    zs_out *= u_taper

    z_out = torch.stack([zm_out + zs_out, zm_out - zs_out], dim=0).cpu()
    y = torch.istft(z_out, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win.cpu(), center=True, length=n_samples)
    return y.T.numpy().astype(np.float32)


@torch.inference_mode()
def restore_file(
    src: Path | str,
    dst: Path | str | None = None,
    apollo_dir: Path | str | None = None,
    apollo_ckpt: Path | str | None = None,
    device: torch.device | str | None = None,
) -> Path:
    src_p = Path(src)
    dst_p = (
        Path(dst)
        if dst is not None
        else src_p.with_name(f"{src_p.stem}_restored{src_p.suffix or '.flac'}")
    )
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ap_dir = Path(apollo_dir) if apollo_dir else (Path(e) if (e := os.environ.get("ACEMUSIC_APOLLO_DIR")) else None)
    ap_ckpt = Path(apollo_ckpt) if apollo_ckpt else (Path(e) if (e := os.environ.get("ACEMUSIC_APOLLO_CKPT")) else None)

    x48 = _decode_audio(src_p, 48000)
    ap48 = None
    if ap_dir and ap_ckpt and ap_dir.is_dir() and ap_ckpt.is_file():
        model, ap = _load_apollo(ap_dir, ap_ckpt, dev)
        x44 = _decode_audio(src_p, 44100)
        t44 = torch.from_numpy(x44.T).unsqueeze(0)
        chunk_s, over_s, pad_s = ap.resolve_chunking(10.0, 2.0, 1.0)
        out44 = ap.run_model(model, t44, dev, chunk_s, over_s, 4, pad_s)
        ap48 = _resample_44_to_48(out44.squeeze(0).numpy().T)

    cleaned = coherence_hpss_shaper(x48, ap48, dev)
    ext = dst_p.suffix.lower()
    if ext == ".wav":
        sf.write(str(dst_p), cleaned, 48000, format="WAV", subtype="FLOAT")
    elif ext == ".mp3":
        tmp_wav = dst_p.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), cleaned, 48000, format="WAV", subtype="FLOAT")
        try:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-b:a", "320k", str(dst_p)], check=True)
        finally:
            tmp_wav.unlink(missing_ok=True)
    else:
        _write_flac_24bit(cleaned, dst_p)
    return dst_p
