"""Native Pure-PyTorch 48 kHz RVC v2 (`SynthesizerTrnMs768NSFsid`) Trainer & Inference Engine.

- Zero `fairseq` dependency (uses native `transformers` `HubertModel` on `lengyue233/content-vec-best` layer-12 `768-dim`).
- Portable path resolution via `studio_models_dir() / "rvc_v2_48k"` with automatic Hugging Face download on first use.
- Continuous Neural Source-Filter (`SineGen` driven by float32 Hz `f0` at 48,000 Hz) + continuous linear log-F0 pitch
  embedding interpolation (avoids 256-bin nearest-neighbor autotune stair-stepping and quantization artifacts).
- Per-speaker `FAISS` feature retrieval (`index_rate=0.55`) + consonant protection (`protect=0.33`) + held-vowel F0
  glitch-spike suppressor.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore[assignment]
try:
    import librosa
except ImportError:
    librosa = None  # type: ignore[assignment]
import numpy as np
import scipy.ndimage
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, spectral_norm, weight_norm
from transformers import HubertConfig, HubertModel

from .paths import studio_models_dir
from .voicebank_v2 import VoiceProfileV2, decode_audio_48k_stereo

SAMPLE_RATE = 48_000
HOP_LENGTH = 480  # 100 fps at 48,000 Hz
N_FFT = 2048
WIN_LENGTH = 2048
N_MELS = 128

LRELU_SLOPE = 0.1


def rvc_base_dir() -> Path:
    return studio_models_dir() / "rvc_v2_48k"


def ensure_rvc_base_models() -> dict[str, Path]:
    """Locate or lazily download portable RVC v2 48k base weights (`f0G48k`, `f0D48k`, `contentvec_768`, `rmvpe`)."""
    base = rvc_base_dir()
    base.mkdir(parents=True, exist_ok=True)
    g_path = base / "pretrained_v2" / "f0G48k.pth"
    d_path = base / "pretrained_v2" / "f0D48k.pth"
    cv_dir = base / "contentvec_768"

    # Check RMVPE in portable studio dir first, then existing local caches before downloading
    rmvpe_candidates = [
        base / "rmvpe.pt",
        studio_models_dir() / "yingmusic_svc" / "weights" / "rmvpe.pt",
    ]
    rmvpe_path = next((p for p in rmvpe_candidates if p.is_file()), base / "rmvpe.pt")

    if not g_path.is_file() or not d_path.is_file() or not rmvpe_path.is_file():
        from huggingface_hub import hf_hub_download

        if not g_path.is_file():
            hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="pretrained_v2/f0G48k.pth", local_dir=str(base))
        if not d_path.is_file():
            hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="pretrained_v2/f0D48k.pth", local_dir=str(base))
        if not rmvpe_path.is_file():
            rmvpe_path = Path(hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="rmvpe.pt", local_dir=str(base)))

    if not (cv_dir / "config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="lengyue233/content-vec-best",
            local_dir=str(cv_dir),
            allow_patterns=["*.json", "*.bin", "*.safetensors"],
        )

    return {"f0G48k": g_path, "f0D48k": d_path, "contentvec_dir": cv_dir, "rmvpe": rmvpe_path}


# ---------------------------------------------------------------------------
# ContentVec-768 Feature Extractor (Native Transformers, Zero Fairseq)
# ---------------------------------------------------------------------------


def _hp48_16k(wav_16k_np: np.ndarray) -> np.ndarray:
    """Canonical RVC/Applio 5th-order 48 Hz Butterworth high-pass filter before HuBERT/ContentVec & RMVPE."""
    if len(wav_16k_np) < 64:
        return wav_16k_np.astype(np.float32)
    sos = scipy.signal.butter(5, 48.0, btype="highpass", fs=16000.0, output="sos")
    return scipy.signal.sosfiltfilt(sos, wav_16k_np.astype(np.float64)).astype(np.float32)


class _HubertModelWithFinalProj(HubertModel):
    def __init__(self, config: HubertConfig):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


class ContentVec768Extractor:
    def __init__(self, model_dir: Path, device: torch.device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = _HubertModelWithFinalProj.from_pretrained(str(model_dir), local_files_only=True).to(device, dtype=self.dtype).eval()

    @torch.inference_mode()
    def extract(self, wav_16k_1d: torch.Tensor) -> torch.Tensor:
        """Return `(T_50fps, 768)` float32 ContentVec layer-12 features on raw `[-1, 1]` 16 kHz audio (no F.layer_norm!)."""
        x = wav_16k_1d.detach().float().view(1, -1)
        # Single unsplit pass up to 36s (576k samples = 1,799 tokens < 45 MB VRAM -> zero internal CNN seam!)
        win = 36 * 16000
        ov = 320 * 10  # exact multiple of 320 samples (10 frames = 0.20s)
        if x.shape[-1] <= win:
            if x.shape[-1] < 800:
                x = F.pad(x, (0, 800 - x.shape[-1]))
            inp = x.to(self.device, dtype=self.dtype)
            out = self.model(inp, output_hidden_states=False).last_hidden_state
            return out[0].float()

        chunks: list[torch.Tensor] = []
        pos = 0
        total = x.shape[-1]
        step = win - ov
        half_ov_frames = (ov // 2) // 320
        while pos < total:
            end = min(total, pos + win)
            # Pad +80 samples for HuBERT's 400-sample CNN receptive field on non-final windows so frame count is exact
            sub_end = min(total, end + (80 if end < total else 0))
            sub = x[:, pos:sub_end].to(self.device, dtype=self.dtype)
            if sub.shape[-1] < 800:
                sub = F.pad(sub, (0, 800 - sub.shape[-1]))
            h = self.model(sub, output_hidden_states=False).last_hidden_state[0].float()
            expected_f = (end - pos) // 320
            if pos == 0:
                keep_end = h.shape[0] if end == total else min(h.shape[0], expected_f - half_ov_frames)
                chunks.append(h[:keep_end])
            elif end == total:
                chunks.append(h[half_ov_frames:])
                break
            else:
                chunks.append(h[half_ov_frames : min(h.shape[0], expected_f - half_ov_frames)])
            pos += step
        return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Glitch-Free Pitch Tracking, Viterbi Duet Guard & Spike Sanitizer
# ---------------------------------------------------------------------------


def extract_rmvpe_with_duet_guard(
    rmvpe: Any,
    wav_16k_np: np.ndarray,
    *,
    thred: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Run RMVPE and detect polyphonic/duet frames + apply Viterbi melody-continuity decoding on dual-pitch spans."""
    f0_std = np.asarray(rmvpe.infer_from_audio(wav_16k_np, thred=thred), dtype=np.float32)
    n_f = len(f0_std)
    poly_mask = np.zeros(n_f, dtype=np.float32)
    try:
        if hasattr(rmvpe, "mel_extractor") and hasattr(rmvpe, "mel2hidden"):
            mel = rmvpe.mel_extractor(torch.from_numpy(wav_16k_np).float().to(rmvpe.device).unsqueeze(0), center=True)
            hidden = rmvpe.mel2hidden(mel)[0].detach().cpu().numpy()[:n_f]  # (T, 360), 20 cents/bin
            cents_map = 20.0 * np.arange(hidden.shape[1], dtype=np.float64) + 1997.3794084376191
            for t in range(len(hidden)):
                row = hidden[t]
                p_max = float(np.max(row))
                if p_max < max(thred, 0.05):
                    continue
                peaks, props = scipy.signal.find_peaks(row, height=max(0.07, 0.34 * p_max), distance=16)
                if len(peaks) >= 2:
                    hs = props["peak_heights"]
                    order = np.argsort(hs)[::-1]
                    b1, b2 = int(peaks[order[0]]), int(peaks[order[1]])
                    bin_diff = abs(b1 - b2)
                    # Non-octave simultaneous second singer/chord (20 cents/bin -> 60 bins = 1200 cents = 1 octave)
                    if abs(bin_diff - 60) > 5 and abs(bin_diff - 120) > 6:
                        poly_mask[t] = float(np.clip(hs[order[1]] / (hs[order[0]] + 1e-6), 0.0, 1.0))
            poly_mask = scipy.ndimage.gaussian_filter1d(poly_mask, sigma=2.0).astype(np.float32)
            # On polyphonic spans (>0.22), track continuous upper lead melody via lightweight DP instead of frame argmax!
            idx_poly = np.flatnonzero(poly_mask > 0.20)
            if len(idx_poly) >= 6:
                cuts = np.where(np.diff(idx_poly) > 3)[0] + 1
                for span in np.split(idx_poly, cuts):
                    if len(span) < 5:
                        continue
                    t0 = max(0, int(span[0]) - 2)
                    t1 = min(len(hidden), int(span[-1]) + 3)
                    sub = hidden[t0:t1]
                    T_s, B_s = sub.shape
                    dp = np.log(np.maximum(sub[0], 1e-6)) + 0.04 * (np.arange(B_s) / float(B_s))
                    back = np.zeros((T_s, B_s), dtype=np.int32)
                    offsets = np.arange(-18, 19)
                    step_pen = -0.09 * np.abs(offsets)
                    for ti in range(1, T_s):
                        if float(np.max(sub[ti])) < thred:
                            back[ti] = np.arange(B_s)
                            continue
                        best_prev = np.full(B_s, -1e9, dtype=np.float64)
                        best_idx = np.arange(B_s, dtype=np.int32)
                        for off, pen in zip(offsets, step_pen):
                            src_b = np.clip(np.arange(B_s) + off, 0, B_s - 1)
                            cand = dp[src_b] + pen
                            better = cand > best_prev
                            best_prev[better] = cand[better]
                            best_idx[better] = src_b[better]
                        back[ti] = best_idx
                        dp = best_prev + np.log(np.maximum(sub[ti], 1e-6)) + 0.04 * (np.arange(B_s) / float(B_s))
                    cur_b = int(np.argmax(dp))
                    path_b = [0] * T_s
                    for ti in range(T_s - 1, -1, -1):
                        path_b[ti] = cur_b
                        cur_b = int(back[ti, cur_b])
                    for ti in range(T_s):
                        if float(np.max(sub[ti])) >= thred:
                            b_k = path_b[ti]
                            lo, hi = max(0, b_k - 4), min(B_s, b_k + 5)
                            w_c = sub[ti, lo:hi]
                            c_val = float(np.sum(w_c * cents_map[lo:hi]) / max(float(np.sum(w_c)), 1e-8))
                            f0_std[t0 + ti] = float(10.0 * (2.0 ** (c_val / 1200.0)))
    except Exception:
        pass
    return f0_std, poly_mask


def sanitize_singing_f0_hz(
    f0_rmvpe: np.ndarray,
    f0_fcpe_fallback: np.ndarray | None = None,
    wav_16k: np.ndarray | None = None,
    *,
    max_frame_jump_st: float = 2.4,
    spike_max_frames: int = 12,
    delivery_style: str = "sung",
) -> np.ndarray:
    """Clean F0 contour (100 fps) without `nanmedian` averaging, silent tail-hang, or fricative sine bridging."""
    f0 = np.asarray(f0_rmvpe, dtype=np.float64).copy()
    n = len(f0)
    if n < 8:
        return f0.astype(np.float32)

    is_rap = delivery_style == "rap"
    eff_jump_st = 7.0 if is_rap else max_frame_jump_st
    eff_spike_frames = 2 if is_rap else spike_max_frames

    # Step 0: Gate RMVPE pitch-hang on silent stop closures (-36 dB below active vocal p90) BEFORE bridging
    if wav_16k is not None and len(wav_16k) >= 320:
        f_rms = np.array(
            [
                math.sqrt(float(np.mean(wav_16k[min(len(wav_16k) - 320, k * 160) : min(len(wav_16k), k * 160 + 320)] ** 2)) + 1e-12)
                for k in range(n)
            ],
            dtype=np.float64,
        )
        if np.any(f0 > 45.0):
            v_p90 = float(np.percentile(f_rms[f0 > 45.0], 90))
            if v_p90 > 1e-4:
                f0[f_rms < 0.016 * v_p90] = 0.0

    # Step 1: Fill brief unvoiced dropouts inside held vowels ONLY if voiced/vowel-like (NEVER across sibilants or rap stops!)
    if not is_rap and delivery_style != "animal":
        voiced = f0 > 45.0
        i = 0
        while i < n:
            if not voiced[i]:
                j = i
                while j < n and not voiced[j]:
                    j += 1
                gap_len = j - i
                if 0 < i and j < n and gap_len <= 16:
                    left_f0 = f0[i - 1]
                    right_f0 = f0[j]
                    bridge_st = abs(12.0 * math.log2(right_f0 / left_f0))
                    is_vowel_gap = True
                    if wav_16k is not None:
                        s0, s1 = i * 160, min(len(wav_16k), j * 160)
                        ref_s0, ref_s1 = max(0, (i - 8) * 160), i * 160
                        if s1 - s0 > 16 and ref_s1 > ref_s0:
                            seg_gap = wav_16k[s0:s1]
                            e_gap = float(np.sqrt(np.mean(seg_gap ** 2) + 1e-12))
                            e_ref = float(np.sqrt(np.mean(wav_16k[ref_s0:ref_s1] ** 2) + 1e-12))
                            zcr = float(np.mean((seg_gap[:-1] * seg_gap[1:]) < 0.0))
                            # Reject unvoiced fricatives/sibilants (/s, sh, f, t, h/) where ZCR >= 0.15!
                            is_vowel_gap = (e_gap >= 0.26 * e_ref) and (zcr < 0.15)
                        else:
                            is_vowel_gap = False
                    if is_vowel_gap and bridge_st <= 3.2:
                        filled = False
                        if f0_fcpe_fallback is not None and len(f0_fcpe_fallback) == n:
                            fc_sub = f0_fcpe_fallback[i:j]
                            if np.all(fc_sub > 45.0):
                                mid_target = math.sqrt(left_f0 * right_f0)
                                if np.max(np.abs(12.0 * np.log2(fc_sub / mid_target))) <= 2.5:
                                    f0[i:j] = fc_sub
                                    filled = True
                        if not filled and gap_len <= 4:
                            f0[i:j] = np.geomspace(left_f0, right_f0, gap_len + 2)[1:-1]
                i = j
            else:
                i += 1

    # Step 1.5: Cross-check sustained 2nd-harmonic humming locks (e.g. 03A 1:08 655Hz vs 327Hz FCPE)
    if f0_fcpe_fallback is not None and len(f0_fcpe_fallback) == n:
        both_v = (f0 > 260.0) & (f0_fcpe_fallback > 65.0)
        if np.any(both_v):
            st_vs_fcpe = np.zeros(n, dtype=np.float64)
            st_vs_fcpe[both_v] = 12.0 * np.log2(f0[both_v] / f0_fcpe_fallback[both_v])
            harm2_lock = both_v & (st_vs_fcpe > 10.2) & (st_vs_fcpe < 13.8)
            harm2_runs = scipy.ndimage.binary_opening(harm2_lock, structure=np.ones(5, dtype=bool))
            f0[harm2_runs] *= 0.5

    # Step 2: Within each continuous voiced phrase, snap octave-flips and interpolate short harmonic glitch excursions
    voiced = f0 > 45.0
    idx = np.flatnonzero(voiced)
    if len(idx) >= 5:
        phrase_med_st = float(np.median(12.0 * np.log2(f0[idx])))
        cuts = np.where(np.diff(idx) > 1)[0] + 1
        runs = np.split(idx, cuts)
        for run in runs:
            if len(run) < (3 if is_rap else 5):
                if len(run) <= 2 and not is_rap:
                    f0[run] = 0.0
                continue
            lf = 12.0 * np.log2(f0[run])
            # Macro 121-frame (1.2s) anchor catches >250ms 2nd-harmonic humming flips before 21-frame local median
            win_macro = min(len(lf) if len(lf) % 2 == 1 else len(lf) - 1, 121)
            if win_macro >= 25:
                med_mac = scipy.ndimage.median_filter(lf, size=win_macro, mode="nearest")
                d_mac = lf - med_mac
                lf[(d_mac > 10.0) & (d_mac < 14.0) & ((lf - phrase_med_st) > 9.5)] -= 12.0

            win_m = min(len(lf) if len(lf) % 2 == 1 else len(lf) - 1, 21)
            if win_m >= 5:
                med = scipy.ndimage.median_filter(lf, size=win_m, mode="nearest")
                diff = lf - med
                oct_up = (diff > 9.5) & (diff < 14.5)
                oct_dn = (diff < -9.5) & (diff > -14.5)
                lf[oct_up] -= 12.0
                lf[oct_dn] += 12.0

                med2 = scipy.ndimage.median_filter(lf, size=min(win_m, 15), mode="nearest")
                bad = np.abs(lf - med2) > eff_jump_st
                k = 0
                while k < len(lf):
                    if bad[k]:
                        m = k
                        while m < len(lf) and bad[m]:
                            m += 1
                        if (m - k) <= eff_spike_frames:
                            left_v = lf[k - 1] if k > 0 else med2[k]
                            right_v = lf[m] if m < len(lf) else med2[m - 1]
                            lf[k:m] = np.linspace(left_v, right_v, (m - k) + 2)[1:-1]
                        k = m
                    else:
                        k += 1

            lf = scipy.ndimage.gaussian_filter1d(lf, sigma=(0.45 if is_rap else 0.75), mode="nearest")
            f0[run] = 2.0 ** (lf / 12.0)

    return f0.astype(np.float32)


def f0_to_coarse_rvc(f0_hz: torch.Tensor) -> torch.Tensor:
    """Canonical RVC/Applio coarse pitch bins in `[1, 225]` (NEVER dead padding row `0` or untrained `226..255`!)."""
    f0_min, f0_max = 50.0, 1100.0
    f0_mel_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * torch.log1p(torch.clamp(f0_hz, min=0.0) / 700.0)
    voiced = f0_hz > 1.0
    f0_mel = torch.where(
        voiced,
        (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0,
        torch.ones_like(f0_mel),
    )
    return torch.clamp(torch.round(f0_mel), min=1.0, max=225.0).long()


def f0_to_continuous_pitch_emb(f0_hz: torch.Tensor, emb_pitch: nn.Embedding) -> torch.Tensor:
    """Linearly interpolate `emb_pitch` in `[1.0, 225.0]`; unvoiced frames map to `emb_pitch(1)` (never dead row 0!)."""
    f0_min, f0_max = 50.0, 1100.0
    f0_mel_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * torch.log1p(torch.clamp(f0_hz, min=0.0) / 700.0)
    voiced = f0_hz > 1.0
    pos = torch.clamp((f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0, 1.0, 224.0)
    idx0 = torch.floor(pos).long()
    idx1 = torch.clamp(idx0 + 1, max=225)
    frac = (pos - idx0.float()).unsqueeze(-1).to(emb_pitch.weight.dtype)
    e_voiced = (1.0 - frac) * emb_pitch(idx0) + frac * emb_pitch(idx1)
    e_uv = emb_pitch(torch.ones_like(idx0))
    return torch.where(voiced.unsqueeze(-1), e_voiced, e_uv)


# ---------------------------------------------------------------------------
# RVC v2 48 kHz Architecture (`SynthesizerTrnMs768NSFsid` + `MPDv2`)
# ---------------------------------------------------------------------------


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


@torch.jit.script
def _fused_add_tanh_sigmoid_multiply(input_a: torch.Tensor, input_b: torch.Tensor, n_channels: torch.Tensor) -> torch.Tensor:
    n_channels_int = n_channels[0]
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    return t_act * s_act


class _LayerNorm1d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, -1)
        y = F.layer_norm(x_t, (self.channels,), self.gamma, self.beta, self.eps)
        return y.transpose(1, -1)


class _MultiHeadAttention(nn.Module):
    def __init__(self, channels: int, out_channels: int, n_heads: int, p_dropout: float = 0.0, window_size: int = 10):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.window_size = window_size
        self.k_channels = channels // n_heads
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)
        if window_size:
            rel_stddev = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)
            self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)

    def _pad_last_dim(self, x: torch.Tensor, pad: tuple[int, int]) -> torch.Tensor:
        return F.pad(x, pad)

    def _skew(self, x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.shape
        x = F.pad(x, (0, 1))
        x = x.view(b, h, -1)
        x = F.pad(x, (0, l - self.window_size))
        x = x.view(b, h, l, 2 * l + self.window_size)
        return x[:, :, :, self.window_size : self.window_size + l]

    def _unskew(self, x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.shape
        x = F.pad(x, (0, l + 1 - self.window_size))
        x = x.view(b, h, -1)
        x = x[:, :, : l * (2 * self.window_size + l)]
        x = x.view(b, h, l, 2 * self.window_size + l)
        return x[:, :, :, l - 1 : l - 1 + 2 * self.window_size + 1]

    def _get_rel_emb(self, rel_emb: torch.Tensor, length: int) -> torch.Tensor:
        pad_len = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_len > 0:
            rel_emb = F.pad(rel_emb, (0, 0, pad_len, pad_len))
        return rel_emb[:, slice_start:slice_end]

    def _rel_pos_to_abs(self, x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.size()
        x = F.pad(x, (0, 1))
        x_flat = x.view(b, h, l * 2 * l)
        x_flat = F.pad(x_flat, (0, l - 1))
        x_final = x_flat.view(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1 :]
        return x_final

    def _abs_pos_to_rel(self, x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.size()
        x = F.pad(x, (0, l - 1))
        x_flat = x.view(b, h, l * l + l * (l - 1))
        x_flat = F.pad(x_flat, (l, 0))
        x_final = x_flat.view(b, h, l, 2 * l)[:, :, :, 1:]
        return x_final

    def forward(self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        b, d, t_s = k.size()
        t_t = q.size(2)
        q = q.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        k = k.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        v = v.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(q / math.sqrt(self.k_channels), k.transpose(-2, -1))
        if self.window_size and t_s == t_t:
            key_rel = self._get_rel_emb(self.emb_rel_k.to(q.dtype), t_s)
            rel_logits = torch.matmul(q / math.sqrt(self.k_channels), key_rel.unsqueeze(0).transpose(-2, -1))
            scores = scores + self._rel_pos_to_abs(rel_logits)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = self.drop(F.softmax(scores, dim=-1))
        output = torch.matmul(p_attn, v)
        if self.window_size and t_s == t_t:
            rel_weights = self._abs_pos_to_rel(p_attn)
            val_rel = self._get_rel_emb(self.emb_rel_v.to(q.dtype), t_s)
            output = output + torch.matmul(rel_weights, val_rel.unsqueeze(0))
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return self.conv_o(output)


class _FFN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, filter_channels: int, kernel_size: int, p_dropout: float = 0.0):
        super().__init__()
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv_1(x * x_mask)
        x = F.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class _AttEncoder(nn.Module):
    def __init__(self, hidden_channels: int = 192, filter_channels: int = 768, n_heads: int = 2, n_layers: int = 6, kernel_size: int = 3, p_dropout: float = 0.0, window_size: int = 10):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(_MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size))
            self.norm_layers_1.append(_LayerNorm1d(hidden_channels))
            self.ffn_layers.append(_FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
            self.norm_layers_2.append(_LayerNorm1d(hidden_channels))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        return x * x_mask


class _TextEncoder768(nn.Module):
    def __init__(self, out_channels: int = 192, hidden_channels: int = 192, filter_channels: int = 768, n_heads: int = 2, n_layers: int = 6, kernel_size: int = 3, p_dropout: float = 0.0):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(768, hidden_channels)
        self.emb_pitch = nn.Embedding(256, hidden_channels)
        self.encoder = _AttEncoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor,
        lengths: torch.Tensor,
        continuous_f0_hz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if continuous_f0_hz is not None:
            p_emb = f0_to_continuous_pitch_emb(continuous_f0_hz, self.emb_pitch)
        else:
            p_emb = self.emb_pitch(pitch)
        x = (self.emb_phone(phone) + p_emb) * math.sqrt(self.hidden_channels)
        x = F.leaky_relu(x, 0.1).transpose(1, -1)
        x_mask = _sequence_mask(lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class _WN(nn.Module):
    def __init__(self, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int = 0, p_dropout: float = 0.0):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)
        if gin_channels != 0:
            self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight")
        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(weight_norm(nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding), name="weight"))
            res_skip_channels = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, res_skip_channels, 1), name="weight"))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        output = torch.zeros_like(x)
        n_channels_tensor = torch.IntTensor([self.hidden_channels])
        g_cond = self.cond_layer(g) if (g is not None and self.gin_channels != 0) else None
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g_cond is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g_cond[:, cond_offset : cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = self.drop(_fused_add_tanh_sigmoid_multiply(x_in, g_l, n_channels_tensor))
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[:, : self.hidden_channels, :]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l_in in self.in_layers:
            remove_weight_norm(l_in)
        for l_rs in self.res_skip_layers:
            remove_weight_norm(l_rs)


class _ResidualCouplingLayer(nn.Module):
    def __init__(self, channels: int, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, p_dropout: float = 0.0, gin_channels: int = 0):
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = _WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = False) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], dim=1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        m = self.post(h) * x_mask
        x1 = (x1 - m) * x_mask if reverse else (x1 + m) * x_mask
        return torch.cat([x0, x1], dim=1)


class _Flip(nn.Module):
    def forward(self, x: torch.Tensor, *args, reverse: bool = False, **kwargs) -> torch.Tensor:
        return torch.flip(x, [1])


class _ResidualCouplingBlock(nn.Module):
    def __init__(self, channels: int = 192, hidden_channels: int = 192, kernel_size: int = 5, dilation_rate: int = 1, n_layers: int = 3, n_flows: int = 4, gin_channels: int = 256):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(_ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels))
            self.flows.append(_Flip())

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = False) -> torch.Tensor:
        if not reverse:
            for flow in self.flows:
                x = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x


class _PosteriorEncoder(nn.Module):
    def __init__(self, in_channels: int = 1025, out_channels: int = 192, hidden_channels: int = 192, kernel_size: int = 5, dilation_rate: int = 1, n_layers: int = 16, gin_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = _WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x: torch.Tensor, x_lengths: torch.Tensor, g: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_mask = _sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class _ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int, int] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=_get_padding(kernel_size, dilation[0]))),
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=_get_padding(kernel_size, dilation[1]))),
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2], padding=_get_padding(kernel_size, dilation[2]))),
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
            ]
        )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor | None = None) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c2(xt)
            x = xt + x
        return x * x_mask if x_mask is not None else x


class _SineGen(nn.Module):
    def __init__(self, samp_rate: int = 48000, harmonic_num: int = 0, sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 0.0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: torch.Tensor, upp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            f0 = f0[:, None].transpose(1, 2)  # (B, T, 1)
            # Canonical @yxlllc / Applio phase accumulator (exact sub-frame instantaneous frequency, zero align_corners drift)
            rad = (f0 / float(self.sampling_rate)) * torch.arange(1, upp + 1, device=f0.device, dtype=torch.float32)
            rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
            rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0.dtype)
            rad = rad + F.pad(rad_acc, (0, 0, 1, -1))
            rad = rad.reshape(f0.shape[0], -1, 1) * torch.arange(1, self.dim + 1, device=f0.device, dtype=f0.dtype).reshape(1, 1, -1)
            rand_ini = torch.rand(1, 1, self.dim, device=f0.device, dtype=f0.dtype)
            rand_ini[..., 0] = 0.0
            sine_waves = torch.sin(2.0 * math.pi * (rad + rand_ini)) * self.sine_amp
            uv_frame = (f0 > self.voiced_threshold).to(f0.dtype)
            # Smooth uv over 2 frames (20ms) via linear interpolation to prevent 11x unvoiced noise click bursts on high F0!
            uv = F.interpolate(uv_frame.transpose(2, 1), size=f0.shape[1] * upp, mode="linear", align_corners=False).transpose(2, 1)
            noise = (uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)) * torch.randn_like(sine_waves)
            sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class _SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int = 48000, harmonic_num: int = 0, sine_amp: float = 0.1, add_noise_std: float = 0.003):
        super().__init__()
        self.sine_amp = sine_amp
        self.l_sin_gen = _SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, upp: int = 480) -> tuple[torch.Tensor, None, None]:
        sine_wavs, _, _ = self.l_sin_gen(x, upp)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs.to(self.l_linear.weight.dtype)))
        return sine_merge, None, None


class _GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int = 192,
        resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11),
        resblock_dilation_sizes: tuple[tuple[int, int, int], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        upsample_rates: tuple[int, ...] = (12, 10, 2, 2),
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: tuple[int, ...] = (24, 20, 4, 4),
        gin_channels: int = 256,
        sr: int = 48000,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.f0_upsamp = nn.Upsample(scale_factor=math.prod(upsample_rates))
        self.m_source = _SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)
        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(weight_norm(nn.ConvTranspose1d(upsample_initial_channel // (2 ** i), c_cur, k, u, padding=(k - u) // 2)))
            if i + 1 < len(upsample_rates):
                stride_f0 = math.prod(upsample_rates[i + 1 :])
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(_ResBlock1(ch, k, d))
        self.conv_post = nn.Conv1d(upsample_initial_channel // (2 ** len(upsample_rates)), 1, 7, 1, padding=3, bias=False)
        self.upp = math.prod(upsample_rates)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        har_source, _, _ = self.m_source(f0, self.upp)
        har_source = har_source.transpose(1, 2)
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                blk = self.resblocks[i * self.num_kernels + j](x)
                xs = blk if xs is None else xs + blk
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        return torch.tanh(self.conv_post(x))


def _slice_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 32) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        idx_s = int(ids_str[i].item())
        ret[i] = x[i, :, idx_s : idx_s + segment_size]
    return ret


def _slice_segments_1d(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 32) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :segment_size])
    for i in range(x.size(0)):
        idx_s = int(ids_str[i].item())
        ret[i] = x[i, idx_s : idx_s + segment_size]
    return ret


def _rand_slice_segments(x: torch.Tensor, x_lengths: torch.Tensor, segment_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    b, _, t = x.size()
    ids_str_max = torch.clamp(x_lengths - segment_size + 1, min=1)
    ids_str = (torch.rand([b], device=x.device) * ids_str_max.float()).long()
    return _slice_segments(x, ids_str, segment_size), ids_str


class SynthesizerTrnMs768NSFsid(nn.Module):
    """Exact RVC v2 48 kHz Generator (`f0G48k.pth` 560/560 state_dict keys)."""

    def __init__(self, segment_size: int = 32, spk_embed_dim: int = 109, gin_channels: int = 256, sr: int = 48000):
        super().__init__()
        self.segment_size = segment_size
        self.enc_p = _TextEncoder768(192, 192, 768, 2, 6, 3, 0.0)
        self.dec = _GeneratorNSF(192, (3, 7, 11), ((1, 3, 5), (1, 3, 5), (1, 3, 5)), (12, 10, 2, 2), 512, (24, 20, 4, 4), gin_channels=gin_channels, sr=sr)
        self.enc_q = _PosteriorEncoder(1025, 192, 192, 5, 1, 16, gin_channels=gin_channels)
        self.flow = _ResidualCouplingBlock(192, 192, 5, 1, 3, 4, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
        ds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)
        z_slice, ids_slice = _rand_slice_segments(z, y_lengths, self.segment_size)
        pitchf_slice = _slice_segments_1d(pitchf, ids_slice, self.segment_size)
        o = self.dec(z_slice, pitchf_slice, g=g)
        return o, ids_slice, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    @torch.inference_mode()
    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
        continuous_pitch_emb: bool = True,
    ) -> torch.Tensor:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(
            phone,
            pitch,
            phone_lengths,
            continuous_f0_hz=(nsff0 if continuous_pitch_emb else None),
        )
        # Smoothly damp stochastic prior noise above 300..440 Hz so high sustained singing stays crystal-clear (zero mush!)
        noise_scale = (0.66666 - 0.44666 * torch.clamp((nsff0 - 300.0) / 140.0, 0.0, 1.0)).unsqueeze(1).to(m_p.dtype)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * noise_scale) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        o = self.dec(z * x_mask, nsff0, g=g)
        return o


class _DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm_f(nn.Conv1d(1, 16, 15, 1, padding=7)),
                norm_f(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                norm_f(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                norm_f(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                norm_f(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                norm_f(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap = []
        for l_c in self.convs:
            x = F.leaky_relu(l_c(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class _DiscriminatorP(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3, use_spectral_norm: bool = False):
        super().__init__()
        self.period = period
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm_f(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(_get_padding(kernel_size, 1), 0))),
                norm_f(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(_get_padding(kernel_size, 1), 0))),
                norm_f(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(_get_padding(kernel_size, 1), 0))),
                norm_f(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(_get_padding(kernel_size, 1), 0))),
                norm_f(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(_get_padding(kernel_size, 1), 0))),
            ]
        )
        self.conv_post = norm_f(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        for l_c in self.convs:
            x = F.leaky_relu(l_c(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminatorV2(nn.Module):
    """Exact RVC v2 Discriminator (`f0D48k.pth` 165/165 state_dict keys)."""

    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        periods = [2, 3, 5, 7, 11, 17, 23, 37]
        self.discriminators = nn.ModuleList([_DiscriminatorS(use_spectral_norm=use_spectral_norm)] + [_DiscriminatorP(p) for p in periods])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


# ---------------------------------------------------------------------------
# Spectrograms, Losses, & Smart Clean-Reference Preparation
# ---------------------------------------------------------------------------


_HANN_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_MEL_BASIS_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _spectrogram_torch_48k(y_1d_or_2d: torch.Tensor, n_fft: int = N_FFT, hop: int = HOP_LENGTH, win: int = WIN_LENGTH) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        y = (y_1d_or_2d if y_1d_or_2d.dim() == 2 else y_1d_or_2d.unsqueeze(0)).float()
        key = (win, str(y.device))
        if key not in _HANN_CACHE:
            with torch.enable_grad():
                _HANN_CACHE[key] = torch.hann_window(win, device=y.device, dtype=torch.float32).clone()
        pad = (n_fft - hop) // 2
        y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(y_pad, n_fft, hop_length=hop, win_length=win, window=_HANN_CACHE[key], center=False, return_complex=True)
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)


def _spec_to_mel_48k(spec: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        spec_f = spec.float()
        key = (N_MELS, str(spec_f.device))
        if key not in _MEL_BASIS_CACHE:
            mel = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=None)
            with torch.enable_grad():
                _MEL_BASIS_CACHE[key] = torch.from_numpy(mel).float().to(spec_f.device).clone()
        return torch.log(torch.clamp(torch.matmul(_MEL_BASIS_CACHE[key], spec_f), min=1e-5))


def _kl_loss(z_p: torch.Tensor, logs_q: torch.Tensor, m_p: torch.Tensor, logs_p: torch.Tensor, z_mask: torch.Tensor) -> torch.Tensor:
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.clamp(torch.sum(z_mask), min=1.0)


def _feature_loss(fmap_r: list[list[torch.Tensor]], fmap_g: list[list[torch.Tensor]]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.detach().float() - gl.float()))
    return loss * 2.0


def _discriminator_loss(disc_real: list[torch.Tensor], disc_gen: list[torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_real[0].device)
    for dr, dg in zip(disc_real, disc_gen):
        loss = loss + torch.mean((1.0 - dr.float()) ** 2) + torch.mean(dg.float() ** 2)
    return loss


def _generator_loss(disc_outputs: list[torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss


RVC_ENGINE_VERSION = 2


def is_reference_already_studio_clean(wav_48k_2xL: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Detect whether a user's reference file is ALREADY dry clean speech/vocals (including speech-dense mono files)."""
    mono = 0.5 * (wav_48k_2xL[0] + wav_48k_2xL[1])
    hop = int(0.05 * SAMPLE_RATE)  # 50ms frames
    n_f = len(mono) // hop
    if n_f < 10:
        return True, {"snr_db": 40.0, "side_rel_db": -60.0}
    frames = mono[: n_f * hop].reshape(n_f, hop)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    p90 = float(np.percentile(rms_db, 90))
    p5 = float(np.percentile(rms_db, 5))
    p2 = float(np.percentile(rms_db, 2))
    snr_db = p90 - p5
    side = 0.5 * (wav_48k_2xL[0] - wav_48k_2xL[1])
    side_rel_db = 20.0 * math.log10((float(np.sqrt(np.mean(side * side))) + 1e-9) / (float(np.sqrt(np.mean(mono * mono))) + 1e-9))
    is_clean = ((snr_db >= 26.0) and (side_rel_db <= -14.0)) or ((p90 - p2) >= 42.0 and side_rel_db <= -35.0)
    return is_clean, {"snr_db": round(snr_db, 2), "side_rel_db": round(side_rel_db, 2)}


def prepare_clean_48k_voice_Mono(v_prof: VoiceProfileV2, device: torch.device, out_wav_48k: Path) -> dict[str, Any]:
    """Smart reference ingest: prefer VAD/subtitle-enrolled clean_ref_48k_wav; separate ONLY noisy human BGM."""
    archetype = getattr(v_prof, "voice_archetype", "human")
    enrolled_ref = Path(v_prof.clean_ref_48k_wav) if getattr(v_prof, "clean_ref_48k_wav", "") else None
    src_files = [Path(p) for p in v_prof.source_paths if Path(p).is_file()]
    if enrolled_ref is not None and enrolled_ref.is_file():
        wav_48k = decode_audio_48k_stereo(enrolled_ref)
        clean_enr, _ = is_reference_already_studio_clean(wav_48k)
        if clean_enr or archetype in ("animal_nonphonetic", "creature_phonetic"):
            mono = (0.5 * (wav_48k[0] + wav_48k[1])).astype(np.float32)
            sos = scipy.signal.butter(2, (65.0 if archetype == "animal_nonphonetic" else 45.0), btype="highpass", fs=SAMPLE_RATE, output="sos")
            mono = scipy.signal.sosfiltfilt(sos, mono).astype(np.float32)
            out_wav_48k.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav_48k), mono, SAMPLE_RATE, subtype="PCM_24")
            return {
                "num_sources": max(1, len(src_files)),
                "used_enrolled_segments": True,
                "bypassed_destructive_cleanup": True,
                "raw_duration_sec": round(len(mono) / SAMPLE_RATE, 2),
            }
        src_files = [enrolled_ref]
    elif not src_files and enrolled_ref is not None:
        src_files = [enrolled_ref]

    pieces: list[np.ndarray] = []
    clean_flags: list[bool] = []
    for sf_p in src_files[:32]:
        wav_48k = decode_audio_48k_stereo(sf_p)
        clean, _ = is_reference_already_studio_clean(wav_48k)
        if archetype in ("animal_nonphonetic", "creature_phonetic"):
            clean = True
        clean_flags.append(clean)
        if clean:
            mono = (0.5 * (wav_48k[0] + wav_48k[1])).astype(np.float32)
            sos = scipy.signal.butter(2, 45.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
            mono = scipy.signal.sosfiltfilt(sos, mono).astype(np.float32)
            pieces.append(mono)
        else:
            import warnings
            import torchaudio.functional as TAF
            from .cover_pipeline import SEP_DIR, SVC_SR, YING_BS_ROFORMER, _run_bs_roformer_3stem, _run_mel_roformer_ckpt

            if not YING_BS_ROFORMER.is_file():
                warnings.warn(
                    f"Optional BS-RoFormer reference denoiser not found at {YING_BS_ROFORMER}; using high-pass filtered mono reference.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                mono = (0.5 * (wav_48k[0] + wav_48k[1])).astype(np.float32)
                sos = scipy.signal.butter(2, 55.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
                pieces.append(scipy.signal.sosfiltfilt(sos, mono).astype(np.float32))
                continue

            w44 = TAF.resample(torch.from_numpy(wav_48k), SAMPLE_RATE, SVC_SR)
            denoise_ckpt = SEP_DIR / "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
            chunk = 90 * SVC_SR
            sub_out = []
            for s in range(0, w44.shape[-1], chunk):
                part = w44[:, s : s + chunk]
                if part.shape[-1] < SVC_SR // 2:
                    continue
                lead_p, _, _ = _run_bs_roformer_3stem(part, device)
                if denoise_ckpt.is_file():
                    lead_p = _run_mel_roformer_ckpt(lead_p, denoise_ckpt, device)
                sub_out.append(0.5 * (lead_p[0] + lead_p[1]))
            if sub_out:
                m44 = torch.cat(sub_out, dim=0)
                m48 = TAF.resample(m44.unsqueeze(0), SVC_SR, SAMPLE_RATE)[0].numpy()
                sos = scipy.signal.butter(2, 55.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
                pieces.append(scipy.signal.sosfiltfilt(sos, m48).astype(np.float32))

    full_mono = np.concatenate(pieces) if pieces else np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    out_wav_48k.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_48k), full_mono, SAMPLE_RATE, subtype="PCM_24")
    return {
        "num_sources": len(src_files),
        "bypassed_destructive_cleanup": all(clean_flags),
        "raw_duration_sec": round(len(full_mono) / SAMPLE_RATE, 2),
    }


def _load_rmvpe(rmvpe_path: Path, device: torch.device):
    from .rmvpe import RMVPE

    return RMVPE(str(rmvpe_path), is_half=False, device=device)


# ---------------------------------------------------------------------------
# Per-Character RVC v2 48k Training + FAISS Index Builder (Zero-Overtrain v2)
# ---------------------------------------------------------------------------


def ensure_rvc_v2_voice_trained(
    v_prof: VoiceProfileV2,
    device: torch.device,
    *,
    total_steps: int = 550,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train (or load cached) 48 kHz RVC v2 model + FAISS index with epoch-bounded singing-prior preservation."""
    import torchaudio.functional as TAF

    v_dir = studio_models_dir() / "rvc_voices" / v_prof.voice_name
    v_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = v_dir / "rvc_v2_48k.safetensors"
    legacy_pt = v_dir / "rvc_v2_48k.pt"
    idx_out = v_dir / "added.index"
    meta_out = v_dir / "rvc_meta.json"

    if (ckpt_out.is_file() or legacy_pt.is_file()) and idx_out.is_file() and meta_out.is_file() and not force_retrain:
        old_meta = json.loads(meta_out.read_text(encoding="utf-8"))
        if int(old_meta.get("rvc_engine_version", 1)) >= RVC_ENGINE_VERSION:
            return old_meta

    t0 = time.monotonic()
    archetype = getattr(v_prof, "voice_archetype", "human")
    is_animal = archetype == "animal_nonphonetic"
    base = ensure_rvc_base_models()
    clean_wav_path = v_dir / "clean_source_48k.wav"
    if clean_wav_path.is_file() and clean_wav_path.stat().st_size > SAMPLE_RATE * 4 and not force_retrain and not is_animal:
        mono_48k, _ = sf.read(str(clean_wav_path), dtype="float32")
        ingest_info = {"cached": True, "raw_duration_sec": round(len(mono_48k) / SAMPLE_RATE, 2)}
    else:
        ingest_info = prepare_clean_48k_voice_Mono(v_prof, device=device, out_wav_48k=clean_wav_path)
        mono_48k, _ = sf.read(str(clean_wav_path), dtype="float32")

    # Slice active phrases into ~2.4s..4.0s 48kHz training segments
    intervals = librosa.effects.split(mono_48k, top_db=(24 if is_animal else 28), frame_length=2048, hop_length=512)
    segments: list[np.ndarray] = []
    cur_buf: list[np.ndarray] = []
    cur_len = 0
    gap_pad = np.zeros(int(0.045 * SAMPLE_RATE), dtype=np.float32)
    for a, b in intervals:
        ch = mono_48k[int(a) : int(b)]
        pos = 0
        while pos < len(ch):
            take = ch[pos : pos + int(3.8 * SAMPLE_RATE)]
            pos += int(3.8 * SAMPLE_RATE)
            if cur_len + len(take) > int(4.1 * SAMPLE_RATE) and cur_len >= int(1.6 * SAMPLE_RATE):
                segments.append(np.concatenate(cur_buf))
                cur_buf, cur_len = [], 0
            cur_buf.extend([take, gap_pad])
            cur_len += len(take) + len(gap_pad)
    if cur_len >= int(0.8 * SAMPLE_RATE):
        segments.append(np.concatenate(cur_buf))
    if not segments:
        segments = [mono_48k[: min(len(mono_48k), int(4.0 * SAMPLE_RATE))]]

    # If tiny clip (< 3 segments), repeat-tile active audio so batch sampling has clean variety without dead silence
    if len(segments) < 3 and segments[0].size > 0:
        base_s = segments[0]
        while len(base_s) < int(2.2 * SAMPLE_RATE):
            base_s = np.concatenate([base_s, gap_pad, segments[0]])
        segments = [base_s.copy() for _ in range(3)]

    norm_segs: list[np.ndarray] = []
    for seg in segments[:96]:
        if len(seg) < int(1.85 * SAMPLE_RATE):
            reps = int(math.ceil(1.9 * SAMPLE_RATE / max(1, len(seg))))
            seg = np.tile(seg, reps)[: int(1.95 * SAMPLE_RATE)]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        pk = float(np.max(np.abs(seg)) + 1e-8)
        if rms < 0.003:
            continue
        seg = seg * min(0.125 / rms, 0.88 / pk)
        fade = int(0.015 * SAMPLE_RATE)
        seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        norm_segs.append(seg)
    if not norm_segs:
        norm_segs = [segments[0]]

    cv_ext = ContentVec768Extractor(base["contentvec_dir"], device=device)
    rmvpe = _load_rmvpe(base["rmvpe"], device=device)
    fcpe_model = None
    if is_animal:
        try:
            import torchfcpe

            fcpe_model = torchfcpe.spawn_bundled_infer_model(device=str(device))
        except Exception:
            fcpe_model = None

    cached_items: list[dict[str, torch.Tensor]] = []
    all_index_feats: list[np.ndarray] = []
    voiced_f0_collect: list[np.ndarray] = []

    with torch.no_grad():
        for seg in norm_segs:
            w48 = torch.from_numpy(seg).float().to(device)
            w16_raw = TAF.resample(w48.unsqueeze(0), SAMPLE_RATE, 16000)[0].cpu().numpy()
            w16_hp = _hp48_16k(w16_raw)
            w16 = torch.from_numpy(w16_hp).to(device)
            feats_50 = cv_ext.extract(w16)  # (T_50, 768)
            feats_np = feats_50.cpu().numpy().astype(np.float32)
            # Keep only active non-silent frames in the FAISS index so silence never pollutes k-NN!
            hop50 = 320
            act_mask = np.array(
                [
                    float(np.sqrt(np.mean(w16_hp[i * hop50 : min(len(w16_hp), (i + 1) * hop50)] ** 2))) > 0.012
                    for i in range(len(feats_np))
                ],
                dtype=bool,
            )
            if np.any(act_mask):
                all_index_feats.append(feats_np[act_mask])
            else:
                all_index_feats.append(feats_np)

            feats_100 = F.interpolate(feats_50.transpose(0, 1).unsqueeze(0), scale_factor=2.0, mode="nearest")[0].transpose(0, 1)
            f0_np = np.asarray(rmvpe.infer_from_audio(w16_hp, thred=(0.01 if is_animal else 0.03)), dtype=np.float32)
            if is_animal and fcpe_model is not None:
                f0_fc = (
                    fcpe_model.infer(
                        w16.view(1, -1, 1),
                        sr=16000,
                        decoder_mode="local_argmax",
                        threshold=0.004,
                        f0_min=90.0,
                        f0_max=900.0,
                        interp_uv=False,
                        output_interp_target_length=len(f0_np),
                    )[0, :, 0]
                    .cpu()
                    .numpy()
                )
                f0_np = np.where(f0_np > 55.0, f0_np, f0_fc).astype(np.float32)
            f0_clean = sanitize_singing_f0_hz(
                f0_np,
                wav_16k=w16_hp,
                delivery_style=("animal" if is_animal else "sung"),
            )
            if np.any(f0_clean > 50.0):
                voiced_f0_collect.append(f0_clean[f0_clean > 50.0])
            spec = _spectrogram_torch_48k(w48)[0]

            t_min = min(feats_100.shape[0], len(f0_clean), spec.shape[1])
            if t_min < 40:
                continue
            f0_t = torch.from_numpy(f0_clean[:t_min])
            pitch_t = f0_to_coarse_rvc(f0_t)
            wav_trim = w48[: t_min * HOP_LENGTH].cpu()
            cached_items.append(
                {
                    "phone": feats_100[:t_min].cpu(),
                    "pitch": pitch_t.cpu(),
                    "pitchf": f0_t.cpu(),
                    "spec": spec[:, :t_min].cpu(),
                    "wave": wav_trim,
                    "frames": torch.tensor(t_min, dtype=torch.long),
                }
            )

        # Canonical RVC/Applio silent mute anchor (~2.0s zero waveform, f0=0) so net_g outputs dead silence on vocal rests
        mute_48 = torch.zeros(SAMPLE_RATE * 2, dtype=torch.float32, device=device)
        mute_16 = torch.zeros(16000 * 2, dtype=torch.float32, device=device)
        m_f50 = cv_ext.extract(mute_16)
        m_f100 = F.interpolate(m_f50.transpose(0, 1).unsqueeze(0), scale_factor=2.0, mode="nearest")[0].transpose(0, 1)
        m_spec = _spectrogram_torch_48k(mute_48)[0]
        m_t = min(m_f100.shape[0], m_spec.shape[1])
        m_f0 = torch.zeros(m_t, dtype=torch.float32)
        mute_item = {
            "phone": m_f100[:m_t].cpu(),
            "pitch": f0_to_coarse_rvc(m_f0).cpu(),
            "pitchf": m_f0.cpu(),
            "spec": m_spec[:, :m_t].cpu(),
            "wave": mute_48[: m_t * HOP_LENGTH].cpu(),
            "frames": torch.tensor(m_t, dtype=torch.long),
        }

    del cv_ext, rmvpe, fcpe_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if faiss is None:
        raise RuntimeError("faiss-cpu is required to build RVC feature indices (pip install 'acemusic[studio]')")
    big_npy = np.concatenate(all_index_feats, axis=0)
    n_ivf = min(int(16 * np.sqrt(len(big_npy))), max(1, len(big_npy) // 39))
    if n_ivf <= 1 or len(big_npy) < 80:
        index = faiss.IndexFlatL2(768)
        index.add(big_npy)
    else:
        quantizer = faiss.IndexFlatL2(768)
        index = faiss.IndexIVFFlat(quantizer, 768, n_ivf, faiss.METRIC_L2)
        index.train(big_npy)
        index.add(big_npy)
        index.nprobe = min(8, n_ivf)
    faiss.write_index(index, str(idx_out))

    all_vf0 = np.concatenate(voiced_f0_collect) if voiced_f0_collect else np.array([v_prof.median_f0_hz or 220.0], dtype=np.float32)
    train_f0_p90 = round(float(np.percentile(all_vf0, 90)), 2)
    train_f0_p99 = round(float(np.percentile(all_vf0, 99)), 2)
    voiced_dur_s = float(len(all_vf0)) * 0.01

    # Official RVC v2 48k slice length (`36 * 480 = 17,280` samples) + singing-preserving parameter freeze!
    segment_frames = 36
    net_g = SynthesizerTrnMs768NSFsid(segment_size=segment_frames, sr=SAMPLE_RATE).to(device)
    net_d = MultiPeriodDiscriminatorV2().to(device)
    sd_g = torch.load(str(base["f0G48k"]), map_location="cpu", weights_only=True)["model"]
    sd_d = torch.load(str(base["f0D48k"]), map_location="cpu", weights_only=True)["model"]
    net_g.load_state_dict(sd_g, strict=True)
    net_d.load_state_dict(sd_d, strict=True)

    # Freeze speaker-independent NSF harmonic excitation & high-register pitch table so >420Hz singing NEVER mushes out!
    for name, p in net_g.named_parameters():
        if name.startswith(("dec.m_source.", "dec.noise_convs.", "enc_p.emb_pitch.")):
            p.requires_grad_(False)

    prior_params = {k: v.detach().clone() for k, v in net_g.named_parameters() if v.requires_grad}
    dec_params = [p for n, p in net_g.named_parameters() if p.requires_grad and n.startswith("dec.")]
    other_params = [p for n, p in net_g.named_parameters() if p.requires_grad and not n.startswith("dec.")]

    dec_lr = 8.0e-5 if is_animal else 4.8e-5
    enc_lr = 9.5e-5 if is_animal else 8.5e-5
    opt_g = torch.optim.AdamW(
        [{"params": dec_params, "lr": dec_lr}, {"params": other_params, "lr": enc_lr}],
        betas=(0.8, 0.99),
        eps=1e-9,
        weight_decay=0.0,
    )
    opt_d = torch.optim.AdamW([p for p in net_d.parameters() if p.requires_grad], lr=8.0e-5, betas=(0.8, 0.99), eps=1e-9, weight_decay=0.0)

    # True cropped-audio epoch schedule (`segment_frames = 36` = `0.36s` crop per item in batch):
    # v8 ran ~57 real-audio epochs unfrozen (overtrained) vs <4 real-audio epochs (underfit).
    # Lock to ~13.5 real-audio epochs (20.0 for non-phonetic animal) so timbre is locked without memorization!
    batch_size = min(4, max(2, len(cached_items)))
    slice_sec = float(segment_frames * HOP_LENGTH) / float(SAMPLE_RATE)  # 0.36s
    corpus_sec = max(8.0, float(sum(int(it["wave"].numel()) for it in cached_items)) / float(SAMPLE_RATE))
    audio_per_step_sec = float(batch_size) * slice_sec
    req_steps = max(1, int(total_steps))
    if is_animal:
        target_audio_epochs = 20.0
        auto_steps = max(200, min(320, int(round(target_audio_epochs * corpus_sec / audio_per_step_sec))))
    else:
        target_audio_epochs = 13.5
        auto_steps = max(240, min(600, int(round(target_audio_epochs * corpus_sec / audio_per_step_sec))))
    eff_steps = req_steps if int(total_steps) != 550 else auto_steps
    real_audio_epochs = (eff_steps * audio_per_step_sec) / corpus_sec

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, eff_steps), eta_min=1.5e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, eff_steps), eta_min=1.5e-5)

    ema_decay = 0.965
    ema_sd = {k: v.detach().float().clone() for k, v in net_g.state_dict().items() if not k.startswith("enc_q.")}

    train_pool = list(cached_items)
    rng = np.random.default_rng(42)
    net_g.train()
    net_d.train()

    use_anchor = (not is_animal) and (v_prof.delivery_mode == "spoken")
    last_mel_loss = 0.0
    for step in range(eff_steps):
        idxs = rng.choice(len(train_pool), size=batch_size, replace=(len(train_pool) < batch_size))
        batch = [train_pool[int(i)] for i in idxs]
        # Inject silent rest anchor on 12% of batches so generator learns zero-noise rests
        if step % 8 == 7:
            batch[-1] = mute_item
        max_t = max(int(it["frames"].item()) for it in batch)
        max_w = max_t * HOP_LENGTH

        phone_b = torch.zeros(batch_size, max_t, 768, device=device)
        pitch_b = torch.zeros(batch_size, max_t, dtype=torch.long, device=device)
        pitchf_b = torch.zeros(batch_size, max_t, device=device)
        spec_b = torch.zeros(batch_size, 1025, max_t, device=device)
        wave_b = torch.zeros(batch_size, 1, max_w, device=device)
        lengths_b = torch.zeros(batch_size, dtype=torch.long, device=device)
        sid_b = torch.zeros(batch_size, dtype=torch.long, device=device)

        for bi, it in enumerate(batch):
            tl = int(it["frames"].item())
            wl = tl * HOP_LENGTH
            phone_b[bi, :tl] = it["phone"].to(device)
            pitch_b[bi, :tl] = it["pitch"].to(device)
            pitchf_b[bi, :tl] = it["pitchf"].to(device)
            spec_b[bi, :, :tl] = it["spec"].to(device)
            wave_b[bi, 0, :wl] = it["wave"][:wl].to(device)
            lengths_b[bi] = tl

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            y_hat, ids_slice, _, (_, z_p, m_p, logs_p, _, logs_q) = net_g(
                phone_b, lengths_b, pitch_b, pitchf_b, spec_b, lengths_b, sid_b
            )
            y_real = _slice_segments(wave_b, ids_slice * HOP_LENGTH, segment_frames * HOP_LENGTH)
            y_d_r, y_d_g, _, _ = net_d(y_real, y_hat.detach())
            loss_d = _discriminator_loss(y_d_r, y_d_g)

        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(net_d.parameters(), 100.0)
        opt_d.step()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            y_d_r, y_d_g, fmap_r, fmap_g = net_d(y_real, y_hat)
            loss_fm = _feature_loss(fmap_r, fmap_g)
            loss_gen = _generator_loss(y_d_g)

        # Compute mel + short-window 512-FFT harmonic STFT + KL + singing-prior anchor in exact FP32!
        y_mel = _spec_to_mel_48k(_spectrogram_torch_48k(y_real.squeeze(1)))
        y_hat_mel = _spec_to_mel_48k(_spectrogram_torch_48k(y_hat.squeeze(1)))
        min_m = min(y_mel.size(-1), y_hat_mel.size(-1))
        loss_mel = F.l1_loss(y_mel[:, :, :min_m], y_hat_mel[:, :, :min_m]) * 45.0

        s_hi_r = torch.log(torch.clamp(_spectrogram_torch_48k(y_real.squeeze(1), n_fft=512, hop=120, win=512), min=1e-5))
        s_hi_g = torch.log(torch.clamp(_spectrogram_torch_48k(y_hat.squeeze(1), n_fft=512, hop=120, win=512), min=1e-5))
        min_h = min(s_hi_r.size(-1), s_hi_g.size(-1))
        loss_stft_hi = F.l1_loss(s_hi_r[:, :, :min_h], s_hi_g[:, :, :min_h]) * 6.0

        z_mask = _sequence_mask(lengths_b, z_p.size(2)).unsqueeze(1).float()
        loss_kl = _kl_loss(z_p.float(), logs_q.float(), m_p.float(), logs_p.float(), z_mask)

        loss_anchor = torch.tensor(0.0, device=device)
        if use_anchor:
            for k, p in net_g.named_parameters():
                if p.requires_grad and k in prior_params:
                    w_anc = 2.0e-2 if k.startswith("dec.") else 4.0e-3
                    loss_anchor = loss_anchor + w_anc * F.mse_loss(p.float(), prior_params[k].float(), reduction="sum")

        loss_g = loss_gen.float() + loss_fm.float() + loss_mel + loss_stft_hi + loss_kl + loss_anchor

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_([p for p in net_g.parameters() if p.requires_grad], 100.0)
        opt_g.step()
        sched_g.step()
        sched_d.step()

        with torch.no_grad():
            cur_sd = net_g.state_dict()
            for k, v_ema in ema_sd.items():
                v_ema.mul_(ema_decay).add_(cur_sd[k].detach().float(), alpha=1.0 - ema_decay)

        last_mel_loss = float(loss_mel.item() / 45.0)

    from safetensors.torch import save_file as _save_safetensors

    infer_sd = {k: v.detach().cpu().half().contiguous() for k, v in ema_sd.items()}
    _save_safetensors(infer_sd, str(ckpt_out), metadata={"format": "pt", "sr": str(SAMPLE_RATE), "f0": "1", "version": "v2"})

    del net_g, net_d, opt_g, opt_d, prior_params, ema_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "rvc_engine_version": RVC_ENGINE_VERSION,
        "voice_name": v_prof.voice_name,
        "voice_archetype": archetype,
        "ckpt_path": str(ckpt_out),
        "index_path": str(idx_out),
        "num_segments": len(cached_items),
        "index_frames": int(len(big_npy)),
        "trained_steps": int(eff_steps),
        "effective_epochs": round(real_audio_epochs, 1),
        "corpus_sec": round(corpus_sec, 2),
        "train_f0_p90_hz": train_f0_p90,
        "train_f0_p99_hz": train_f0_p99,
        "final_mel_l1": round(last_mel_loss, 4),
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
        "ingest": ingest_info,
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# High-Definition 48 kHz RVC v2 Singing / Rap / Creature / Animal Inference
# ---------------------------------------------------------------------------


def _find_silence_valley_cuts_48k(mono_np: np.ndarray, target_chunk_sec: float = 24.0, search_sec: float = 6.0) -> list[tuple[int, int]]:
    """Canonical RVC/Applio silence-valley splitter: NEVER cuts or crossfades across sustained sung vowels!"""
    n = len(mono_np)
    win = int(target_chunk_sec * SAMPLE_RATE)
    if n <= int((target_chunk_sec + search_sec) * SAMPLE_RATE):
        return [(0, n)]
    q_s = int(search_sec * SAMPLE_RATE)
    frame = int(0.02 * SAMPLE_RATE)  # 20ms energy frame
    n_f = n // frame
    e_f = np.mean(mono_np[: n_f * frame].reshape(n_f, frame) ** 2, axis=1)
    e_smooth = scipy.ndimage.uniform_filter1d(e_f, size=5)

    cuts = [0]
    cur = 0
    while cur + win < n:
        c_target = cur + win
        if n - c_target < int(6.0 * SAMPLE_RATE):
            break
        f_lo = max((cur + int(8.0 * SAMPLE_RATE)) // frame, (c_target - q_s) // frame)
        f_hi = min(n_f - 2, (c_target + q_s) // frame)
        if f_hi > f_lo:
            best_f = f_lo + int(np.argmin(e_smooth[f_lo:f_hi]))
            cut_s = best_f * frame
        else:
            cut_s = c_target
        cuts.append(cut_s)
        cur = cut_s
    cuts.append(n)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


def _shape_animal_quack_articulation_48k(mono_np: np.ndarray, f0_100: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Break sustained human singing notes into crisp syllable/beat-locked 'Quack! Quack? Quack?!' articulations."""
    sr = SAMPLE_RATE
    env_hop = 480  # 10ms
    o_env = librosa.onset.onset_strength(y=mono_np, sr=sr, hop_length=env_hop)
    onsets = list(librosa.onset.onset_detect(onset_envelope=o_env, sr=sr, hop_length=env_hop, backtrack=True, wait=14))
    # Also trigger on melodic note changes (>= 1.6 st) and subdivide long held notes (> 440ms) into rhythmic quacks!
    voiced = f0_100 > 55.0
    for t in range(2, min(len(f0_100), len(o_env))):
        if voiced[t] and voiced[t - 1]:
            if abs(12.0 * math.log2(float(f0_100[t]) / float(f0_100[t - 1]))) >= 1.6:
                onsets.append(t)
    onsets = sorted(set(int(x) for x in onsets if 0 <= x < len(f0_100)))
    filtered: list[int] = []
    for o in onsets:
        if not filtered or (o - filtered[-1]) >= 14:  # >= 140ms spacing
            filtered.append(o)
    expanded: list[int] = []
    for idx, o in enumerate(filtered):
        expanded.append(o)
        nxt = filtered[idx + 1] if idx + 1 < len(filtered) else len(f0_100)
        cur = o + 32  # subdivide >460ms held vowels every 320ms into bouncy quacks
        while cur + 16 < nxt and cur < len(f0_100) and voiced[cur]:
            expanded.append(cur)
            cur += 32
    if not expanded:
        return mono_np, f0_100

    gate_100 = np.full(len(f0_100), 0.25, dtype=np.float32)
    f0_out = f0_100.copy()
    for idx, o in enumerate(expanded):
        nxt = expanded[idx + 1] if idx + 1 < len(expanded) else min(len(f0_100), o + 35)
        span = max(4, min(36, nxt - o))
        t_rel = np.arange(span, dtype=np.float32)
        # Sharp 15ms beak attack + crisp 210ms quack decay (prevents continuous nasal 'quaaaaaaa' kazoo!)
        q_env = np.minimum(1.0, (t_rel + 1.0) / 1.5) * (0.20 + 0.80 * np.exp(-t_rel / 16.0))
        end_t = min(len(gate_100), o + span)
        gate_100[o:end_t] = np.maximum(gate_100[o:end_t], q_env[: end_t - o])
        # Subtle comical '+1.1 st' upward 'quack?!' pitch inflection at phrase endings
        is_phrase_end = (nxt - o >= 28) or (end_t < len(voiced) and not np.any(voiced[end_t : min(len(voiced), end_t + 10)]))
        if is_phrase_end and span >= 10:
            tail_n = min(6, span // 2)
            sl = slice(end_t - tail_n, end_t)
            scoop = 2.0 ** (np.linspace(0.0, 1.1, tail_n, dtype=np.float32) / 12.0)
            f0_out[sl] = np.where(f0_out[sl] > 55.0, f0_out[sl] * scoop, 0.0)

    gate_48k = F.interpolate(torch.from_numpy(gate_100)[None, None], size=len(mono_np), mode="linear", align_corners=False)[0, 0].numpy()
    return (mono_np * gate_48k).astype(np.float32), f0_out


@torch.inference_mode()
def convert_vocal_stem_rvc_v2_48k(
    dry_vocal_48k_or_44k: torch.Tensor,
    sr_in: int,
    v_prof: VoiceProfileV2,
    semitone_shift: int,
    device: torch.device,
    *,
    index_rate: float | None = None,
    protect: float | None = None,
    rms_mix_rate: float | None = None,
    continuous_pitch_emb: bool = True,
    total_train_steps: int = 550,
    delivery_style: str = "sung",
) -> torch.Tensor:
    """Convert a vocal stem `(2, T_in)` into `v_prof` at native 48,000 Hz using silence-valley RVC v2 + adaptive FAISS."""
    import torchaudio.functional as TAF

    meta = ensure_rvc_v2_voice_trained(v_prof, device=device, total_steps=total_train_steps)
    base = ensure_rvc_base_models()
    archetype = getattr(v_prof, "voice_archetype", meta.get("voice_archetype", "human"))

    # Archetype- & delivery-optimal RVC hyperparameters (zero user knob-guessing required!)
    if archetype == "animal_nonphonetic":
        eff_index = 0.94 if index_rate is None else float(index_rate)
        eff_protect = 0.50 if protect is None else float(protect)  # 0.50 = OFF so zero human sibilants leak!
        eff_rms_mix = 0.08 if rms_mix_rate is None else float(rms_mix_rate)
    elif delivery_style == "rap":
        eff_index = 0.52 if index_rate is None else float(index_rate)
        eff_protect = 0.42 if protect is None else float(protect)  # crisp /p, t, k, s/ plosive attacks
        eff_rms_mix = 0.15 if rms_mix_rate is None else float(rms_mix_rate)
    elif archetype == "creature_phonetic":
        eff_index = 0.48 if index_rate is None else float(index_rate)
        eff_protect = 0.33 if protect is None else float(protect)
        eff_rms_mix = 0.25 if rms_mix_rate is None else float(rms_mix_rate)
    else:
        eff_index = 0.38 if index_rate is None else float(index_rate)
        eff_protect = 0.33 if protect is None else float(protect)
        eff_rms_mix = 0.25 if rms_mix_rate is None else float(rms_mix_rate)

    wav_in = dry_vocal_48k_or_44k.detach().float()
    mono_in = 0.5 * (wav_in[0] + wav_in[1]) if wav_in.dim() == 2 else wav_in
    mono_48k = TAF.resample(mono_in.unsqueeze(0), sr_in, SAMPLE_RATE)[0] if sr_in != SAMPLE_RATE else mono_in
    n_48 = mono_48k.shape[0]
    if float(torch.sqrt(mono_48k.pow(2).mean() + 1e-12).item()) < 0.0015:
        return torch.zeros((2, n_48), dtype=torch.float32)

    ckpt_p = Path(meta["ckpt_path"])
    if ckpt_p.suffix == ".safetensors":
        from safetensors.torch import load_file as _load_safetensors

        raw_w = _load_safetensors(str(ckpt_p), device="cpu")
    else:
        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
        raw_w = ck["weight"] if isinstance(ck, dict) and "weight" in ck else ck
    net_g = SynthesizerTrnMs768NSFsid(segment_size=36, sr=SAMPLE_RATE)
    if not any(k.startswith("enc_q.") for k in raw_w) and hasattr(net_g, "enc_q"):
        del net_g.enc_q
    net_g.load_state_dict({k: v.float() for k, v in raw_w.items()}, strict=True)
    net_g = net_g.eval().to(device)

    index = faiss.read_index(meta["index_path"]) if (faiss is not None and eff_index > 0.01 and Path(meta["index_path"]).is_file()) else None
    big_npy = index.reconstruct_n(0, index.ntotal) if index is not None else None

    cv_ext = ContentVec768Extractor(base["contentvec_dir"], device=device)
    rmvpe = _load_rmvpe(base["rmvpe"], device=device)

    fcpe_model = None
    try:
        import torchfcpe

        fcpe_model = torchfcpe.spawn_bundled_infer_model(device=str(device))
    except Exception:
        fcpe_model = None

    mono_np = mono_48k.cpu().numpy().astype(np.float32)
    pitch_mult = 2.0 ** (float(semitone_shift) / 12.0)

    # 1. Global 16 kHz 48 Hz HPF + Global F0 + Duet Viterbi Guard (zero chunk-boundary F0 desync!)
    w16_full_raw = TAF.resample(mono_48k.to(device).unsqueeze(0), SAMPLE_RATE, 16000)[0].cpu().numpy()
    w16_full = _hp48_16k(w16_full_raw)
    f0_raw_full, poly_mask_full = extract_rmvpe_with_duet_guard(rmvpe, w16_full, thred=0.03)
    f0_fcpe_full = None
    if fcpe_model is not None:
        w16_t_full = torch.from_numpy(w16_full).to(device)
        # Process FCPE in 45s slices if track > 60s to keep peak VRAM tiny
        fc_parts = []
        fc_win = 45 * 16000
        for s_fc in range(0, len(w16_t_full), fc_win):
            sub_fc = w16_t_full[s_fc : s_fc + fc_win]
            tgt_l = min(len(f0_raw_full) - len(fc_parts), max(1, int(round(len(sub_fc) / 160.0))))
            if tgt_l <= 0:
                break
            fc_p = (
                fcpe_model.infer(
                    sub_fc.view(1, -1, 1),
                    sr=16000,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                    f0_min=50.0,
                    f0_max=1100.0,
                    interp_uv=False,
                    output_interp_target_length=tgt_l,
                )[0, :, 0]
                .cpu()
                .numpy()
            )
            fc_parts.extend(fc_p.tolist())
        f0_fcpe_full = np.asarray(fc_parts[: len(f0_raw_full)], dtype=np.float32)
        if len(f0_fcpe_full) < len(f0_raw_full):
            f0_fcpe_full = np.pad(f0_fcpe_full, (0, len(f0_raw_full) - len(f0_fcpe_full)))

    f0_clean_full = sanitize_singing_f0_hz(
        f0_raw_full,
        f0_fcpe_fallback=f0_fcpe_full,
        wav_16k=w16_full,
        delivery_style=("animal" if archetype == "animal_nonphonetic" else delivery_style),
    )
    f0_shifted_full = np.where(f0_clean_full > 45.0, f0_clean_full * pitch_mult, 0.0).astype(np.float32)

    if archetype == "animal_nonphonetic":
        mono_np, f0_shifted_full = _shape_animal_quack_articulation_48k(mono_np, f0_shifted_full)
        w16_full = _hp48_16k(TAF.resample(torch.from_numpy(mono_np).to(device).unsqueeze(0), SAMPLE_RATE, 16000)[0].cpu().numpy())

    # Pre-bridge consonant protection mask (`20ms` smoothed around raw unbridged `f0_raw_full > 45 Hz`)
    raw_voiced_100 = scipy.ndimage.gaussian_filter1d((f0_raw_full > 45.0).astype(np.float32), sigma=1.0)
    f0_anchor_hz = float(meta.get("train_f0_p90_hz", v_prof.p90_f0_hz or 290.0))
    use_spoken_taper = (archetype == "human") and (v_prof.delivery_mode == "spoken") and (delivery_style != "rap")

    # 2. Silence-valley chunking (`24s +- 6s`, `1.0s` real neighboring audio `t_pad` -> ZERO mid-vowel crossfades!)
    spans = _find_silence_valley_cuts_48k(mono_np, target_chunk_sec=24.0, search_sec=6.0)
    t_pad_48 = SAMPLE_RATE  # 1.0s @ 48kHz = 48,000 samples (exact multiple of 480!)
    out_48k = np.zeros(n_48, dtype=np.float32)
    splice_48 = int(0.015 * SAMPLE_RATE)  # 15ms micro-splice strictly inside silence valley

    for s_idx, (s48, e48) in enumerate(spans):
        pad_l = min(t_pad_48, s48)
        pad_r = min(t_pad_48, n_48 - e48)
        ext_s48 = s48 - pad_l
        ext_e48 = e48 + pad_r
        chunk_48 = mono_np[ext_s48:ext_e48]
        # Reflect-pad only at absolute track start/end if pad_l/pad_r < t_pad_48
        miss_l = t_pad_48 - pad_l
        miss_r = t_pad_48 - pad_r
        if miss_l > 0 or miss_r > 0:
            chunk_48 = np.pad(chunk_48, (miss_l, miss_r), mode="constant")

        s16 = (ext_s48 * 16000) // SAMPLE_RATE
        e16 = (ext_e48 * 16000) // SAMPLE_RATE
        chunk_16 = w16_full[s16:e16]
        if miss_l > 0 or miss_r > 0:
            chunk_16 = np.pad(chunk_16, ((miss_l * 16000) // SAMPLE_RATE, (miss_r * 16000) // SAMPLE_RATE), mode="constant")

        f_s100 = ext_s48 // HOP_LENGTH
        f_e100 = ext_e48 // HOP_LENGTH
        f0_sub = f0_shifted_full[min(len(f0_shifted_full), f_s100) : min(len(f0_shifted_full), f_e100)]
        rv_sub = raw_voiced_100[min(len(raw_voiced_100), f_s100) : min(len(raw_voiced_100), f_e100)]
        poly_sub = poly_mask_full[min(len(poly_mask_full), f_s100) : min(len(poly_mask_full), f_e100)]
        pad_f_l = miss_l // HOP_LENGTH
        pad_f_r = miss_r // HOP_LENGTH
        if pad_f_l > 0 or pad_f_r > 0:
            f0_sub = np.pad(f0_sub, (pad_f_l, pad_f_r), mode="constant")
            rv_sub = np.pad(rv_sub, (pad_f_l, pad_f_r), mode="constant")
            poly_sub = np.pad(poly_sub, (pad_f_l, pad_f_r), mode="constant")

        w16_t = torch.from_numpy(chunk_16).float().to(device)
        feats = cv_ext.extract(w16_t)  # (T_50, 768) single unsplit pass!
        feats0 = feats.clone()

        if index is not None and big_npy is not None and index.ntotal >= 4:
            npy = feats.cpu().numpy().astype(np.float32)
            k_nn = min(8, index.ntotal)
            score, ix = index.search(npy, k=k_nn)
            weight = np.square(1.0 / np.maximum(score, 1e-6))
            weight /= np.sum(weight, axis=1, keepdims=True)
            retrieved = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            ret_t = torch.from_numpy(retrieved).to(device).float()

            # Restore k-NN L2 norm so averaging 8 neighbors never shrinks activation energy by 32-36%!
            q_norm = torch.norm(feats, dim=-1, keepdim=True).clamp_min(1e-6)
            r_norm = torch.norm(ret_t, dim=-1, keepdim=True).clamp_min(1e-6)
            ret_t = ret_t * torch.clamp(q_norm / r_norm, min=0.92, max=1.15)

            n50 = feats.shape[0]
            f0_50 = torch.from_numpy(f0_sub[::2][:n50]).to(device)
            if f0_50.shape[0] < n50:
                f0_50 = F.pad(f0_50, (0, n50 - f0_50.shape[0]))
            poly_50 = torch.from_numpy(poly_sub[::2][:n50]).to(device)
            if poly_50.shape[0] < n50:
                poly_50 = F.pad(poly_50, (0, n50 - poly_50.shape[0]))

            if archetype == "animal_nonphonetic":
                dyn_irate = torch.full((n50, 1), eff_index, device=device)
            else:
                cos_sim = F.cosine_similarity(feats, ret_t, dim=-1)
                cos_gate = torch.clamp((cos_sim - 0.20) / 0.35, 0.20, 1.0)
                pitch_taper = (
                    1.0 - 0.78 * torch.clamp((f0_50 - f0_anchor_hz) / 130.0, 0.0, 1.0)
                    if use_spoken_taper
                    else torch.ones_like(f0_50)
                )
                duet_soften = 1.0 - 0.65 * poly_50
                dyn_irate = (eff_index * cos_gate * pitch_taper * duet_soften).unsqueeze(-1)
            feats = dyn_irate * ret_t + (1.0 - dyn_irate) * feats

        feats_100 = F.interpolate(feats.transpose(0, 1).unsqueeze(0), scale_factor=2.0, mode="nearest")[0].transpose(0, 1)
        feats0_100 = F.interpolate(feats0.transpose(0, 1).unsqueeze(0), scale_factor=2.0, mode="nearest")[0].transpose(0, 1)

        p_len = min(feats_100.shape[0], len(f0_sub), len(chunk_48) // HOP_LENGTH)
        feats_100 = feats_100[:p_len]
        feats0_100 = feats0_100[:p_len]
        f0_t = torch.from_numpy(f0_sub[:p_len]).to(device)
        pitch_t = f0_to_coarse_rvc(f0_t)

        if eff_protect < 0.5:
            rv_t = torch.from_numpy(rv_sub[:p_len]).to(device)
            poly_t = torch.from_numpy(poly_sub[:p_len]).to(device)
            eff_prot_frame = eff_protect + (0.45 - eff_protect) * poly_t
            w_prot = torch.clamp(eff_prot_frame + (1.0 - eff_prot_frame) * rv_t, min=eff_protect, max=1.0).unsqueeze(-1)
            feats_100 = feats_100 * w_prot + feats0_100 * (1.0 - w_prot)

        audio_pad = (
            net_g.infer(
                feats_100.unsqueeze(0),
                torch.tensor([p_len], dtype=torch.long, device=device),
                pitch_t.unsqueeze(0),
                f0_t.unsqueeze(0),
                torch.zeros(1, dtype=torch.long, device=device),
                continuous_pitch_emb=continuous_pitch_emb,
            )[0, 0]
            .cpu()
            .numpy()
        )
        want_len = e48 - s48
        gen_chunk = audio_pad[t_pad_48 : t_pad_48 + want_len]
        if len(gen_chunk) < want_len:
            gen_chunk = np.pad(gen_chunk, (0, want_len - len(gen_chunk)))

        if s_idx > 0 and splice_48 > 0 and s48 >= splice_48 and want_len > 2 * splice_48:
            # Tiny 15ms splice strictly inside the silence valley
            prev_tail = audio_pad[t_pad_48 - splice_48 : t_pad_48]
            if len(prev_tail) == splice_48:
                w_sp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, splice_48, dtype=np.float32)))
                out_48k[s48 - splice_48 : s48] = (1.0 - w_sp) * out_48k[s48 - splice_48 : s48] + w_sp * prev_tail
        out_48k[s48:e48] = gen_chunk

    del net_g, cv_ext, rmvpe, fcpe_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Canonical macro-phrase RMS envelope blend (`0.5s` win / `0.25s` hop -> preserves natural vibrato & formants!)
    if eff_rms_mix < 0.99 and n_48 >= SAMPLE_RATE // 2:
        win_r = SAMPLE_RATE // 2
        hop_r = SAMPLE_RATE // 4
        rms1 = librosa.feature.rms(y=mono_np, frame_length=win_r, hop_length=hop_r)[0]
        rms2 = librosa.feature.rms(y=out_48k, frame_length=win_r, hop_length=hop_r)[0]
        r1 = F.interpolate(torch.from_numpy(rms1)[None, None], size=n_48, mode="linear", align_corners=True)[0, 0].numpy()
        r2 = F.interpolate(torch.from_numpy(np.maximum(rms2, 1e-4))[None, None], size=n_48, mode="linear", align_corners=True)[0, 0].numpy()
        env_scale = np.power(np.maximum(r1, 1e-5), 1.0 - eff_rms_mix) * np.power(r2, eff_rms_mix - 1.0)
        out_48k = (out_48k * np.clip(env_scale, 0.0, 2.8)).astype(np.float32)

    # Subtle 38 Hz purr-flutter shimmer on sustained vowels (>= 280ms) for `creature_phonetic` (creature_ref alien kitten!)
    if archetype == "creature_phonetic":
        sust_100 = scipy.ndimage.binary_opening(f0_shifted_full > 260.0, structure=np.ones(28, dtype=bool)).astype(np.float32)
        sust_100 = scipy.ndimage.gaussian_filter1d(sust_100, sigma=4.0)
        sust_48k = F.interpolate(torch.from_numpy(sust_100)[None, None], size=n_48, mode="linear", align_corners=False)[0, 0].numpy()
        t_sec = np.arange(n_48, dtype=np.float32) / float(SAMPLE_RATE)
        purr_mod = 1.0 + 0.065 * sust_48k * np.sin(2.0 * np.pi * 38.0 * t_sec)
        out_48k = (out_48k * purr_mod).astype(np.float32)

    conv_mono = torch.from_numpy(out_48k)
    rms_src = float(torch.sqrt(mono_48k.pow(2).mean() + 1e-12).item())
    active = mono_48k.pow(2) > (1e-3 * rms_src * rms_src)
    if active.any():
        ro = torch.sqrt(mono_48k[active].pow(2).mean() + 1e-12)
        rc = torch.sqrt(conv_mono[active].pow(2).mean() + 1e-12)
        conv_mono = conv_mono * torch.clamp(0.98 * ro / rc, 0.35, 2.8)
    # Gentle -50 dB noise-floor gate (never clips quiet -38 dB humming tails!)
    env = torch.sqrt(F.avg_pool1d(mono_48k.pow(2)[None, None], kernel_size=2400, stride=480, padding=1200) + 1e-12)
    gate = F.interpolate(torch.clamp(env / max(rms_src * 0.0032, 1e-6), 0.0, 1.0), size=n_48, mode="linear", align_corners=False)[0, 0]
    conv_mono = conv_mono * gate
    return torch.stack([conv_mono, conv_mono], dim=0)
