"""Audio quality and spectral diagnostics scorer (`golden_ear.py`).

Computes high-frequency noise-floor clearance, stereo phase correlation (`6-14 kHz`), vocal harmonic-to-noise ratio,
and optional `audiobox-aesthetics` scores when `model.safetensors` is present locally.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from safetensors import safe_open
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchaudio.models import wavlm_base

from .paths import studio_models_dir
DEFAULT_AUDIOBOX_DIR = studio_models_dir() / "audiobox_aesthetics"
TARGET_RMS_DBFS = -18.0
TARGET_RMS_LIN = 10.0 ** (TARGET_RMS_DBFS / 20.0)  # 0.12589254


@dataclass
class YodelMetrics:
    voiced_ratio: float
    median_f0_hz: float
    f0_range_semitones: float
    mean_voiced_hnr_db: float
    register_flip_count: int
    flip_rate_per_min: float
    mean_flip_semitones: float
    yodel_clarity_score: float  # [0.0, 1.0]


@dataclass
class Physics48kMetrics:
    sample_rate: int
    duration_sec: float
    sim_bands_mean: float
    wall_of_sound_pct: float
    floor25_db: float
    floor50_db: float
    brush75_pct: float
    hf_pocket_db: float
    zero_gap_pct: float
    hf_quiet_jump_db: float
    ghost_corr_5_9k: float
    quiet_sfm_5_9k: float
    ew_icc_6_14k: float
    audible_antiphase_pct: float


@dataclass
class AudioboxScores:
    PQ: float  # Production Quality
    CU: float  # Content Usefulness
    CE: float  # Content Enjoyment
    PC: float  # Production Complexity


@dataclass
class GoldenEarReport:
    path: str
    ges: float
    passed_hard_gate: bool
    reject_reasons: list[str]
    neural_musicality_subscore: float
    audiobox: AudioboxScores
    physics: Physics48kMetrics
    yodel: YodelMetrics

    def to_dict(self) -> dict:
        return asdict(self)


def load_audio_stereo_48k(path: str | Path, target_sr: int = 48_000) -> tuple[torch.Tensor, int]:
    """Decode WAV/FLAC/MP3/OGG into `(2, N)` float32 tensor at `target_sr` without playing audio."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())  # (C, N)
    except Exception:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "2", "-ar", str(target_sr), "-f", "f32le", "-"]
        )
        arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        return torch.from_numpy(arr.T.copy()), target_sr

    if wav.shape[0] == 1:
        wav = wav.expand(2, -1).clone()
    elif wav.shape[0] > 2:
        wav = wav[:2].clone()

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.contiguous(), target_sr


class NativeAudioboxAesthetics(nn.Module):
    """Zero-dependency `torchaudio.models.wavlm_base` loader (`strict=True`) for `facebook/audiobox-aesthetics`."""

    AXES = ("PQ", "CU", "CE", "PC")

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_AUDIOBOX_DIR,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        ckpt_dir = Path(checkpoint_dir)
        cfg_path = ckpt_dir / "config.json"
        st_path = ckpt_dir / "model.safetensors"
        if not st_path.is_file():
            # Fallback to local HuggingFace cache if needed
            hf_glob = sorted(
                Path.home().glob(".cache/huggingface/hub/models--facebook--audiobox-aesthetics/snapshots/*/model.safetensors")
            )
            if not hf_glob:
                raise FileNotFoundError(f"Audiobox Aesthetics weights not found at {st_path}")
            st_path = hf_glob[-1]
            cfg_path = st_path.with_name("config.json")

        self.config = json.loads(cfg_path.read_text())
        self.target_transform: dict[str, dict[str, float]] = self.config["target_transform"]
        self.normalize_embed: bool = bool(self.config.get("normalize_embed", True))

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            ab_sd = {k: f.get_tensor(k) for k in f.keys()}

        self.wavlm = wavlm_base()
        # Fairseq WavLM Base Post-LN uses layer_norm_first=False in transformer blocks and post-pos-conv LN
        self.wavlm.encoder.transformer.layer_norm_first = False
        for layer in self.wavlm.encoder.transformer.layers:
            layer.layer_norm_first = False

        mapped_wavlm = self._map_wavlm_weights(ab_sd)
        self.wavlm.load_state_dict(mapped_wavlm, strict=True)

        self.layer_weights = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        for axis in self.AXES:
            self.layer_weights[axis] = nn.Parameter(ab_sd[f"layer_weights.{axis}"].float(), requires_grad=False)
            mlp = nn.Sequential(
                nn.Linear(768, 768),
                nn.LayerNorm(768),
                nn.GELU(),
                nn.Linear(768, 768),
                nn.LayerNorm(768),
                nn.GELU(),
                nn.Linear(768, 768),
                nn.LayerNorm(768),
                nn.GELU(),
                nn.Linear(768, 768),
                nn.LayerNorm(768),
                nn.GELU(),
                nn.Linear(768, 1),
            )
            head_sd = {
                k.removeprefix(f"proj_layer.{axis}."): v.float()
                for k, v in ab_sd.items()
                if k.startswith(f"proj_layer.{axis}.")
            }
            mlp.load_state_dict(head_sd, strict=True)
            self.heads[axis] = mlp

        self.device_obj = torch.device(device)
        self.to(self.device_obj)
        self.eval()
        self.requires_grad_(False)

    @staticmethod
    def _map_wavlm_weights(ab_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mapped: dict[str, torch.Tensor] = {}
        for i in range(7):
            mapped[f"feature_extractor.conv_layers.{i}.conv.weight"] = ab_sd[
                f"wavlm_model.feature_extractor.conv_layers.{i}.0.weight"
            ].float()
        mapped["feature_extractor.conv_layers.0.layer_norm.weight"] = ab_sd[
            "wavlm_model.feature_extractor.conv_layers.0.2.weight"
        ].float()
        mapped["feature_extractor.conv_layers.0.layer_norm.bias"] = ab_sd[
            "wavlm_model.feature_extractor.conv_layers.0.2.bias"
        ].float()

        mapped["encoder.feature_projection.layer_norm.weight"] = ab_sd["wavlm_model.layer_norm.weight"].float()
        mapped["encoder.feature_projection.layer_norm.bias"] = ab_sd["wavlm_model.layer_norm.bias"].float()
        mapped["encoder.feature_projection.projection.weight"] = ab_sd["wavlm_model.post_extract_proj.weight"].float()
        mapped["encoder.feature_projection.projection.bias"] = ab_sd["wavlm_model.post_extract_proj.bias"].float()

        mapped["encoder.transformer.pos_conv_embed.conv.bias"] = ab_sd["wavlm_model.encoder.pos_conv.0.bias"].float()
        mapped["encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original0"] = ab_sd[
            "wavlm_model.encoder.pos_conv.0.weight_g"
        ].float()
        mapped["encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original1"] = ab_sd[
            "wavlm_model.encoder.pos_conv.0.weight_v"
        ].float()
        mapped["encoder.transformer.layer_norm.weight"] = ab_sd["wavlm_model.encoder.layer_norm.weight"].float()
        mapped["encoder.transformer.layer_norm.bias"] = ab_sd["wavlm_model.encoder.layer_norm.bias"].float()

        for l_idx in range(12):
            p_ab = f"wavlm_model.encoder.layers.{l_idx}"
            p_ta = f"encoder.transformer.layers.{l_idx}"
            mapped[f"{p_ta}.attention.attention.in_proj_weight"] = torch.cat(
                [ab_sd[f"{p_ab}.self_attn.{proj}_proj.weight"].float() for proj in ("q", "k", "v")], dim=0
            )
            mapped[f"{p_ta}.attention.attention.in_proj_bias"] = torch.cat(
                [ab_sd[f"{p_ab}.self_attn.{proj}_proj.bias"].float() for proj in ("q", "k", "v")], dim=0
            )
            mapped[f"{p_ta}.attention.attention.out_proj.weight"] = ab_sd[
                f"{p_ab}.self_attn.out_proj.weight"
            ].float()
            mapped[f"{p_ta}.attention.attention.out_proj.bias"] = ab_sd[f"{p_ab}.self_attn.out_proj.bias"].float()
            mapped[f"{p_ta}.attention.gru_rel_pos_const"] = ab_sd[f"{p_ab}.self_attn.grep_a"].float()
            mapped[f"{p_ta}.attention.gru_rel_pos_linear.weight"] = ab_sd[
                f"{p_ab}.self_attn.grep_linear.weight"
            ].float()
            mapped[f"{p_ta}.attention.gru_rel_pos_linear.bias"] = ab_sd[f"{p_ab}.self_attn.grep_linear.bias"].float()
            rel_key = f"{p_ab}.self_attn.relative_attention_bias.weight"
            if rel_key in ab_sd:
                mapped[f"{p_ta}.attention.rel_attn_embed.weight"] = ab_sd[rel_key].float()
            mapped[f"{p_ta}.layer_norm.weight"] = ab_sd[f"{p_ab}.self_attn_layer_norm.weight"].float()
            mapped[f"{p_ta}.layer_norm.bias"] = ab_sd[f"{p_ab}.self_attn_layer_norm.bias"].float()
            mapped[f"{p_ta}.feed_forward.intermediate_dense.weight"] = ab_sd[f"{p_ab}.fc1.weight"].float()
            mapped[f"{p_ta}.feed_forward.intermediate_dense.bias"] = ab_sd[f"{p_ab}.fc1.bias"].float()
            mapped[f"{p_ta}.feed_forward.output_dense.weight"] = ab_sd[f"{p_ab}.fc2.weight"].float()
            mapped[f"{p_ta}.feed_forward.output_dense.bias"] = ab_sd[f"{p_ab}.fc2.bias"].float()
            mapped[f"{p_ta}.final_layer_norm.weight"] = ab_sd[f"{p_ab}.final_layer_norm.weight"].float()
            mapped[f"{p_ta}.final_layer_norm.bias"] = ab_sd[f"{p_ab}.final_layer_norm.bias"].float()
        return mapped

    @torch.inference_mode()
    def score_waveform(
        self,
        wav_stereo: torch.Tensor,
        sr: int = 48_000,
        window_sec: float = 10.0,
        anchor_fracs: Sequence[float] = (0.20, 0.50, 0.80),
    ) -> AudioboxScores:
        """Evaluate 3 representative 10s windows (20%, 50%, 80% of song) at 16 kHz mono."""
        mono = wav_stereo.mean(dim=0, keepdim=True) if wav_stereo.ndim == 2 else wav_stereo.unsqueeze(0)
        mono16 = torchaudio.functional.resample(mono, sr, 16_000)[0]
        # Normalize to -18 dBFS RMS so WavLM PQ/CE/CU never reward louder/brickwalled candidates over dynamic ones!
        rms16 = torch.sqrt(torch.mean(mono16.square()) + 1e-24)
        mono16 = mono16 * (TARGET_RMS_LIN / rms16)
        total = mono16.shape[0]
        win_len = int(round(16_000 * window_sec))

        if total <= win_len:
            pad = max(0, 16_000 - total)
            batch = F.pad(mono16, (0, pad)).unsqueeze(0).to(self.device_obj)
        else:
            # Dense 5-window coverage (12%, 31%, 50%, 69%, 88%) catches mid-song/outro collapses cleanly
            use_fracs = (0.12, 0.31, 0.50, 0.69, 0.88) if tuple(anchor_fracs) == (0.20, 0.50, 0.80) else anchor_fracs
            crops = []
            for frac in use_fracs:
                center = int(total * frac)
                start = max(0, min(center - win_len // 2, total - win_len))
                crops.append(mono16[start : start + win_len])
            batch = torch.stack(crops, dim=0).to(self.device_obj)

        feats, _ = self.wavlm.feature_extractor(batch, None)
        x_proj, _ = self.wavlm.encoder._preprocess(feats, None)
        x0 = x_proj + self.wavlm.encoder.transformer.pos_conv_embed(x_proj)

        layers_out = [x0]
        pos_bias = None
        curr = x0
        for layer in self.wavlm.encoder.transformer.layers:
            curr, pos_bias = layer(curr, None, position_bias=pos_bias)
            layers_out.append(curr)
        layers_out[-1] = self.wavlm.encoder.transformer.layer_norm(layers_out[-1])

        # Shape: (13, B, T, 768)
        stacked = torch.stack(layers_out, dim=0)
        norm_stacked = F.normalize(stacked, dim=-1) if self.normalize_embed else stacked

        out: dict[str, float] = {}
        for axis in self.AXES:
            w = F.softmax(self.layer_weights[axis], dim=0).view(13, 1, 1, 1)
            emb = (norm_stacked * w).sum(dim=0).mean(dim=1)  # (B, 768)
            if self.normalize_embed:
                emb = F.normalize(emb, dim=-1)
            raw_pred = self.heads[axis](emb).squeeze(-1)
            scaled = raw_pred * self.target_transform[axis]["std"] + self.target_transform[axis]["mean"]
            if scaled.numel() >= 3 and axis in ("PQ", "CE", "CU"):
                # Combine mean + worst-window anchor so a mid-song glitch/collapse cannot hide behind good intro/outro!
                val = 0.72 * float(scaled.mean().item()) + 0.28 * float(scaled.min().item())
            else:
                val = float(scaled.mean().item())
            out[axis] = round(val, 4)

        return AudioboxScores(PQ=out["PQ"], CU=out["CU"], CE=out["CE"], PC=out["PC"])


def _sliding_median_1d(x: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    """Reflect-padded exact 1D sliding median on a 2D `[F, T]` tensor."""
    pad = k // 2
    if dim == 0:
        p = F.pad(x.unsqueeze(0).unsqueeze(0), (0, 0, pad, pad), mode="reflect").squeeze(0).squeeze(0)
        return p.unfold(0, k, 1).median(dim=-1).values
    p = F.pad(x.unsqueeze(0).unsqueeze(0), (pad, pad, 0, 0), mode="reflect").squeeze(0).squeeze(0)
    return p.unfold(1, k, 1).median(dim=-1).values


@torch.inference_mode()
def compute_48k_physics(wav_stereo: torch.Tensor, sr: int = 48_000) -> Physics48kMetrics:
    """Compute 48 kHz sub-band physics on `-18.0 dBFS` RMS-normalized stereo audio."""
    if sr != 48_000:
        wav_stereo = torchaudio.functional.resample(wav_stereo, sr, 48_000)
        sr = 48_000

    rms = torch.sqrt(torch.mean(wav_stereo.square()) + 1e-24)
    x = wav_stereo * (TARGET_RMS_LIN / rms)

    n_fft = 2048
    hop = 480  # 10.0 ms hop @ 48 kHz
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    z_stft = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    # Normalize STFT magnitude by window sum so bin dB matches physical dBFS scale (-99.8 dB on Gold)
    win_norm = float(win.sum().item())
    z_l = z_stft[0] / win_norm
    z_r = z_stft[1] / win_norm
    z_m = 0.5 * (z_l + z_r)

    mag_m = torch.abs(z_m)
    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=x.device)

    def _bin_slice(f_lo: float, f_hi: float) -> slice:
        i0 = int(torch.searchsorted(freqs, torch.tensor(f_lo, device=x.device)).item())
        i1 = int(torch.searchsorted(freqs, torch.tensor(f_hi, device=x.device)).item())
        return slice(max(0, i0), min(len(freqs), max(i0 + 1, i1)))

    # 0) 6-Sub-Band Simultaneous Activity ("Wall%" & "SimBands") at 40 ms (4-hop) resolution
    band_defs = ((35.0, 180.0), (180.0, 600.0), (600.0, 2000.0), (2000.0, 5000.0), (5000.0, 10000.0), (10000.0, 18000.0))
    band_active = []
    for f0, f1 in band_defs:
        sl = _bin_slice(f0, f1)
        bp = torch.mean(mag_m[sl].square(), dim=0)
        # Pool to 40 ms frames matching 25 Hz ACE latent rate
        n4 = (bp.numel() // 4) * 4
        if n4 >= 4:
            bp = bp[:n4].view(-1, 4).mean(dim=1)
        p90 = torch.quantile(bp, 0.90) + 1e-24
        # Active when within 24 dB of that band's own P90 AND above -82 dBFS absolute floor
        active = (bp > p90 * (10.0 ** (-24.0 / 10.0))) & (bp > 10.0 ** (-82.0 / 10.0))
        band_active.append(active.float())
    sim_bands = torch.stack(band_active, dim=0).sum(dim=0)
    sim_bands_mean = float(sim_bands.mean().item())
    wall_pct = float((sim_bands >= 5.0).float().mean().item() * 100.0)

    # 1) 2D Isotropic High-Band Spray Floor (3.5 - 15.0 kHz, k_t=13 [130ms], k_f=13 [305Hz])
    sl_spray = _bin_slice(3500.0, 15000.0)
    b_spray = _sliding_median_1d(_sliding_median_1d(mag_m[sl_spray], 13, dim=1), 13, dim=0)
    e_spray_db = 20.0 * torch.log10(torch.sqrt(torch.mean(b_spray.square(), dim=0) + 1e-24))
    floor25_db = float(torch.quantile(e_spray_db, 0.25).item())
    floor50_db = float(torch.quantile(e_spray_db, 0.50).item())
    brush75_pct = float((e_spray_db > -75.0).float().mean().item() * 100.0)

    # 2) Ghost-Brushing / Quiet-Hiss Asymmetry & High-Band Pocket Clearance
    sl_body = _bin_slice(80.0, 4000.0)
    sl_hi = _bin_slice(5000.0, 15000.0)
    p_body = torch.mean(mag_m[sl_body].square(), dim=0) + 1e-24
    p_hi = torch.mean(mag_m[sl_hi].square(), dim=0) + 1e-24

    # Exclude absolute digital-zero padding ends when computing musical quiet valleys
    non_pad = p_body > (torch.quantile(p_body, 0.90) * 1e-7)
    p_body_act = p_body[non_pad] if non_pad.sum() >= 16 else p_body
    p_hi_act = p_hi[non_pad] if non_pad.sum() >= 16 else p_hi

    q25 = torch.quantile(p_body_act, 0.25)
    q75 = torch.quantile(p_body_act, 0.75)
    q_mask = p_body_act <= q25
    l_mask = p_body_act >= q75
    ratio_q_db = 10.0 * torch.median(torch.log10(p_hi_act[q_mask] / p_body_act[q_mask]))
    ratio_l_db = 10.0 * torch.median(torch.log10(p_hi_act[l_mask] / p_body_act[l_mask]))
    hf_quiet_jump_db = float((ratio_q_db - ratio_l_db).item())

    # Spectral Flatness Correlation in 5 - 9 kHz
    sl_5_9k = _bin_slice(5000.0, 9000.0)
    pow_5_9k = mag_m[sl_5_9k].square() + 1e-24
    geo_mean = torch.exp(torch.mean(torch.log(pow_5_9k), dim=0))
    ari_mean = torch.mean(pow_5_9k, dim=0) + 1e-24
    sfm_5_9k = geo_mean / ari_mean
    log_e_5_9k = torch.log10(ari_mean)

    le_c = log_e_5_9k - log_e_5_9k.mean()
    sf_c = sfm_5_9k - sfm_5_9k.mean()
    denom = torch.sqrt(le_c.square().sum() * sf_c.square().sum()) + 1e-12
    ghost_corr = float(((le_c * sf_c).sum() / denom).item())
    quiet_sfm = float(sfm_5_9k[non_pad][q_mask].mean().item()) if non_pad.sum() >= 16 else float(sfm_5_9k.mean().item())

    # 3) High-Band Pocket Clearance (HF_Pocket_dB & ZeroGap%)
    sl_35_15k = _bin_slice(3500.0, 15000.0)
    p_pocket = torch.mean(mag_m[sl_35_15k].square(), dim=0) + 1e-24
    hf_pocket_db = float((10.0 * torch.log10(torch.quantile(p_pocket, 0.95) / (torch.quantile(p_pocket, 0.15) + 1e-24))).item())
    p90_hi = torch.quantile(p_pocket, 0.90)
    zero_gap_pct = float((p_pocket < (10.0 ** (-2.5)) * p90_hi).float().mean().item() * 100.0)

    # 4) Energy-Weighted Stereo High-Band Coherence (6 - 14 kHz)
    sl_icc = _bin_slice(6000.0, 14000.0)
    zl_i = z_l[sl_icc]
    zr_i = z_r[sl_icc]
    cross_re = (zl_i * torch.conj(zr_i)).real
    mag_prod = torch.abs(zl_i) * torch.abs(zr_i)
    ew_icc = float((cross_re.sum() / (mag_prod.sum() + 1e-24)).item())

    frame_hf_pow = torch.mean(mag_prod, dim=0)
    audible_mask = frame_hf_pow > (torch.quantile(frame_hf_pow, 0.90) * 1e-3 + 1e-20)
    if audible_mask.any():
        frame_cross = cross_re.sum(dim=0)[audible_mask]
        audible_ap_pct = float((frame_cross < 0.0).float().mean().item() * 100.0)
    else:
        audible_ap_pct = 0.0

    return Physics48kMetrics(
        sample_rate=sr,
        duration_sec=round(wav_stereo.shape[1] / sr, 3),
        sim_bands_mean=round(sim_bands_mean, 3),
        wall_of_sound_pct=round(wall_pct, 2),
        floor25_db=round(floor25_db, 2),
        floor50_db=round(floor50_db, 2),
        brush75_pct=round(brush75_pct, 2),
        hf_pocket_db=round(hf_pocket_db, 2),
        zero_gap_pct=round(zero_gap_pct, 2),
        hf_quiet_jump_db=round(hf_quiet_jump_db, 2),
        ghost_corr_5_9k=round(ghost_corr, 4),
        quiet_sfm_5_9k=round(quiet_sfm, 4),
        ew_icc_6_14k=round(ew_icc, 4),
        audible_antiphase_pct=round(audible_ap_pct, 2),
    )


@torch.inference_mode()
def detect_yodel_register_flips(
    wav_stereo: torch.Tensor,
    sr: int = 48_000,
    fmin_hz: float = 85.0,
    fmax_hz: float = 1100.0,
) -> YodelMetrics:
    """Vectorized F0 + HNR tracker detecting clean chest-to-falsetto yodel register leaps.

    Isolates the vocal-dominant Mid channel (`180 - 3800 Hz`), computes 10 ms normalized
    autocorrelation via FFT (Wiener-Khinchin) at 16 kHz, extracts sub-sample parabolic F0 + HNR,
    and counts clean glottal register flips (`>= 5.0` semitone leap across the `260 - 520 Hz`
    passaggio within `40 - 220 ms` with `HNR >= 7.5 dB`, rejecting unvoiced screaming/noise).
    """
    mid = 0.5 * (wav_stereo[0] + wav_stereo[1]) if wav_stereo.ndim == 2 else wav_stereo
    mid16 = torchaudio.functional.resample(mid.unsqueeze(0), sr, 16_000)[0]

    # Band-limit to primary vocal fundamental + 2nd/3rd harmonic region (85 - 2400 Hz) via FFT
    n_tot = mid16.numel()
    if n_tot < 3200:
        return YodelMetrics(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0)

    spec = torch.fft.rfft(mid16)
    f_grid = torch.linspace(0.0, 8000.0, spec.numel(), device=mid16.device)
    bp_mask = ((f_grid >= 80.0) & (f_grid <= 2600.0)).float()
    voc_band = torch.fft.irfft(spec * bp_mask, n=n_tot)

    win_len = 1024  # 64 ms @ 16 kHz
    hop_len = 160   # 10 ms @ 16 kHz
    if voc_band.numel() < win_len:
        return YodelMetrics(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0)

    frames = voc_band.unfold(0, win_len, hop_len)  # (T, 1024)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    win = torch.hann_window(win_len, device=mid16.device)
    fw = frames * win

    frame_rms = torch.sqrt(torch.mean(fw.square(), dim=-1) + 1e-24)
    active_gate = frame_rms > (torch.quantile(frame_rms, 0.85) * 0.08 + 1e-7)

    # Wiener-Khinchin exact linear autocorrelation via zero-padded 2048-FFT
    fft_f = torch.fft.rfft(fw, n=2048, dim=-1)
    acf = torch.fft.irfft(fft_f * torch.conj(fft_f), n=2048, dim=-1)[:, :win_len]
    # Compensate Hann-window lag taper so low-pitch lags aren't penalized vs short lags
    win_fft = torch.fft.rfft(win, n=2048)
    win_acf = torch.fft.irfft(win_fft * torch.conj(win_fft), n=2048)[:win_len].clamp(min=1e-4)
    r_norm = (acf / (acf[:, :1] + 1e-20)) / (win_acf / win_acf[0])
    r_norm = torch.clamp(r_norm, -0.999, 0.999)

    lag_min = max(2, int(16_000 / fmax_hz))   # 14 samples (~1142 Hz)
    lag_max = min(win_len - 2, int(16_000 / fmin_hz))  # 188 samples (~85 Hz)
    search = r_norm[:, lag_min : lag_max + 1]

    # Octave-error suppression: prefer shortest local peak within 88% of global max (SHS/Praat heuristic)
    max_val, max_idx = torch.max(search, dim=-1)
    is_local_peak = (search[:, 1:-1] >= search[:, :-2]) & (search[:, 1:-1] > search[:, 2:])
    strong_peak = is_local_peak & (search[:, 1:-1] >= 0.88 * max_val.unsqueeze(-1))
    has_strong = strong_peak.any(dim=-1)
    first_strong_idx = torch.argmax(strong_peak.int(), dim=-1) + 1
    chosen_rel = torch.where(has_strong, first_strong_idx, max_idx)
    chosen_lag = chosen_rel + lag_min

    row_idx = torch.arange(frames.shape[0], device=mid16.device)
    y_m1 = r_norm[row_idx, chosen_lag - 1]
    y_0 = r_norm[row_idx, chosen_lag]
    y_p1 = r_norm[row_idx, chosen_lag + 1]
    denom = (y_m1 - 2.0 * y_0 + y_p1)
    delta = torch.where(denom.abs() > 1e-6, 0.5 * (y_m1 - y_p1) / denom, torch.zeros_like(denom)).clamp(-0.5, 0.5)
    refined_lag = chosen_lag.float() + delta
    f0_hz = 16_000.0 / refined_lag

    # Harmonic-to-Noise Ratio: HNR_dB = 10 * log10(r / (1 - r))
    r_peak = y_0.clamp(1e-4, 0.995)
    hnr_db = 10.0 * torch.log10(r_peak / (1.0 - r_peak))

    voiced = active_gate & (r_peak >= 0.55) & (hnr_db >= 1.5)
    voiced_ratio = float(voiced.float().mean().item())
    if voiced.sum() < 8:
        return YodelMetrics(round(voiced_ratio, 4), 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0)

    v_f0 = f0_hz[voiced]
    v_hnr = hnr_db[voiced]
    med_f0 = float(torch.median(v_f0).item())
    f0_span_st = float((12.0 * torch.log2((torch.quantile(v_f0, 0.95) + 1e-6) / (torch.quantile(v_f0, 0.05) + 1e-6))).item())
    mean_hnr = float(v_hnr.mean().item())

    # Detect clean chest <-> falsetto register flips across 60 - 180 ms windows
    # Compare stable 50 ms median before [t-9..t-4] vs stable 50 ms median after [t+4..t+9]
    f0_np = f0_hz.cpu().numpy()
    hnr_np = hnr_db.cpu().numpy()
    v_np = voiced.cpu().numpy()
    n_f = len(f0_np)

    flips: list[float] = []
    cooldown_until = 0
    for t in range(10, n_f - 10):
        if t < cooldown_until:
            continue
        pre_v = v_np[t - 9 : t - 2]
        post_v = v_np[t + 2 : t + 9]
        if pre_v.sum() < 5 or post_v.sum() < 5:
            continue
        pre_hnr = float(np.median(hnr_np[t - 9 : t - 2][pre_v]))
        post_hnr = float(np.median(hnr_np[t + 2 : t + 9][post_v]))
        # True yodeling is pure glottal harmonic oscillation (high HNR >= 7.5 dB on both registers)
        if pre_hnr < 7.5 or post_hnr < 7.5:
            continue

        pre_f0s = f0_np[t - 9 : t - 2][pre_v]
        post_f0s = f0_np[t + 2 : t + 9][post_v]
        # Each plateau must be locally stable (< 1.8 semitone intra-plateau MAD) — rejects vibrato/glissando noise
        pre_med = float(np.median(pre_f0s))
        post_med = float(np.median(post_f0s))
        pre_spread = float(np.median(np.abs(12.0 * np.log2(pre_f0s / pre_med))))
        post_spread = float(np.median(np.abs(12.0 * np.log2(post_f0s / post_med))))
        if pre_spread > 1.8 or post_spread > 1.8:
            continue

        jump_st = abs(12.0 * math.log2(post_med / pre_med))
        lo_f0, hi_f0 = min(pre_med, post_med), max(pre_med, post_med)
        # Must leap >= 5.0 semitones (4th/5th/6th/octave) AND cross chest/head passaggio (lo < 420 Hz, hi > 310 Hz)
        if 5.0 <= jump_st <= 19.0 and lo_f0 < 420.0 and hi_f0 > 310.0:
            flips.append(jump_st)
            cooldown_until = t + 14  # 140 ms minimum refractory period between flips

    dur_min = max((n_tot / 16_000.0) / 60.0, 1e-4)
    flip_count = len(flips)
    flip_rate = flip_count / dur_min
    mean_flip_st = float(np.mean(flips)) if flips else 0.0

    hnr_factor = min(1.0, max(0.0, (mean_hnr - 5.0) / 10.0))
    rate_factor = min(1.0, flip_rate / 18.0)
    yodel_score = round(hnr_factor * rate_factor, 4) if flip_count >= 2 else 0.0

    return YodelMetrics(
        voiced_ratio=round(voiced_ratio, 4),
        median_f0_hz=round(med_f0, 2),
        f0_range_semitones=round(f0_span_st, 2),
        mean_voiced_hnr_db=round(mean_hnr, 2),
        register_flip_count=flip_count,
        flip_rate_per_min=round(flip_rate, 2),
        mean_flip_semitones=round(mean_flip_st, 2),
        yodel_clarity_score=yodel_score,
    )


class GoldenEarScorer:
    """Complete Golden-Ear Scorer (`GES`) combining Audiobox-Aesthetics + 48 kHz Physics + Yodel F0."""

    def __init__(
        self,
        audiobox_dir: str | Path = DEFAULT_AUDIOBOX_DIR,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.audiobox = NativeAudioboxAesthetics(checkpoint_dir=audiobox_dir, device=self.device)

    @staticmethod
    def _clip(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def score_tensor(
        self,
        wav_stereo: torch.Tensor,
        sr: int = 48_000,
        label_path: str = "<tensor>",
        expect_yodel: bool = False,
    ) -> GoldenEarReport:
        ab = self.audiobox.score_waveform(wav_stereo, sr=sr)
        phys = compute_48k_physics(wav_stereo, sr=sr)
        yod = detect_yodel_register_flips(wav_stereo, sr=sr)

        # Exact Section 4.3 Golden-Ear Score (GES) equation:
        neural_sub = (
            0.45 * ab.CE
            + 0.35 * ab.PQ
            + 0.20 * ab.CU
            - 0.25 * max(0.0, ab.PC - 4.0)
        )
        floor_bonus = 1.0 * self._clip((-72.0 - phys.floor25_db) / 20.0, -1.5, 1.0)
        if phys.wall_of_sound_pct > 75.0:
            floor_bonus = min(0.0, floor_bonus)
        pocket_bonus = 0.8 * self._clip((phys.hf_pocket_db - 22.0) / 20.0, -1.0, 0.8)
        jump_penalty = 1.5 * max(0.0, (phys.hf_quiet_jump_db - 6.0) / 10.0)
        wall_penalty = 1.1 * max(0.0, (phys.wall_of_sound_pct - 64.0) / 25.0)
        phase_penalty = 2.5 * max(0.0, 0.15 - phys.ew_icc_6_14k) + 0.8 * max(0.0, (phys.audible_antiphase_pct - 12.0) / 20.0)
        yodel_bonus = (0.45 * yod.yodel_clarity_score) if expect_yodel else 0.0

        ges = self._clip(
            neural_sub + floor_bonus + pocket_bonus - jump_penalty - wall_penalty - phase_penalty + yodel_bonus,
            0.0,
            10.0,
        )

        # Section 5.4 Hard Reject Gate
        rejects: list[str] = []
        if phys.ew_icc_6_14k < 0.05:
            rejects.append(f"stereo_phase_inversion(EW_ICC={phys.ew_icc_6_14k:.3f}<0.05)")
        if phys.hf_quiet_jump_db > 12.0:
            rejects.append(f"quiet_hiss_or_brushing(HF_Jump=+{phys.hf_quiet_jump_db:.2f}dB>12dB)")
        if phys.floor25_db > -68.0 and (phys.zero_gap_pct / 100.0) < 0.05:
            rejects.append(f"wall_of_static(Floor25={phys.floor25_db:.1f}dB,ZeroGap={phys.zero_gap_pct:.1f}%)")

        return GoldenEarReport(
            path=str(label_path),
            ges=round(ges, 4),
            passed_hard_gate=(len(rejects) == 0),
            reject_reasons=rejects,
            neural_musicality_subscore=round(neural_sub, 4),
            audiobox=ab,
            physics=phys,
            yodel=yod,
        )

    def score_file(self, path: str | Path, expect_yodel: bool = False) -> GoldenEarReport:
        wav, sr = load_audio_stereo_48k(path, target_sr=48_000)
        return self.score_tensor(wav, sr=sr, label_path=str(path), expect_yodel=expect_yodel)

    def rank_files(self, paths: Sequence[str | Path], expect_yodel: bool = False) -> list[GoldenEarReport]:
        reports = [self.score_file(p, expect_yodel=expect_yodel) for p in paths]
        # Lexicographic sort: passed_hard_gate first, then highest GES
        reports.sort(key=lambda r: (r.passed_hard_gate, r.ges), reverse=True)
        return reports


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Golden-Ear Perceptual & 48 kHz Physics Scorer (GES) — CPU/GPU safe, silent evaluation."
    )
    parser.add_argument("files", nargs="+", help="Audio files (FLAC/WAV/MP3) to score and rank.")
    parser.add_argument("--audiobox-dir", type=Path, default=DEFAULT_AUDIOBOX_DIR)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--expect-yodel", action="store_true", help="Include yodel register-flip bonus in GES.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    scorer = GoldenEarScorer(audiobox_dir=args.audiobox_dir, device=args.device)
    ranked = scorer.rank_files(args.files, expect_yodel=args.expect_yodel)

    header = (
        f"{'RANK':>4}  {'GES':>6}  {'GATE':>4}  {'CE':>5}  {'PQ':>5}  {'PC':>5}  "
        f"{'Floor25':>8}  {'Pocket':>7}  {'HFJump':>7}  {'EW_ICC':>7}  {'YodFlips':>8}  FILE"
    )
    print(header)
    print("-" * len(header))
    for idx, r in enumerate(ranked, start=1):
        gate_str = "PASS" if r.passed_hard_gate else "FAIL"
        name = f"{Path(r.path).parent.name}/{Path(r.path).name}"
        print(
            f"{idx:>4}  {r.ges:>6.2f}  {gate_str:>4}  {r.audiobox.CE:>5.2f}  {r.audiobox.PQ:>5.2f}  "
            f"{r.audiobox.PC:>5.2f}  {r.physics.floor25_db:>7.1f}dB  {r.physics.hf_pocket_db:>6.1f}dB  "
            f"{r.physics.hf_quiet_jump_db:>+6.1f}dB  {r.physics.ew_icc_6_14k:>+7.3f}  "
            f"{r.yodel.register_flip_count:>8d}  {name}"
        )
        if r.reject_reasons:
            print(f"      └─ REJECT: {', '.join(r.reject_reasons)}")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps([r.to_dict() for r in ranked], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
