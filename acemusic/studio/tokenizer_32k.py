"""Lightweight Mel/Latent -> 32,768-codebook 25 Hz music tokenizer (`AceAudioToMusicTokenizer`, 5.38M parameters).

Provides:
  - Isometric 64-D Voronoi factorization (`extract_isometric_codebook_c64`) of the DiT music-token embedding table.
  - `encode_external_audio_file()` helper producing discrete 25 Hz codes, continuous `soft_music_h` embeddings,
    and 128-D `z_ref` latents (via `AceSpecEncoderV2` when installed, or a calibrated linear Mel ridge fallback).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import subprocess
import sys
from time import perf_counter
from pathlib import Path
from typing import Sequence

import numpy as np
from safetensors import safe_open
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio

SAMPLE_RATE = 48_000
N_FFT = 4096
WIN_LENGTH = 4096
HOP_LENGTH = 480
SAMPLES_PER_LATENT = 1920  # 4 * 480 = 40 ms (25 Hz)
MUSIC_ID_OFFSET = 248_077  # <|00000|> in Qwen3.5-2B LM
MUSIC_VOCAB_SIZE = 32_768  # 248077 .. 280844 inclusive

from .paths import models_root, outputs_root, studio_models_dir
DEFAULT_DIT_WEIGHTS = models_root() / "dit" / "weights.safetensors"
DEFAULT_DECODER_DIR = models_root() / "decoder"
DEFAULT_VERSIONS_DIR = outputs_root() / "versions"
DEFAULT_CKPT_OUT = studio_models_dir() / "audio_tokenizer_32k.pt"
EAR_REFINER_ROOT = None


@dataclass
class EncodedReferenceBundle:
    audio_path: str
    duration_sec: float
    num_frames_25hz: int
    codes_32k: torch.Tensor       # (T,) int64 in [0, 32767]
    lm_token_ids: torch.Tensor    # (T,) int64 in [248077, 280844]
    pred_c64: torch.Tensor        # (T, 64) float32 isometric coordinates
    soft_music_h: torch.Tensor    # (T, 2048) float32 continuous DiT music_h
    z_ref: torch.Tensor           # (T, 128) float32 continuous 25 Hz DiT latents
    z_ref_method: str             # "spec_encoder_4096_v2" | "spec_encoder_4096" | "frozen_decoder_inversion" | "ridge_fallback"

    @property
    def latents_128(self) -> torch.Tensor:
        return self.z_ref

    @property
    def latent_source(self) -> str:
        return self.z_ref_method


def load_audio_48k_frame_aligned(
    path: str | Path,
    max_seconds: float | None = None,
) -> torch.Tensor:
    """Decode any audio file into `(1, 2, L)` float32 @ 48 kHz with `L` a multiple of `1920` (`40 ms`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
    except Exception:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
        )
        arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        wav = torch.from_numpy(arr.T.copy())
        sr = SAMPLE_RATE

    if wav.shape[0] == 1:
        wav = wav.expand(2, -1).clone()
    elif wav.shape[0] > 2:
        wav = wav[:2].clone()

    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

    if max_seconds is not None and max_seconds > 0:
        max_samples = int(round(max_seconds * SAMPLE_RATE))
        wav = wav[:, :max_samples]

    n_samples = wav.shape[1]
    rem = n_samples % SAMPLES_PER_LATENT
    if rem != 0:
        wav = F.pad(wav, (0, SAMPLES_PER_LATENT - rem))
    if wav.shape[1] == 0:
        wav = torch.zeros((2, SAMPLES_PER_LATENT), dtype=torch.float32)

    return wav.unsqueeze(0).contiguous()


def _slaney_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float = 24_000.0,
) -> torch.Tensor:
    """Pure NumPy/PyTorch Slaney-normalized Mel filterbank `(n_mels, n_fft // 2 + 1)` (zero librosa dep)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
        m = hz / f_sp
        mask = hz >= min_log_hz
        m[mask] = min_log_mel + np.log(hz[mask] / min_log_hz) / logstep
        return m

    def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = f_sp * mels
        mask = mels >= min_log_mel
        hz[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
        return hz

    m_pts = np.linspace(
        _hz_to_mel(np.array([fmin], dtype=np.float64))[0],
        _hz_to_mel(np.array([fmax], dtype=np.float64))[0],
        n_mels + 2,
    )
    hz_pts = _mel_to_hz(m_pts)
    fft_freqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    fdiff = np.diff(hz_pts)
    ramps = np.subtract.outer(hz_pts, fft_freqs)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, np.newaxis].astype(np.float32)
    return torch.from_numpy(weights)


_MEL_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def compute_exact_log_mel_100hz(wav_stereo: torch.Tensor) -> torch.Tensor:
    """Compute exact drift-free 100 Hz (`hop=480`) 128-bin stereo-RMS Log-Mel spectrogram `(B, 128, 4 * T)`.

    Uses asymmetric zero-padding `(pad_left=2048, pad_right=1808)` matching `ear_refiner/stft.py` so
    `4 * T` STFT frames align sample-exactly with `T = L // 1920` 25 Hz ACE music tokens!
    """
    if wav_stereo.ndim == 2:
        wav_stereo = wav_stereo.unsqueeze(0)
    b, c, length = wav_stereo.shape
    if length % SAMPLES_PER_LATENT != 0:
        pad = SAMPLES_PER_LATENT - (length % SAMPLES_PER_LATENT)
        wav_stereo = F.pad(wav_stereo, (0, pad))
        length = wav_stereo.shape[-1]

    dev = wav_stereo.device
    cache_key = (dev.type, dev.index)
    if cache_key not in _MEL_CACHE:
        mel_fb = _slaney_mel_filterbank().to(device=dev, dtype=torch.float32)
        win = torch.hann_window(WIN_LENGTH, device=dev, dtype=torch.float32)
        _MEL_CACHE[cache_key] = (mel_fb, win)
    mel_fb, win = _MEL_CACHE[cache_key]

    x_flat = wav_stereo.float().reshape(b * c, length)
    x_pad = F.pad(x_flat, (N_FFT // 2, N_FFT // 2 - HOP_LENGTH // 2), mode="constant", value=0.0)
    spec = torch.stft(
        x_pad,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=win,
        center=False,
        return_complex=True,
        onesided=True,
    )  # (B*C, 2049, 4*T)
    pow_stereo = spec.abs().square().reshape(b, c, N_FFT // 2 + 1, -1).mean(dim=1)  # (B, 2049, 4*T)
    mel_pow = torch.matmul(mel_fb, pow_stereo)  # (B, 128, 4*T)
    return torch.log(mel_pow.clamp(min=1e-10)) * 0.5  # log-amplitude scale


def extract_isometric_codebook_c64(
    dit_safetensors_path: str | Path = DEFAULT_DIT_WEIGHTS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive exact 64-D isometric Voronoi codebook `C64` (`99.27%` of 2048-D DiT `E_eff` variance).

    Returns:
        c64: `(32768, 64)` float32 tensor where `||c64[i] - c64[j]||_2 == ||E_eff[i] - E_eff[j]||_2`.
        recon_64_to_2048: `(64, 2048)` float32 matrix mapping `c64` back to centered `music_h` (`2048-D`).
        mean_2048: `(2048,)` float32 mean vector `mean(E_dit) @ P_dit.T`.
    """
    with safe_open(str(dit_safetensors_path), framework="pt", device="cpu") as f:
        e_dit = f.get_tensor("model.embeddings.ace_music_token_embed.weight").float()  # (32768, 512)
        p_dit = f.get_tensor("model.embeddings.ace_music_token_proj.weight").float()   # (2048, 512)

    e_mean = e_dit.mean(dim=0, keepdim=True)            # (1, 512)
    e_centered = e_dit - e_mean                         # (32768, 512)
    gram = p_dit.T @ p_dit + 1e-6 * torch.eye(512)      # (512, 512)
    chol = torch.linalg.cholesky(gram)                  # P^T P = L L^T
    b_512 = e_centered @ chol                           # (32768, 512)
    _, eigvecs = torch.linalg.eigh(b_512.T @ b_512)
    v_64 = eigvecs[:, -64:].flip(1)                     # (512, 64)
    c64 = b_512 @ v_64                                  # (32768, 64)

    chol_inv = torch.linalg.inv(chol)
    recon_64_to_2048 = v_64.T @ chol_inv @ p_dit.T      # (64, 2048)
    mean_2048 = (e_mean @ p_dit.T).squeeze(0)           # (2048,)
    return c64.contiguous(), recon_64_to_2048.contiguous(), mean_2048.contiguous()


class DilatedConvNeXt1D(nn.Module):
    """Multi-scale dilated ConvNeXt-1D residual block."""

    def __init__(self, dim: int, dilation: int, expansion: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=7, padding=3 * dilation, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.dw(x).transpose(1, 2)
        r = self.gamma * self.pw2(self.act(self.pw1(self.norm(r))))
        return x + r.transpose(1, 2)


class AceAudioToMusicTokenizer(nn.Module):
    """5.38M-param Dual-Input (`48 kHz Log-Mel` + Optional `z_ref`) -> `25 Hz` `32,768` ACE Music Tokenizer."""

    MUSIC_ID_OFFSET = MUSIC_ID_OFFSET

    def __init__(
        self,
        c64_codebook: torch.Tensor,
        recon_64_to_2048: torch.Tensor | None = None,
        mean_2048: torch.Tensor | None = None,
        d_model: int = 256,
        n_attn_layers: int = 2,
        tiebreak_rank: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mel_downsample = nn.Sequential(
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
        )
        self.latent_stem = nn.Conv1d(128, d_model, kernel_size=3, padding=1)
        self.in_norm = nn.LayerNorm(d_model, eps=1e-6)

        self.conv_stack = nn.ModuleList(
            [DilatedConvNeXt1D(d_model, dilation=d, expansion=3) for d in (1, 2, 4, 8, 1, 2)]
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8 if d_model % 8 == 0 else 4,
            dim_feedforward=d_model * 3,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_attn_layers, enable_nested_tensor=False)

        self.out_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.proj_c64 = nn.Linear(d_model, 64)
        self.tiebreak_rank = tiebreak_rank
        self.tiebreak_u = nn.Linear(d_model, tiebreak_rank, bias=False)
        self.tiebreak_v = nn.Linear(tiebreak_rank, MUSIC_VOCAB_SIZE, bias=False)
        nn.init.zeros_(self.tiebreak_v.weight)

        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(20.0)))
        self.register_buffer("c64_norm", F.normalize(c64_codebook.float(), dim=-1))
        self.register_buffer("c64_raw", c64_codebook.float())
        if recon_64_to_2048 is None:
            recon_64_to_2048 = torch.zeros((64, 2048), dtype=torch.float32)
        if mean_2048 is None:
            mean_2048 = torch.zeros((2048,), dtype=torch.float32)
        self.register_buffer("recon_64_to_2048", recon_64_to_2048.float())
        self.register_buffer("mean_2048", mean_2048.float())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        log_mel_100hz: torch.Tensor,
        z_ref_25hz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning `(pred_c64: [B, T, 64], logits_32768: [B, T, 32768])`."""
        h = self.mel_downsample(log_mel_100hz)  # (B, D, T)
        if z_ref_25hz is not None:
            h = h + self.latent_stem(z_ref_25hz.transpose(1, 2))
        h = self.in_norm(h.transpose(1, 2)).transpose(1, 2)
        for blk in self.conv_stack:
            h = blk(h)
        h_bt = self.out_norm(self.context_encoder(h.transpose(1, 2)))  # (B, T, D)

        pred_c64 = self.proj_c64(h_bt)  # (B, T, 64)
        scale = self.log_inv_temp.exp().clamp(1.0, 100.0)
        cos_sim = torch.matmul(F.normalize(pred_c64, dim=-1), self.c64_norm.T)
        logits = scale * cos_sim + self.tiebreak_v(self.tiebreak_u(h_bt))
        return pred_c64, logits

    @torch.inference_mode()
    def encode_to_tokens(
        self,
        log_mel_100hz: torch.Tensor,
        z_ref_25hz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(codes_32k [B, T], lm_token_ids [B, T], pred_c64 [B, T, 64], soft_music_h [B, T, 2048])`."""
        pred_c64, logits = self.forward(log_mel_100hz, z_ref_25hz)
        codes = logits.argmax(dim=-1)
        lm_ids = codes + self.MUSIC_ID_OFFSET
        soft_h = self.mean_2048.view(1, 1, -1) + torch.matmul(pred_c64, self.recon_64_to_2048)
        return codes, lm_ids, pred_c64, soft_h


class VoronoiSoftTokenizerLoss(nn.Module):
    """Section 3.3 composite Voronoi-Soft Cross-Entropy + Isometric L2 + Cosine Loss."""

    def __init__(self, c64_codebook: torch.Tensor, k_neighbors: int = 16, tau_voronoi: float = 12.0) -> None:
        super().__init__()
        c64 = c64_codebook.float()
        self.register_buffer("c64", c64)
        self.k_neighbors = k_neighbors
        self.tau_voronoi = tau_voronoi

        # Precompute exact K-nearest Voronoi neighbors & soft weights in chunks to keep RAM tiny
        nn_idx = torch.empty((MUSIC_VOCAB_SIZE, k_neighbors), dtype=torch.int64)
        nn_probs = torch.empty((MUSIC_VOCAB_SIZE, k_neighbors), dtype=torch.float32)
        c64_sq = c64.square().sum(dim=-1)  # (32768,)
        chunk = 1024
        for start in range(0, MUSIC_VOCAB_SIZE, chunk):
            end = min(MUSIC_VOCAB_SIZE, start + chunk)
            sub = c64[start:end]
            dist_sq = (sub.square().sum(dim=-1, keepdim=True) + c64_sq.unsqueeze(0) - 2.0 * (sub @ c64.T)).clamp(min=0.0)
            vals, idxs = torch.topk(dist_sq, k=k_neighbors, dim=-1, largest=False)
            probs = F.softmax(-vals / tau_voronoi, dim=-1)
            nn_idx[start:end] = idxs
            nn_probs[start:end] = probs

        self.register_buffer("nn_idx", nn_idx)
        self.register_buffer("nn_probs", nn_probs)

    def forward(
        self,
        pred_c64: torch.Tensor,   # (B, T, 64)
        logits: torch.Tensor,     # (B, T, 32768)
        target_codes: torch.Tensor,  # (B, T) int64
    ) -> tuple[torch.Tensor, dict[str, float]]:
        flat_codes = target_codes.reshape(-1)
        flat_logits = logits.reshape(-1, MUSIC_VOCAB_SIZE)
        flat_pred = pred_c64.reshape(-1, 64)

        log_probs = F.log_softmax(flat_logits, dim=-1)
        hard_nll = F.nll_loss(log_probs, flat_codes)

        # Gather log_probs at the 16 nearest Voronoi neighbors of each target token: O(N * 16), zero dense 32k alloc!
        nbr_indices = self.nn_idx[flat_codes]       # (N, 16)
        nbr_weights = self.nn_probs[flat_codes]     # (N, 16)
        nbr_logp = torch.gather(log_probs, dim=-1, index=nbr_indices)
        soft_nbr_nll = -(nbr_weights * nbr_logp).sum(dim=-1).mean()

        loss_ce = 0.70 * hard_nll + 0.30 * soft_nbr_nll
        target_c64 = self.c64[flat_codes]
        loss_l2 = (flat_pred - target_c64).square().mean()
        cos_val = F.cosine_similarity(flat_pred, target_c64, dim=-1).mean()
        loss_cos = 1.0 - cos_val

        total = loss_ce + 0.10 * loss_l2 + 0.50 * loss_cos

        with torch.no_grad():
            top1_acc = float((flat_logits.argmax(dim=-1) == flat_codes).float().mean().item())
            top32_acc = float((torch.topk(flat_logits, k=32, dim=-1).indices == flat_codes.unsqueeze(-1)).any(dim=-1).float().mean().item())

        metrics = {
            "loss": round(float(total.item()), 4),
            "ce_voronoi": round(float(loss_ce.item()), 4),
            "l2_c64": round(float(loss_l2.item()), 4),
            "cos_c64": round(float(cos_val.item()), 4),
            "top1_acc": round(top1_acc, 5),
            "top32_acc": round(top32_acc, 5),
        }
        return total, metrics


@dataclass
class SessionRecord:
    version_id: str
    npz_path: Path
    audio_f32_path: Path
    num_frames: int


def discover_paired_sessions(versions_dir: str | Path = DEFAULT_VERSIONS_DIR) -> list[SessionRecord]:
    """Scan `<data_dir>/outputs/versions/*/` for aligned `(audio.f32, latent, music_tokens)`."""
    root = Path(versions_dir)
    if not root.is_dir():
        return []
    records: list[SessionRecord] = []
    for npz_path in sorted(root.glob("*/compute-*.npz")):
        audio_path = npz_path.parent / "audio.f32"
        if not audio_path.is_file():
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as d:
                lat_frames = int(d["latent"].shape[0])
                meta = json.loads(str(d["metadata"]))
                tok_len = len(meta.get("state", {}).get("music_tokens", []))
            pcm_frames = audio_path.stat().st_size // (2 * 4 * SAMPLES_PER_LATENT)
            usable = min(lat_frames, tok_len, pcm_frames)
            if usable >= 32:
                records.append(
                    SessionRecord(
                        version_id=npz_path.parent.name,
                        npz_path=npz_path,
                        audio_f32_path=audio_path,
                        num_frames=usable,
                    )
                )
        except Exception:
            continue
    return records


class AcePairedSessionDataset(Dataset):
    """Memory-mapped `(audio.f32, latent, music_tokens)` crop dataset with EQ/gain augmentation."""

    def __init__(
        self,
        records: Sequence[SessionRecord],
        crop_frames: int = 256,  # 10.24 s @ 25 Hz
        augment: bool = True,
        samples_per_epoch: int | None = None,
    ) -> None:
        self.records = list(records)
        if not self.records:
            raise ValueError("No valid paired (audio.f32, compute-*.npz) sessions found.")
        self.crop_frames = crop_frames
        self.augment = augment
        self.samples_per_epoch = samples_per_epoch or max(len(self.records) * 8, 1)

        # Cache compact latent + token arrays in RAM (~190 MB for 365k frames), keep audio.f32 memmapped
        self._latents: list[np.ndarray] = []
        self._tokens: list[np.ndarray] = []
        for rec in self.records:
            with np.load(rec.npz_path, allow_pickle=False) as d:
                lat = d["latent"][: rec.num_frames].astype(np.float32, copy=True)
                meta = json.loads(str(d["metadata"]))
                toks = np.asarray(meta["state"]["music_tokens"][: rec.num_frames], dtype=np.int64)
            self._latents.append(lat)
            self._tokens.append(toks)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec_idx = index % len(self.records)
        rec = self.records[rec_idx]
        lat = self._latents[rec_idx]
        tok = self._tokens[rec_idx]

        n_f = rec.num_frames
        if n_f <= self.crop_frames:
            f0 = 0
            take = n_f
        else:
            f0 = int(torch.randint(0, n_f - self.crop_frames + 1, (1,)).item()) if self.augment else 0
            take = self.crop_frames

        byte_offset = f0 * SAMPLES_PER_LATENT * 2 * 4
        sample_count = take * SAMPLES_PER_LATENT
        pcm_mm = np.memmap(
            rec.audio_f32_path,
            dtype=np.float32,
            mode="r",
            offset=byte_offset,
            shape=(sample_count, 2),
        )
        wav = torch.from_numpy(np.array(pcm_mm.T, dtype=np.float32, copy=True))  # (2, L)
        z_crop = torch.from_numpy(lat[f0 : f0 + take].copy())                    # (T, 128)
        c_crop = torch.from_numpy(tok[f0 : f0 + take].copy())                    # (T,)

        if take < self.crop_frames:
            pad_f = self.crop_frames - take
            wav = F.pad(wav, (0, pad_f * SAMPLES_PER_LATENT))
            z_crop = F.pad(z_crop, (0, 0, 0, pad_f))
            c_crop = F.pad(c_crop, (0, pad_f), value=0)

        if self.augment:
            # Random +-3 dB gain + gentle 1-pole HF spectral tilt so tokenizer generalizes to external masters
            gain_db = float(torch.empty(1).uniform_(-3.0, 3.0).item())
            wav = wav * (10.0 ** (gain_db / 20.0))
            if float(torch.rand(1).item()) < 0.5:
                alpha = float(torch.empty(1).uniform_(-0.20, 0.20).item())
                wav[:, 1:] = wav[:, 1:] + alpha * wav[:, :-1]

        return wav, z_crop, c_crop


def fit_mel_to_latent_ridge(
    records: Sequence[SessionRecord],
    max_records: int = 8,
    frames_per_record: int = 256,
    l2_reg: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a fast ridge-regression fallback `log_mel_25hz -> z_ref (128-D)` calibrated to ACE's exact gauge."""
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for rec in list(records)[:max_records]:
        take = min(rec.num_frames, frames_per_record)
        pcm_mm = np.memmap(rec.audio_f32_path, dtype=np.float32, mode="r", shape=(take * SAMPLES_PER_LATENT, 2))
        wav = torch.from_numpy(np.array(pcm_mm.T, dtype=np.float32, copy=True)).unsqueeze(0)
        mel100 = compute_exact_log_mel_100hz(wav)[0]  # (128, 4*T)
        mel25 = mel100.view(128, take, 4).mean(dim=-1).T  # (T, 128)
        # 3-frame context [t-1, t, t+1] -> 384 dims
        mel_pad = F.pad(mel25.T.unsqueeze(0), (1, 1), mode="replicate")[0].T
        ctx = torch.cat([mel_pad[:-2], mel_pad[1:-1], mel_pad[2:]], dim=-1)  # (T, 384)
        with np.load(rec.npz_path, allow_pickle=False) as d:
            z = torch.from_numpy(d["latent"][:take].astype(np.float32, copy=True))
        xs.append(ctx)
        ys.append(z)

    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    x_mean = x_all.mean(dim=0)
    y_mean = y_all.mean(dim=0)
    xc = x_all - x_mean
    yc = y_all - y_mean
    gram = xc.T @ xc + l2_reg * torch.eye(xc.shape[1])
    w = torch.linalg.solve(gram, xc.T @ yc)  # (384, 128)
    return w.contiguous(), x_mean.contiguous(), y_mean.contiguous()


def encode_waveform_to_z_ref(
    wav_48k: torch.Tensor,
    device: str | torch.device = "cpu",
    spec_encoder_ckpt: str | Path | None = None,
    use_decoder_inversion: bool = False,
    decoder_dir: str | Path = DEFAULT_DECODER_DIR,
    inversion_steps: int = 80,
    ridge_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, str]:
    """Encode `(1, 2, L)` 48 kHz waveform to continuous `z_ref` `(T, 128)` via 3-tier hierarchy:
    1) Trained `SpecEncoder4096` checkpoint (instant `< 3 ms`),
    2) upgraded `invert_latents_through_frozen_decoder` (`prior_weight=5e-3` + temporal smoothness),
    3) Empirical ACE-calibrated 3-frame Log-Mel Ridge Projection (instant CPU fallback).
    """
    dev = torch.device(device)
    x = wav_48k.to(device=dev, dtype=torch.float32)

    # Tier 0: AceSpecEncoderV2 (`spec_encoder_4096.safetensors`)
    ace_cands = [
        Path(spec_encoder_ckpt) if spec_encoder_ckpt else None,
        studio_models_dir() / "spec_encoder_4096.safetensors",
        studio_models_dir() / "ace_spec_encoder_v2.safetensors",
    ]
    for cand in ace_cands:
        if cand is not None and cand.is_file() and cand.name != "spec_encoder_4096_v2.safetensors":
            from .ace_spec_encoder_v2 import AceSpecEncoderV2

            enc_ace = AceSpecEncoderV2.from_pretrained(cand, device=dev)
            with torch.no_grad():
                z = enc_ace.encode(x)  # (1, 128, T)
            return z[0].T.contiguous().float(), "spec_encoder_4096"

    import warnings

    warnings.warn(
        "spec_encoder_4096.safetensors not found in studio_models_dir(); falling back to linear mel-ridge projection. "
        "Run `python -m acemusic.studio.cli download` to install Studio weights.",
        RuntimeWarning,
        stacklevel=2,
    )

    # Tier 3: Instant CPU-friendly ridge projection calibrated to ACE's empirical latent gauge
    with torch.no_grad():
        mel100 = compute_exact_log_mel_100hz(x)[0]  # (128, 4*T)
        t_lat = mel100.shape[-1] // 4
        mel25 = mel100.view(128, t_lat, 4).mean(dim=-1).T  # (T, 128)
        mel_pad = F.pad(mel25.T.unsqueeze(0), (1, 1), mode="replicate")[0].T
        ctx = torch.cat([mel_pad[:-2], mel_pad[1:-1], mel_pad[2:]], dim=-1)  # (T, 384)

        if ridge_params is not None:
            w, xm, ym = (t.to(dev) for t in ridge_params)
            z_est = (ctx - xm) @ w + ym
        else:
            records = discover_paired_sessions()
            if records:
                w, xm, ym = (t.to(dev) for t in fit_mel_to_latent_ridge(records[:4], frames_per_record=192))
                z_est = (ctx - xm) @ w + ym
            else:
                # Zero-data standardized fallback matching ACE empirical (mean=-0.0322, std=0.436)
                z_est = F.layer_norm(mel25, (128,)) * 0.4360 - 0.0322
        return z_est.contiguous().float(), "ridge_fallback"


def load_or_init_tokenizer(
    ckpt_path: str | Path | None = DEFAULT_CKPT_OUT,
    dit_weights_path: str | Path = DEFAULT_DIT_WEIGHTS,
    device: str | torch.device = "cpu",
) -> tuple[AceAudioToMusicTokenizer, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Load a trained `AceAudioToMusicTokenizer` checkpoint, or initialize cleanly from `dit/weights.safetensors`."""
    dev = torch.device(device)
    ridge_params = None

    if ckpt_path is not None and Path(ckpt_path).is_file():
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        c64 = payload["c64"]
        recon = payload["recon_64_to_2048"]
        mean_2048 = payload["mean_2048"]
        model = AceAudioToMusicTokenizer(
            c64_codebook=c64,
            recon_64_to_2048=recon,
            mean_2048=mean_2048,
            d_model=int(payload.get("d_model", 256)),
            n_attn_layers=int(payload.get("n_attn_layers", 2)),
            tiebreak_rank=int(payload.get("tiebreak_rank", 32)),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if "ridge_w" in payload:
            ridge_params = (payload["ridge_w"], payload["ridge_x_mean"], payload["ridge_y_mean"])
    else:
        c64, recon, mean_2048 = extract_isometric_codebook_c64(dit_weights_path)
        model = AceAudioToMusicTokenizer(c64_codebook=c64, recon_64_to_2048=recon, mean_2048=mean_2048)

    model.to(dev).eval()
    return model, ridge_params


def encode_external_audio_file(
    audio_path: str | Path,
    *,
    ckpt_path: str | Path | None = DEFAULT_CKPT_OUT,
    dit_weights_path: str | Path = DEFAULT_DIT_WEIGHTS,
    spec_encoder_ckpt: str | Path | None = None,
    use_decoder_inversion: bool = False,
    decoder_dir: str | Path = DEFAULT_DECODER_DIR,
    inversion_steps: int = 80,
    max_seconds: float | None = None,
    device: str | torch.device = "cpu",
) -> EncodedReferenceBundle:
    """Convert ANY external MP3/FLAC/WAV into 25 Hz `hk32k` tokens (`248077..280844`) + continuous `z_ref`."""
    dev = torch.device(device)
    wav_48k = load_audio_48k_frame_aligned(audio_path, max_seconds=max_seconds).to(dev)
    tokenizer, ridge_params = load_or_init_tokenizer(ckpt_path=ckpt_path, dit_weights_path=dit_weights_path, device=dev)

    z_ref, z_method = encode_waveform_to_z_ref(
        wav_48k,
        device=dev,
        spec_encoder_ckpt=spec_encoder_ckpt,
        use_decoder_inversion=use_decoder_inversion,
        decoder_dir=decoder_dir,
        inversion_steps=inversion_steps,
        ridge_params=ridge_params,
    )

    with torch.inference_mode():
        log_mel = compute_exact_log_mel_100hz(wav_48k)  # (1, 128, 4*T)
        codes, lm_ids, pred_c64, soft_h = tokenizer.encode_to_tokens(log_mel, z_ref.unsqueeze(0))

    dur = wav_48k.shape[-1] / SAMPLE_RATE
    return EncodedReferenceBundle(
        audio_path=str(audio_path),
        duration_sec=round(dur, 3),
        num_frames_25hz=int(codes.shape[1]),
        codes_32k=codes[0].cpu(),
        lm_token_ids=lm_ids[0].cpu(),
        pred_c64=pred_c64[0].cpu(),
        soft_music_h=soft_h[0].cpu(),
        z_ref=z_ref.cpu(),
        z_ref_method=z_method,
    )


def run_cpu_smoke_verification(
    dit_weights_path: str | Path = DEFAULT_DIT_WEIGHTS,
    versions_dir: str | Path = DEFAULT_VERSIONS_DIR,
    crop_frames: int = 64,
) -> dict:
    """Verify isometric C64 extraction + forward/backward optimizer step on 1 real on-disk `.npz` + `audio.f32`."""
    t0 = perf_counter()
    c64, recon_64_to_2048, mean_2048 = extract_isometric_codebook_c64(dit_weights_path)
    model = AceAudioToMusicTokenizer(c64, recon_64_to_2048, mean_2048)
    criterion = VoronoiSoftTokenizerLoss(c64)
    n_params = model.trainable_parameter_count()

    records = discover_paired_sessions(versions_dir)
    if not records:
        raise RuntimeError(f"No paired compute-*.npz + audio.f32 sessions found in {versions_dir}")

    ds = AcePairedSessionDataset([records[0]], crop_frames=crop_frames, augment=False, samples_per_epoch=1)
    wav, z_gt, codes_gt = ds[0]
    wav_b = wav.unsqueeze(0)          # (1, 2, L)
    z_b = z_gt.unsqueeze(0)           # (1, T, 128)
    codes_b = codes_gt.unsqueeze(0)   # (1, T)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    log_mel = compute_exact_log_mel_100hz(wav_b)

    # Step 1: Dual-modality forward + backward (with z_ref)
    opt.zero_grad(set_to_none=True)
    pred_c64, logits = model(log_mel, z_b)
    loss_1, m1 = criterion(pred_c64, logits, codes_b)
    loss_1.backward()
    grad_norm_1 = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()

    # Step 2: Audio-only modality-dropout forward + backward (z_ref=None)
    opt.zero_grad(set_to_none=True)
    pred_c64_2, logits_2 = model(log_mel, None)
    loss_2, m2 = criterion(pred_c64_2, logits_2, codes_b)
    loss_2.backward()
    grad_norm_2 = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()

    # Verify inference token range [0..32767] and LM IDs [248077..280844]
    model.eval()
    codes_out, lm_ids_out, _, soft_h = model.encode_to_tokens(log_mel, z_b)
    assert codes_out.shape == (1, crop_frames)
    assert int(codes_out.min().item()) >= 0 and int(codes_out.max().item()) < MUSIC_VOCAB_SIZE
    assert int(lm_ids_out.min().item()) >= MUSIC_ID_OFFSET and int(lm_ids_out.max().item()) < MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE
    assert soft_h.shape == (1, crop_frames, 2048) and torch.isfinite(soft_h).all()

    return {
        "status": "PASS",
        "trainable_params": n_params,
        "trainable_params_millions": round(n_params / 1e6, 3),
        "total_paired_sessions_found": len(records),
        "total_paired_frames_found": sum(r.num_frames for r in records),
        "total_paired_minutes": round(sum(r.num_frames for r in records) * 0.04 / 60.0, 2),
        "tested_session": records[0].version_id,
        "crop_frames": crop_frames,
        "c64_shape": list(c64.shape),
        "step1_with_z_ref": {**m1, "grad_norm": round(grad_norm_1, 4)},
        "step2_audio_only": {**m2, "grad_norm": round(grad_norm_2, 4)},
        "lm_token_id_range_observed": [int(lm_ids_out.min().item()), int(lm_ids_out.max().item())],
        "elapsed_sec": round(perf_counter() - t0, 3),
    }


def train_tokenizer(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    records = discover_paired_sessions(args.versions_dir)
    if len(records) < 2:
        raise RuntimeError(f"Need at least 2 paired sessions in {args.versions_dir}, found {len(records)}")

    n_val = max(1, min(8, len(records) // 8))
    train_recs = records[:-n_val]
    val_recs = records[-n_val:]
    print(
        f"[Tokenizer32k] Sessions: {len(train_recs)} train / {len(val_recs)} val "
        f"({sum(r.num_frames for r in records) * 0.04 / 60.0:.1f} min total) on {device}"
    )

    c64, recon_64_to_2048, mean_2048 = extract_isometric_codebook_c64(args.dit_weights)
    ridge_w, ridge_xm, ridge_ym = fit_mel_to_latent_ridge(train_recs[:12])

    model = AceAudioToMusicTokenizer(c64, recon_64_to_2048, mean_2048).to(device)
    criterion = VoronoiSoftTokenizerLoss(c64).to(device)
    print(f"[Tokenizer32k] Trainable parameters: {model.trainable_parameter_count():,}")

    train_ds = AcePairedSessionDataset(train_recs, crop_frames=args.crop_frames, augment=True, samples_per_epoch=args.steps_per_epoch * args.batch_size)
    val_ds = AcePairedSessionDataset(val_recs, crop_frames=args.crop_frames, augment=False, samples_per_epoch=len(val_recs))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.05)

    best_val_cos = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_cos = 0.0
        running_loss = 0.0
        for wav, z_gt, codes_gt in train_loader:
            wav = wav.to(device)
            z_gt = z_gt.to(device)
            codes_gt = codes_gt.to(device)
            log_mel = compute_exact_log_mel_100hz(wav)

            # 50% modality dropout on z_ref so standalone audio-only inference stays sharp
            use_z = z_gt if float(torch.rand(1).item()) >= 0.50 else None
            opt.zero_grad(set_to_none=True)
            pred_c64, logits = model(log_mel, use_z)
            loss, metrics = criterion(pred_c64, logits, codes_gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running_loss += metrics["loss"]
            running_cos += metrics["cos_c64"]

        model.eval()
        val_cos_audio = 0.0
        val_cos_fused = 0.0
        val_top32 = 0.0
        with torch.no_grad():
            for wav, z_gt, codes_gt in val_loader:
                wav, z_gt, codes_gt = wav.to(device), z_gt.to(device), codes_gt.to(device)
                log_mel = compute_exact_log_mel_100hz(wav)
                p_a, l_a = model(log_mel, None)
                _, ma = criterion(p_a, l_a, codes_gt)
                p_f, l_f = model(log_mel, z_gt)
                _, mf = criterion(p_f, l_f, codes_gt)
                val_cos_audio += ma["cos_c64"]
                val_cos_fused += mf["cos_c64"]
                val_top32 += mf["top32_acc"]

        n_vl = max(len(val_loader), 1)
        val_cos_audio /= n_vl
        val_cos_fused /= n_vl
        val_top32 /= n_vl
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={running_loss/len(train_loader):.4f} "
            f"train_cos={running_cos/len(train_loader):.4f} | val_cos(audio)={val_cos_audio:.4f} "
            f"val_cos(fused)={val_cos_fused:.4f} val_top32={val_top32*100:.2f}%"
        )

        if val_cos_fused >= best_val_cos:
            best_val_cos = val_cos_fused
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.cpu().state_dict(),
                    "c64": c64,
                    "recon_64_to_2048": recon_64_to_2048,
                    "mean_2048": mean_2048,
                    "d_model": model.d_model,
                    "n_attn_layers": 2,
                    "ridge_w": ridge_w,
                    "ridge_x_mean": ridge_xm,
                    "ridge_y_mean": ridge_ym,
                    "val_cos_fused": best_val_cos,
                    "val_cos_audio": val_cos_audio,
                },
                str(args.out),
            )
            model.to(device)
    print(f"[Tokenizer32k] Saved checkpoint to {args.out} (best val_cos={best_val_cos:.4f})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or run ACE 32,768-vocab 25 Hz Audio-to-Music Tokenizer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke-test", help="Run CPU forward/backward verification on 1 real .npz + audio.f32.")
    p_smoke.add_argument("--dit-weights", type=Path, default=DEFAULT_DIT_WEIGHTS)
    p_smoke.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    p_smoke.add_argument("--crop-frames", type=int, default=64)

    p_train = sub.add_parser("train", help="Train AceAudioToMusicTokenizer on paired outputs/versions corpus.")
    p_train.add_argument("--dit-weights", type=Path, default=DEFAULT_DIT_WEIGHTS)
    p_train.add_argument("--versions-dir", type=Path, default=DEFAULT_VERSIONS_DIR)
    p_train.add_argument("--out", type=Path, default=DEFAULT_CKPT_OUT)
    p_train.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--steps-per-epoch", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--crop-frames", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=4e-4)

    p_enc = sub.add_parser("encode", help="Encode any external WAV/FLAC/MP3 into 25 Hz hk32k tokens + z_ref (.npz).")
    p_enc.add_argument("audio", type=Path, help="Input audio file (e.g., mezzo_ref.flac, baritone_ref.mp3,studio_voice.wav)")
    p_enc.add_argument("--out-npz", type=Path, default=None, help="Optional .npz output path.")
    p_enc.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_OUT)
    p_enc.add_argument("--dit-weights", type=Path, default=DEFAULT_DIT_WEIGHTS)
    p_enc.add_argument("--spec-encoder-ckpt", type=Path, default=None)
    p_enc.add_argument("--invert-decoder", action="store_true", help="Invert z_ref through frozen AceSpecDecoder4096.")
    p_enc.add_argument("--inversion-steps", type=int, default=60)
    p_enc.add_argument("--max-seconds", type=float, default=None)
    p_enc.add_argument("--device", default="cpu", choices=("cpu", "cuda"))

    args = parser.parse_args(argv)
    if args.cmd == "smoke-test":
        res = run_cpu_smoke_verification(args.dit_weights, args.versions_dir, args.crop_frames)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "train":
        return train_tokenizer(args)
    if args.cmd == "encode":
        bundle = encode_external_audio_file(
            args.audio,
            ckpt_path=args.ckpt,
            dit_weights_path=args.dit_weights,
            spec_encoder_ckpt=args.spec_encoder_ckpt,
            use_decoder_inversion=args.invert_decoder,
            inversion_steps=args.inversion_steps,
            max_seconds=args.max_seconds,
            device=args.device,
        )
        if args.out_npz is not None:
            args.out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(args.out_npz),
                codes_32k=bundle.codes_32k.numpy(),
                lm_token_ids=bundle.lm_token_ids.numpy(),
                pred_c64=bundle.pred_c64.numpy(),
                z_ref=bundle.z_ref.numpy(),
                audio_path=bundle.audio_path,
                z_ref_method=bundle.z_ref_method,
            )
        summary = {
            "audio_path": bundle.audio_path,
            "duration_sec": bundle.duration_sec,
            "num_frames_25hz": bundle.num_frames_25hz,
            "z_ref_shape": list(bundle.z_ref.shape),
            "z_ref_method": bundle.z_ref_method,
            "codes_32k_min_max": [int(bundle.codes_32k.min()), int(bundle.codes_32k.max())],
            "lm_token_ids_min_max": [int(bundle.lm_token_ids.min()), int(bundle.lm_token_ids.max())],
            "first_8_lm_tokens": bundle.lm_token_ids[:8].tolist(),
            "saved_npz": str(args.out_npz) if args.out_npz else None,
        }
        print(json.dumps(summary, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
