"""`SpecRefinerUniversal4096`: 48 kHz Mid/Side spectral refiner (`23.50M` parameters, `RF_t = 47` frames).

Architecture summary:
  1. `< 4.5 kHz` (`bins 0..384`): Unmodified complex STFT pass-through (`~72.5 dB` iSTFT reconstruction SI-SDR).
  2. `> 4.5 kHz` (`bins 385..2047`):
     - Unitary Mid/Side decomposition (`M = (X_L + X_R) / sqrt(2)`, `S = (X_L - X_R) / sqrt(2)`).
     - Bounded Mid mask `G_M(f, t) in [0.03, 1.00]` (`-30 dB` floor, `<= 0 dB` ceiling) with raised-cosine `4.5 - 5.8 kHz` crossover.
     - Bounded Side mask `G_S(f, t) in [0.0, 1.0]`.
  3. Odd-equivariant Gerzon ERB Mid-to-Side quadrature air rotation (`> 5.0 kHz`, `|psi| <= 0.58 rad`, exact `0.0` on mono inputs).
  4. Optional `20.4 - 24.0 kHz` harmonic synthesis head (zero-initialized in the published 1,000-step checkpoint).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .refiner.stft import HOP_LENGTH, N_FFT, SAMPLE_RATE, WIN_LENGTH, istft_exact_4096, stft_exact_4096

INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _apply_rotary_emb_1d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q1, q2 = q[..., ::2], q[..., 1::2]
    k1, k2 = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
    return q_rot, k_rot


class BandRoPEAxialBlock(nn.Module):
    """Frequency-axial RoPE attention block over `K` sub-bands per STFT frame (`RF_t == 0`)."""

    def __init__(self, num_bands: int = 32, band_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.band_dim = band_dim
        self.num_heads = num_heads
        self.head_dim = band_dim // num_heads

        self.norm1 = nn.LayerNorm(band_dim, eps=1e-5)
        self.qkv = nn.Linear(band_dim, 3 * band_dim, bias=False)
        self.proj = nn.Linear(band_dim, band_dim, bias=False)
        self.norm2 = nn.LayerNorm(band_dim, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(band_dim, band_dim * 2),
            nn.GELU(),
            nn.Linear(band_dim * 2, band_dim),
        )
        self.gamma1 = nn.Parameter(0.1 * torch.ones(band_dim))
        self.gamma2 = nn.Parameter(0.1 * torch.ones(band_dim))

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(torch.arange(num_bands, dtype=torch.float32), inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, num_bands, -1), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, num_bands, -1), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        n, k, d_b, t = z.shape
        x = z.permute(0, 3, 1, 2).reshape(n * t, k, d_b)
        qkv = self.qkv(self.norm1(x)).reshape(n * t, k, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        key = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, key = _apply_rotary_emb_1d(q, key, self.rope_cos.to(q.dtype), self.rope_sin.to(q.dtype))
        attn = F.scaled_dot_product_attention(q, key, v).transpose(1, 2).reshape(n * t, k, d_b)
        x = x + self.gamma1 * self.proj(attn)
        x = x + self.gamma2 * self.mlp(self.norm2(x))
        return x.reshape(n, t, k, d_b).permute(0, 2, 3, 1).contiguous()


class AntiAliasedSnakeBeta1d(nn.Module):
    """First-order anti-derivative anti-aliased (ADAA-1) SnakeBeta1d activation."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, apply_temporal_adaa: bool = True) -> torch.Tensor:
        a = torch.exp(torch.clamp(self.alpha.view(1, -1, 1), -10.0, 3.5))
        b = torch.exp(torch.clamp(self.beta.view(1, -1, 1), -10.0, 6.0))
        if not apply_temporal_adaa:
            return x + torch.sin(a * x).square() / (b + 1e-9)

        x_prev = F.pad(x[:, :, :-1], (1, 0), mode="replicate")
        x_next = F.pad(x[:, :, 1:], (0, 1), mode="replicate")

        def _adaa_pair(u0: torch.Tensor, u1: torch.Tensor) -> torch.Tensor:
            mid = 0.5 * (u0 + u1)
            hd = 0.5 * (u1 - u0)
            sinc_term = torch.sinc((2.0 * a * hd) / math.pi)
            return mid + (1.0 - sinc_term * torch.cos(2.0 * a * mid)) / (2.0 * b + 1e-9)

        return 0.5 * (_adaa_pair(x_prev, x) + _adaa_pair(x, x_next))


class ConvNeXtV2LocalGRNBlock1D(nn.Module):
    """ConvNeXt-V2 1D block with frame-local GRN and ADAA-1 SnakeBeta."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        layer_scale_init: float,
        temporal_adaa: bool = True,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = AntiAliasedSnakeBeta1d(intermediate_dim)
        self.temporal_adaa = temporal_adaa
        self.grn_gamma = nn.Parameter(torch.zeros(1, 1, intermediate_dim))
        self.grn_beta = nn.Parameter(torch.zeros(1, 1, intermediate_dim))
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.layer_scale = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dwconv(x).transpose(1, 2))
        h = self.pwconv1(h)
        h = self.act(h.transpose(1, 2), apply_temporal_adaa=self.temporal_adaa).transpose(1, 2)
        gx = torch.abs(h)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        h = self.grn_gamma * (h * nx) + self.grn_beta + h
        h = (self.layer_scale * self.pwconv2(h)).transpose(1, 2)
        return x + h


def hz_to_erb_cam(freqs_hz: torch.Tensor) -> torch.Tensor:
    """Glasberg & Moore (1990) Equivalent Rectangular Bandwidth rate `ERB_N(f) = 21.4 * log10(1 + 0.00437 * f)`."""
    return 21.4 * torch.log10(1.0 + 0.00437 * torch.clamp(freqs_hz, min=0.0))


class OddEquivariantStereoAnchor(nn.Module):
    """Bias-free odd-equivariant sub-band stereo anchor `sigma_odd(b, t) in (-1, 1)`.

    Satisfies for all weights:
      - `forward(-u_odd) == -forward(u_odd)` (exact `L <-> R` antisymmetry)
      - `forward(0) == 0` (exact mono identity when `X_L == X_R`)
    """

    def __init__(self, num_bands: int = 32, hidden_channels: int = 64, tau_odd: float = 0.05) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.tau_odd = tau_odd
        # 4 odd cues per band: [ild_band, ipd_band, ild_midbody, ipd_midbody]
        in_ch = num_bands * 4
        self.conv1 = nn.Conv1d(in_ch, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv1d(hidden_channels, num_bands, kernel_size=1, bias=False)
        nn.init.zeros_(self.conv2.weight)

    def forward(self, u_odd_4xB: torch.Tensor, base_odd_anchor: torch.Tensor) -> torch.Tensor:
        """Args:
            `u_odd_4xB`: `(B, num_bands * 4, T)` strictly odd stereo cues.
            `base_odd_anchor`: `(B, num_bands, T)` physics prior `(ild_band + 0.5*ipd_band + 0.6*ild_body + 0.3*ipd_body)`.
        Returns:
            `sigma_odd`: `(B, num_bands, T)` in `(-1, 1)`, strictly odd in `(L, R)`.
        """
        # tanh is strictly odd: tanh(-z) == -tanh(z), and bias=False preserves exact odd parity!
        delta = self.conv2(torch.tanh(self.conv1(u_odd_4xB)))
        v = base_odd_anchor.float() + 0.5 * delta.float()
        # Soft-RMS odd normalization: maps modest ~0.12 midrange panning to ~0.92 stereo air authority
        # while staying strictly 0.0 at v == 0 (mono) and smooth C^infinity everywhere!
        denom = torch.sqrt(v.square() + self.tau_odd * self.tau_odd)
        return v / denom


class SpecRefinerUniversal4096(nn.Module):
    """Universal 48 kHz Mid/Side Attenuate-Bounded + Gerzon ERB Quadrature Spectral Refiner (`RF_t = 47 <= 64`)."""

    EXACT_TEMPORAL_RF_FRAMES = 47

    def __init__(
        self,
        input_freq_bins: int = 2048,
        num_bands: int = 32,
        stem_channels: int = 16,
        band_dim: int = 64,
        dim: int = 384,
        intermediate_dim: int = 1536,
        num_layers: int = 12,
        layer_norm_eps: float = 1e-5,
        f_cross_start_hz: float = 4500.0,
        f_cross_full_hz: float = 5800.0,
        f_air_start_hz: float = 5000.0,
        f_air_full_hz: float = 6200.0,
        f_ultra_synth_hz: float = 20390.625,
        active_floor_gain: float = 0.03,
        decomb_min_gain: float = 0.70,
        max_psi_rad: float = 0.58,
        erb_lobe_cam: float = 1.5,
        ultra_synth_scale: float = 0.22,
        silence_threshold_rms: float = 2e-4,
    ) -> None:
        super().__init__()
        self.input_freq_bins = input_freq_bins
        self.num_bands = num_bands
        self.bins_per_band = input_freq_bins // num_bands
        self.stem_channels = stem_channels
        self.band_dim = band_dim
        self.dim = dim
        self.intermediate_dim = intermediate_dim
        self.num_layers = num_layers
        self.layer_norm_eps = layer_norm_eps
        self.f_cross_start_hz = f_cross_start_hz
        self.f_cross_full_hz = f_cross_full_hz
        self.f_air_start_hz = f_air_start_hz
        self.f_air_full_hz = f_air_full_hz
        self.f_ultra_synth_hz = f_ultra_synth_hz
        self.active_floor_gain = active_floor_gain
        self.decomb_min_gain = decomb_min_gain
        self.max_psi_rad = max_psi_rad
        self.erb_lobe_cam = erb_lobe_cam
        self.ultra_synth_scale = ultra_synth_scale
        self.silence_threshold_rms = silence_threshold_rms

        # Bin frequency axis [0 .. 23,988.28125 Hz] across 2048 bins (df = 11.71875 Hz)
        freqs = torch.linspace(0.0, (SAMPLE_RATE / 2.0) * (input_freq_bins - 1) / input_freq_bins, input_freq_bins)

        # 1. C^1 raised-cosine crossover mask [4.5 kHz .. 5.8 kHz]; exact 0.0 on bins 0..384 (<= 4500 Hz)
        u_cross = torch.clamp((freqs - f_cross_start_hz) / max(f_cross_full_hz - f_cross_start_hz, 1.0), 0.0, 1.0)
        w_cross = 0.5 - 0.5 * torch.cos(torch.pi * u_cross)
        w_cross = torch.where(freqs <= f_cross_start_hz, torch.zeros_like(w_cross), w_cross)
        self.register_buffer("w_cross", w_cross.view(1, input_freq_bins, 1), persistent=False)

        # 2. C^1 Gerzon stereo air crossover [5.0 kHz .. 6.2 kHz]; exact 0.0 <= 5.0 kHz
        u_air = torch.clamp((freqs - f_air_start_hz) / max(f_air_full_hz - f_air_start_hz, 1.0), 0.0, 1.0)
        w_air = 0.5 - 0.5 * torch.cos(torch.pi * u_air)
        w_air = torch.where(freqs <= f_air_start_hz, torch.zeros_like(w_air), w_air)
        self.register_buffer("w_air", w_air.view(1, input_freq_bins, 1), persistent=False)

        # 3. Zero-mean smooth flat-topped cochlear ERB basis in [-1, 1] (RMS ~ 0.88, exact <= 0.58 rad ceiling!)
        erb_cam = hz_to_erb_cam(freqs)
        psi_erb = torch.tanh(2.2 * torch.sin(math.pi * erb_cam / max(erb_lobe_cam, 0.1))) / math.tanh(2.2)
        self.register_buffer("psi_erb", psi_erb.view(1, input_freq_bins, 1), persistent=False)

        # Active (> 4.5 kHz) and Ultrasonic (20.4 - 24.0 kHz) bin indices — NO 19.5 kHz brickwall!
        self.active_bins = int((freqs > f_cross_start_hz).sum().item())  # 1663 bins (385..2047)
        self.first_active_bin = input_freq_bins - self.active_bins        # bin 385
        self.split_ultra_bin = min(
            input_freq_bins,
            max(self.first_active_bin + 1, int(round(f_ultra_synth_hz * N_FFT / SAMPLE_RATE))),
        )  # bin 1740 (20,390.625 Hz)
        self.ult_bins = input_freq_bins - self.split_ultra_bin  # 308 bins (1740..2047)

        # Smooth linear interpolation matrix lifting 32 sub-band odd anchors -> active_bins (zero step cliffs!)
        act_bin_indices = torch.arange(self.first_active_bin, input_freq_bins, dtype=torch.float32)
        band_pos = torch.clamp((act_bin_indices + 0.5) / self.bins_per_band - 0.5, 0.0, float(num_bands - 1))
        b_lo = torch.floor(band_pos).long()
        b_hi = torch.clamp(b_lo + 1, max=num_bands - 1)
        frac = band_pos - b_lo.float()
        interp_mat = torch.zeros((self.active_bins, num_bands), dtype=torch.float32)
        interp_mat[torch.arange(self.active_bins), b_lo] += 1.0 - frac
        interp_mat[torch.arange(self.active_bins), b_hi] += frac
        self.register_buffer("band_to_act_interp", interp_mat, persistent=False)

        # Half-frequency harmonic phase reference bin indices for 20.4-24.0 kHz air synthesis (bins 870..1023)
        ult_indices = torch.arange(self.split_ultra_bin, input_freq_bins, dtype=torch.long)
        self.register_buffer("ult_half_bins", ult_indices // 2, persistent=False)

        # Static per-bin learnable de-comb calibration vectors in [decomb_min_gain, 1.0]
        self.decomb_mid_logit = nn.Parameter(torch.full((1, self.active_bins, 1), 2.8))
        self.decomb_side_logit = nn.Parameter(torch.full((1, self.active_bins, 1), 2.8))
        # Step-0 smooth residual gate logit (initialized so step-0 is gentle and non-saturated)
        self.residual_mix_logit = nn.Parameter(torch.tensor(2.2))

        # Odd-equivariant stereo anchor branch
        self.odd_anchor = OddEquivariantStereoAnchor(num_bands=num_bands, hidden_channels=band_dim)

        # 6-ch L<->R invariant Mid/Side 2D psychoacoustic stem:
        # [log1p(|M|), log1p(|S|), d_t log1p(|M|), d_t log1p(|S|), lr_coherence, |M|^0.3]
        self.stem_2d = nn.Sequential(
            nn.Conv2d(6, stem_channels, kernel_size=(7, 3), padding=(3, 1)),
            nn.GELU(),
            nn.Conv2d(
                stem_channels,
                stem_channels,
                kernel_size=(7, 3),
                stride=(2, 1),
                padding=(3, 1),
                groups=stem_channels,
            ),
            nn.Conv2d(stem_channels, stem_channels, kernel_size=1),
            nn.GELU(),
        )
        per_band_in = stem_channels * (self.bins_per_band // 2)
        self.band_proj = nn.Conv1d(
            num_bands * per_band_in, num_bands * band_dim, kernel_size=3, padding=1, groups=num_bands
        )
        self.axial_roformer = nn.ModuleList(
            [BandRoPEAxialBlock(num_bands=num_bands, band_dim=band_dim, num_heads=4) for _ in range(2)]
        )
        self.to_backbone = nn.Conv1d(num_bands * band_dim, dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(dim, eps=layer_norm_eps)

        self.blocks = nn.ModuleList(
            [
                ConvNeXtV2LocalGRNBlock1D(
                    dim,
                    intermediate_dim,
                    layer_scale_init=(0.05 if i < 3 else 0.015),
                    temporal_adaa=(i < 6),
                    layer_norm_eps=layer_norm_eps,
                )
                for i in range(num_layers)
            ]
        )
        self.band_skip_proj = nn.Conv1d(num_bands * band_dim, dim, kernel_size=1)
        self.final_norm = nn.LayerNorm(dim, eps=layer_norm_eps)

        # Output slices: [o_m (act), o_s (act), o_psi (act), o_theta (act), o_ult_mag (ult), o_ult_phi (ult)]
        self.out_features = 4 * self.active_bins + 2 * self.ult_bins
        self.out = nn.Linear(dim, self.out_features)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_even_and_odd_inputs(
        self, x_stereo_c64: torch.Tensor, param_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract `L <-> R` EVEN 6-ch 2D features + ODD sub-band cues from `(B, 2, 2048, T)` complex STFT."""
        with torch.amp.autocast(x_stereo_c64.device.type, enabled=False):
            b, _, f_bins, t_frames = x_stereo_c64.shape
            xl = x_stereo_c64[:, 0]
            xr = x_stereo_c64[:, 1]

            # Unitary Mid / Side
            mid = (xl + xr) * INV_SQRT2
            side = (xl - xr) * INV_SQRT2

            mag_m = mid.abs()
            mag_s = side.abs()
            log_m = torch.log1p(mag_m)
            log_s = torch.log1p(mag_s)
            # Temporal first difference along T (last axis), zero-padded at frame 0 (RF_t = 1)
            dt_m = F.pad(log_m[:, :, 1:] - log_m[:, :, :-1], (1, 0))
            dt_s = F.pad(log_s[:, :, 1:] - log_s[:, :, :-1], (1, 0))

            # Exact L <-> R invariant coherence expressed via |M|^2 and |S|^2:
            # Re(X_L conj(X_R)) = 0.5 * (|M|^2 - |S|^2) and 0.5*(|X_L|^2 + |X_R|^2) = 0.5*(|M|^2 + |S|^2)!
            # Computing from (mag_m, mag_s) guarantees BIT-FOR-BIT L <-> R swap invariance (0 ULP diff)!
            pow_m = mag_m.square()
            pow_s = mag_s.square()
            coh = (pow_m - pow_s) / (pow_m + pow_s + 1e-7)
            pow03_m = (mag_m + 1e-4).pow(0.30) - (1e-4 ** 0.30)

            feat_2d = torch.stack((log_m, log_s, dt_m, dt_s, coh, pow03_m), dim=1).to(param_dtype)  # (B, 6, F, T)

            # Odd-equivariant stereo cues expressed strictly via M * conj(S) so swap(L, R) -> (M, -S) -> EXACT -u_odd!
            ms_cross_re = 2.0 * (mid.real * side.real + mid.imag * side.imag)
            ms_cross_im = 2.0 * (side.real * mid.imag - side.imag * mid.real)
            tot_pow = pow_m + pow_s

            # Sub-band aggregation across K = 32 bands (64 bins each)
            re_b = ms_cross_re.reshape(b, self.num_bands, self.bins_per_band, t_frames).sum(dim=2)
            im_b = ms_cross_im.reshape(b, self.num_bands, self.bins_per_band, t_frames).sum(dim=2)
            pw_b = tot_pow.reshape(b, self.num_bands, self.bins_per_band, t_frames).sum(dim=2) + 1e-7
            ild_band = re_b / pw_b
            ipd_band = im_b / pw_b

            # Musical midrange body anchor (bins 13..384 = 152 Hz .. 4500 Hz)
            pw_body = tot_pow[:, 13:385, :].sum(dim=1, keepdim=True) + 1e-7
            ild_body = (ms_cross_re[:, 13:385, :].sum(dim=1, keepdim=True) / pw_body).expand(-1, self.num_bands, -1)
            ipd_body = (ms_cross_im[:, 13:385, :].sum(dim=1, keepdim=True) / pw_body).expand(-1, self.num_bands, -1)

            u_odd = torch.cat((ild_band, ipd_band, ild_body, ipd_body), dim=1).to(param_dtype)  # (B, 4*K, T)
            base_odd = (0.55 * ild_band + 0.30 * ipd_band + 0.65 * ild_body + 0.30 * ipd_body).to(param_dtype)
            return feat_2d, u_odd, base_odd, mid, side

    def _forward_backbone(
        self,
        feat_2d: torch.Tensor,
        u_odd: torch.Tensor,
        base_odd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure real-valued backbone `(feat_2d, u_odd, base_odd) -> (o_real, sigma_odd_bands)` for `torch.compile`."""
        b, _, _, t_frames = feat_2d.shape
        s = self.stem_2d(feat_2d)
        s = s.reshape(b, self.stem_channels, self.num_bands, self.bins_per_band // 2, t_frames)
        s = s.permute(0, 2, 1, 3, 4).reshape(b, self.num_bands * self.stem_channels * (self.bins_per_band // 2), t_frames)

        z_bands = self.band_proj(s).reshape(b, self.num_bands, self.band_dim, t_frames)
        for axial_blk in self.axial_roformer:
            z_bands = axial_blk(z_bands)
        z_bands_flat = z_bands.reshape(b, self.num_bands * self.band_dim, t_frames)

        h = self.norm(self.to_backbone(z_bands_flat).transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        h = h + self.band_skip_proj(z_bands_flat)
        o_real = self.out(self.final_norm(h.transpose(1, 2))).transpose(1, 2).float()
        sigma_odd_bands = self.odd_anchor(u_odd, base_odd).float()
        return o_real, sigma_odd_bands

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Refine complex STFT `(B, 2, 2048, T)` (or `2049`, or 3D `(N, 2048, T)`) -> `(..., 2049, T)`."""
        is_3d_mono = x.ndim == 3
        if is_3d_mono:
            x_4d = x.unsqueeze(1).expand(-1, 2, -1, -1)
        elif x.ndim == 4 and x.shape[1] == 2:
            x_4d = x
        else:
            raise ValueError(f"Expected (B, 2, F, T) or (N, F, T) complex STFT, got {tuple(x.shape)}")

        if x_4d.shape[2] == self.input_freq_bins + 1:
            x_work = x_4d[:, :, :-1, :]
        elif x_4d.shape[2] == self.input_freq_bins:
            x_work = x_4d
        else:
            raise ValueError(f"Expected {self.input_freq_bins} or {self.input_freq_bins + 1} bins, got {x_4d.shape[2]}")

        b, _, f_bins, t_frames = x_work.shape
        x_c64 = x_work.to(torch.complex64)
        param_dtype = self.to_backbone.weight.dtype

        # 1. Sub-4.5 kHz (bins 0..384) untouched bit-exact pass-through slice
        f_act = self.first_active_bin
        low_unchanged = x_c64[:, :, :f_act, :]

        # 2. Real-valued L<->R equivariant backbone forward (runs in bf16 if autocast is enabled)
        feat_2d, u_odd, base_odd, mid_full, side_full = self._build_even_and_odd_inputs(x_c64, param_dtype)
        o_real, sigma_odd_bands = self._forward_backbone(feat_2d, u_odd, base_odd)

        # Force exact IEEE-754 float32 / complex64 for all post-backbone mask, Gerzonphasor, and energy-cap algebra
        # so bf16 autocast never downcasts matmul/epsilons or triggers sqrt(0) DivBackward0 singularities!
        with torch.amp.autocast(x_c64.device.type, enabled=False):
            o_real = o_real.float()
            sigma_odd_bands = sigma_odd_bands.float()

            n_act = self.active_bins
            n_ult = self.ult_bins
            c = 0
            o_m = o_real[:, c : c + n_act]; c += n_act
            o_s = o_real[:, c : c + n_act]; c += n_act
            o_psi = o_real[:, c : c + n_act]; c += n_act
            o_theta = o_real[:, c : c + n_act]; c += n_act
            o_ult_mag = o_real[:, c : c + n_ult]; c += n_ult
            o_ult_phi = o_real[:, c : c + n_ult]

            # 3. Rational Hill frame-local silence gate (exact 0.0 on digital silence, L<->R invariant)
            pow_ms_full = mid_full.real.square() + mid_full.imag.square() + side_full.real.square() + side_full.imag.square()
            e_act_sq = 0.5 * torch.mean(pow_ms_full[:, 16:1536, :], dim=1, keepdim=True)  # (B, 1, T)
            tau_sq = self.silence_threshold_rms * self.silence_threshold_rms
            g_sil = e_act_sq / (e_act_sq + tau_sq + 1e-24)  # O(||X||^2), exact 0.0 on zeros

            # 4. Attenuate-bounded fine Mid & Side masks on active bins [385..2047] (strictly <= 1.0, NO 19.5kHz brickwall!)
            c_m = self.decomb_min_gain + (1.0 - self.decomb_min_gain) * torch.sigmoid(self.decomb_mid_logit.float())
            c_s = self.decomb_min_gain + (1.0 - self.decomb_min_gain) * torch.sigmoid(self.decomb_side_logit.float())
            res_gate = torch.sigmoid(self.residual_mix_logit.float())
            w_c = self.w_cross[:, f_act:, :].float()  # (1, active_bins, 1)

            raw_m_mask = self.active_floor_gain + (1.0 - self.active_floor_gain) * torch.sigmoid(o_m + 1.5)
            raw_s_mask = self.active_floor_gain + (1.0 - self.active_floor_gain) * torch.sigmoid(o_s + 1.5)
            hi_m = g_sil * c_m * raw_m_mask
            hi_s = g_sil * c_s * raw_s_mask

            g_m = torch.clamp(1.0 - (w_c * res_gate) * (1.0 - hi_m), min=0.0, max=1.0)
            g_s = torch.clamp(1.0 - (w_c * res_gate) * (1.0 - hi_s), min=0.0, max=1.0)

            m_act = mid_full[:, f_act:, :]
            s_act = side_full[:, f_act:, :]
            m_prime = m_act * g_m
            s_prime = s_act * g_s

            # 5. Unitary Odd-Equivariant Gerzon ERB Quadrature Stereo Air (> 5.0 kHz)
            sigma_odd = torch.matmul(self.band_to_act_interp.float(), sigma_odd_bands)  # (B, active_bins, T) in (-1, 1)
            psi_erb_act = self.psi_erb[:, f_act:, :].float()  # (1, active_bins, 1) in [-1, 1]
            w_air_act = self.w_air[:, f_act:, :].float()      # (1, active_bins, 1), 0.0 <= 5.0 kHz

            psi_signed = self.max_psi_rad * w_air_act * g_sil * torch.tanh(o_psi)  # in [-0.58, +0.58]
            psi_for_cos = sigma_odd * psi_erb_act * psi_signed                     # exact odd angle alpha_erb
            m_tilde_base = torch.cos(psi_for_cos) * m_prime

            # Quadrature phase strictly anchored around +pi/2 (90 deg +- 10.8 deg Gerzon quadrature)
            # so Re(M * S*) ~ 0 always holds and psi directly opens 4-16 kHz IC without amplitude-panning collapse!
            theta_quad = (0.5 * math.pi) + (0.06 * math.pi) * torch.tanh(o_theta)
            quad_phasor = torch.polar(torch.ones_like(theta_quad), theta_quad)

            # Gate Gerzon quadrature injection by existing M/S stereo width so already-wide frames
            # never cross |S_tilde| > |M_tilde| (which would flip inter-channel coherence negative).
            m_mag = torch.sqrt(m_prime.real.square() + m_prime.imag.square() + 1e-24)
            s_mag = torch.sqrt(s_prime.real.square() + s_prime.imag.square() + 1e-24)
            width_headroom = torch.clamp(1.0 - s_mag / (m_mag + 1e-7), min=0.0, max=1.0)
            side_inj_gain = torch.sin(psi_for_cos) * width_headroom
            s_tilde_raw = s_prime + (side_inj_gain * m_prime) * quad_phasor

            # Smooth C^infinity energy ceiling + Mid-dominance bound (never widen past |S| == max(|M_tilde|, |S_prime|))
            e_in_act = m_act.real.square() + m_act.imag.square() + s_act.real.square() + s_act.imag.square()
            e_m_tilde = m_tilde_base.real.square() + m_tilde_base.imag.square()
            e_s_prime = s_prime.real.square() + s_prime.imag.square()
            e_s_raw = s_tilde_raw.real.square() + s_tilde_raw.imag.square()
            e_avail = torch.minimum(
                torch.clamp((1.0 - 1e-6) * e_in_act - e_m_tilde, min=0.0),
                torch.maximum(e_m_tilde, e_s_prime),
            )
            q_s = e_avail / torch.clamp(e_s_raw, min=1e-12)
            s_cap_smooth = torch.clamp(torch.sqrt(q_s + 1e-12) - 1e-6, min=0.0, max=1.0)
            s_cap = torch.where(e_s_raw > e_avail, s_cap_smooth, torch.ones_like(s_cap_smooth))
            s_tilde_base = s_tilde_raw * s_cap

            # 6. Cubic Silence-Gated 20.4 - 24.0 kHz Air Synthesis (bins 1740..2047; Nyquist bin 2048 == 0.0)
            if self.ultra_synth_scale > 0.0 and n_ult > 0:
                hf_pow_mean = torch.mean(pow_ms_full[:, 1024 : self.split_ultra_bin, :], dim=1, keepdim=True)
                e_hf = hf_pow_mean / torch.sqrt(hf_pow_mean + 1e-24)  # O(||X||^1), exact 0.0 at silence!
                ult_amp = g_sil * e_hf * self.ultra_synth_scale * F.relu(torch.tanh(o_ult_mag))  # (B, n_ult, T)

                # Octave-doubled harmonic phase from 10.2 - 12.0 kHz Mid bins (EVEN under L <-> R swap!)
                m_half = mid_full[:, self.ult_half_bins, :]
                m_half_mag = torch.sqrt(m_half.real.square() + m_half.imag.square() + 1e-24)
                u_half = m_half / m_half_mag
                harm2_phasor = u_half * u_half  # exp(j * 2 * angle(M(f//2)))
                ult_rot = torch.polar(torch.ones_like(o_ult_phi), math.pi * g_sil * torch.tanh(o_ult_phi))
                ult_complex = ult_amp * harm2_phasor * ult_rot

                u_offset = self.split_ultra_bin - f_act
                psi_ult = psi_for_cos[:, u_offset:, :]
                inj_ult = side_inj_gain[:, u_offset:, :]
                quad_ult = quad_phasor[:, u_offset:, :]

                dm_ult = torch.cos(psi_ult) * ult_complex
                ds_ult = (inj_ult * ult_complex) * quad_ult

                e_used_base = e_m_tilde + (s_tilde_base.real.square() + s_tilde_base.imag.square())
                e_rem_for_ult = torch.clamp(
                    e_in_act.sum(dim=1, keepdim=True) - e_used_base[:, :u_offset, :].sum(dim=1, keepdim=True),
                    min=0.0,
                )

                m_cand = m_tilde_base[:, u_offset:, :] + dm_ult
                s_cand = s_tilde_base[:, u_offset:, :] + ds_ult
                e_ult_cand = (
                    m_cand.real.square() + m_cand.imag.square() + s_cand.real.square() + s_cand.imag.square()
                ).sum(dim=1, keepdim=True)
                q_ult = e_rem_for_ult / torch.clamp(e_ult_cand, min=1e-12)
                ult_cap_smooth = torch.clamp(torch.sqrt(q_ult + 1e-12) - 1e-6, min=0.0, max=1.0)
                ult_cap = torch.where(e_ult_cand > e_rem_for_ult, ult_cap_smooth, torch.ones_like(ult_cap_smooth))

                m_tilde = torch.cat((m_tilde_base[:, :u_offset, :], m_cand * ult_cap), dim=1)
                s_tilde = torch.cat((s_tilde_base[:, :u_offset, :], s_cand * ult_cap), dim=1)
            else:
                m_tilde = m_tilde_base
                s_tilde = s_tilde_base

            # 7. Inverse unitary M/S -> L/R on active bins + exact 0.0 Nyquist bin 2048
            hi_left = (m_tilde + s_tilde) * INV_SQRT2
            hi_right = (m_tilde - s_tilde) * INV_SQRT2
            hi_stereo = torch.stack((hi_left, hi_right), dim=1)  # (B, 2, active_bins, T)

            nyquist = torch.zeros((b, 2, 1, t_frames), dtype=torch.complex64, device=x_c64.device)
            out_4d = torch.cat((low_unchanged, hi_stereo, nyquist), dim=2)  # (B, 2, 2049, T)
            out = out_4d[:, 0] if is_3d_mono else out_4d

        if return_diagnostics:
            diag = {
                "g_m": g_m,
                "g_s": g_s,
                "psi_rad": psi_signed * torch.abs(sigma_odd),
                "sigma_odd": sigma_odd,
                "g_sil": g_sil,
                "m_tilde": m_tilde,
                "s_tilde": s_tilde,
            }
            return out, diag
        return out

    @torch.inference_mode()
    def refine_stft_streaming(
        self,
        spec_coarse: torch.Tensor,
        chunk_stft_frames: int = 512,
        trim_margin_frames: int = 64,
    ) -> torch.Tensor:
        """Overlap-trim streaming evaluation (`trim_margin = 64 >= RF_t = 47` -> seam error `< 1e-6`)."""
        total_t = spec_coarse.shape[-1]
        if total_t <= chunk_stft_frames:
            return self.forward(spec_coarse)
        interior_step = chunk_stft_frames - 2 * trim_margin_frames
        if interior_step <= 0:
            raise ValueError("chunk_stft_frames must exceed 2 * trim_margin_frames")
        chunks_out: list[torch.Tensor] = []
        cursor = 0
        while cursor < total_t:
            end_interior = min(total_t, cursor + interior_step)
            win_start = max(0, cursor - trim_margin_frames)
            win_end = min(total_t, end_interior + trim_margin_frames)
            sub_out = self.forward(spec_coarse[..., win_start:win_end])
            cut_l = cursor - win_start
            cut_r = cut_l + (end_interior - cursor)
            chunks_out.append(sub_out[..., cut_l:cut_r])
            cursor = end_interior
        return torch.cat(chunks_out, dim=-1)

    @torch.inference_mode()
    def refine_waveform(
        self,
        wav_stereo: torch.Tensor,
        chunk_stft_frames: int = 512,
        use_cpu_pocketfft: bool = True,
    ) -> torch.Tensor:
        orig_2d = wav_stereo.ndim == 2
        if orig_2d:
            wav_stereo = wav_stereo.unsqueeze(0)
        orig_len = wav_stereo.shape[-1]
        rem = orig_len % HOP_LENGTH
        x_in = F.pad(wav_stereo, (0, HOP_LENGTH - rem)) if rem != 0 else wav_stereo
        spec_in = stft_exact_4096(x_in)[:, :, :-1, :]
        spec_out = self.refine_stft_streaming(spec_in, chunk_stft_frames=chunk_stft_frames)
        wav_out = istft_exact_4096(spec_out, original_length=x_in.shape[-1], use_cpu_pocketfft=use_cpu_pocketfft)
        wav_out = wav_out[..., :orig_len]
        return wav_out.squeeze(0) if orig_2d else wav_out

    def export_pretrained(self, export_dir: Path | str, extra_meta: dict | None = None) -> None:
        out = Path(export_dir)
        out.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out / "refiner.safetensors"))
        cfg = {
            "arch": "SpecRefinerUniversal4096",
            "input_freq_bins": self.input_freq_bins,
            "num_bands": self.num_bands,
            "stem_channels": self.stem_channels,
            "band_dim": self.band_dim,
            "dim": self.dim,
            "intermediate_dim": self.intermediate_dim,
            "num_layers": self.num_layers,
            "layer_norm_eps": self.layer_norm_eps,
            "f_cross_start_hz": self.f_cross_start_hz,
            "f_cross_full_hz": self.f_cross_full_hz,
            "f_air_start_hz": self.f_air_start_hz,
            "f_air_full_hz": self.f_air_full_hz,
            "f_ultra_synth_hz": self.f_ultra_synth_hz,
            "active_floor_gain": self.active_floor_gain,
            "decomb_min_gain": self.decomb_min_gain,
            "max_psi_rad": self.max_psi_rad,
            "erb_lobe_cam": self.erb_lobe_cam,
            "ultra_synth_scale": self.ultra_synth_scale,
            "silence_threshold_rms": self.silence_threshold_rms,
        }
        if extra_meta:
            cfg.update(extra_meta)
        (out / "refiner_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_export(
        cls, export_dir: Path | str, device: str | torch.device = "cpu"
    ) -> "SpecRefinerUniversal4096":
        d = Path(export_dir)
        if d.is_dir():
            sf_path = d / "spec_refiner_4096.safetensors"
            if not sf_path.is_file():
                sf_path = d / "refiner.safetensors"
            cfg_path = d / "refiner_config.json"
        else:
            sf_path = d
            cfg_path = d.with_name("refiner_config.json")
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"Missing required refiner_config.json next to {sf_path}. "
                "Place refiner_config.json alongside the weights or run `python -m acemusic.studio.cli download`."
            )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        init_keys = (
            "input_freq_bins",
            "num_bands",
            "stem_channels",
            "band_dim",
            "dim",
            "intermediate_dim",
            "num_layers",
            "layer_norm_eps",
            "f_cross_start_hz",
            "f_cross_full_hz",
            "f_air_start_hz",
            "f_air_full_hz",
            "f_ultra_synth_hz",
            "active_floor_gain",
            "decomb_min_gain",
            "max_psi_rad",
            "erb_lobe_cam",
            "ultra_synth_scale",
            "silence_threshold_rms",
        )
        kwargs = {k: cfg[k] for k in init_keys if k in cfg}
        model = cls(**kwargs)
        state = load_file(str(sf_path), device="cpu")
        model.load_state_dict(state, strict=True)
        return model.eval().requires_grad_(False).to(device)
