"""AceSpecEncoderV2: Dual-resolution spectral encoder for ACE Music V1 Flash (`84.15M` parameters).

Architecture:
1. Dual-resolution STFT front-end (`pad_left = n_fft//2, pad_right = n_fft//2 - hop//2`):
   - Stream A (`n_fft=4096, hop=480`, 2,048 bins = 11.72 Hz/bin): 7-stage spectral pyramid over
     10 stereo planes `[L_re, L_im, R_re, R_im, Mid_re, Mid_im, Side_re, Side_im, log|Mid|, log|Side|]`.
   - Stream B (`n_fft=960, hop=480`, 480 bins, 20 ms window): 7-stage transient pyramid.
2. 25 Hz sequence bottleneck (`D=768`, 6x hybrid ConvNeXt1D + bidirectional RoPE PyTorch SDPA blocks).
3. Optional closed-loop spectral residual corrector (`6.0M` parameters, `z0 -> SpecDecoder_spec(z0) -> dS -> z1`)
   active whenever `spec_decoder` is passed to `encode()` or `encode_full_song_overlap()`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint


class FusedSnakeBeta2d(nn.Module):
    """Per-frequency-bin periodic SnakeBeta activation operating directly on `[B, C, T, F]` without transposes."""

    def __init__(self, num_freq_bins: int, sample_rate: int = 48000):
        super().__init__()
        freqs = torch.linspace(0.0, sample_rate / 2.0, num_freq_bins + 1)[:-1]
        init_alpha = torch.log(freqs / freqs.mean().clamp_min(1e-6) + 1e-6)
        self.alpha = nn.Parameter(init_alpha.view(1, 1, 1, num_freq_bins))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, num_freq_bins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.exp(self.alpha.float()).to(dtype=x.dtype)
        inv_b = torch.exp(-self.beta.float()).to(dtype=x.dtype)
        s = torch.sin(x * a)
        return x + (s * s) * inv_b


class FusedSnakeBeta1d(nn.Module):
    """Per-channel periodic SnakeBeta activation over `[B, C, T]`."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.exp(self.alpha.float()).to(dtype=x.dtype)
        inv_b = torch.exp(-self.beta.float()).to(dtype=x.dtype)
        s = torch.sin(x * a)
        return x + (s * s) * inv_b


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class SpectralDownBlock2d(nn.Module):
    """Pre-activated `channels_last`-friendly 2D spectral residual block with strided frequency/time downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int], in_freq_bins: int):
        super().__init__()
        st_t, st_f = stride
        self.stride = (st_t, st_f)
        self.act1 = FusedSnakeBeta2d(in_freq_bins)
        self.conv1 = weight_norm(nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1))
        self.act2 = FusedSnakeBeta2d(in_freq_bins)

        kt = max(3, 2 * st_t)
        kf = max(3, 2 * st_f)
        pt = (kt - st_t) // 2
        pf = (kf - st_f) // 2
        # For odd (kt - st_t), e.g. kt=3, st_t=2 -> pad=1 gives exact ceil(T/2) when T is even?
        # Check: T=512, k=4, s=2, p=1 -> floor((512 + 2 - 4)/2) + 1 = 255 + 1 = 256!
        # Check: F=512, k=8, s=4, p=2 -> floor((512 + 4 - 8)/4) + 1 = 127 + 1 = 128!
        # Check: F=240, k=6, s=3, p=1 -> floor((240 + 2 - 6)/3) + 1 = 78 + 1 = 79 (need asymmetric pad (1,2) for s=3!).
        self.asym_pad_f = (kt - st_t != 2 * pt) or (kf - st_f != 2 * pf)
        if self.asym_pad_f:
            pad_t_total = kt - st_t
            pad_f_total = kf - st_f
            self._manual_pad = (
                pad_f_total // 2,
                pad_f_total - pad_f_total // 2,
                pad_t_total // 2,
                pad_t_total - pad_t_total // 2,
            )
            self.conv2 = weight_norm(nn.Conv2d(in_ch, out_ch, kernel_size=(kt, kf), stride=stride, padding=0))
        else:
            self._manual_pad = (0, 0, 0, 0)
            self.conv2 = weight_norm(nn.Conv2d(in_ch, out_ch, kernel_size=(kt, kf), stride=stride, padding=(pt, pf)))

        self.has_shortcut = (in_ch != out_ch) or (stride != (1, 1))
        if self.has_shortcut:
            self.pool = nn.AvgPool2d(kernel_size=stride, stride=stride) if stride != (1, 1) else nn.Identity()
            self.proj = weight_norm(nn.Conv2d(in_ch, out_ch, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = self.proj(self.pool(x)) if self.has_shortcut else x
        h = self.conv1(self.act1(x))
        h = self.act2(h)
        if self.asym_pad_f:
            h = F.pad(h, self._manual_pad)
        h = self.conv2(h)
        return h + sc


class RotaryEmbedding1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.float())  # [T, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, D]
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


class HybridConvRoPEBlock(nn.Module):
    """25 Hz sequence block: 7-tap depthwise ConvNeXt + bidirectional RoPE SDPA + SwiGLU."""

    def __init__(self, dim: int = 768, heads: int = 12, mlp_dim: int = 2048, layer_scale_init: float = 1e-2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        assert self.head_dim * heads == dim

        # 1. Local 7-tap ConvNeXt branch (280 ms local transient sharpness)
        self.dw_norm = RMSNorm(dim)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.dw_pw1 = nn.Linear(dim, dim * 2)
        self.dw_pw2 = nn.Linear(dim * 2, dim)
        self.gamma_conv = nn.Parameter(torch.full((dim,), layer_scale_init))

        # 2. Global bidirectional RoPE scaled-dot-product attention branch
        self.attn_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.gamma_attn = nn.Parameter(torch.full((dim,), layer_scale_init))

        # 3. SwiGLU FFN branch
        self.ffn_norm = RMSNorm(dim)
        self.w12 = nn.Linear(dim, mlp_dim * 2, bias=False)
        self.w3 = nn.Linear(mlp_dim, dim, bias=False)
        self.gamma_ffn = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.dw_norm(x)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.dw_pw2(F.silu(self.dw_pw1(h)))
        x = x + h * self.gamma_conv.to(x.dtype)

        b, t, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(b, t, d))
        x = x + attn_out * self.gamma_attn.to(x.dtype)

        g1, g2 = self.w12(self.ffn_norm(x)).chunk(2, dim=-1)
        ffn_out = self.w3(F.silu(g1) * g2)
        x = x + ffn_out * self.gamma_ffn.to(x.dtype)
        return x


class DuplexResidualCorrector(nn.Module):
    """Stage-B Closed-Loop Spectral Residual Encoder (`[z0, Spec_in - SpecDecoder(z0)] -> dz`)."""

    def __init__(self, latent_dim: int = 128, seq_dim: int = 384):
        super().__init__()
        self.latent_dim = latent_dim
        # 8 duplex residual planes @ 4096-pt (2048 bins): 4 [L,R,M,S] log-mag diffs + 4 tapered <1.8 kHz complex diffs
        self.in_conv = weight_norm(nn.Conv2d(8, 24, kernel_size=5, padding=2))
        specs = [
            (24, 32, (1, 4), 2048),   # -> 512
            (32, 48, (1, 4), 512),    # -> 128
            (48, 64, (1, 4), 128),    # -> 32
            (64, 96, (2, 2), 32),     # -> 16, 50 Hz
            (96, 128, (2, 2), 16),    # -> 8,  25 Hz
        ]
        self.pyramid = nn.ModuleList([SpectralDownBlock2d(ic, oc, st, fb) for ic, oc, st, fb in specs])
        self.fuse_proj = nn.Linear(128 * 8 + latent_dim, seq_dim)
        self.rope = RotaryEmbedding1D(seq_dim // 6)
        self.seq_blocks = nn.ModuleList(
            [HybridConvRoPEBlock(dim=seq_dim, heads=6, mlp_dim=seq_dim * 3, layer_scale_init=1e-2) for _ in range(2)]
        )
        self.out_norm = RMSNorm(seq_dim)
        self.out_head = nn.Linear(seq_dim, latent_dim)
        # Zero-init residual head & per-channel gate so Stage B starts as exact identity `z1 == z0`!
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.res_gate = nn.Parameter(torch.zeros(1, latent_dim, 1))

        # Smooth cosine low-pass taper for complex phase residual (1.0 below 1,350 Hz -> 0.0 above 1,850 Hz)
        freqs = torch.linspace(0.0, 24000.0, 2049)[:-1]
        taper = ((1850.0 - freqs) / (1850.0 - 1350.0)).clamp(0.0, 1.0)
        taper = 0.5 * (1.0 - torch.cos(math.pi * taper))
        self.register_buffer("low_phase_taper", taper.view(1, 1, 1, 2048), persistent=False)

    def build_duplex_error_planes(
        self,
        l_in: torch.Tensor,
        r_in: torch.Tensor,
        l_hat: torch.Tensor,
        r_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Build `[B, 8, T_100hz, 2048]` Duplex Spectral Error without any iSTFT/STFT round-trip!"""
        # Inputs are `[B, 2, T_100hz, 2048]` float32 (channel 0 = real, channel 1 = imag)
        t_min = min(l_in.shape[2], l_hat.shape[2])
        li, ri = l_in[:, :, :t_min].float(), r_in[:, :, :t_min].float()
        lh, rh = l_hat[:, :, :t_min].float(), r_hat[:, :, :t_min].float()

        mi, si = (li + ri) * 0.70710678, (li - ri) * 0.70710678
        mh, sh = (lh + rh) * 0.70710678, (lh - rh) * 0.70710678

        def _log_mag(c2: torch.Tensor) -> torch.Tensor:
            return (c2[:, 0].pow(2) + c2[:, 1].pow(2) + 1e-8).sqrt().add(1e-4).log()

        # 4 full-band [0-24 kHz] signed log-magnitude error planes (clamped to [-3, +3] Np for stability)
        d_log_l = (_log_mag(li) - _log_mag(lh)).clamp(-3.0, 3.0) * 0.35
        d_log_r = (_log_mag(ri) - _log_mag(rh)).clamp(-3.0, 3.0) * 0.35
        d_log_m = (_log_mag(mi) - _log_mag(mh)).clamp(-3.0, 3.0) * 0.35
        d_log_s = (_log_mag(si) - _log_mag(sh)).clamp(-3.0, 3.0) * 0.35

        # 4 low-frequency (<1.85 kHz) Mid & Side complex phase/waveform residual planes
        taper = self.low_phase_taper.to(device=li.device, dtype=torch.float32)
        dm_c = ((mi - mh) * taper).clamp(-4.0, 4.0) * 0.25  # [B, 2, T, 2048]
        ds_c = ((si - sh) * taper).clamp(-4.0, 4.0) * 0.25  # [B, 2, T, 2048]

        planes = torch.cat(
            [
                d_log_l.unsqueeze(1),
                d_log_r.unsqueeze(1),
                d_log_m.unsqueeze(1),
                d_log_s.unsqueeze(1),
                dm_c,
                ds_c,
            ],
            dim=1,
        )
        return planes.contiguous(memory_format=torch.channels_last)

    def forward(self, z0_b_d_t: torch.Tensor, err_planes_8: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(err_planes_8.to(dtype=z0_b_d_t.dtype))
        for blk in self.pyramid:
            h = blk(h)
        # h: [B, 128, T_25hz, 8]
        b, c, t_out, f_out = h.shape
        t_lat = z0_b_d_t.shape[-1]
        if t_out != t_lat:
            h = h[:, :, :t_lat, :]
        h_flat = h.permute(0, 2, 1, 3).reshape(b, z0_b_d_t.shape[-1], c * f_out)
        cat_in = torch.cat([h_flat, z0_b_d_t.transpose(1, 2)], dim=-1)
        s = self.fuse_proj(cat_in)
        cos, sin = self.rope(s.shape[1], s.device, s.dtype)
        for sb in self.seq_blocks:
            s = sb(s, cos, sin)
        dz = self.out_head(self.out_norm(s)).transpose(1, 2)  # [B, 128, T_25hz]
        return z0_b_d_t + torch.tanh(self.res_gate.to(dz.dtype)) * dz


class AceSpecEncoderV2(nn.Module):
    """Clean-Sheet V2 48 kHz Stereo -> ACE EAR-VAE2 `[B, 128, T_25hz]` Dual-Scale Closed-Loop Encoder."""

    VERSION = "2.0"
    HOP_LENGTH = 480
    SAMPLES_PER_LATENT = 1920  # 40 ms @ 48 kHz = 25 Hz

    def __init__(
        self,
        latent_dim: int = 128,
        seq_dim: int = 768,
        seq_layers: int = 6,
        seq_heads: int = 12,
        enable_closed_loop: bool = True,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.seq_dim = int(seq_dim)
        self.seq_layers = int(seq_layers)
        self.seq_heads = int(seq_heads)
        self.enable_closed_loop = bool(enable_closed_loop)

        self.register_buffer("win_4096", torch.hann_window(4096), persistent=False)
        self.register_buffer("win_960", torch.hann_window(960), persistent=False)

        # --- Stream A: 4096-pt (2,048-bin, 11.72 Hz/bin) Exact ACE-Mirror Pyramid ---
        self.in_conv_4096 = weight_norm(nn.Conv2d(10, 64, kernel_size=5, padding=2))
        specs_4096 = [
            (64, 96, (1, 2), 2048),    # -> 1024
            (96, 128, (1, 2), 1024),   # -> 512
            (128, 192, (1, 4), 512),   # -> 128
            (192, 256, (1, 2), 128),   # -> 64
            (256, 320, (1, 2), 64),    # -> 32
            (320, 384, (2, 2), 32),    # -> 16, 50 Hz
            (384, 512, (2, 2), 16),    # -> 8,  25 Hz
        ]
        self.stream_4096 = nn.ModuleList([SpectralDownBlock2d(ic, oc, st, fb) for ic, oc, st, fb in specs_4096])
        self.post_4096 = SpectralDownBlock2d(512, 512, (1, 1), 8)
        dim_a = (seq_dim * 3) // 4  # 576
        dim_b = seq_dim - dim_a     # 192
        self.proj_4096 = nn.Linear(512 * 8, dim_a)

        # --- Stream B: 960-pt (480-bin, 20 ms window) Fast Transient Pyramid ---
        self.in_conv_960 = weight_norm(nn.Conv2d(10, 32, kernel_size=5, padding=2))
        specs_960 = [
            (32, 48, (1, 2), 480),     # -> 240
            (48, 64, (1, 2), 240),     # -> 120
            (64, 96, (1, 3), 120),     # -> 40
            (96, 128, (1, 2), 40),     # -> 20
            (128, 160, (1, 2), 20),    # -> 10
            (160, 192, (2, 2), 10),    # -> 5, 50 Hz
            (192, 192, (2, 1), 5),     # -> 5, 25 Hz
        ]
        self.stream_960 = nn.ModuleList([SpectralDownBlock2d(ic, oc, st, fb) for ic, oc, st, fb in specs_960])
        self.proj_960 = nn.Linear(192 * 5, dim_b)

        # --- 25 Hz Sequence Backbone (5.12s+ Context) ---
        self.rope = RotaryEmbedding1D(seq_dim // seq_heads)
        self.seq_blocks = nn.ModuleList(
            [
                HybridConvRoPEBlock(dim=seq_dim, heads=seq_heads, mlp_dim=(seq_dim * 8) // 3, layer_scale_init=1e-2)
                for _ in range(seq_layers)
            ]
        )
        self.z0_norm = RMSNorm(seq_dim)
        self.z0_head = nn.Linear(seq_dim, latent_dim)

        # --- Stage B: Closed-Loop Duplex Spectral Residual Refiner ---
        self.residual_corrector = DuplexResidualCorrector(latent_dim=latent_dim, seq_dim=seq_dim // 2) if enable_closed_loop else None

        # Optimize all 2D Convs to `channels_last` memory format for Ada Tensor Cores
        self._apply_channels_last_2d()

    def _apply_channels_last_2d(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.to(memory_format=torch.channels_last)

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "arch": "AceSpecEncoderV2",
            "version": self.VERSION,
            "latent_dim": self.latent_dim,
            "seq_dim": self.seq_dim,
            "seq_layers": self.seq_layers,
            "seq_heads": self.seq_heads,
            "enable_closed_loop": self.enable_closed_loop,
        }

    def save_weights(self, out_path: str | Path, dtype: torch.dtype = torch.bfloat16, extra_meta: dict[str, str] | None = None) -> None:
        sd = {}
        for k, v in self.state_dict().items():
            # Keep 1D/small sensitive parameters (SnakeBeta log-alpha/beta, weight_norm g, RMSNorm, LayerScale, bias) in exact FP32!
            keep_fp32 = (v.ndim <= 1) or (v.numel() <= 16384) or ("alpha" in k) or ("beta" in k) or ("original0" in k)
            t_dtype = torch.float32 if keep_fp32 else dtype
            sd[k] = v.detach().to(device="cpu", dtype=t_dtype).contiguous()
        meta = {"ace_spec_encoder_config": json.dumps(self.get_config_dict())}
        if extra_meta:
            meta.update({str(k): str(v) for k, v in extra_meta.items()})
        save_file(sd, str(out_path), metadata=meta)

    def load_weights(self, ckpt_path: str | Path, strict: bool = True) -> None:
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        self.load_state_dict(sd, strict=strict)
        self._apply_channels_last_2d()

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        fold_weight_norm: bool = True,
        dtype: torch.dtype | None = None,
    ) -> "AceSpecEncoderV2":
        from torch.nn.utils.parametrize import remove_parametrizations

        dev = torch.device(device)
        p = Path(ckpt_path)
        if p.is_dir():
            sf_p = p / "spec_encoder_4096.safetensors"
            if not sf_p.is_file():
                sf_p = p / "ace_spec_encoder_v2.safetensors"
            cfg_p = p / "spec_encoder_config.json"
        else:
            sf_p = p
            cfg_p = p.with_name("spec_encoder_config.json")
        ext_cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        with safe_open(str(sf_p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            meta_cfg = json.loads(meta["ace_spec_encoder_config"]) if "ace_spec_encoder_config" in meta else {}
            cfg = {**meta_cfg, **ext_cfg}
            sd = {k: f.get_tensor(k) for k in f.keys()}
        model = cls(
            latent_dim=int(cfg.get("latent_dim", 128)),
            seq_dim=int(cfg.get("seq_dim", 768)),
            seq_layers=int(cfg.get("seq_layers", 6)),
            seq_heads=int(cfg.get("seq_heads", 12)),
            enable_closed_loop=bool(cfg.get("enable_closed_loop", True)),
        )
        model.load_state_dict(sd, strict=True)
        if fold_weight_norm:
            for m in model.modules():
                if isinstance(m, nn.Conv2d) and hasattr(m, "parametrizations") and "weight" in m.parametrizations:
                    remove_parametrizations(m, "weight", leave_parametrized=True)
        target_dtype = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        model = model.to(device=dev)
        if target_dtype != torch.float32:
            for m in model.modules():
                if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                    m.to(dtype=target_dtype)
        model._apply_channels_last_2d()
        return model.eval()

    @staticmethod
    def stft_aligned(wav_b_n: torch.Tensor, n_fft: int, hop_length: int, window: torch.Tensor) -> torch.Tensor:
        """Exact zero-drift STFT matching `SpecDecoder`'s `istft(center=True)`: returns `[B, 2, T_100hz, n_fft//2]`."""
        pad_left = n_fft // 2
        pad_right = n_fft // 2 - hop_length // 2
        xp = F.pad(wav_b_n.float(), (pad_left, pad_right), mode="constant", value=0.0)
        spec = torch.stft(
            xp, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, center=False, return_complex=True, onesided=True
        )[:, :-1, :]  # drop Nyquist -> [B, F, T]
        return torch.stack([spec.real, spec.imag], dim=1).permute(0, 1, 3, 2).contiguous()  # [B, 2, T, F]

    @staticmethod
    def _build_10_planes(l_c2: torch.Tensor, r_c2: torch.Tensor) -> torch.Tensor:
        """Construct `[B, 10, T, F]` `channels_last` stereo + Mid/Side + log-magnitude representation."""
        m_c2 = (l_c2 + r_c2) * 0.70710678
        s_c2 = (l_c2 - r_c2) * 0.70710678
        log_m = ((m_c2[:, 0].pow(2) + m_c2[:, 1].pow(2) + 1e-8).sqrt().add(1e-4).log() * 0.20).unsqueeze(1)
        log_s = ((s_c2[:, 0].pow(2) + s_c2[:, 1].pow(2) + 1e-8).sqrt().add(1e-4).log() * 0.20).unsqueeze(1)
        out = torch.cat([l_c2, r_c2, m_c2, s_c2, log_m, log_s], dim=1)
        return out.contiguous(memory_format=torch.channels_last)

    @staticmethod
    def tap_decoder_spectrum_4096(spec_decoder: nn.Module, z_b_128_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast spectral-only tap of ComfyUI `AceMusicFlashDecoder` or `SpecDecoder` (NO `iSTFT`!).

        Runs in pure FP16 (`autocast(enabled=False)`) in micro-batches of 2 songs (4 stereo streams) so peak
        transient decoder workspace stays <= 1.6 GB even at B=8 while keeping full Tensor-Core occupancy!
        Returns `(l_hat, r_hat)` each `[B, 2, T*4, 2048]` float32.
        """
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            p = next(spec_decoder.parameters())
            zc_all = z_b_128_t.detach().to(device=p.device, dtype=p.dtype)
            b_all = int(zc_all.shape[0])
            l_list, r_list = [], []
            for i in range(0, b_all, 2):
                zc = zc_all[i : i + 2]
                lh, rh = spec_decoder(zc)
                l_list.append(lh.float())
                r_list.append(rh.float())
            return torch.cat(l_list, dim=0), torch.cat(r_list, dim=0)

    def forward_dual_stage(
        self,
        wav_b_2_n: torch.Tensor,
        spec_decoder: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(z0, z1)` where `z0` is Base 1-pass prediction and `z1` is Closed-Loop refined prediction."""
        if wav_b_2_n.ndim == 2:
            wav_b_2_n = wav_b_2_n.unsqueeze(0)
        n = int(wav_b_2_n.shape[-1])
        rem = n % self.SAMPLES_PER_LATENT
        if rem != 0:
            wav_b_2_n = F.pad(wav_b_2_n, (0, self.SAMPLES_PER_LATENT - rem))

        dev = wav_b_2_n.device
        act_dtype = torch.get_autocast_dtype("cuda") if (dev.type == "cuda" and torch.is_autocast_enabled("cuda")) else self.in_conv_4096.weight.dtype
        w4096 = self.win_4096.to(device=dev, dtype=torch.float32)
        w960 = self.win_960.to(device=dev, dtype=torch.float32)

        l_4096 = self.stft_aligned(wav_b_2_n[:, 0], 4096, self.HOP_LENGTH, w4096)
        r_4096 = self.stft_aligned(wav_b_2_n[:, 1], 4096, self.HOP_LENGTH, w4096)
        in_a = self._build_10_planes(l_4096, r_4096).to(dtype=act_dtype)

        l_960 = self.stft_aligned(wav_b_2_n[:, 0], 960, self.HOP_LENGTH, w960)
        r_960 = self.stft_aligned(wav_b_2_n[:, 1], 960, self.HOP_LENGTH, w960)
        in_b = self._build_10_planes(l_960, r_960).to(dtype=act_dtype)

        # Stream A: 4096-pt pyramid (checkpoint top-3 2048/1024/512-bin blocks during training: huge VRAM savings!)
        ha = self.in_conv_4096(in_a)
        for idx_a, blk in enumerate(self.stream_4096):
            if self.training and ha.requires_grad and idx_a < 3:
                ha = checkpoint(blk, ha, use_reentrant=False)
            else:
                ha = blk(ha)
        ha = self.post_4096(ha)  # [B, 512, T_25, 8]
        b, ca, ta, fa = ha.shape
        fa_flat = self.proj_4096(ha.permute(0, 2, 1, 3).reshape(b, ta, ca * fa))

        # Stream B: 960-pt transient pyramid
        hb = self.in_conv_960(in_b)
        for blk in self.stream_960:
            hb = blk(hb)  # [B, 192, T_25, 5]
        _, cb, tb, fb = hb.shape
        fb_flat = self.proj_960(hb.permute(0, 2, 1, 3).reshape(b, tb, cb * fb))

        t_min = min(fa_flat.shape[1], fb_flat.shape[1])
        seq = torch.cat([fa_flat[:, :t_min], fb_flat[:, :t_min]], dim=-1)  # [B, T_25, 768]
        cos, sin = self.rope(t_min, dev, seq.dtype)
        for sb in self.seq_blocks:
            seq = sb(seq, cos, sin)
        z0 = self.z0_head(self.z0_norm(seq)).transpose(1, 2).contiguous()  # [B, 128, T_25]

        if spec_decoder is not None and self.residual_corrector is not None:
            l_hat, r_hat = self.tap_decoder_spectrum_4096(spec_decoder, z0.detach())
            err_planes = self.residual_corrector.build_duplex_error_planes(l_4096, r_4096, l_hat, r_hat)
            z1 = self.residual_corrector(z0, err_planes)
            return z0, z1
        return z0, z0

    def forward_frozen_base_closed_loop(
        self,
        wav_b_2_n: torch.Tensor,
        spec_decoder: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-loop forward with base encoder under `torch.no_grad()`."""
        assert self.residual_corrector is not None
        if wav_b_2_n.ndim == 2:
            wav_b_2_n = wav_b_2_n.unsqueeze(0)
        n = int(wav_b_2_n.shape[-1])
        rem = n % self.SAMPLES_PER_LATENT
        if rem != 0:
            wav_b_2_n = F.pad(wav_b_2_n, (0, self.SAMPLES_PER_LATENT - rem))

        dev = wav_b_2_n.device
        act_dtype = torch.get_autocast_dtype("cuda") if (dev.type == "cuda" and torch.is_autocast_enabled("cuda")) else self.in_conv_4096.weight.dtype
        w4096 = self.win_4096.to(device=dev, dtype=torch.float32)
        w960 = self.win_960.to(device=dev, dtype=torch.float32)

        with torch.no_grad():
            l_4096 = self.stft_aligned(wav_b_2_n[:, 0], 4096, self.HOP_LENGTH, w4096)
            r_4096 = self.stft_aligned(wav_b_2_n[:, 1], 4096, self.HOP_LENGTH, w4096)
            in_a = self._build_10_planes(l_4096, r_4096).to(dtype=act_dtype)

            l_960 = self.stft_aligned(wav_b_2_n[:, 0], 960, self.HOP_LENGTH, w960)
            r_960 = self.stft_aligned(wav_b_2_n[:, 1], 960, self.HOP_LENGTH, w960)
            in_b = self._build_10_planes(l_960, r_960).to(dtype=act_dtype)

            ha = self.in_conv_4096(in_a)
            for blk in self.stream_4096:
                ha = blk(ha)
            ha = self.post_4096(ha)
            b, ca, ta, fa = ha.shape
            fa_flat = self.proj_4096(ha.permute(0, 2, 1, 3).reshape(b, ta, ca * fa))

            hb = self.in_conv_960(in_b)
            for blk in self.stream_960:
                hb = blk(hb)
            _, cb, tb, fb = hb.shape
            fb_flat = self.proj_960(hb.permute(0, 2, 1, 3).reshape(b, tb, cb * fb))

            t_min = min(fa_flat.shape[1], fb_flat.shape[1])
            seq = torch.cat([fa_flat[:, :t_min], fb_flat[:, :t_min]], dim=-1)
            cos, sin = self.rope(t_min, dev, seq.dtype)
            for sb in self.seq_blocks:
                seq = sb(seq, cos, sin)
            z0 = self.z0_head(self.z0_norm(seq)).transpose(1, 2).contiguous()

            l_hat, r_hat = self.tap_decoder_spectrum_4096(spec_decoder, z0)
            err_planes = self.residual_corrector.build_duplex_error_planes(l_4096, r_4096, l_hat, r_hat)

        z1 = self.residual_corrector(z0.detach(), err_planes)
        return z0.detach(), z1

    def forward(self, wav_b_2_n: torch.Tensor, spec_decoder: nn.Module | None = None) -> torch.Tensor:
        _z0, z1 = self.forward_dual_stage(wav_b_2_n, spec_decoder=spec_decoder)
        return z1

    @torch.inference_mode()
    def encode_track(
        self,
        wav_2_n: torch.Tensor,
        *,
        spec_decoder: nn.Module | None = None,
        window_frames: int = 128,
        stride_frames: int = 96,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Overlap-add crossfaded encoding of arbitrary-length `[2, N]` 48 kHz stereo audio -> `[T_25hz, 128]`."""
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        if wav_2_n.ndim == 3:
            wav_2_n = wav_2_n[0]
        wav_2_n = wav_2_n.to(device=dev, dtype=torch.float32)

        prev_bench = torch.backends.cudnn.benchmark
        if dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
        try:
            # Soft-protect extreme digital overs (>0.98) while preserving natural studio LUFS
            peak = float(wav_2_n.abs().max().item())
            if peak > 0.98:
                width = 480  # 10 ms @ 48k
                env = wav_2_n.abs().amax(dim=0, keepdim=True).unsqueeze(0)
                need = (0.98 / env.clamp_min(1e-9)).clamp(max=1.0)
                need = -F.max_pool1d(-need, 2 * width + 1, 1, width)
                smooth = F.avg_pool1d(need, 2 * width + 1, 1, width, count_include_pad=False)[0]
                wav_2_n = (wav_2_n * smooth).contiguous()

            total_samples = int(wav_2_n.shape[-1])
            total_frames = max(1, (total_samples + self.SAMPLES_PER_LATENT - 1) // self.SAMPLES_PER_LATENT)
            padded_samples = total_frames * self.SAMPLES_PER_LATENT
            if padded_samples > total_samples:
                wav_2_n = F.pad(wav_2_n, (0, padded_samples - total_samples))

            if total_frames <= window_frames:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    lat = self.forward(wav_2_n.unsqueeze(0), spec_decoder=spec_decoder)[0]
                return lat[:, :total_frames].transpose(0, 1).float().cpu().contiguous()

            out = torch.zeros((self.latent_dim, total_frames), dtype=torch.float32, device=dev)
            weight = torch.zeros((1, total_frames), dtype=torch.float32, device=dev)
            overlap = window_frames - stride_frames
            win_w = torch.ones((1, window_frames), dtype=torch.float32, device=dev)
            if overlap > 0:
                ramp = torch.linspace(0.0, 1.0, overlap + 2, device=dev)[1:-1]
                win_w[:, :overlap] = ramp
                win_w[:, -overlap:] = ramp.flip(0)

            # Batch windows in groups of 4 for maximum CUDA GPU throughput during full-song encoding!
            spans: list[tuple[int, int]] = []
            pos = 0
            while pos < total_frames:
                end = min(pos + window_frames, total_frames)
                if end - pos < window_frames and total_frames > window_frames:
                    pos = total_frames - window_frames
                    end = total_frames
                spans.append((pos, end))
                if end == total_frames:
                    break
                pos += stride_frames

            batch_sz = 4
            for i in range(0, len(spans), batch_sz):
                sub_spans = spans[i : i + batch_sz]
                seg_wavs = torch.stack(
                    [wav_2_n[:, s * self.SAMPLES_PER_LATENT : e * self.SAMPLES_PER_LATENT] for s, e in sub_spans], dim=0
                )
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    preds = self.forward(seg_wavs, spec_decoder=spec_decoder).float()
                for bi, (s, e) in enumerate(sub_spans):
                    seg_len = e - s
                    w = win_w[:, :seg_len].clone()
                    if s == 0:
                        w[:, : min(overlap, seg_len)] = 1.0
                    if e == total_frames:
                        w[:, max(0, seg_len - overlap) :] = 1.0
                    out[:, s:e] += preds[bi, :, :seg_len] * w
                    weight[:, s:e] += w

            return (out / weight.clamp_min(1e-6)).transpose(0, 1).cpu().contiguous()
        finally:
            if dev.type == "cuda":
                torch.backends.cudnn.benchmark = prev_bench

    @torch.inference_mode()
    def encode_full_song_overlap(
        self,
        wav_stereo: torch.Tensor,
        *,
        spec_decoder: nn.Module | None = None,
        window_frames: int = 128,
        stride_frames: int = 96,
    ) -> torch.Tensor:
        """Overlap-crossfaded `[B, 128, T_25hz]` encoder; runs closed-loop `residual_corrector` when `spec_decoder` is supplied."""
        dev = next(self.parameters()).device
        w = wav_stereo.unsqueeze(0) if wav_stereo.ndim == 2 else wav_stereo
        outs = []
        for b in range(w.shape[0]):
            lat_t128 = self.encode_track(
                w[b], spec_decoder=spec_decoder, window_frames=window_frames, stride_frames=stride_frames, device=dev
            )
            outs.append(lat_t128.transpose(0, 1).to(wav_stereo.device))
        return torch.stack(outs, dim=0)

    @torch.inference_mode()
    def encode(
        self,
        wav_stereo: torch.Tensor,
        *,
        spec_decoder: nn.Module | None = None,
        window_frames: int = 128,
        stride_frames: int = 96,
    ) -> torch.Tensor:
        """Encode `[B, 2, N]` 48 kHz stereo audio to `[B, 128, T_25hz]` using unified peak protection and overlap tiling."""
        w = wav_stereo.unsqueeze(0) if wav_stereo.ndim == 2 else wav_stereo
        return self.encode_full_song_overlap(
            w, spec_decoder=spec_decoder, window_frames=window_frames, stride_frames=stride_frames
        )
