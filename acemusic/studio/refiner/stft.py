"""Exact drift-free STFT / iSTFT pair for n_fft=4096, hop_length=480 @ 48 kHz.

Upstream EAR_VAE2's ``stft_center_false`` assumed ``n_fft == 2 * hop_length``
(960 == 2 * 480) and right-padded ``hop_length // 2`` (240), which produces
125 frames instead of 128 at ``n_fft=4096`` and fails NOLA!

Generalizing right-padding to ``n_fft // 2 - hop_length // 2`` (= 1808) guarantees:
  1. Exact frame count ``T_stft == L // 480`` for every multiple of 480.
  2. Zero temporal phase shift relative to ``istft_center_true``.
  3. ~1e-15 float64 / ~2e-7 float32 round-trip reconstruction accuracy.
  4. Optional CPU ``pocketfft`` iSTFT mode for final inference / eval to avoid
     CUDA 13 cuFFT's -68 dB Nyquist bin leak at (n_fft=4096, hop=480).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SAMPLE_RATE: int = 48_000
N_FFT: int = 4096
WIN_LENGTH: int = 4096
HOP_LENGTH: int = 480
SAMPLES_PER_LATENT: int = 1920  # 4 * 480 = 40 ms (25 Hz latent rate)

_WINDOW_CACHE: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}


def get_hann_window(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (dev.type, dev.index, dtype)
    win = _WINDOW_CACHE.get(key)
    if win is None or win.is_inference():
        with torch.inference_mode(False):
            win = torch.hann_window(WIN_LENGTH, dtype=dtype, device=dev)
        _WINDOW_CACHE[key] = win
    return win


def stft_exact_4096(
    x: torch.Tensor,
    window: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact-alignment STFT counterpart to ACE's ``istft_center_true`` at n_fft=4096, hop=480.

    Args:
        x: Waveform ``(B, L)`` or ``(B, C, L)`` where ``L`` is divisible by 480.
        window: Optional Hann window of length 4096 on ``x.device``.

    Returns:
        Complex STFT ``(B, 2049, L // 480)`` or ``(B, C, 2049, L // 480)``.
    """
    orig_ndim = x.ndim
    if orig_ndim == 3:
        b, c, length = x.shape
        x_flat = x.reshape(b * c, length)
    elif orig_ndim == 2:
        b, length = x.shape
        c = 1
        x_flat = x
    else:
        raise ValueError(f"Expected 2D or 3D waveform, got shape {tuple(x.shape)}")

    if length % HOP_LENGTH != 0:
        raise ValueError(f"Waveform length {length} must be divisible by HOP_LENGTH={HOP_LENGTH}")

    # Perform STFT in at least float32 (preserve float64 if requested for losses)
    work_dtype = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
    x_work = x_flat.to(work_dtype)
    win = window.to(device=x_work.device, dtype=work_dtype) if window is not None else get_hann_window(x_work.device, work_dtype)

    pad_left = N_FFT // 2                    # 2048: matches istft(center=True) head trim
    pad_right = N_FFT // 2 - HOP_LENGTH // 2 # 1808: guarantees 1 + (L + 3856 - 4096)//480 == L//480
    x_padded = F.pad(x_work, (pad_left, pad_right), mode="constant", value=0.0)
    spec = torch.stft(
        x_padded,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=win,
        center=False,
        return_complex=True,
        onesided=True,
    )
    if orig_ndim == 3:
        return spec.reshape(b, c, N_FFT // 2 + 1, length // HOP_LENGTH)
    return spec


def istft_exact_4096(
    spec: torch.Tensor,
    original_length: int,
    window: torch.Tensor | None = None,
    use_cpu_pocketfft: bool = False,
) -> torch.Tensor:
    """Exact-alignment inverse STFT matching ACE's ``istft_center_true``.

    Supports differentiable GPU backprop (default ``use_cpu_pocketfft=False``)
    and clean CPU ``pocketfft`` synthesis (``use_cpu_pocketfft=True``) which
    eliminates CUDA 13 cuFFT's -68 dB 24 kHz Nyquist residual.

    Args:
        spec: Complex STFT ``(B, 2049, T)`` or ``(B, C, 2049, T)``.
        original_length: Output waveform length ``L = T * 480``.
        window: Optional Hann window of length 4096.
        use_cpu_pocketfft: Run iSTFT on CPU float32/float64 then return on original device.

    Returns:
        Waveform ``(B, original_length)`` or ``(B, C, original_length)``.
    """
    orig_ndim = spec.ndim
    orig_device = spec.device
    if orig_ndim == 4:
        b, c, f_bins, t_frames = spec.shape
        spec_flat = spec.reshape(b * c, f_bins, t_frames)
    elif orig_ndim == 3:
        b, f_bins, t_frames = spec.shape
        c = 1
        spec_flat = spec
    else:
        raise ValueError(f"Expected 3D or 4D complex STFT, got shape {tuple(spec.shape)}")

    if f_bins != N_FFT // 2 + 1:
        raise ValueError(f"Expected {N_FFT // 2 + 1} frequency bins, got {f_bins}")

    real_dtype = torch.float64 if spec_flat.dtype == torch.complex128 else torch.float32
    target_dev = torch.device("cpu") if use_cpu_pocketfft else orig_device
    s_in = spec_flat.to(device=target_dev)
    win = (
        window.to(device=target_dev, dtype=real_dtype)
        if window is not None
        else get_hann_window(target_dev, real_dtype)
    )

    istft_length = original_length + HOP_LENGTH // 2
    wav = torch.istft(
        s_in,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=win,
        center=True,
        length=istft_length,
        onesided=True,
    )
    wav = wav[:, :original_length]
    if target_dev != orig_device:
        wav = wav.to(orig_device)
    if orig_ndim == 4:
        return wav.reshape(b, c, original_length)
    return wav
