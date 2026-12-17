"""Slaney Mel and Zwicker/Traunmuller critical-band filterbank tables."""

from __future__ import annotations

import math
import numpy as np

SAMPLE_RATE = 48_000
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mels = hz / f_sp
    above = hz >= min_log_hz
    mels[above] = min_log_mel + np.log(np.maximum(hz[above], 1e-9) / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hz = f_sp * mels
    above = mels >= min_log_mel
    hz[above] = min_log_hz * np.exp(logstep * (mels[above] - min_log_mel))
    return hz


def build_mel_filterbank_np(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 20.0,
    fmax: float = 24000.0,
) -> tuple[np.ndarray, np.ndarray]:
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel_slaney(np.array([fmin]))[0], _hz_to_mel_slaney(np.array([fmax]))[0], n_mels + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = np.subtract.outer(hz_pts, fftfreqs)
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-9)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-9)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
        weights[i] *= 2.0 / max(hz_pts[i + 2] - hz_pts[i], 1e-9)
    return weights, hz_pts[1:-1].astype(np.float32)


def _hz_to_bark_traunmuller(f_hz: np.ndarray) -> np.ndarray:
    f = np.maximum(np.asarray(f_hz, dtype=np.float64), 0.0)
    z = (26.81 * f) / (1960.0 + f) - 0.53
    low = z < 2.0
    z[low] = z[low] + 0.15 * (2.0 - z[low])
    high = z > 20.1
    z[high] = z[high] + 0.22 * (z[high] - 20.1)
    return z


def _bark_to_hz_traunmuller(z_bark: np.ndarray) -> np.ndarray:
    f_grid = np.linspace(0.0, 26000.0, 52001, dtype=np.float64)
    z_grid = _hz_to_bark_traunmuller(f_grid)
    return np.interp(np.asarray(z_bark, dtype=np.float64), z_grid, f_grid)


def build_half_bark_psychoacoustic_tables_np(
    sr: int = SAMPLE_RATE,
    n_fft: int = 2048,
    n_bands: int = 48,
    fmin: float = 20.0,
    fmax: float = 24000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fft_barks = _hz_to_bark_traunmuller(fftfreqs)
    z_min = float(_hz_to_bark_traunmuller(np.array([fmin]))[0])
    z_max = float(_hz_to_bark_traunmuller(np.array([fmax]))[0])
    z_edges = np.linspace(z_min, z_max, n_bands + 2, dtype=np.float64)
    z_centers = z_edges[1:-1]
    cf_hz = _bark_to_hz_traunmuller(z_centers)
    fb = np.zeros((n_bands, n_fft // 2 + 1), dtype=np.float64)
    for b in range(n_bands):
        zl, zc, zr = z_edges[b], z_edges[b + 1], z_edges[b + 2]
        w = np.maximum(0.0, np.minimum((fft_barks - zl) / max(zc - zl, 1e-9), (zr - fft_barks) / max(zr - zc, 1e-9)))
        if w.sum() < 1e-6:
            w[int(np.argmin(np.abs(fftfreqs - cf_hz[b])))] = 1.0
        fb[b] = w / max(w.sum(), 1.0)
    dz = z_centers[:, None] - z_centers[None, :]
    s_db = 15.81 + 7.5 * (dz + 0.474) - 17.5 * np.sqrt(1.0 + (dz + 0.474) ** 2)
    spread = 10.0 ** (s_db / 10.0)
    spread = spread / np.maximum(spread.sum(axis=1, keepdims=True), 1e-12)
    f_khz = np.maximum(cf_hz / 1000.0, 0.02)
    tq_db_spl = np.clip(3.64 * (f_khz ** -0.8) - 6.5 * np.exp(-0.6 * ((f_khz - 3.3) ** 2)) + 1e-3 * (f_khz ** 4), -6.0, 48.0)
    ath_power = 10.0 ** ((tq_db_spl - 96.0) / 10.0)
    return fb.astype(np.float32), cf_hz.astype(np.float32), spread.astype(np.float32), ath_power.astype(np.float32)
