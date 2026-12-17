"""Volume-invariant 48 kHz spectral static, flatness, and anti-phase quality gate."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 48_000


def measure_static_quality(
    pcm_stereo: np.ndarray,
    *,
    static_gate: float | None = None,
    min_chunk_seconds: float = 10.0,
) -> dict[str, float | bool | str | None]:
    """Measure volume-invariant spectral flatness, HF static ratio, and stereo coherence on 48 kHz stereo PCM.

    Normalizes RMS before computing 2048-point Hann STFTs (`hop = 480`, 10 ms frames), so overall
    loudness has zero effect on the score (loudness normalization happens downstream).

    Parameters
    ----------
    pcm_stereo : np.ndarray
        Float32 stereo PCM array of shape `(N, 2)` at 48 kHz.
    static_gate : float | None
        Maximum allowed sustained `3.6 - 18 kHz` spectral flatness (`0 < static_gate <= 1.0`,
        recommended `0.70`). When `None` or `<= 0`, only metrics are returned (`passed = True`).
    min_chunk_seconds : float
        Window size in seconds for tracking sustained mid-song static collapse (`flatness_p80`).
    """
    arr = np.asarray(pcm_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    n_samples = int(arr.shape[0])
    if n_samples < SAMPLE_RATE * 3:
        return {
            "passed": True,
            "reason": None,
            "quality": 1.0,
            "flatness": 0.0,
            "flatness_p80": 0.0,
            "hi_ratio": 0.0,
            "icc_hi": 1.0,
            "floor25_db": -80.0,
            "pocket_db": 25.0,
        }

    # Volume-invariant RMS normalization (-18 dBFS reference)
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64)) + 1e-24))
    if rms < 1e-7:
        passed = static_gate is None or static_gate <= 0
        return {
            "passed": passed,
            "reason": None if passed else "silent output",
            "quality": 0.0,
            "flatness": 1.0,
            "flatness_p80": 1.0,
            "hi_ratio": 0.0,
            "icc_hi": 1.0,
            "floor25_db": -120.0,
            "pocket_db": 0.0,
        }

    scale = np.float32(0.12589254 / rms)
    x_l = arr[:, 0] * scale
    x_r = arr[:, 1] * scale

    n_fft = 2048
    hop = 480
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    wn = float(np.sum(win))

    n_frames = 1 + (n_samples - n_fft) // hop
    if n_frames < 8:
        return {
            "passed": True,
            "reason": None,
            "quality": 1.0,
            "flatness": 0.0,
            "flatness_p80": 0.0,
            "hi_ratio": 0.0,
            "icc_hi": 1.0,
            "floor25_db": -80.0,
            "pocket_db": 25.0,
        }

    # Strided framing (zero extra copy when contiguous; sub-sample hop by 2 = 20 ms for fast <40 ms CPU runtime)
    step = hop * 2
    n_sub = 1 + (n_samples - n_fft) // step
    idx_base = np.arange(n_fft, dtype=np.int64)[None, :] + (np.arange(n_sub, dtype=np.int64) * step)[:, None]
    frames_l = x_l[idx_base] * win[None, :]
    frames_r = x_r[idx_base] * win[None, :]

    zl = (np.fft.rfft(frames_l, n=n_fft, axis=1) / wn).T  # (1025, T)
    zr = (np.fft.rfft(frames_r, n=n_fft, axis=1) / wn).T  # (1025, T)

    mag_m = 0.5 * (np.abs(zl) + np.abs(zr))
    pow_m = np.square(mag_m, dtype=np.float64)

    p_tot = float(np.sum(pow_m[3:850])) + 1e-24
    hi_ratio = float(np.sum(pow_m[256:850]) / p_tot)

    p_pocket = np.mean(pow_m[150:640], axis=0) + 1e-24
    q25, q15, q95 = np.quantile(p_pocket, [0.25, 0.15, 0.95])
    floor25_db = float(10.0 * np.log10(q25))
    pocket_db = float(10.0 * np.log10(q95 / max(q15, 1e-24)))

    # Global and windowed 3.6 - 17.6 kHz spectral flatness (Wiener entropy: 0 = pure tone, 1 = white noise)
    hf_band = pow_m[150:750] + 1e-24
    mean_spec = np.mean(hf_band, axis=1)
    flatness = float(np.exp(np.mean(np.log(mean_spec))) / np.mean(mean_spec))

    chunk_frames = max(10, int(round(min_chunk_seconds * SAMPLE_RATE / step)))
    chunk_flats: list[float] = []
    chunk_floors: list[float] = []
    for i in range(0, pow_m.shape[1], chunk_frames):
        sub = hf_band[:, i : i + chunk_frames]
        if sub.shape[1] < max(5, chunk_frames // 2):
            break
        ms = np.mean(sub, axis=1)
        chunk_flats.append(float(np.exp(np.mean(np.log(ms))) / np.mean(ms)))
        sub_p = p_pocket[i : i + chunk_frames]
        chunk_floors.append(float(10.0 * np.log10(np.quantile(sub_p, 0.25))))

    flatness_p80 = float(np.quantile(chunk_flats, 0.80)) if chunk_flats else flatness
    floor_worst_p80 = float(np.quantile(chunk_floors, 0.80)) if chunk_floors else floor25_db

    zl_i = zl[256:597]
    zr_i = zr[256:597]
    icc_hi = float(np.sum(np.real(zl_i * np.conj(zr_i))) / (np.sum(np.abs(zl_i) * np.abs(zr_i)) + 1e-24))

    s_floor = float(np.clip((-62.0 - floor25_db) / 18.0, -0.5, 1.0))
    s_pocket = float(np.clip((pocket_db - 10.0) / 20.0, 0.0, 1.0))
    s_icc = float(np.clip((icc_hi - 0.15) / 0.65, -0.5, 1.0))
    s_flat_pen = float(np.clip((flatness_p80 - 0.58) / 0.22, 0.0, 1.0))
    quality = float(0.38 * s_floor + 0.25 * s_pocket + 0.17 * s_icc + 0.20 * (1.0 - s_flat_pen) - 0.25 * s_flat_pen)

    passed = True
    reason: str | None = None
    if static_gate is not None and static_gate > 0:
        gate = float(static_gate)
        if hi_ratio > 0.55:
            passed = False
            reason = f"high-frequency static wall (hi_ratio={hi_ratio:.3f} > 0.55)"
        elif icc_hi < -0.25:
            passed = False
            reason = f"anti-phase stereo collapse (icc_hi={icc_hi:.3f} < -0.25)"
        elif flatness_p80 > gate and floor_worst_p80 > -74.0:
            passed = False
            reason = (
                f"sustained high-band static collapse (flatness_p80={flatness_p80:.3f} > {gate:.3f}, "
                f"floor_p80={floor_worst_p80:.1f} dB)"
            )

    return {
        "passed": passed,
        "reason": reason,
        "quality": round(quality, 4),
        "flatness": round(flatness, 4),
        "flatness_p80": round(flatness_p80, 4),
        "hi_ratio": round(hi_ratio, 4),
        "icc_hi": round(icc_hi, 4),
        "floor25_db": round(floor25_db, 2),
        "pocket_db": round(pocket_db, 2),
    }
