"""5-Pillar Enterprise Psychoacoustic QC Gates, 2D Morphological Forensics, KAD, & ViSQOL-NSIM.

Implements:
  1. `audit_refiner_pair(wav_in, wav_out, require_positive_work=True)`:
     - 2D Morphological Ridge-vs-Valley Separation in `5-16 kHz` (`interharmonic_valley_delta_db` vs
       `structured_treble_peak_delta_db`), replacing broken 1D `q_mask` `hiss_lift` while keeping all
       legacy keys for backward compatibility.
     - Exact Welch cepstral `comb_25hz_snr_in` & `comb_25hz_snr_out` (`span_hz = fw[mc_w][-1] - fw[mc_w][0]`).
     - Temporal `hf_mod25hz_snr_in_db` / `hf_mod25hz_snr_out_db` (`hop=120`, `24-26 Hz` & `49-51 Hz` >4.4 kHz).
     - DIN 45692 `zwicker_sharpness_loud_acum`, ECMA-418-1 `ecma418_prominence_db`, `ic_4_16k_in`/`out`,
       and `mono_downmix_drop_db` / `mono_downmix_drop_delta_db`.
     - Dual-verdict `gates_pass = preservation_pass and positive_work_pass` so a 0.0 dB no-op on noisy
       ACE audio (`audit_refiner_pair(w_dnb, w_dnb)["gates_pass"]`) is strictly `False`!
  2. `compute_kad_mmd_unbiased(emb_eval, emb_ref)`: `arXiv:2502.15602` unbiased U-statistic RBF-MMD^2
     with permutation-symmetric median-distance bandwidth calibration (`E[KAD] == 0.0` on same-dist splits).
  3. `extract_cochlear_bark_stereo_features_48k(wav_2xL)`: 48-half-Bark (`20 Hz - 24 kHz`) Mid/Side
     mean, std, P90, Interaural Coherence (IC), and 25 Hz modulation feature vector for `Bark-KAD`.
  4. `compute_nsim_48k(est_2xL, ref_2xL)`: ViSQOL v3 48 kHz Gammatone/Bark Neurogram Structural
     Similarity `[0, 1]` on unitary Mid & Side.
  5. `WatchdogAbortError(RuntimeError)`: Early-abort exception for collapsed masks or gate regressions.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal
import torch

from .dsp_tables import (
    INV_SQRT2,
    _bark_to_hz_traunmuller,
    _hz_to_bark_traunmuller,
    build_half_bark_psychoacoustic_tables_np,
)

SAMPLE_RATE = 48_000


class WatchdogAbortError(RuntimeError):
    """Raised by training sanity watchdogs when collapsed masks, NaNs, or gate regressions are detected."""


@functools.lru_cache(maxsize=8)
def _cached_bark_tables(n_fft: int, n_bands: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fb, cf_hz, spread, ath = build_half_bark_psychoacoustic_tables_np(
        sr=SAMPLE_RATE, n_fft=n_fft, n_bands=n_bands, fmin=20.0, fmax=SAMPLE_RATE / 2.0
    )
    z_centers = _hz_to_bark_traunmuller(cf_hz).astype(np.float64)
    return fb, cf_hz, spread, ath, z_centers


@functools.lru_cache(maxsize=4)
def _cached_gammatone_48k_fb(n_fft: int = 2048, n_bands: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """ViSQOL v3 48 kHz 32-band ERB-spaced 4th-order Gammatone power filterbank `(32, n_fft // 2 + 1)`."""
    freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, n_fft // 2 + 1, dtype=np.float64)

    def _hz_to_erb_num(f: np.ndarray | float) -> np.ndarray | float:
        return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))

    def _erb_num_to_hz(e: np.ndarray) -> np.ndarray:
        return (10.0 ** (e / 21.4) - 1.0) / 0.00437

    e_lo = float(_hz_to_erb_num(50.0))
    e_hi = float(_hz_to_erb_num(23500.0))
    cf_hz = _erb_num_to_hz(np.linspace(e_lo, e_hi, n_bands))
    # Glasberg & Moore (1990) ERB bandwidth: ERB(f) = 24.7 * (4.37 * f / 1000 + 1), b = 1.019 * ERB(f)
    erb_bw = 1.019 * 24.7 * (0.00437 * cf_hz + 1.0)

    fb = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for k in range(n_bands):
        # 4th-order Gammatone power transfer function |H_k(f)|^2 = (1 + ((f - f_k) / b_k)^2)^(-4)
        w = (1.0 + ((freqs - cf_hz[k]) / np.maximum(erb_bw[k], 1.0)) ** 2) ** (-4.0)
        fb[k] = w / max(w.sum(), 1e-12)

    f_khz = np.maximum(cf_hz / 1000.0, 0.05)
    tq_spl = np.clip(
        3.64 * (f_khz ** -0.8) - 6.5 * np.exp(-0.6 * ((f_khz - 3.3) ** 2)) + 1e-3 * (f_khz ** 4),
        -6.0,
        48.0,
    )
    ath_pow = 10.0 ** ((tq_spl - 96.0) / 10.0)
    return fb, ath_pow


def compute_si_sdr_np(est: np.ndarray, ref: np.ndarray) -> float:
    e = est.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    e = e - e.mean()
    r = r - r.mean()
    r_energy = float(np.dot(r, r))
    if r_energy < 1e-18:
        return 100.0 if float(np.dot(e, e)) < 1e-18 else -100.0
    alpha = float(np.dot(e, r)) / (r_energy + 1e-18)
    proj = alpha * r
    err = e - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + 1e-18) / (np.dot(err, err) + 1e-18)))


def integrated_lufs_approx_48k(wav_2xL: np.ndarray) -> float:
    """ITU-R BS.1770-4 K-weighted gated loudness approximation at 48 kHz stereo `(2, L)`."""
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

    x = wav_2xL.astype(np.float64)
    y = scipy.signal.lfilter(b2, a2, scipy.signal.lfilter(b1, a1, x, axis=-1), axis=-1)

    block = int(0.400 * SAMPLE_RATE)
    hop = int(0.100 * SAMPLE_RATE)
    if y.shape[-1] < block:
        ms = float(np.mean(np.sum(y * y, axis=0)))
        return float(-0.691 + 10.0 * np.log10(max(ms, 1e-20)))

    powers = []
    for i in range(0, y.shape[-1] - block + 1, hop):
        seg = y[:, i : i + block]
        powers.append(float(np.mean(seg[0] ** 2) + np.mean(seg[1] ** 2)))
    p_arr = np.asarray(powers, dtype=np.float64)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(p_arr, 1e-20))
    keep_abs = p_arr[l_blocks > -70.0]
    if len(keep_abs) == 0:
        return -70.0
    rel_thresh = -0.691 + 10.0 * np.log10(np.mean(keep_abs)) - 10.0
    keep_rel = keep_abs[(-0.691 + 10.0 * np.log10(keep_abs)) > rel_thresh]
    if len(keep_rel) == 0:
        keep_rel = keep_abs
    return float(-0.691 + 10.0 * np.log10(np.mean(keep_rel)))


def match_lufs_48k(wav_2xL: np.ndarray, target_lufs: float = -14.0, true_peak_ceiling_db: float = -1.0) -> np.ndarray:
    """Loudness-match stereo `(2, L)` waveform to `target_lufs` with soft safety limiter if needed."""
    cur = integrated_lufs_approx_48k(wav_2xL)
    if cur <= -65.0:
        return wav_2xL.astype(np.float32)
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    out = wav_2xL.astype(np.float64) * gain
    ceil_lin = 10.0 ** (true_peak_ceiling_db / 20.0)
    pk = float(np.max(np.abs(out)))
    if pk > ceil_lin:
        env = scipy.ndimage.maximum_filter1d(np.max(np.abs(out), axis=0), size=int(0.010 * SAMPLE_RATE))
        env_smooth = scipy.ndimage.gaussian_filter1d(env, sigma=int(0.003 * SAMPLE_RATE))
        lim_gain = np.minimum(1.0, ceil_lin / np.maximum(env_smooth, 1e-12))
        out = out * lim_gain[None, :]
    return out.astype(np.float32)


def _compute_welch_comb_25hz_snr(wav_2xL: np.ndarray) -> float:
    """Cepstral 25 Hz comb-ripple SNR in `4-18 kHz` using exact `span_hz = fw[mc_w][-1] - fw[mc_w][0]`."""
    length = wav_2xL.shape[-1]
    nper = min(16384, length)
    if nper < 512:
        return 1.0
    fw, pw_l = scipy.signal.welch(wav_2xL[0], fs=SAMPLE_RATE, nperseg=nper, noverlap=nper // 2)
    _, pw_r = scipy.signal.welch(wav_2xL[1], fs=SAMPLE_RATE, nperseg=nper, noverlap=nper // 2)
    psd_w = 10.0 * np.log10(0.5 * (pw_l + pw_r) + 1e-24)
    mc_w = (fw >= 4000.0) & (fw <= 18000.0)
    if int(np.sum(mc_w)) <= 32:
        return 1.0
    span_hz = float(fw[mc_w][-1] - fw[mc_w][0])
    sl_w = psd_w[mc_w] - scipy.ndimage.median_filter(psd_w, size=min(65, len(psd_w) | 1))[mc_w]
    cep_w = np.abs(np.fft.rfft(sl_w * np.hanning(len(sl_w))))
    q25 = int(round(span_hz / 25.0))
    if len(cep_w) <= max(40, q25 + 1):
        return 1.0
    q_lo, q_hi = max(3, q25 - 3), min(len(cep_w), q25 + 4)
    bg_slice = cep_w[20 : min(800, len(cep_w))]
    return float(np.max(cep_w[q_lo:q_hi]) / (float(np.median(bg_slice)) + 1e-9))


def _compute_hf_mod25hz_snr_db(wav_2xL: np.ndarray, hop: int = 120) -> float:
    """Temporal `24-26 Hz` & `49-51 Hz` envelope modulation line SNR (dB) above `4.4 kHz` (`hop=120` -> `400 Hz`)."""
    length = wav_2xL.shape[-1]
    n_hops = length // hop
    if n_hops < 64:
        return 0.0
    sos_hp = scipy.signal.butter(6, 4400.0 / (SAMPLE_RATE / 2.0), btype="high", output="sos")
    whp = scipy.signal.sosfiltfilt(sos_hp, wav_2xL, axis=-1)
    used = n_hops * hop
    env_pow = 0.5 * (
        whp[0, :used].reshape(n_hops, hop) ** 2 + whp[1, :used].reshape(n_hops, hop) ** 2
    ).mean(axis=1)
    if float(np.max(env_pow)) < 1e-22:
        return 0.0

    log_env = np.log(np.sqrt(env_pow + 1e-24) + 1e-12)
    log_env = log_env - np.mean(log_env)
    fs_env = float(SAMPLE_RATE) / float(hop)  # 400.0 Hz
    nper = min(800, len(log_env))
    f_env, p_env = scipy.signal.welch(log_env, fs=fs_env, nperseg=nper, noverlap=nper // 2)
    m_line = ((f_env >= 24.0) & (f_env <= 26.0)) | ((f_env >= 49.0) & (f_env <= 51.0))
    m_bg = (f_env >= 15.0) & (f_env <= 65.0) & (~m_line)
    if not np.any(m_line) or not np.any(m_bg):
        return 0.0
    return float(10.0 * np.log10((float(np.max(p_env[m_line])) + 1e-24) / (float(np.median(p_env[m_bg])) + 1e-24)))


def _compute_zwicker_sharpness_acum(power_spec_2049: np.ndarray) -> float:
    """DIN 45692 / Zwicker sharpness in `acum` from a 2049-bin (`n_fft=4096`) average power spectrum."""
    fb, _, _, ath, z_c = _cached_bark_tables(4096, 48)
    e_bark = fb.astype(np.float64) @ power_spec_2049.astype(np.float64)
    n_spec = (e_bark + ath.astype(np.float64)) ** 0.23 - (ath.astype(np.float64) ** 0.23)
    n_spec = np.maximum(n_spec, 0.0)
    tot_loud = float(np.sum(n_spec))
    if tot_loud < 1e-9:
        return 0.0
    g_z = np.where(z_c <= 15.8, 1.0, 0.85 + 0.15 * np.exp(0.42 * (z_c - 15.8)))
    return float(0.11 * np.sum(n_spec * g_z * z_c) / tot_loud)


def _compute_ecma418_prominence_db(power_spec_2049: np.ndarray, freqs_2049: np.ndarray) -> float:
    """ECMA-418-1 / ANSI S1.13 maximum critical-band prominence ratio (dB) across `1 - 22 kHz`."""
    z_bins = _hz_to_bark_traunmuller(freqs_2049)
    cand_centers_hz = np.geomspace(1000.0, 21500.0, 96)
    cand_z = _hz_to_bark_traunmuller(cand_centers_hz)

    p = np.asarray(power_spec_2049, dtype=np.float64)
    max_prom_db = 0.0
    for z0 in cand_z:
        m_mid = (z_bins >= z0 - 0.5) & (z_bins < z0 + 0.5)
        m_low = (z_bins >= z0 - 1.5) & (z_bins < z0 - 0.5)
        m_up = (z_bins >= z0 + 0.5) & (z_bins <= z0 + 1.5)
        if not (np.any(m_mid) and np.any(m_low) and np.any(m_up)):
            continue
        # Normalize by critical-band bin count (mean PSD per critical band) so narrowband needles stand out cleanly
        e_mid = float(np.mean(p[m_mid]))
        e_adj = 0.5 * (float(np.mean(p[m_low])) + float(np.mean(p[m_up])))
        if e_mid > 1e-22:
            prom = 10.0 * math.log10((e_mid + 1e-24) / (e_adj + 1e-24))
            if prom > max_prom_db:
                max_prom_db = prom
    return float(max(0.0, max_prom_db))


def _mono_downmix_drop_db(wav_2xL: np.ndarray) -> float:
    """Mono fold-down power change (dB) vs average L/R channel power (`0 dB` mono, `-3 dB` uncorrelated, `-inf` anti-phase)."""
    mono = 0.5 * (wav_2xL[0] + wav_2xL[1])
    p_mono = float(np.mean(mono * mono))
    p_st = 0.5 * float(np.mean(wav_2xL[0] ** 2) + np.mean(wav_2xL[1] ** 2))
    if p_st < 1e-22:
        return 0.0
    return float(10.0 * math.log10((p_mono + 1e-24) / (p_st + 1e-24)))


def audit_refiner_pair(
    wav_in: np.ndarray | torch.Tensor,
    wav_out: np.ndarray | torch.Tensor,
    require_positive_work: bool = True,
) -> dict[str, float | bool]:
    """5-Pillar Forensic QC Gate comparing `wav_out` `(2, L)` against unprocessed `wav_in` `(2, L)`."""
    a = wav_in.detach().cpu().numpy() if isinstance(wav_in, torch.Tensor) else np.asarray(wav_in)
    b = wav_out.detach().cpu().numpy() if isinstance(wav_out, torch.Tensor) else np.asarray(wav_out)
    if a.ndim == 3:
        a = a[0]
    if b.ndim == 3:
        b = b[0]
    length = min(a.shape[-1], b.shape[-1])
    a = a[:2, :length].astype(np.float64)
    b = b[:2, :length].astype(np.float64)

    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx < 1e-12 or sy < 1e-12:
            return 1.0 if (sx < 1e-12 and sy < 1e-12) else 0.0
        return float(np.corrcoef(x, y)[0, 1])

    corr_lr_in = _safe_corr(a[0], a[1])
    corr_lr_out = _safe_corr(b[0], b[1])
    corr_ll = _safe_corr(a[0], b[0])
    corr_rr = _safe_corr(a[1], b[1])

    mono_drop_in_db = _mono_downmix_drop_db(a)
    mono_drop_out_db = _mono_downmix_drop_db(b)
    mono_downmix_drop_delta_db = mono_drop_out_db - mono_drop_in_db

    peak_in_db = 20.0 * math.log10(float(np.max(np.abs(a))) + 1e-12)
    peak_out_db = 20.0 * math.log10(float(np.max(np.abs(b))) + 1e-12)
    peak_delta_db = peak_out_db - peak_in_db

    # Low-pass < 4.0 kHz SI-SDR transparency check
    sos_lp = scipy.signal.butter(8, 4000.0 / (SAMPLE_RATE / 2.0), btype="low", output="sos")
    a_low = scipy.signal.sosfiltfilt(sos_lp, a, axis=-1)
    b_low = scipy.signal.sosfiltfilt(sos_lp, b, axis=-1)
    low_4k_sisdr_db = compute_si_sdr_np(b_low, a_low)

    # STFT 4096/480 complex & power spectral forensics
    if length < 4096:
        a_stft_in = np.pad(a, ((0, 0), (0, 4096 + 480 - length)))
        b_stft_in = np.pad(b, ((0, 0), (0, 4096 + 480 - length)))
    else:
        a_stft_in = a
        b_stft_in = b
    stft_len = a_stft_in.shape[-1]
    starts = range(0, max(1, stft_len - 4096 + 1), 480)
    win = np.hanning(4096).astype(np.float64)

    sl_a = np.fft.rfft(np.stack([a_stft_in[0, i : i + 4096] * win for i in starts]), axis=1)
    sr_a = np.fft.rfft(np.stack([a_stft_in[1, i : i + 4096] * win for i in starts]), axis=1)
    sl_b = np.fft.rfft(np.stack([b_stft_in[0, i : i + 4096] * win for i in starts]), axis=1)
    sr_b = np.fft.rfft(np.stack([b_stft_in[1, i : i + 4096] * win for i in starts]), axis=1)

    pa = 0.5 * (np.abs(sl_a) ** 2 + np.abs(sr_a) ** 2)
    pb = 0.5 * (np.abs(sl_b) ** 2 + np.abs(sr_b) ** 2)
    freqs = np.fft.rfftfreq(4096, 1.0 / SAMPLE_RATE)

    def _band_delta_db(f0: float, f1: float) -> float:
        m = (freqs >= f0) & (freqs <= f1)
        ea = float(np.mean(pa[:, m])) + 1e-24
        eb = float(np.mean(pb[:, m])) + 1e-24
        return 10.0 * math.log10(eb / ea)

    bass_delta_db = _band_delta_db(30.0, 250.0)
    mid_delta_db = _band_delta_db(250.0, 4000.0)

    # Interaural Coherence (IC) in 4 - 16 kHz
    m_ic = (freqs >= 4000.0) & (freqs <= 16000.0)
    ic_4_16k_in = float(
        np.real(np.sum(sl_a[:, m_ic] * np.conj(sr_a[:, m_ic])))
        / (math.sqrt(float(np.sum(np.abs(sl_a[:, m_ic]) ** 2)) * float(np.sum(np.abs(sr_a[:, m_ic]) ** 2))) + 1e-24)
    )
    ic_4_16k_out = float(
        np.real(np.sum(sl_b[:, m_ic] * np.conj(sr_b[:, m_ic])))
        / (math.sqrt(float(np.sum(np.abs(sl_b[:, m_ic]) ** 2)) * float(np.sum(np.abs(sr_b[:, m_ic]) ** 2))) + 1e-24)
    )

    # 2D Morphological Ridge-vs-Valley Separation in 5 - 16 kHz
    # Smooth power over a 5x7 time-frequency patch when selecting valley_mask so single-bin Rayleigh
    # destructive-interference zeros do not bias valley power by +5.6 dB!
    m_hf_2d = (freqs >= 5000.0) & (freqs <= 16000.0)
    pa_hf = pa[:, m_hf_2d]
    pb_hf = pb[:, m_hf_2d]
    log_hf_a = 10.0 * np.log10(pa_hf + 1e-24)
    pa_hf_patch = scipy.ndimage.uniform_filter(pa_hf, size=(min(5, pa_hf.shape[0]), min(7, pa_hf.shape[1])))
    log_hf_patch = 10.0 * np.log10(pa_hf_patch + 1e-24)

    k_freq = min(25, log_hf_a.shape[1])
    k_time = min(9, log_hf_a.shape[0])
    harm_bg = scipy.ndimage.grey_opening(log_hf_a, size=(1, max(1, k_freq)))
    trans_bg = scipy.ndimage.grey_opening(log_hf_a, size=(max(1, k_time), 1))
    prom_2d = log_hf_a - np.minimum(harm_bg, trans_bg)

    harm_bg_p = scipy.ndimage.grey_opening(log_hf_patch, size=(1, max(1, k_freq)))
    trans_bg_p = scipy.ndimage.grey_opening(log_hf_patch, size=(max(1, k_time), 1))
    prom_2d_p = log_hf_patch - np.minimum(harm_bg_p, trans_bg_p)

    ridge_mask = (prom_2d >= np.percentile(prom_2d, 80)) & (log_hf_a >= np.percentile(log_hf_a, 60))
    if not np.any(ridge_mask):
        ridge_mask = log_hf_a >= np.percentile(log_hf_a, 80)
    valley_mask = (prom_2d_p <= np.percentile(prom_2d_p, 40)) & (log_hf_patch <= np.percentile(log_hf_patch, 50))
    if not np.any(valley_mask):
        valley_mask = log_hf_patch <= np.percentile(log_hf_patch, 40)

    valley_in_pow = float(np.mean(pa_hf[valley_mask])) + 1e-24
    valley_out_pow = float(np.mean(pb_hf[valley_mask])) + 1e-24
    ridge_in_pow = float(np.mean(pa_hf[ridge_mask])) + 1e-24
    ridge_out_pow = float(np.mean(pb_hf[ridge_mask])) + 1e-24

    interharmonic_valley_in_db = 10.0 * math.log10(valley_in_pow)
    interharmonic_valley_out_db = 10.0 * math.log10(valley_out_pow)
    interharmonic_valley_delta_db = 10.0 * math.log10(valley_out_pow / valley_in_pow)

    structured_treble_peak_in_db = 10.0 * math.log10(ridge_in_pow)
    structured_treble_peak_out_db = 10.0 * math.log10(ridge_out_pow)
    structured_treble_peak_delta_db = 10.0 * math.log10(ridge_out_pow / ridge_in_pow)

    # Legacy 1D keys retained for backward compatibility with older scripts/plots
    mid_e = pa[:, (freqs >= 400.0) & (freqs <= 4000.0)].mean(axis=1) + 1e-24
    hi_a = pa[:, (freqs >= 7000.0) & (freqs <= 15000.0)].mean(axis=1) + 1e-24
    hi_b = pb[:, (freqs >= 7000.0) & (freqs <= 15000.0)].mean(axis=1) + 1e-24
    q_mask = mid_e <= np.percentile(mid_e, 15)
    l_mask = mid_e >= np.percentile(mid_e, 75)
    hiss_lift_in_db = float(
        10.0 * np.log10(np.mean(hi_a[q_mask]) / np.mean(mid_e[q_mask]))
        - 10.0 * np.log10(np.mean(hi_a[l_mask]) / np.mean(mid_e[l_mask]))
    )
    hiss_lift_out_db = float(
        10.0 * np.log10(np.mean(hi_b[q_mask]) / np.mean(mid_e[q_mask]))
        - 10.0 * np.log10(np.mean(hi_b[l_mask]) / np.mean(mid_e[l_mask]))
    )
    quiet_hf_reduction_db = float(10.0 * np.log10(np.mean(hi_b[q_mask]) / np.mean(hi_a[q_mask])))
    hi_loud_delta_db = float(10.0 * np.log10(np.mean(hi_b[l_mask]) / np.mean(hi_a[l_mask])))

    # Narrowband Whine / Tonal Boost Detector across audible 1 kHz .. 20 kHz band
    # Floor at 0.1 unnormalized FFT power (~-70 dBFS at n_fft=4096) so <-80 dBFS silent-intro fluctuations are ignored,
    # while every audible narrowband whistle (> -65 dBFS) is measured accurately.
    ltas_a_lin = pa.mean(axis=0)
    ltas_b_lin = pb.mean(axis=0)
    ltas_a = 10.0 * np.log10(ltas_a_lin + 0.1)
    ltas_b = 10.0 * np.log10(ltas_b_lin + 0.1)
    diff_ltas = ltas_b - ltas_a
    pos_diff = np.maximum(0.0, diff_ltas)
    prom_pos_spike = pos_diff - scipy.ndimage.median_filter(pos_diff, size=33)
    prom_a = np.maximum(0.0, ltas_a - scipy.ndimage.median_filter(ltas_a, size=33))
    prom_b = np.maximum(0.0, ltas_b - scipy.ndimage.median_filter(ltas_b, size=33))
    true_whine_spike = np.minimum(prom_pos_spike, np.maximum(0.0, prom_b - prom_a))
    valid_whine = (freqs >= 1000.0) & (freqs <= 20000.0)
    max_narrowband_spike_db = float(np.max(true_whine_spike[valid_whine]))
    max_raw_bin_boost_db = float(np.max(diff_ltas[(freqs >= 100.0) & (freqs <= 20000.0)]))

    # DIN 45692 Zwicker Sharpness (acum) on loud frames & ECMA-418-1 Tonal Prominence (dB)
    zwicker_sharpness_loud_in_acum = _compute_zwicker_sharpness_acum(pa[l_mask].mean(axis=0))
    zwicker_sharpness_loud_out_acum = _compute_zwicker_sharpness_acum(pb[l_mask].mean(axis=0))
    ecma418_prominence_in_db = _compute_ecma418_prominence_db(ltas_a_lin, freqs)
    ecma418_prominence_out_db = _compute_ecma418_prominence_db(ltas_b_lin, freqs)

    # Deezer ISMIR 2025 Comb-Ripple (98th percentile above 17-bin median in 4..18 kHz)
    m_comb = (freqs >= 4000.0) & (freqs <= 18000.0)
    comb_in_db = float(np.percentile(np.maximum(0.0, ltas_a[m_comb] - scipy.ndimage.median_filter(ltas_a[m_comb], size=17)), 98))
    comb_out_db = float(np.percentile(np.maximum(0.0, ltas_b[m_comb] - scipy.ndimage.median_filter(ltas_b[m_comb], size=17)), 98))

    # Cymbal / Reverb Tail Chop Detector
    if len(hi_a) >= 2:
        env_hi_a_db = 10.0 * np.log10(hi_a + 1e-20)
        env_hi_b_db = 10.0 * np.log10(hi_b + 1e-20)
        drop_a = np.maximum(0.0, env_hi_a_db[:-1] - env_hi_a_db[1:])
        drop_b = np.maximum(0.0, env_hi_b_db[:-1] - env_hi_b_db[1:])
        tail_chop_excess_db_per_hop = float(np.percentile(drop_b, 99) - np.percentile(drop_a, 99))
    else:
        tail_chop_excess_db_per_hop = 0.0

    # Ultrasonic Energy Delta (20.2..23.5 kHz) + Cepstral & Temporal 25 Hz Frame-Rate Buzz SNR
    m_ult = (freqs >= 20200.0) & (freqs <= 23500.0)
    ultra_delta_db = float(10.0 * math.log10((float(np.mean(pb[:, m_ult])) + 1e-24) / (float(np.mean(pa[:, m_ult])) + 1e-24)))

    comb_25hz_snr_in = _compute_welch_comb_25hz_snr(a)
    comb_25hz_snr_out = _compute_welch_comb_25hz_snr(b)
    hf_mod25hz_snr_in_db = _compute_hf_mod25hz_snr_db(a, hop=120)
    hf_mod25hz_snr_out_db = _compute_hf_mod25hz_snr_db(b, hop=120)
    hf_mod25hz_delta_db = hf_mod25hz_snr_out_db - hf_mod25hz_snr_in_db

    # Pillar 1-4 Preservation Verdict ("Do No Harm")
    lr_floor = 0.25 if corr_lr_in >= 0.25 else (corr_lr_in - 0.05)
    preservation_pass = bool(
        corr_ll >= 0.96
        and corr_rr >= 0.96
        and corr_lr_out >= lr_floor
        and mono_downmix_drop_delta_db >= -0.60
        and abs(bass_delta_db) <= 0.18
        and abs(mid_delta_db) <= 0.28
        and -1.80 <= peak_delta_db <= 0.40
        and low_4k_sisdr_db >= 40.0
        and max_narrowband_spike_db <= 0.40
        and structured_treble_peak_delta_db >= -1.50
    )

    # Pillar 5 Positive-Work Verdict (catches 0.0 dB no-op models on noisy ACE / static inputs!)
    input_is_noisy = bool(
        comb_25hz_snr_in >= 2.0
        or hf_mod25hz_snr_in_db >= 6.5
        or (ic_4_16k_in >= 0.85 and interharmonic_valley_in_db >= -65.0)
        or (interharmonic_valley_in_db - structured_treble_peak_in_db) >= -16.0
    )
    if require_positive_work and input_is_noisy:
        positive_work_pass = bool(interharmonic_valley_delta_db <= -1.80 or hf_mod25hz_delta_db <= -1.00)
    else:
        positive_work_pass = True

    gates_pass = bool(preservation_pass and positive_work_pass)

    return {
        "gates_pass": gates_pass,
        "preservation_pass": preservation_pass,
        "positive_work_pass": positive_work_pass,
        "input_is_noisy": input_is_noisy,
        "corr_lr_in": round(corr_lr_in, 4),
        "corr_lr_out": round(corr_lr_out, 4),
        "corr_ll": round(corr_ll, 4),
        "corr_rr": round(corr_rr, 4),
        "mono_downmix_drop_in_db": round(mono_drop_in_db, 3),
        "mono_downmix_drop_out_db": round(mono_drop_out_db, 3),
        "mono_downmix_drop_db": round(mono_drop_out_db, 3),
        "mono_downmix_drop_delta_db": round(mono_downmix_drop_delta_db, 3),
        "bass_30_250_delta_db": round(bass_delta_db, 3),
        "mid_250_4000_delta_db": round(mid_delta_db, 3),
        "peak_delta_db": round(peak_delta_db, 3),
        "low_4k_sisdr_db": round(low_4k_sisdr_db, 2),
        "interharmonic_valley_in_db": round(interharmonic_valley_in_db, 3),
        "interharmonic_valley_out_db": round(interharmonic_valley_out_db, 3),
        "interharmonic_valley_delta_db": round(interharmonic_valley_delta_db, 3),
        "structured_treble_peak_in_db": round(structured_treble_peak_in_db, 3),
        "structured_treble_peak_out_db": round(structured_treble_peak_out_db, 3),
        "structured_treble_peak_delta_db": round(structured_treble_peak_delta_db, 3),
        "hiss_lift_in_db": round(hiss_lift_in_db, 2),
        "hiss_lift_out_db": round(hiss_lift_out_db, 2),
        "quiet_hf_reduction_db": round(quiet_hf_reduction_db, 2),
        "hi_loud_delta_db": round(hi_loud_delta_db, 2),
        "max_narrowband_spike_db": round(max_narrowband_spike_db, 3),
        "max_raw_bin_boost_db": round(max_raw_bin_boost_db, 3),
        "comb_p98_in_db": round(comb_in_db, 3),
        "comb_p98_out_db": round(comb_out_db, 3),
        "comb_25hz_snr_in": round(comb_25hz_snr_in, 3),
        "comb_25hz_snr_out": round(comb_25hz_snr_out, 3),
        "hf_mod25hz_snr_in_db": round(hf_mod25hz_snr_in_db, 3),
        "hf_mod25hz_snr_out_db": round(hf_mod25hz_snr_out_db, 3),
        "hf_mod25hz_delta_db": round(hf_mod25hz_delta_db, 3),
        "zwicker_sharpness_loud_in_acum": round(zwicker_sharpness_loud_in_acum, 4),
        "zwicker_sharpness_loud_out_acum": round(zwicker_sharpness_loud_out_acum, 4),
        "zwicker_sharpness_loud_acum": round(zwicker_sharpness_loud_out_acum, 4),
        "ecma418_prominence_in_db": round(ecma418_prominence_in_db, 3),
        "ecma418_prominence_out_db": round(ecma418_prominence_out_db, 3),
        "ecma418_prominence_db": round(ecma418_prominence_out_db, 3),
        "ic_4_16k_in": round(ic_4_16k_in, 4),
        "ic_4_16k_out": round(ic_4_16k_out, 4),
        "ultra_20k_delta_db": round(ultra_delta_db, 2),
        "tail_chop_excess_db_per_hop": round(tail_chop_excess_db_per_hop, 3),
    }


def compute_kad_mmd_unbiased(emb_eval: np.ndarray, emb_ref: np.ndarray) -> float:
    """Unbiased U-statistic RBF-MMD^2 Kernel Audio Distance (`arXiv:2502.15602`, `E[KAD] == 0.0` on same-dist splits).

    Uses permutation-invariant median pairwise squared-distance bandwidth calibration across the pooled
    sample `W = [emb_eval; emb_ref]`, guaranteeing exact finite-sample exchangeability `E[KAD(X, Y)] == 0.0`
    whenever `X` and `Y` are drawn from the same distribution (unlike biased sample-size-dependent FAD).
    """
    x = emb_eval.detach().cpu().numpy() if isinstance(emb_eval, torch.Tensor) else np.asarray(emb_eval)
    y = emb_ref.detach().cpu().numpy() if isinstance(emb_ref, torch.Tensor) else np.asarray(emb_ref)
    x = np.atleast_2d(x).astype(np.float64)
    y = np.atleast_2d(y).astype(np.float64)
    n, d_x = x.shape
    m, d_y = y.shape
    if d_x != d_y:
        raise ValueError(f"Embedding dimension mismatch: {d_x} vs {d_y}")
    if n < 2 or m < 2:
        raise ValueError(f"Unbiased U-statistic MMD^2 requires at least 2 samples per set, got n={n}, m={m}")

    w = np.concatenate([x, y], axis=0)
    sq_norms = np.sum(w * w, axis=1, keepdims=True)
    d_ww = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (w @ w.T))

    iu = np.triu_indices(n + m, k=1)
    off_diag = d_ww[iu]
    pos_off = off_diag[off_diag > 1e-18]
    # 2 * sigma^2 = median(||w_a - w_b||^2) (Gretton median heuristic, symmetric over W -> exact E[KAD] == 0.0!)
    denom = float(np.median(pos_off)) if len(pos_off) > 0 else 1.0
    denom = max(denom, 1e-12)

    k_ww = np.exp(-d_ww / denom)
    k_xx = k_ww[:n, :n].copy()
    k_yy = k_ww[n:, n:].copy()
    k_xy = k_ww[:n, n:]

    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)

    term_xx = float(np.sum(k_xx)) / float(n * (n - 1))
    term_yy = float(np.sum(k_yy)) / float(m * (m - 1))
    term_xy = float(np.mean(k_xy))
    return float(term_xx + term_yy - 2.0 * term_xy)


def extract_cochlear_bark_stereo_features_48k(wav_2xL: np.ndarray) -> np.ndarray:
    """Extract 384-D 48-half-Bark (`20 Hz - 24 kHz`) Mid/Side mean, std, P90, IC, & 25 Hz modulation vector (`Bark-KAD`)."""
    w = wav_2xL.detach().cpu().numpy() if isinstance(wav_2xL, torch.Tensor) else np.asarray(wav_2xL)
    if w.ndim == 3:
        return np.stack([extract_cochlear_bark_stereo_features_48k(w[i]) for i in range(w.shape[0])], axis=0)
    if w.ndim != 2 or w.shape[0] != 2:
        raise ValueError(f"Expected stereo `(2, L)` or `(B, 2, L)` waveform, got {tuple(w.shape)}")

    x = w.astype(np.float64, copy=False)
    n_fft = 2048
    hop = 240  # 200 Hz envelope frame rate -> resolves 25 Hz & 50 Hz frame-rate flutter cleanly
    if x.shape[-1] < n_fft + hop:
        x = np.pad(x, ((0, 0), (0, n_fft + hop - x.shape[-1])))

    fb_32, _, _, ath_32, _ = _cached_bark_tables(n_fft, 48)
    fb = fb_32.astype(np.float64)
    ath = ath_32.astype(np.float64)[:, None]

    win = np.hanning(n_fft).astype(np.float64)
    starts = range(0, x.shape[-1] - n_fft + 1, hop)
    fl = np.stack([x[0, s : s + n_fft] * win for s in starts], axis=1)  # (n_fft, T)
    fr = np.stack([x[1, s : s + n_fft] * win for s in starts], axis=1)
    sl = scipy.fft.rfft(fl, axis=0)  # (1025, T)
    sr = scipy.fft.rfft(fr, axis=0)

    sm = INV_SQRT2 * (sl + sr)
    ss = INV_SQRT2 * (sl - sr)

    p_mid = fb @ (np.abs(sm) ** 2)   # (48, T)
    p_side = fb @ (np.abs(ss) ** 2)  # (48, T)
    p_ll = fb @ (np.abs(sl) ** 2)
    p_rr = fb @ (np.abs(sr) ** 2)
    c_re = fb @ np.real(sl * np.conj(sr))

    # Zwicker specific loudness compression in Sones: O(1) dimensionless scale across all 48 half-Bark bands
    n_mid = (p_mid + ath) ** 0.23
    n_side = (p_side + ath) ** 0.23

    mid_mean = np.mean(n_mid, axis=1)
    mid_std = np.std(n_mid, axis=1)
    mid_p90 = np.percentile(n_mid, 90, axis=1)

    side_mean = np.mean(n_side, axis=1)
    side_std = np.std(n_side, axis=1)
    side_p90 = np.percentile(n_side, 90, axis=1)

    # Full-band 48-half-Bark Interaural Coherence (IC in [-1, 1])
    ic_bark = np.sum(c_re, axis=1) / (np.sqrt(np.sum(p_ll, axis=1) * np.sum(p_rr, axis=1)) + 1e-18)

    # Per-Bark-band 25 Hz (& 50 Hz harmonic) normalized modulation ratio
    n_tot = ((0.5 * (p_ll + p_rr)) + ath) ** 0.23
    t_frames = n_tot.shape[1]
    if t_frames >= 16:
        n_ac = (n_tot - np.mean(n_tot, axis=1, keepdims=True)) * np.hanning(t_frames)[None, :]
        mod_pow = np.abs(scipy.fft.rfft(n_ac, axis=1)) ** 2
        f_mod = np.fft.rfftfreq(t_frames, d=float(hop) / SAMPLE_RATE)
        m25 = ((f_mod >= 23.5) & (f_mod <= 26.5)) | ((f_mod >= 48.5) & (f_mod <= 51.5))
        m_bg = (f_mod >= 8.0) & (f_mod <= 70.0) & (~m25)
        if np.any(m25) and np.any(m_bg):
            mod25_bark = 0.1 * np.log10((np.max(mod_pow[:, m25], axis=1) + 1e-18) / (np.median(mod_pow[:, m_bg], axis=1) + 1e-18))
        else:
            mod25_bark = np.zeros(48, dtype=np.float64)
    else:
        mod25_bark = np.zeros(48, dtype=np.float64)

    feat = np.concatenate(
        [mid_mean, mid_std, mid_p90, side_mean, side_std, side_p90, ic_bark, mod25_bark],
        axis=0,
    )
    return feat.astype(np.float32)


def _neurogram_nsim_2d(u_est: np.ndarray, u_ref: np.ndarray) -> float:
    """Hines & Harte (2012) / ViSQOL v3 Neurogram Similarity Index Measure (`NSIM` in `[0, 1]`)."""
    dyn_range = float(np.max(u_ref) - np.min(u_ref))
    if dyn_range < 1e-9 and float(np.max(np.abs(u_est - u_ref))) < 1e-9:
        return 1.0
    dyn_range = max(dyn_range, 1e-4)
    c1 = (0.01 * dyn_range) ** 2
    c2 = (0.03 * dyn_range) ** 2

    # Smooth 2D Gaussian window across (Gammatone band, time frame) matching ViSQOL patch statistics
    sigma = (1.0, 1.5)
    mu_x = scipy.ndimage.gaussian_filter(u_est, sigma=sigma, mode="nearest")
    mu_y = scipy.ndimage.gaussian_filter(u_ref, sigma=sigma, mode="nearest")

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(0.0, scipy.ndimage.gaussian_filter(u_est * u_est, sigma=sigma, mode="nearest") - mu_x2)
    sig_y2 = np.maximum(0.0, scipy.ndimage.gaussian_filter(u_ref * u_ref, sigma=sigma, mode="nearest") - mu_y2)
    sig_xy = scipy.ndimage.gaussian_filter(u_est * u_ref, sigma=sigma, mode="nearest") - mu_xy

    sig_x = np.sqrt(sig_x2)
    sig_y = np.sqrt(sig_y2)

    lum = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)
    struct = (sig_xy + c2) / (sig_x * sig_y + c2)
    nsim_map = np.clip(lum * struct, 0.0, 1.0)
    return float(np.mean(nsim_map))


def compute_nsim_48k(est_2xL: np.ndarray, ref_2xL: np.ndarray) -> float:
    """ViSQOL v3 48 kHz 32-band Gammatone Neurogram Structural Similarity (`[0, 1]`) on unitary Mid & Side."""
    e = est_2xL.detach().cpu().numpy() if isinstance(est_2xL, torch.Tensor) else np.asarray(est_2xL)
    r = ref_2xL.detach().cpu().numpy() if isinstance(ref_2xL, torch.Tensor) else np.asarray(ref_2xL)
    if e.ndim == 3:
        e = e[0]
    if r.ndim == 3:
        r = r[0]
    length = min(e.shape[-1], r.shape[-1])
    e = e[:2, :length].astype(np.float64, copy=False)
    r = r[:2, :length].astype(np.float64, copy=False)

    n_fft = 2048
    hop = 480
    if length < n_fft + hop:
        e = np.pad(e, ((0, 0), (0, n_fft + hop - length)))
        r = np.pad(r, ((0, 0), (0, n_fft + hop - length)))
        length = e.shape[-1]

    fb, ath = _cached_gammatone_48k_fb(n_fft=n_fft, n_bands=32)
    ath_col = ath[:, None]
    win = np.hanning(n_fft).astype(np.float64)
    starts = range(0, length - n_fft + 1, hop)

    def _to_ms_neurograms(wav_2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        mid = INV_SQRT2 * (wav_2[0] + wav_2[1])
        side = INV_SQRT2 * (wav_2[0] - wav_2[1])
        fm = np.stack([mid[s : s + n_fft] * win for s in starts], axis=1)
        fs = np.stack([side[s : s + n_fft] * win for s in starts], axis=1)
        pm = fb @ (np.abs(scipy.fft.rfft(fm, axis=0)) ** 2)
        ps = fb @ (np.abs(scipy.fft.rfft(fs, axis=0)) ** 2)
        # ViSQOL log-compressed cochlear neurogram above ATH floor
        um = 10.0 * np.log10((pm + ath_col) / ath_col)
        us = 10.0 * np.log10((ps + ath_col) / ath_col)
        return um, us, float(np.mean(mid * mid)), float(np.mean(side * side))

    um_e, us_e, em_e, es_e = _to_ms_neurograms(e)
    um_r, us_r, em_r, es_r = _to_ms_neurograms(r)

    nsim_mid = _neurogram_nsim_2d(um_e, um_r)
    nsim_side = _neurogram_nsim_2d(us_e, us_r)

    # Energy-adaptive stereo Mid/Side blend (defaults to ~0.70 Mid + 0.30 Side on normal stereo, 1.0 Mid if pure mono)
    tot_side = es_e + es_r
    tot_all = em_e + em_r + tot_side
    if tot_all < 1e-18:
        return float(0.5 * (nsim_mid + nsim_side))
    w_side = min(0.35, max(0.15, tot_side / tot_all)) if tot_side > 1e-12 else 0.0
    return float(np.clip((1.0 - w_side) * nsim_mid + w_side * nsim_side, 0.0, 1.0))


def measure_narrowband_11hz_pitch_corr_48k(
    wav_ref_2xL: np.ndarray,
    wav_est_2xL: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Measure 4096-FFT (`11.72 Hz` bin) harmonic pitch-comb correlation & `5-18 kHz` spectral tilt vs `wav_ref_2xL`."""
    n = min(wav_ref_2xL.shape[-1], wav_est_2xL.shape[-1])
    if n < 4096:
        return {"pitch_corr_11hz": 1.0, "hi_5k_18k_delta_db": 0.0, "sub_30_200_delta_db": 0.0}
    win = np.hanning(4096)[None, :, None]

    def _mag(w: np.ndarray) -> np.ndarray:
        fr = np.lib.stride_tricks.sliding_window_view(w[:, :n], 4096, axis=1)[:, ::960, :]  # (2, T, 4096)
        fr = np.transpose(fr, (0, 2, 1)) * win
        return np.abs(np.fft.rfft(fr, axis=1))  # (2, 2049, T)

    mr = _mag(wav_ref_2xL.astype(np.float32))
    me = _mag(wav_est_2xL.astype(np.float32))
    freqs = np.linspace(0.0, sr / 2.0, 2049)

    def _band_db(f0: float, f1: float) -> float:
        m = (freqs >= f0) & (freqs <= f1)
        pr = float(np.mean(mr[:, m, :] ** 2))
        pe = float(np.mean(me[:, m, :] ** 2))
        return float(10.0 * np.log10((pe + 1e-18) / (pr + 1e-18)))

    hm = (freqs >= 80.0) & (freqs <= 3500.0)
    lr = np.log(np.mean(mr[:, hm, :], axis=0) + 1e-6)
    le = np.log(np.mean(me[:, hm, :], axis=0) + 1e-6)
    ker = np.ones(9, dtype=np.float32) / 9.0
    lr_p = lr - np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 0, lr)
    le_p = le - np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 0, le)
    corr = float(np.sum(lr_p * le_p) / np.sqrt(np.sum(lr_p * lr_p) * np.sum(le_p * le_p) + 1e-18))
    return {
        "pitch_corr_11hz": round(corr, 5),
        "hi_5k_18k_delta_db": round(_band_db(5000.0, 18000.0), 3),
        "sub_30_200_delta_db": round(_band_db(30.0, 200.0), 3),
    }


def check_highband_tilt_and_pitch_gate(
    wav_ref_2xL: np.ndarray,
    wav_est_2xL: np.ndarray,
    *,
    min_hi_delta_db: float = -1.5,
    max_hi_delta_db: float = 0.6,
    min_pitch_corr_11hz: float = 0.99,
) -> tuple[bool, dict[str, float]]:
    """Hard gate preventing SpecDecoder-HD-style `-8 dB` treble muffling & SpecEncoder-v3-style pitch smearing."""
    m = measure_narrowband_11hz_pitch_corr_48k(wav_ref_2xL, wav_est_2xL)
    ok = (
        min_hi_delta_db <= m["hi_5k_18k_delta_db"] <= max_hi_delta_db
        and m["pitch_corr_11hz"] >= min_pitch_corr_11hz
        and abs(m["sub_30_200_delta_db"]) <= 0.60
    )
    return ok, m
