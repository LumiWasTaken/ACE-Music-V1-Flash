"""Voice reference enrollment, subtitle cue slicing, and vocal range estimation (`VoiceBankV2`).

Supports single audio files or multi-clip directories (with optional `.srt` / `.vtt` / `.txt` / `.json` cues),
estimates median/p90 `f0` and spoken-vs-sung register, recommends compatible musical keys, and stores clean
48 kHz reference audio and metadata under `studio_models_dir() / "voicebank_v2" / <voice_name>/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.ndimage
import scipy.signal
from safetensors.torch import load_file, save_file
import soundfile as sf
import torch

from .paths import studio_models_dir

SAMPLE_RATE = 48_000
MIN_SEG_SEC = 1.8
MAX_SEG_SEC = 15.0
MAX_ENROLL_CLIPS = 50
SPOKEN_TO_SUNG_SHIFT_ST = 7.5
SUNG_TO_SUNG_SHIFT_ST = 0.0

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")
SUBTITLE_EXTENSIONS = (".srt", ".vtt", ".json", ".txt")

DEFAULT_VOICEBANK_V2_ROOT = Path(
    os.environ.get(
        "ACEMUSIC_VOICEBANK_V2_DIR",
        str(studio_models_dir() / "voicebank_v2"),
    )
).expanduser()

DEFAULT_VOICE_SOURCES: dict[str, Path] = {}

# Clean enharmonic key names for major and minor keys indexed by tonic pitch class 0..11 (C=0 .. B=11)
MAJOR_KEY_NAMES = (
    "C major",
    "Db major",
    "D major",
    "Eb major",
    "E major",
    "F major",
    "F# major",
    "G major",
    "Ab major",
    "A major",
    "Bb major",
    "B major",
)
MINOR_KEY_NAMES = (
    "C minor",
    "C# minor",
    "D minor",
    "D# minor",
    "E minor",
    "F minor",
    "F# minor",
    "G minor",
    "G# minor",
    "A minor",
    "Bb minor",
    "B minor",
)


@dataclass
class SubtitleCue:
    start_sec: float
    end_sec: float
    text: str = ""
    clip_name: str | None = None


@dataclass
class VoiceProfileV2:
    voice_name: str
    profile_dir: str
    vocalref_safetensors: str
    clean_ref_48k_wav: str
    source_paths: list[str]
    subtitle_files: list[str]
    num_input_files: int
    num_selected_segments: int
    total_voiced_duration_sec: float
    delivery_mode: str  # "spoken" | "sung"
    median_f0_hz: float
    p10_f0_hz: float
    p90_f0_hz: float
    f0_span_semitones: float
    f0_std_semitones: float
    tessitura_shift_semitones: float
    target_singing_f0_hz: float
    recommended_keyscale: str
    recommended_keyscale_minor: str
    recommended_keyscale_major: str
    vocal_register: str
    ace_vocal_prompt: str
    encoder_status: str
    voice_gender: str = "auto"
    voice_archetype: str = "human"  # "human" | "creature_phonetic" | "animal_nonphonetic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TIMECODE_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_NON_VOCAL_CUE_RE = re.compile(
    r"^\s*[\[\(]\s*(?:music|sfx|noise|silence|applause|laughter|sighs?|groans?|breathes?)\s*[\]\)]\s*$",
    re.IGNORECASE,
)


def _hms_to_sec(h: str | None, m: str, s: str, ms: str) -> float:
    hours = int(h) if h else 0
    mins = int(m)
    secs = int(s)
    frac = float(f"0.{ms}")
    return hours * 3600.0 + mins * 60.0 + secs + frac


def parse_subtitle_cues(sub_path: str | Path) -> list[SubtitleCue]:
    """Parse `.srt`, `.vtt`, `.json`, or timestamped `.txt` into clean vocal `SubtitleCue` intervals."""
    p = Path(sub_path)
    if not p.is_file():
        return []
    raw = p.read_text(encoding="utf-8", errors="replace")
    ext = p.suffix.lower()

    if ext == ".json":
        try:
            obj = json.loads(raw)
        except Exception:
            return []
        rows = obj.get("segments", obj) if isinstance(obj, dict) else obj
        cues: list[SubtitleCue] = []
        if isinstance(rows, list):
            for r in rows:
                if not isinstance(r, dict):
                    continue
                t0 = r.get("start", r.get("start_sec"))
                t1 = r.get("end", r.get("end_sec"))
                txt = _TAG_STRIP_RE.sub("", str(r.get("text", ""))).strip()
                if t0 is not None and t1 is not None and float(t1) > float(t0) + 0.05:
                    if not _NON_VOCAL_CUE_RE.match(txt):
                        cues.append(
                            SubtitleCue(
                                start_sec=max(0.0, float(t0)),
                                end_sec=float(t1),
                                text=txt,
                                clip_name=r.get("file") or r.get("clip"),
                            )
                        )
        return sorted(cues, key=lambda c: c.start_sec)

    # .srt, .vtt, or timestamped .txt
    cues = []
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith("WEBVTT") or lines[0].upper().startswith("NOTE"):
            continue
        tc_idx = -1
        m_tc = None
        for idx, ln in enumerate(lines):
            m_tc = _TIMECODE_RE.search(ln)
            if m_tc is not None:
                tc_idx = idx
                break
        if m_tc is None:
            continue
        t0 = _hms_to_sec(m_tc.group(1), m_tc.group(2), m_tc.group(3), m_tc.group(4))
        t1 = _hms_to_sec(m_tc.group(5), m_tc.group(6), m_tc.group(7), m_tc.group(8))
        if t1 <= t0 + 0.05:
            continue
        txt = " ".join(_TAG_STRIP_RE.sub("", ln).strip() for ln in lines[tc_idx + 1 :]).strip()
        if txt and _NON_VOCAL_CUE_RE.match(txt):
            continue
        cues.append(SubtitleCue(start_sec=max(0.0, t0), end_sec=t1, text=txt))
    return sorted(cues, key=lambda c: c.start_sec)


def coalesce_and_bound_cues(
    cues: Sequence[SubtitleCue],
    total_dur_sec: float,
    min_sec: float = MIN_SEG_SEC,
    max_sec: float = MAX_SEG_SEC,
    merge_gap_sec: float = 0.45,
) -> list[SubtitleCue]:
    """Coalesce adjacent short subtitle cues into `[min_sec, max_sec]` spans and split overlong cues."""
    if not cues:
        return []
    merged: list[SubtitleCue] = []
    cur = SubtitleCue(
        start_sec=max(0.0, min(cues[0].start_sec, total_dur_sec)),
        end_sec=max(0.0, min(cues[0].end_sec, total_dur_sec)),
        text=cues[0].text,
        clip_name=cues[0].clip_name,
    )
    for nxt in cues[1:]:
        s = max(0.0, min(nxt.start_sec, total_dur_sec))
        e = max(0.0, min(nxt.end_sec, total_dur_sec))
        if e <= s:
            continue
        cur_dur = cur.end_sec - cur.start_sec
        gap = s - cur.end_sec
        combined_dur = e - cur.start_sec
        if (cur_dur < min_sec or gap <= merge_gap_sec) and gap <= 1.25 and combined_dur <= max_sec:
            cur.end_sec = max(cur.end_sec, e)
            if nxt.text:
                cur.text = f"{cur.text} {nxt.text}".strip()
        else:
            merged.append(cur)
            cur = SubtitleCue(start_sec=s, end_sec=e, text=nxt.text, clip_name=nxt.clip_name)
    merged.append(cur)

    bounded: list[SubtitleCue] = []
    for c in merged:
        dur = c.end_sec - c.start_sec
        if dur < min_sec:
            continue
        if dur <= max_sec:
            bounded.append(c)
        else:
            n_parts = int(math.ceil(dur / max_sec))
            step = dur / n_parts
            for k in range(n_parts):
                p0 = c.start_sec + k * step
                p1 = min(c.end_sec, c.start_sec + (k + 1) * step)
                if p1 - p0 >= min_sec:
                    bounded.append(SubtitleCue(start_sec=p0, end_sec=p1, text=c.text, clip_name=c.clip_name))
    return bounded


def decode_audio_48k_stereo(path: str | Path, *, highpass_hz: float = 0.0) -> np.ndarray:
    """Decode WAV/FLAC/MP3/OGG/M4A to `(2, N)` float32 at 48 kHz (full-bandwidth by default; optional DC/rumble high-pass)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = data.T.copy()  # (C, N)
    except Exception:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
        )
        wav = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
        sr = SAMPLE_RATE

    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2].copy()

    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = scipy.signal.resample_poly(wav, SAMPLE_RATE // g, int(sr) // g, axis=-1).astype(np.float32)

    if highpass_hz > 0.0 and wav.shape[-1] >= 256:
        sos_hp = scipy.signal.butter(2, float(highpass_hz) / (SAMPLE_RATE / 2.0), btype="highpass", output="sos")
        wav = scipy.signal.sosfiltfilt(sos_hp, wav, axis=-1).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def strip_silence_and_noise_bursts(
    wav_2xL: np.ndarray,
    sr: int = SAMPLE_RATE,
    preserve_percussive: bool = False,
) -> np.ndarray:
    """Trim leading/trailing silence, suppress non-vocal impulse/noise bursts, and apply 15 ms cosine fades."""
    if wav_2xL.shape[-1] == 0:
        return wav_2xL
    mono = 0.5 * (wav_2xL[0] + wav_2xL[1])
    hop = int(0.020 * sr)  # 20 ms = 960 samples
    n_frames = len(mono) // hop
    if n_frames < 4:
        return wav_2xL.copy()

    framed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-16)
    peak_f = np.max(np.abs(framed), axis=1) + 1e-12
    zcr = np.mean(np.abs(np.diff(np.signbit(framed).astype(np.int8), axis=1)), axis=1)

    p90_rms = float(np.percentile(rms, 90))
    if p90_rms < 1e-5:
        return np.zeros((2, 0), dtype=np.float32)

    # Identify active vocal frames vs digital silence and broadband impulsive clicks/pops
    sil_thresh = max(1e-4, p90_rms * (0.04 if preserve_percussive else 0.06))
    if preserve_percussive:
        burst_mask = np.zeros_like(rms, dtype=bool)
    else:
        burst_mask = (peak_f > 4.5 * np.median(peak_f[rms > sil_thresh]) if np.any(rms > sil_thresh) else False) & (
            (zcr > 0.42) | ((peak_f / (rms + 1e-9)) > 8.5)
        )
    vocal_active = (rms >= sil_thresh) & (~burst_mask)
    # Dilate active vocal mask by +-2 frames (40 ms) to preserve natural consonant onsets/releases
    vocal_active = scipy.ndimage.binary_dilation(vocal_active, iterations=2) & (~burst_mask)

    if not np.any(vocal_active):
        return np.zeros((2, 0), dtype=np.float32)

    # Keep contiguous vocal islands (>= 160 ms, or >= 40 ms for short percussive creature/animal calls)
    labeled, n_islands = scipy.ndimage.label(vocal_active)
    fade = int(0.015 * sr)
    gap = np.zeros((2, int(0.045 * sr)), dtype=np.float32)
    min_island_frames = 2 if preserve_percussive else 6
    pieces: list[np.ndarray] = []
    for idx in range(1, n_islands + 1):
        where = np.where(labeled == idx)[0]
        if len(where) < min_island_frames:
            continue
        s0 = int(where[0] * hop)
        s1 = min(wav_2xL.shape[-1], int((where[-1] + 1) * hop))
        seg = wav_2xL[:, s0:s1].copy()
        if seg.shape[-1] > 2 * fade:
            w_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade, dtype=np.float32)))
            seg[:, :fade] *= w_in[None, :]
            seg[:, -fade:] *= w_in[::-1][None, :]
        pieces.append(seg)

    if not pieces:
        return np.zeros((2, 0), dtype=np.float32)
    if len(pieces) == 1:
        return pieces[0]
    interleaved: list[np.ndarray] = []
    for i, pc in enumerate(pieces):
        if i > 0:
            interleaved.append(gap)
        interleaved.append(pc)
    return np.concatenate(interleaved, axis=-1).astype(np.float32)


def slice_energy_segments(
    wav_2xL: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_sec: float = MIN_SEG_SEC,
    max_sec: float = MAX_SEG_SEC,
) -> list[SubtitleCue]:
    """Automatic VAD/RMS phrase slicer into `[min_sec, max_sec]` spans when no subtitles are supplied."""
    total_sec = wav_2xL.shape[-1] / float(sr)
    if total_sec <= 0.25:
        return []
    if total_sec <= max_sec:
        return [SubtitleCue(start_sec=0.0, end_sec=total_sec)]

    mono = 0.5 * (wav_2xL[0] + wav_2xL[1])
    hop = int(0.025 * sr)
    n_f = len(mono) // hop
    rms = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-16)
    rms_smooth = scipy.ndimage.gaussian_filter1d(rms, sigma=2.0)
    thresh = max(1e-4, float(np.percentile(rms_smooth, 85)) * 0.08)
    active = scipy.ndimage.binary_closing(rms_smooth >= thresh, iterations=6)
    labeled, n_lbl = scipy.ndimage.label(active)

    raw_cues: list[SubtitleCue] = []
    for k in range(1, n_lbl + 1):
        idx = np.where(labeled == k)[0]
        t0 = float(idx[0] * hop) / sr
        t1 = min(total_sec, float((idx[-1] + 1) * hop) / sr)
        if t1 - t0 >= 0.35:
            raw_cues.append(SubtitleCue(start_sec=t0, end_sec=t1))

    if not raw_cues:
        return coalesce_and_bound_cues([SubtitleCue(0.0, total_sec)], total_sec, min_sec=min_sec, max_sec=max_sec)
    out = coalesce_and_bound_cues(raw_cues, total_sec, min_sec=min_sec, max_sec=max_sec)
    if not out:
        return [SubtitleCue(start_sec=0.0, end_sec=min(total_sec, max_sec))]
    return out


def estimate_f0_and_hnr(wav_2xL: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, float, float]:
    """Fast FFT-autocorrelation sub-sample F0 contour (Hz) + mean voiced HNR (dB) + voiced ratio."""
    mono = 0.5 * (wav_2xL[0] + wav_2xL[1]).astype(np.float64)
    # Downsample 2x to 24 kHz for clean [55 Hz .. 850 Hz] fundamental tracking
    x24 = mono[::2] if sr == 48_000 else scipy.signal.resample_poly(mono, 24_000, sr)
    fs = 24_000.0
    win_len = 1024  # 42.7 ms
    hop = 480       # 20.0 ms
    if len(x24) < win_len:
        return np.array([], dtype=np.float32), 0.0, 0.0

    starts = range(0, len(x24) - win_len + 1, hop)
    frames = np.stack([x24[s : s + win_len] for s in starts], axis=0)
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rms_floor = max(1e-4, float(np.percentile(rms, 85)) * 0.08)

    win = np.hanning(win_len)
    f_win = frames * win[None, :]
    n_fft = 2048
    spec = scipy.fft.rfft(f_win, n=n_fft, axis=1)
    acf = scipy.fft.irfft(np.abs(spec) ** 2, n=n_fft, axis=1)[:, :win_len]
    # Normalize by zero-lag energy and Hann window autocorrelation envelope
    win_acf = np.maximum(scipy.fft.irfft(np.abs(scipy.fft.rfft(win, n=n_fft)) ** 2, n=n_fft)[:win_len], 0.15)
    r0 = acf[:, 0:1] + 1e-18
    norm_acf = (acf / r0) / (win_acf[None, :] / win_acf[0])

    lag_min = max(2, int(fs / 850.0))   # ~28 samples
    lag_max = min(win_len - 2, int(fs / 55.0))  # ~436 samples

    voiced_f0: list[float] = []
    voiced_hnr: list[float] = []
    for idx in range(len(frames)):
        if rms[idx] < rms_floor:
            continue
        seg_r = norm_acf[idx, lag_min : lag_max + 1]
        # Prefer the earliest strong harmonic peak (>= 0.88 * global max) to prevent octave-halving!
        g_max = float(np.max(seg_r))
        if g_max < 0.42:
            continue
        peaks, props = scipy.signal.find_peaks(seg_r, height=max(0.40, 0.86 * g_max))
        best_local = int(peaks[0]) if len(peaks) > 0 else int(np.argmax(seg_r))
        lag = lag_min + best_local
        r_peak = float(np.clip(norm_acf[idx, lag], 0.0, 0.999))
        if r_peak < 0.42:
            continue
        # Parabolic sub-sample lag interpolation
        if 1 <= lag < win_len - 1:
            y0, y1, y2 = norm_acf[idx, lag - 1], norm_acf[idx, lag], norm_acf[idx, lag + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            lag_refined = lag + float(np.clip(delta, -0.5, 0.5))
        else:
            lag_refined = float(lag)
        f0_hz = fs / max(lag_refined, 1.0)
        if 55.0 <= f0_hz <= 850.0:
            voiced_f0.append(f0_hz)
            voiced_hnr.append(10.0 * math.log10(r_peak / max(1.0 - r_peak, 1e-4)))

    v_ratio = len(voiced_f0) / float(max(1, len(frames)))
    mean_hnr = float(np.mean(voiced_hnr)) if voiced_hnr else 0.0
    return np.asarray(voiced_f0, dtype=np.float32), mean_hnr, v_ratio


def classify_delivery_and_tessitura(
    f0_hz_values: np.ndarray,
    forced_mode: str = "auto",
    preferred_scale_mode: str = "auto",
    forced_gender: str = "auto",
    sustained_override: float | None = None,
) -> dict[str, Any]:
    """Classify `spoken` vs `sung`, apply `+7.5 st` / `0.0 st` tessitura shift, & recommend `keyscale`."""
    if len(f0_hz_values) == 0:
        f0_hz_values = np.array([165.0], dtype=np.float32)

    med_f0 = float(np.median(f0_hz_values))
    p10_f0 = float(np.percentile(f0_hz_values, 10))
    p75_f0 = float(np.percentile(f0_hz_values, 75))
    p90_f0 = float(np.percentile(f0_hz_values, 90))
    semitones = 12.0 * np.log2(np.maximum(f0_hz_values, 40.0) / max(med_f0, 40.0))
    span_st = float(12.0 * math.log2(max(p90_f0, 40.0) / max(p10_f0, 40.0)))
    std_st = float(np.std(semitones))

    # Sustained melodic plateau ratio: consecutive voiced frames within +-0.35 semitones for >= 160 ms
    if sustained_override is not None:
        sustained_ratio = float(sustained_override)
    elif len(semitones) >= 8:
        diffs = np.abs(np.diff(semitones))
        steady_runs = scipy.ndimage.binary_opening(diffs <= 0.32, structure=np.ones(7, dtype=bool))
        sustained_ratio = float(np.mean(steady_runs))
    else:
        sustained_ratio = 0.0

    mode_norm = forced_mode.strip().lower()
    if mode_norm in ("spoken", "speech"):
        delivery = "spoken"
    elif mode_norm in ("sung", "singing", "vocal"):
        delivery = "sung"
    else:
        is_sung = (sustained_ratio >= 0.24 and span_st >= 5.5) or (sustained_ratio >= 0.36 and span_st >= 4.0)
        delivery = "sung" if is_sung else "spoken"

    gender_norm = forced_gender.strip().lower()
    if gender_norm in ("female", "f", "woman", "girl"):
        gender = "female"
    elif gender_norm in ("male", "m", "man", "boy"):
        gender = "male"
    else:
        if delivery == "spoken":
            gender = "female" if (med_f0 >= 172.0 or p75_f0 >= 232.0) else "male"
        else:
            gender = "female" if (med_f0 >= 235.0 or (med_f0 >= 185.0 and p10_f0 >= 150.0)) else "male"

    if delivery == "spoken":
        if gender == "male" and med_f0 < 150.0:
            # Deep male spoken baritone (~127 Hz -> ~165 Hz E3 chest singing, avoiding 200+ Hz tenor strain)
            shift_st = 4.5
        elif med_f0 > 260.0:
            shift_st = SPOKEN_TO_SUNG_SHIFT_ST * max(0.0, min(1.0, (360.0 - med_f0) / 100.0))
        else:
            shift_st = 6.5
    else:
        shift_st = SUNG_TO_SUNG_SHIFT_ST
    target_f0_hz = min(493.88, med_f0 * (2.0 ** (shift_st / 12.0)))

    # Map target singing tessitura center to MIDI pitch class and place melody 3rd/4th on tessitura center
    midi_target = 69.0 + 12.0 * math.log2(max(target_f0_hz, 40.0) / 440.0)
    pc_center = midi_target % 12.0
    tonic_minor = int(round(pc_center - 3.0)) % 12
    tonic_major = int(round(pc_center - 4.0)) % 12
    key_minor = MINOR_KEY_NAMES[tonic_minor]
    key_major = MAJOR_KEY_NAMES[tonic_major]

    pref = preferred_scale_mode.strip().lower()
    if pref == "major":
        rec_key = key_major
    elif pref == "minor":
        rec_key = key_minor
    else:
        # Minor keys give extra upper-fifth comfort headroom before primo/secondo passaggio
        err_min = abs(((tonic_minor + 3.0 - pc_center + 6.0) % 12.0) - 6.0)
        err_maj = abs(((tonic_major + 4.0 - pc_center + 6.0) % 12.0) - 6.0)
        rec_key = key_major if (err_maj + 0.12 < err_min) else key_minor

    # Gender-locked vocal register & ACE prompt (NEVER label a female voice as male "tenor"!)
    if gender == "female":
        if target_f0_hz >= 365.0:
            register = "soprano"
            prompt = "clear expressive female soprano lead vocals, bright natural head-voice resonance, close-mic studio presence"
        else:
            register = "alto_mezzo"
            prompt = "clear expressive female mezzo-soprano lead vocals, warm sweet tone, natural chest-to-head voice, close-mic studio presence"
    else:
        if target_f0_hz < 195.0:
            register = "bass_baritone"
            prompt = "expressive resonant male baritone lead vocals, warm chest tone, zero strain, close-mic studio presence"
        else:
            register = "tenor"
            prompt = "expressive warm male tenor lead vocals, smooth chest-to-mix register, close-mic studio presence"

    return {
        "delivery_mode": delivery,
        "voice_gender": gender,
        "median_f0_hz": round(med_f0, 2),
        "p10_f0_hz": round(p10_f0, 2),
        "p90_f0_hz": round(p90_f0, 2),
        "f0_span_semitones": round(span_st, 2),
        "f0_std_semitones": round(std_st, 2),
        "tessitura_shift_semitones": round(shift_st, 2),
        "target_singing_f0_hz": round(target_f0_hz, 2),
        "recommended_keyscale": rec_key,
        "recommended_keyscale_minor": key_minor,
        "recommended_keyscale_major": key_major,
        "vocal_register": register,
        "ace_vocal_prompt": prompt,
    }


def _normalize_vocal_segment_48k(seg_2xL: np.ndarray, target_rms: float = 0.14, max_peak: float = 0.84) -> np.ndarray:
    rms = float(np.sqrt(np.mean(seg_2xL * seg_2xL) + 1e-16))
    pk = float(np.max(np.abs(seg_2xL)) + 1e-12)
    gain = min(target_rms / rms, max_peak / pk)
    return (seg_2xL * gain).astype(np.float32)


def _compute_fallback_formant_summary_tokens(clips_48k: list[np.ndarray]) -> torch.Tensor:
    """Deterministic `(1, 8, 2048)` liftered spectral-envelope summary when weights are not yet exported."""
    cat = np.concatenate(clips_48k, axis=-1)
    mono = 0.5 * (cat[0] + cat[1])
    if len(mono) < 4096:
        mono = np.pad(mono, (0, 4096 - len(mono)))
    win = np.hanning(4096).astype(np.float32)
    starts = np.linspace(0, max(0, len(mono) - 4096), num=min(64, max(8, len(mono) // 2048)), dtype=int)
    frames = np.stack([mono[s : s + 4096] * win for s in starts], axis=0)
    log_mag = np.log(np.abs(np.fft.rfft(frames, axis=1)[:, :2048]) + 1e-5).astype(np.float32)
    # Lifter out fine harmonic comb (keep low-quefrency vocal tract formants F1-F5)
    cep = np.fft.rfft(log_mag, axis=1)
    cep[:, 48:] = 0.0
    env = np.fft.irfft(cep, n=2048, axis=1)
    env = (env - np.mean(env, axis=1, keepdims=True)) / (np.std(env, axis=1, keepdims=True) + 1e-5)
    # Pool into 8 quantile/cluster queries of shape (1, 8, 2048)
    qs = np.linspace(10, 90, 8)
    tok8 = np.percentile(env, qs, axis=0).astype(np.float32)
    return torch.from_numpy(tok8).unsqueeze(0).contiguous()


def _try_encode_stage4_vocalref(
    clips_48k: list[np.ndarray],
    target_singing_f0_hz: float,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, str]:
    """Compute deterministic `(1, 8, 2048)` liftered vocal-tract formant envelope summary."""
    _ = (target_singing_f0_hz, device)
    return _compute_fallback_formant_summary_tokens(clips_48k), "liftered_formant_summary"


class VoiceBankV2:
    """Multi-shot and single-WAV voice enrollment and tessitura manager."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve() if root_dir is not None else DEFAULT_VOICEBANK_V2_ROOT

    @staticmethod
    def sanitize_voice_name(raw_name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name.strip().lower()).strip("_")
        if not clean:
            raise ValueError(f"Invalid voice name: {raw_name!r}")
        return clean[:48]

    def list_voices(self) -> list[dict[str, Any]]:
        if not self.root_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.root_dir.glob("*/profile.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def load_profile(self, voice_name: str) -> VoiceProfileV2:
        vname = self.sanitize_voice_name(voice_name)
        p_json = self.root_dir / vname / "profile.json"
        if not p_json.is_file():
            raise FileNotFoundError(f"Voice '{vname}' is not enrolled in {self.root_dir}")
        data = json.loads(p_json.read_text(encoding="utf-8"))
        valid_keys = set(VoiceProfileV2.__dataclass_fields__.keys())
        return VoiceProfileV2(**{k: v for k, v in data.items() if k in valid_keys})

    def load_safetensors(self, voice_name: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        prof = self.load_profile(voice_name)
        return load_file(prof.vocalref_safetensors, device=device)

    def enroll(
        self,
        source: str | Path | Sequence[str | Path],
        voice_name: str | None = None,
        subtitle_path: str | Path | None = None,
        delivery_mode: str = "auto",
        preferred_scale_mode: str = "auto",
        min_seg_sec: float = MIN_SEG_SEC,
        max_seg_sec: float = MAX_SEG_SEC,
        max_segments: int = 20,
        device: str | torch.device = "cpu",
        force: bool = True,
    ) -> VoiceProfileV2:
        """Enroll a single WAV/MP3/FLAC or multi-shot folder (`1..50` clips) + optional subtitles."""
        audio_files, sub_files, inferred_name = self._collect_inputs(source, subtitle_path)
        vname = self.sanitize_voice_name(voice_name or inferred_name)
        vdir = self.root_dir / vname
        prof_path = vdir / "profile.json"
        st_path = vdir / f"{vname}.vocalref.safetensors"
        if prof_path.is_file() and st_path.is_file() and not force:
            return self.load_profile(vname)

        # Parse global / per-clip subtitle cues
        global_cues: list[SubtitleCue] = []
        cues_by_stem: dict[str, list[SubtitleCue]] = {}
        used_subs: list[str] = []
        for sp in sub_files:
            parsed = parse_subtitle_cues(sp)
            if parsed:
                used_subs.append(str(sp))
                cues_by_stem.setdefault(sp.stem.lower(), []).extend(parsed)
                global_cues.extend(parsed)

        is_animal_name = any(tok in vname for tok in ("duck", "quack", "meow", "bark", "goose", "frog"))
        scored_segments: list[tuple[float, np.ndarray, np.ndarray]] = []
        all_f0_chunks: list[np.ndarray] = []
        clip_sustained_ratios: list[float] = []
        all_hnrs: list[float] = []
        all_vratios: list[float] = []

        for pass_idx in (0, 1):
            # Pass 0: standard studio vocal VAD; Pass 1: automatic percussive/novelty/short-SFX recovery (e.g. duck quacks!)
            percussive_mode = is_animal_name or (pass_idx == 1)
            eff_min_seg = 0.12 if percussive_mode else min_seg_sec
            for af in audio_files[:MAX_ENROLL_CLIPS]:
                wav = decode_audio_48k_stereo(af)
                dur_s = wav.shape[-1] / float(SAMPLE_RATE)
                if dur_s < (0.12 if percussive_mode else 0.35):
                    continue

                file_cues = cues_by_stem.get(af.stem.lower())
                if not file_cues and len(audio_files) == 1 and global_cues:
                    file_cues = global_cues
                elif not file_cues and global_cues:
                    matched = [c for c in global_cues if c.clip_name and Path(c.clip_name).stem.lower() == af.stem.lower()]
                    file_cues = matched if matched else None

                if file_cues:
                    spans = coalesce_and_bound_cues(file_cues, dur_s, min_sec=eff_min_seg, max_sec=max_seg_sec)
                    if not spans:
                        spans = coalesce_and_bound_cues(file_cues, dur_s, min_sec=0.25, max_sec=max_seg_sec)
                else:
                    spans = slice_energy_segments(wav, sr=SAMPLE_RATE, min_sec=eff_min_seg, max_sec=max_seg_sec)

                for cue in spans:
                    i0 = max(0, int(round(cue.start_sec * SAMPLE_RATE)))
                    i1 = min(wav.shape[-1], int(round(cue.end_sec * SAMPLE_RATE)))
                    if i1 - i0 < int((0.12 if percussive_mode else 0.5) * SAMPLE_RATE):
                        continue
                    cleaned = strip_silence_and_noise_bursts(wav[:, i0:i1], sr=SAMPLE_RATE, preserve_percussive=percussive_mode)
                    c_dur = cleaned.shape[-1] / float(SAMPLE_RATE)
                    min_req = 0.10 if percussive_mode else min(min_seg_sec, max(0.6, dur_s * 0.7))
                    if c_dur < min_req:
                        continue
                    if c_dur > max_seg_sec:
                        cleaned = cleaned[:, : int(round(max_seg_sec * SAMPLE_RATE))]

                    f0_arr, hnr_db, v_ratio = estimate_f0_and_hnr(cleaned, sr=SAMPLE_RATE)
                    all_hnrs.append(hnr_db)
                    all_vratios.append(v_ratio)
                    if len(f0_arr) >= 3:
                        all_f0_chunks.append(f0_arr)
                        if len(f0_arr) >= 8:
                            st_seg = 12.0 * np.log2(np.maximum(f0_arr, 40.0) / max(float(np.median(f0_arr)), 40.0))
                            steady_seg = scipy.ndimage.binary_opening(np.abs(np.diff(st_seg)) <= 0.32, structure=np.ones(7, dtype=bool))
                            clip_sustained_ratios.append(float(np.mean(steady_seg)))
                    rms = float(np.sqrt(np.mean(cleaned * cleaned) + 1e-16))
                    clip_pen = 0.6 if float(np.max(np.abs(cleaned))) > 0.97 else 1.0
                    q_score = (0.25 + v_ratio) * (1.0 + max(0.0, hnr_db) / 20.0) * min(rms, 0.15) * clip_pen
                    scored_segments.append((q_score, _normalize_vocal_segment_48k(cleaned), f0_arr))
            if scored_segments:
                break

        if not scored_segments:
            raise ValueError(f"No usable vocal segments could be extracted from {[str(x) for x in audio_files]}")

        scored_segments.sort(key=lambda item: item[0], reverse=True)
        chosen = scored_segments[: max(1, min(max_segments, MAX_ENROLL_CLIPS))]
        chosen_clips = [c[1] for c in chosen]
        total_voiced_sec = sum(c.shape[-1] / float(SAMPLE_RATE) for c in chosen_clips)

        mean_hnr_all = float(np.mean(all_hnrs)) if all_hnrs else 0.0
        mean_vr_all = float(np.mean(all_vratios)) if all_vratios else 0.0
        if is_animal_name or (mean_vr_all < 0.16 and mean_hnr_all < 5.5):
            archetype = "animal_nonphonetic"
            # Tile clean short animal calls into >= 3.2s active composite loops so RVC & FAISS have active audio!
            if total_voiced_sec < 12.0:
                gap_q = np.zeros((2, int(0.065 * SAMPLE_RATE)), dtype=np.float32)
                unit = []
                for c in chosen_clips:
                    unit.extend([c, gap_q])
                base_loop = np.concatenate(unit, axis=-1)
                reps = max(1, int(math.ceil(3.4 * SAMPLE_RATE / max(1, base_loop.shape[-1]))))
                comp = np.tile(base_loop, (1, reps))[:, : int(3.6 * SAMPLE_RATE)]
                chosen_clips = [comp.copy() for _ in range(4)]
                total_voiced_sec = sum(c.shape[-1] / float(SAMPLE_RATE) for c in chosen_clips)
        else:
            archetype = "human"

        if all_f0_chunks:
            f0_all = np.concatenate(all_f0_chunks)
        elif archetype == "animal_nonphonetic":
            # Estimate dominant reed resonance peak (~290-360 Hz for ducks) instead of fake 165 Hz male tenor
            f0_all = np.array([310.0], dtype=np.float32)
        else:
            f0_all = np.array([165.0], dtype=np.float32)
        sust_med = float(np.median(clip_sustained_ratios)) if clip_sustained_ratios else None
        tess = classify_delivery_and_tessitura(
            f0_all,
            forced_mode=delivery_mode,
            preferred_scale_mode=preferred_scale_mode,
            sustained_override=sust_med,
        )
        if archetype == "human" and tess["delivery_mode"] == "spoken" and tess["median_f0_hz"] >= 385.0:
            archetype = "creature_phonetic"
            tess["ace_vocal_prompt"] = (
                "playful high-pitched cute character lead vocals, bright energetic chibi head-voice, crisp close-mic studio presence"
            )
        elif archetype == "animal_nonphonetic":
            tess["tessitura_shift_semitones"] = 0.0
            tess["target_singing_f0_hz"] = round(max(260.0, min(420.0, tess["median_f0_hz"])), 2)
            tess["ace_vocal_prompt"] = (
                "playful rhythmic novelty character vocals,bouncy crisp staccato phrasing, close-mic studio presence"
            )

        vdir.mkdir(parents=True, exist_ok=True)
        # Build stitched <= 24s clean 48 kHz 24-bit reference WAV
        gap = np.zeros((2, int(0.060 * SAMPLE_RATE)), dtype=np.float32)
        stitch_parts: list[np.ndarray] = []
        acc = 0
        max_stitch = int(24.0 * SAMPLE_RATE)
        for clip in chosen_clips:
            if stitch_parts:
                stitch_parts.append(gap)
                acc += gap.shape[-1]
            stitch_parts.append(clip)
            acc += clip.shape[-1]
            if acc >= max_stitch:
                break
        stitched_48k = np.concatenate(stitch_parts, axis=-1)[:, :max_stitch].astype(np.float32)
        clean_wav_path = vdir / "clean_ref_48k.wav"
        sf.write(str(clean_wav_path), stitched_48k.T, SAMPLE_RATE, subtype="PCM_24")

        vocal_ref_tokens, enc_status = _try_encode_stage4_vocalref(
            chosen_clips, target_singing_f0_hz=tess["target_singing_f0_hz"], device=device
        )

        # Pack variable-length normalized 48 kHz clips into a padded tensor + lengths tensor
        max_len = max(c.shape[-1] for c in chosen_clips)
        padded_clips = np.zeros((len(chosen_clips), 2, max_len), dtype=np.float32)
        clip_lengths = np.zeros((len(chosen_clips),), dtype=np.int64)
        for i, c in enumerate(chosen_clips):
            padded_clips[i, :, : c.shape[-1]] = c
            clip_lengths[i] = c.shape[-1]

        f0_stats_tensor = torch.tensor(
            [
                tess["median_f0_hz"],
                tess["p10_f0_hz"],
                tess["p90_f0_hz"],
                tess["target_singing_f0_hz"],
                tess["tessitura_shift_semitones"],
            ],
            dtype=torch.float32,
        )
        save_file(
            {
                "vocal_ref_tokens": vocal_ref_tokens,
                "ref_clips_48k": torch.from_numpy(padded_clips),
                "clip_lengths": torch.from_numpy(clip_lengths),
                "stitched_ref_48k": torch.from_numpy(stitched_48k),
                "f0_stats": f0_stats_tensor,
            },
            str(st_path),
            metadata={
                "voice_name": vname,
                "recommended_keyscale": tess["recommended_keyscale"],
                "delivery_mode": tess["delivery_mode"],
                "encoder_status": enc_status,
            },
        )

        prof = VoiceProfileV2(
            voice_name=vname,
            profile_dir=str(vdir),
            vocalref_safetensors=str(st_path),
            clean_ref_48k_wav=str(clean_wav_path),
            source_paths=[str(p) for p in audio_files[:MAX_ENROLL_CLIPS]],
            subtitle_files=used_subs,
            num_input_files=min(len(audio_files), MAX_ENROLL_CLIPS),
            num_selected_segments=len(chosen_clips),
            total_voiced_duration_sec=round(total_voiced_sec, 2),
            delivery_mode=tess["delivery_mode"],
            median_f0_hz=tess["median_f0_hz"],
            p10_f0_hz=tess["p10_f0_hz"],
            p90_f0_hz=tess["p90_f0_hz"],
            f0_span_semitones=tess["f0_span_semitones"],
            f0_std_semitones=tess["f0_std_semitones"],
            tessitura_shift_semitones=tess["tessitura_shift_semitones"],
            target_singing_f0_hz=tess["target_singing_f0_hz"],
            recommended_keyscale=tess["recommended_keyscale"],
            recommended_keyscale_minor=tess["recommended_keyscale_minor"],
            recommended_keyscale_major=tess["recommended_keyscale_major"],
            vocal_register=tess["vocal_register"],
            ace_vocal_prompt=tess["ace_vocal_prompt"],
            encoder_status=enc_status,
            voice_gender=tess["voice_gender"],
            voice_archetype=archetype,
        )
        prof_path.write_text(json.dumps(prof.to_dict(), indent=2) + "\n", encoding="utf-8")
        return prof

    def resolve_or_enroll(
        self,
        voice_spec: str | Path,
        subtitle_path: str | Path | None = None,
        delivery_mode: str = "auto",
        device: str | torch.device = "cpu",
    ) -> VoiceProfileV2:
        """Resolve an existing `VoiceBankV2` name or auto-enroll a file/folder/default voice on first use."""
        spec_str = str(voice_spec).strip()
        try_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", spec_str.lower()).strip("_")
        if try_name and (self.root_dir / try_name / "profile.json").is_file():
            return self.load_profile(try_name)

        p = Path(spec_str).expanduser()
        if p.exists():
            p_res = p.resolve()
            stem_name = self.sanitize_voice_name(p_res.stem or p_res.name)
            existing_json = self.root_dir / stem_name / "profile.json"
            if existing_json.is_file():
                existing_prof = self.load_profile(stem_name)
                if any(str(p_res) in sp or sp in str(p_res) for sp in existing_prof.source_paths):
                    return existing_prof
                h = hashlib.sha1(str(p_res).encode("utf-8")).hexdigest()[:6]
                vname = f"{stem_name}_{h}"
            else:
                vname = stem_name
            return self.enroll(p_res, voice_name=vname, subtitle_path=subtitle_path, delivery_mode=delivery_mode, device=device, force=False)

        if try_name in DEFAULT_VOICE_SOURCES and DEFAULT_VOICE_SOURCES[try_name].exists():
            return self.enroll(
                DEFAULT_VOICE_SOURCES[try_name],
                voice_name=try_name,
                subtitle_path=subtitle_path,
                delivery_mode=delivery_mode,
                device=device,
                force=False,
            )
        raise FileNotFoundError(f"Voice '{voice_spec}' not found in {self.root_dir} or on disk.")

    @staticmethod
    def _collect_inputs(
        source: str | Path | Sequence[str | Path],
        subtitle_path: str | Path | None,
    ) -> tuple[list[Path], list[Path], str]:
        sub_files: list[Path] = []
        if subtitle_path is not None:
            sp = Path(subtitle_path).expanduser().resolve()
            if not sp.is_file():
                raise FileNotFoundError(f"Subtitle file not found: {sp}")
            sub_files.append(sp)

        if isinstance(source, (str, Path)):
            s_str = str(source).strip()
            low = s_str.lower()
            p = Path(s_str).expanduser()
            if not p.exists() and low in DEFAULT_VOICE_SOURCES and DEFAULT_VOICE_SOURCES[low].exists():
                p = DEFAULT_VOICE_SOURCES[low]
            p = p.resolve()
            if p.is_dir():
                auds = sorted(
                    [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS]
                )[:MAX_ENROLL_CLIPS]
                if not auds:
                    auds = sorted(
                        [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS]
                    )[:MAX_ENROLL_CLIPS]
                if not auds:
                    raise FileNotFoundError(f"No audio clips ({AUDIO_EXTENSIONS}) found in directory: {p}")
                if subtitle_path is None:
                    for sf_cand in sorted(p.rglob("*")):
                        if sf_cand.is_file() and sf_cand.suffix.lower() in (".srt", ".vtt", ".json"):
                            sub_files.append(sf_cand)
                return auds, sub_files, p.name
            if p.is_file():
                if subtitle_path is None:
                    for ext in (".srt", ".vtt", ".json"):
                        cand = p.with_suffix(ext)
                        if cand.is_file():
                            sub_files.append(cand)
                return [p], sub_files, p.stem
            raise FileNotFoundError(f"Voice source does not exist: {source}")

        auds = [Path(x).expanduser().resolve() for x in source]
        auds = [f for f in auds if f.is_file()][:MAX_ENROLL_CLIPS]
        if not auds:
            raise FileNotFoundError("No valid audio files in sequence.")
        return auds, sub_files, auds[0].stem


__all__ = [
    "DEFAULT_VOICEBANK_V2_ROOT",
    "DEFAULT_VOICE_SOURCES",
    "MAJOR_KEY_NAMES",
    "MINOR_KEY_NAMES",
    "SPOKEN_TO_SUNG_SHIFT_ST",
    "SUNG_TO_SUNG_SHIFT_ST",
    "SubtitleCue",
    "VoiceBankV2",
    "VoiceProfileV2",
    "classify_delivery_and_tessitura",
    "coalesce_and_bound_cues",
    "decode_audio_48k_stereo",
    "estimate_f0_and_hnr",
    "parse_subtitle_cues",
    "slice_energy_segments",
    "strip_silence_and_noise_bursts",
]
