"""48 kHz stereo listening output shared by the CLI and web player."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np
from scipy.signal import resample_poly, sosfilt
import soundfile

RATE = 48000
BLOCK = RATE * 4
HOP = RATE // 10
TARGET_LUFS = -16.0
# BS.1770 K-weighting, at the decoder's fixed 48 kHz sample rate.
K_WEIGHT = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)
# 4x Hann-windowed sinc (width 32, rolloff 0.95), the resampler of the accepted listening export.
_phase = np.arange(-135, 136) * (0.95 / 4)
FIR = (np.sinc(_phase) * np.cos(np.clip(_phase, -32, 32) * np.pi / 64) ** 2 * (0.95 / 4)).astype(np.float32)
CONTEXT = 70  # Combined lookahead of the two resamplers, in original samples.
# PCM is normalized around +/-1. Leave even very loud material alone, but prevent
# a decoder blow-up from determining the loudness of an otherwise healthy song.
MAX_PCM = 32.0
MAX_GAP = RATE // 10
# Download formats: media type and the libsndfile settings. All keep 48 kHz stereo. FLAC is
# lossless 24-bit; MP3 is 320 kbps constant bitrate, the highest the format has (libsndfile
# maps compression level 0 to it).
FORMATS = {
    "flac": ("audio/flac", dict(format="FLAC", subtype="PCM_24")),
    "mp3": ("audio/mpeg", dict(format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.0)),
    "wav": ("audio/wav", None),
}


def _listening_samples(audio, start, end):
    """Bridge isolated corrupt samples without changing the recording or the other channel."""
    samples = audio[start:end]
    if np.all(np.abs(samples) <= MAX_PCM):
        return samples

    # Look past both ends of a request so a seek or block boundary never becomes
    # an interpolation endpoint. Only the damaged path needs the extra context.
    left = max(0, start - MAX_GAP - 1)
    right = min(len(audio), end + MAX_GAP + 1)
    context = audio[left:right]
    result = samples.copy()
    for channel in range(samples.shape[1]):
        signal = context[:, channel]
        # The inverted comparison also catches NaN and infinities.
        invalid = ~(np.abs(signal) <= MAX_PCM)
        edges = np.flatnonzero(np.diff(invalid, prepend=False, append=False))
        for first, stop in edges.reshape(-1, 2):
            begin = max(start, left + first)
            finish = min(end, left + stop)
            if begin >= finish:
                continue
            if stop - first > MAX_GAP or (first == 0 and stop == len(signal)):
                raise ValueError(
                    f"Corrupt decoder PCM at {(left + first) / RATE:.4f}–{(left + stop) / RATE:.4f} s "
                    f"(channel {channel + 1})"
                )
            before = signal[first - 1] if first else 0.0
            after = signal[stop] if stop < len(signal) else 0.0
            result[begin - start : finish - start, channel] = np.interp(
                np.arange(begin, finish), [left + first - 1, left + stop], [before, after]
            )
    return result


def track_gain(audio):
    """Gate overlapping 400 ms K-weighted blocks and return one stereo gain."""
    if not len(audio):
        return 1.0
    energies = []
    state = np.zeros((2, 2, 2))
    for start in range(0, len(audio), BLOCK):
        samples = _listening_samples(audio, start, min(start + BLOCK, len(audio)))
        filtered, state = sosfilt(K_WEIGHT, samples, axis=0, zi=state)
        power = np.square(filtered).sum(axis=1)
        if len(audio) < 4 * HOP:
            power = np.pad(power, (0, 4 * HOP - len(power)))
        hops = len(power) // HOP
        energies.extend(power[: hops * HOP].reshape(hops, HOP).mean(axis=1))
    blocks = np.convolve(energies, np.full(4, 0.25), mode="valid")
    audible = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not audible.size:
        return 1.0
    gated = audible[audible >= audible.mean() * 0.1]
    loudness = -0.691 + 10 * np.log10(gated.mean())
    return float(10 ** ((TARGET_LUFS - loudness) / 20))


def soft_clip(audio):
    """Apply the audition's oversampled exponential knee, then bound output samples."""
    if not len(audio):
        return audio
    up = resample_poly(audio, 4, 1, axis=0, window=FIR)
    threshold = 10 ** (-0.01 / 20)
    knee = 10 ** (-2 / 20)
    room = threshold - knee
    mag = np.abs(up)
    above = mag > knee
    up[above] = np.sign(up[above]) * (threshold - room * np.exp(-(mag[above] - knee) / room))
    return resample_poly(up, 1, 4, axis=0, window=FIR).clip(-1, 1)


def processed_range(audio, start, end, gain):
    """Include both filter tails so separate output ranges share a continuous waveform."""
    left = max(0, start - CONTEXT)
    samples = _listening_samples(audio, left, min(len(audio), end + CONTEXT)) * np.float32(gain)
    return soft_clip(samples)[start - left : end - left]


def write_pcm_range(audio, destination, start, end, gain=None):
    """Stream a playback range to the service without oversampling the entire request."""
    path = Path(destination)
    output = path.open("wb")
    try:
        with output:
            for offset in range(start, end, BLOCK):
                stop = min(offset + BLOCK, end)
                # Use the whole recording for filter context on both sides of every seam.
                samples = (
                    _listening_samples(audio, offset, stop)
                    if gain is None
                    else processed_range(audio, offset, stop, gain)
                )
                samples.astype("<f4", copy=False).tofile(output)
    except Exception:
        # The service only takes ownership of the temporary range after success.
        path.unlink(missing_ok=True)
        raise


def raw_gain(audio, ceiling=0.98):
    """Linear headroom scale that fits repaired samples into [-ceiling, ceiling] without soft-clipping."""
    if not len(audio):
        return 1.0
    peak = 0.0
    for start in range(0, len(audio), BLOCK):
        samples = _listening_samples(audio, start, min(start + BLOCK, len(audio)))
        peak = max(peak, float(np.max(np.abs(samples))))
    return float(ceiling / peak) if peak > ceiling else 1.0


def _raw_range(audio, start, end, gain):
    return _listening_samples(audio, start, end) * np.float32(gain)


def write_wav(audio, destination, *, raw=False):
    """Publish a complete 24-bit listening WAV atomically and return its applied gain."""
    gain = raw_gain(audio) if raw else track_gain(audio)
    render_chunk = _raw_range if raw else processed_range
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with wave.open(str(path), "wb") as output:
            output.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
            for start in range(0, len(audio), BLOCK):
                chunk = render_chunk(audio, start, min(start + BLOCK, len(audio)), gain)
                ints = np.rint(chunk * 8388608).clip(-8388608, 8388607).astype("<i4")
                output.writeframesraw(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return gain


def write_audio(audio, destination, kind, *, raw=False):
    """Write the listening master in one of FORMATS and return its applied gain."""
    settings = FORMATS[kind][1]
    if settings is None:
        return write_wav(audio, destination, raw=raw)
    gain = raw_gain(audio) if raw else track_gain(audio)
    render_chunk = _raw_range if raw else processed_range
    with soundfile.SoundFile(str(destination), "w", samplerate=RATE, channels=2, **settings) as output:
        for start in range(0, len(audio), BLOCK):
            output.write(render_chunk(audio, start, min(start + BLOCK, len(audio)), gain))
    return gain


def committed_pcm(path):
    """Open a fixed-length snapshot of the append-only interleaved float recording."""
    count = path.stat().st_size // 8
    if not count:
        return np.empty((0, 2), dtype="<f4")
    return np.memmap(path, dtype="<f4", mode="r", shape=(count, 2))
