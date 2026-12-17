"""`AceSemanticTokenizerV2`: 25 Hz semantic reference tokenizer for ACE Music V1 Flash (`115.84M` total parameters).

Maps 48 kHz stereo audio to the `32,768`-entry discrete music token space (`248077..280844`):
  - Multi-backbone 25 Hz front-end: frozen `OpenMuQ/MuQ-large-msd-iter` (24 kHz -> 25 Hz),
    frozen `openai/whisper-large-v3` encoder (16 kHz -> 50 Hz -> stride-2), and 100 Hz Mid/Side Mel features.
  - Trainable sequence adapter (`22.2M` parameters): `6x DilatedConvNeXt1D` + `4x RoPE` bidirectional transformer blocks.
  - Frozen upstream ACE Music tables (`93.6M` elements): LM `embed_tokens[248077:280845]` (`67.1M`),
    drafter Markov transition tables (`24.5M`), and DiT `SimVQ` rank-64 codebook (`2.1M`).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..lm import contract
from .paths import models_root
from .dsp_tables import INV_SQRT2, build_mel_filterbank_np

SAMPLE_RATE: int = 48_000
MUQ_SAMPLE_RATE: int = 24_000
WHISPER_SAMPLE_RATE: int = 16_000
SAMPLES_PER_FRAME: int = 1920  # 48,000 / 25 = 1920 samples (40.000 ms)
N_FFT_48K: int = 4096
HOP_48K: int = 480             # 100.000 Hz (4 STFT hops per 25 Hz token frame)
MUSIC_ID_OFFSET: int = 248_077
MUSIC_VOCAB_SIZE: int = 32_768

UNDERSTAND_SYSTEM_PROMPT: str = (
    "# Instruction\nUnderstand the given musical conditions and describe the audio semantics accordingly:\n\n"
)

HF_HUB_CACHE_ROOT = Path(
    os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))
)
OPENAI_WHISPER_CACHE_ROOT = Path(
    os.environ.get("WHISPER_CACHE_DIR", str(Path.home() / ".cache" / "whisper"))
)
DEFAULT_MUQ_REPO = "OpenMuQ/MuQ-large-msd-iter"
DEFAULT_WHISPER_REPO = "openai/whisper-large-v3"

_BANNED_AUDIO_SPECIALS = ("<|audio_start|>", "<|audio_end|>", "<|audio_pad|>")
_REF_TOKEN_FULL_RE = re.compile(r"^(?:<\|\d{5}\|>)+$")
_REF_TOKEN_ITEM_RE = re.compile(r"<\|(\d{5})\|>")


def format_reference_tokens(tokens_1d: Sequence[int] | torch.Tensor | np.ndarray) -> str:
    """Format 1D `hk32k` token indices in `0..32767` as bare `<|00000|>..<|32767|>` strings."""
    if isinstance(tokens_1d, torch.Tensor):
        arr = tokens_1d.detach().cpu().reshape(-1).tolist()
    elif isinstance(tokens_1d, np.ndarray):
        arr = tokens_1d.reshape(-1).tolist()
    else:
        arr = [int(t) for t in tokens_1d]
    out: list[str] = []
    for raw in arr:
        val = int(raw)
        if not 0 <= val < MUSIC_VOCAB_SIZE:
            raise ValueError(f"Music reference token {val} out of valid range [0, {MUSIC_VOCAB_SIZE - 1}]")
        out.append(f"<|{val:05d}|>")
    return "".join(out)


def normalize_reference_field(reference_tokens: str | Sequence[int] | torch.Tensor | np.ndarray | None) -> str:
    """Validate & format `reference_tokens` for `# Reference\\n{ref_str}`, defaulting to `'none'`."""
    if reference_tokens is None:
        return "none"
    if isinstance(reference_tokens, str):
        text = reference_tokens.strip()
        if not text or text.casefold() == "none":
            return "none"
        for bad in _BANNED_AUDIO_SPECIALS:
            if bad in text:
                raise ValueError(f"Forbidden dead token {bad!r} in reference_tokens; use bare <|NNNNN|> only")
        if not _REF_TOKEN_FULL_RE.fullmatch(text):
            raise ValueError("Preformatted reference_tokens string must consist strictly of <|00000|>..<|32767|> tokens")
        for m in _REF_TOKEN_ITEM_RE.finditer(text):
            if int(m.group(1)) >= MUSIC_VOCAB_SIZE:
                raise ValueError(f"Music reference token <|{m.group(1)}|> exceeds 32767")
        return text
    formatted = format_reference_tokens(reference_tokens)
    return formatted if formatted else "none"


def build_understand_prompt(music_tokens: Sequence[int] | torch.Tensor | np.ndarray | str) -> str:
    """Build exact reverse-understanding ChatML prompt (`music_tokens -> CoT YAML + ABC + Lyrics`)."""
    ref_str = normalize_reference_field(music_tokens)
    if ref_str == "none":
        raise ValueError("understand_tokens requires at least one music token")
    return contract.build_chat_prompt(ref_str, system_prompt=UNDERSTAND_SYSTEM_PROMPT)


def parse_understand_output(raw_text: str) -> dict[str, Any]:
    """Parse reverse-understanding LM output (`<think>...YAML...</think>` + optional `<abc>` + `# Lyric`)."""
    text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    meta: dict[str, Any] = {}
    rest = text
    if "<think>" in text and "</think>" in text:
        cot, ok = contract.extract_cot(text[text.index("<think>") :])
        if ok:
            try:
                meta = contract.parse_cot_metadata(cot)
            except (ValueError, TypeError):
                meta = {}
            rest = text[text.index("</think>") + len("</think>") :].strip()

    abc_score = ""
    if "<abc>" in rest and "</abc>" in rest:
        a0 = rest.index("<abc>") + len("<abc>")
        a1 = rest.index("</abc>", a0)
        abc_score = rest[a0:a1].strip()
        rest = (rest[: rest.index("<abc>")] + "\n" + rest[a1 + len("</abc>") :]).strip()

    lyrics = rest
    if "# Lyric" in lyrics:
        lyrics = lyrics.split("# Lyric", 1)[1].strip()
    return {
        "bpm": meta.get("bpm"),
        "caption": meta.get("caption") or "",
        "duration": meta.get("duration"),
        "keyscale": meta.get("keyscale") or "",
        "language": meta.get("language") or "",
        "timesignature": meta.get("timesignature") or "",
        "abc": abc_score,
        "lyrics": lyrics,
        "raw_text": raw_text,
    }


def load_audio_48k_stereo(path: str | Path, max_seconds: float | None = None) -> torch.Tensor:
    """Load any WAV/FLAC/MP3 audio file into `(1, 2, L)` float32 @ 48 kHz (`L` padded to multiple of 1920)."""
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
        wav = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy())
        sr = SAMPLE_RATE
    if wav.shape[0] == 1:
        wav = wav.expand(2, -1).clone()
    elif wav.shape[0] > 2:
        wav = wav[:2].clone()
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if max_seconds is not None and max_seconds > 0:
        wav = wav[:, : int(round(max_seconds * SAMPLE_RATE))]
    rem = wav.shape[1] % SAMPLES_PER_FRAME
    if rem != 0 or wav.shape[1] == 0:
        pad = (SAMPLES_PER_FRAME - rem) if wav.shape[1] > 0 else SAMPLES_PER_FRAME
        wav = F.pad(wav, (0, pad))
    return wav.unsqueeze(0).contiguous()


def normalize_loudness_48k(
    wav_48k: torch.Tensor,
    target_dbfs: float = -16.0,
    silence_floor_dbfs: float = -70.0,
) -> torch.Tensor:
    """Scale-invariant `-14 LUFS` / `-16 dBFS` ITU-R BS.1770-style gated-RMS input normalization.

    Maps quiet (`-32 LUFS`) and brickwalled (`-6 LUFS`) masters of the same song to identical
    waveforms while leaving digital silence untouched (`0.0` gain burst protection).
    """
    squeeze_b = wav_48k.ndim == 2
    x = wav_48k.unsqueeze(0) if squeeze_b else wav_48k
    if x.shape[1] == 1:
        x = x.expand(-1, 2, -1)
    x_f32 = x.float()
    b, _, length = x_f32.shape

    block = 19_200  # 400 ms @ 48 kHz
    hop = 4_800     # 100 ms @ 48 kHz
    pow_ch = 0.5 * (x_f32[:, 0].square() + x_f32[:, 1].square())  # [B, L]
    if length >= block:
        blocks = pow_ch.unfold(dimension=-1, size=block, step=hop).mean(dim=-1)  # [B, N_blk]
    else:
        blocks = pow_ch.mean(dim=-1, keepdim=True)

    abs_floor = 10.0 ** (silence_floor_dbfs / 10.0)
    active_abs = blocks > abs_floor
    mean_abs = (blocks * active_abs.float()).sum(dim=-1, keepdim=True) / active_abs.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    rel_floor = mean_abs * 0.1  # -10 dB relative gate (ITU-R BS.1770-4)
    active_rel = active_abs & (blocks >= rel_floor)
    gated_ms = (blocks * active_rel.float()).sum(dim=-1) / active_rel.float().sum(dim=-1).clamp(min=1.0)

    has_signal = active_abs.any(dim=-1)
    target_ms = 10.0 ** (target_dbfs / 10.0)
    gain = torch.where(has_signal, torch.sqrt(target_ms / gated_ms.clamp(min=1e-18)), torch.ones_like(gated_ms))
    out = x_f32 * gain.view(b, 1, 1)
    return out.squeeze(0) if squeeze_b else out


_MS_MEL_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def compute_mid_side_mel_100hz(wav_48k: torch.Tensor) -> torch.Tensor:
    """Differentiable `100.000 Hz` (`hop=480` @ `48 kHz`) Stereo `[Mid, Side]` `128`-Mel `(B, 256, 4 * T)`."""
    if wav_48k.ndim == 2:
        wav_48k = wav_48k.unsqueeze(0)
    b, _, length = wav_48k.shape
    if length % SAMPLES_PER_FRAME != 0:
        wav_48k = F.pad(wav_48k, (0, SAMPLES_PER_FRAME - (length % SAMPLES_PER_FRAME)))
        length = wav_48k.shape[-1]

    dev = wav_48k.device
    key = (dev.type, dev.index)
    cached = _MS_MEL_CACHE.get(key)
    if cached is None or cached[0].is_inference():
        with torch.inference_mode(False):
            fb_np, _ = build_mel_filterbank_np(SAMPLE_RATE, N_FFT_48K, 128, fmin=20.0, fmax=24_000.0)
            fb = torch.from_numpy(fb_np).to(device=dev, dtype=torch.float32)
            win = torch.hann_window(N_FFT_48K, device=dev, dtype=torch.float32)
        _MS_MEL_CACHE[key] = (fb, win)
    fb, win = _MS_MEL_CACHE[key]

    x_f32 = wav_48k.float()
    mid = INV_SQRT2 * (x_f32[:, 0:1] + x_f32[:, 1:2])
    side = INV_SQRT2 * (x_f32[:, 0:1] - x_f32[:, 1:2])
    ms = torch.cat([mid, side], dim=1).reshape(b * 2, length)
    ms_pad = F.pad(ms, (N_FFT_48K // 2, N_FFT_48K // 2 - HOP_48K // 2), mode="constant", value=0.0)
    spec = torch.stft(
        ms_pad,
        n_fft=N_FFT_48K,
        hop_length=HOP_48K,
        win_length=N_FFT_48K,
        window=win,
        center=False,
        return_complex=True,
        onesided=True,
    )  # [B*2, 2049, 4*T]
    mel_pow = torch.matmul(fb, spec.abs().square())  # [B*2, 128, 4*T]
    log_mel = 0.5 * torch.log(mel_pow.clamp(min=1e-10))
    return log_mel.reshape(b, 256, length // HOP_48K)


def resolve_hf_snapshot_offline(
    repo_id_or_path: str | Path,
    cache_root: Path = HF_HUB_CACHE_ROOT,
) -> Path:
    """Resolve a Hugging Face model snapshot from local cache, downloading when online if missing."""
    p = Path(repo_id_or_path)
    if p.is_dir():
        return p
    model_dir = cache_root / f"models--{str(repo_id_or_path).replace('/', '--')}"
    snaps_dir = model_dir / "snapshots"
    if snaps_dir.is_dir():
        refs_main = model_dir / "refs" / "main"
        if refs_main.is_file():
            rev = refs_main.read_text(encoding="utf-8").strip()
            if (snaps_dir / rev).is_dir():
                return snaps_dir / rev
        snaps = sorted(d for d in snaps_dir.iterdir() if d.is_dir())
        if snaps:
            return snaps[-1]
    from huggingface_hub import snapshot_download

    offline_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    return Path(snapshot_download(repo_id=str(repo_id_or_path), cache_dir=str(cache_root), local_files_only=offline_only))


class _MuQRes2DBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv3 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1)
        self.bn3 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.bn3(self.conv3(x))
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + res)


class _MuQConv2dSubsampling(nn.Module):
    def __init__(self, conv_dim: int = 512, n_mels: int = 128, out_dim: int = 1024) -> None:
        super().__init__()
        self.conv = nn.ModuleList(
            [_MuQRes2DBlock(1, conv_dim, stride=2), _MuQRes2DBlock(conv_dim, conv_dim, stride=2)]
        )
        self.linear = nn.Linear(conv_dim * (n_mels // 4), out_dim)

    def forward(self, x_ft: torch.Tensor) -> torch.Tensor:
        # x_ft: [B, 1, F=128, 4*T] -> [B, 512, 32, T] -> [B, T, 1024]
        h = x_ft
        for blk in self.conv:
            h = blk(h)
        return self.linear(h.permute(0, 3, 1, 2).flatten(2))


class CachedMuQ25HzBackbone(nn.Module):
    """Frozen offline `OpenMuQ/MuQ-large-msd-iter` (`24 kHz` -> exact `25.000 Hz` `[B, T, 1024]`)."""

    def __init__(self, repo_id_or_path: str | Path = DEFAULT_MUQ_REPO, cache_root: Path = HF_HUB_CACHE_ROOT) -> None:
        super().__init__()
        from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
            Wav2Vec2ConformerConfig,
            Wav2Vec2ConformerEncoder,
        )

        snap = resolve_hf_snapshot_offline(repo_id_or_path, cache_root=cache_root)
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self.output_dim = int(cfg.get("encoder_dim", 1024))
        self.n_mels = int(cfg.get("n_mels", 128))
        self.hop_24k = int(cfg.get("hop_length", 240))
        stat = cfg.get("stat") or {}
        self.mel_mean = float(stat.get("melspec_2048_mean", 6.768444971712967))
        self.mel_std = float(stat.get("melspec_2048_std", 18.417922652295623))

        w2v_dict = dict(cfg["w2v2_config"])
        w2v_dict["num_hidden_layers"] = int(cfg.get("encoder_depth", 12))
        w2v_cfg = Wav2Vec2ConformerConfig(**w2v_dict)
        w2v_cfg._attn_implementation = "sdpa"

        self.sub = _MuQConv2dSubsampling(int(cfg.get("conv_dim", 512)), self.n_mels, self.output_dim)
        self.conformer = Wav2Vec2ConformerEncoder(w2v_cfg)
        self.register_buffer("cls_token", torch.zeros(self.output_dim, dtype=torch.float32))
        self.mel_24k = torchaudio.transforms.MelSpectrogram(
            sample_rate=MUQ_SAMPLE_RATE,
            n_fft=2048,
            hop_length=self.hop_24k,
            n_mels=self.n_mels,
            center=False,
            power=2.0,
        )
        self.amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

        with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as f:
            sub_sd = {k.removeprefix("model.conv."): f.get_tensor(k) for k in f.keys() if k.startswith("model.conv.")}
            conf_sd = {
                k.removeprefix("model.conformer."): f.get_tensor(k)
                for k in f.keys()
                if k.startswith("model.conformer.")
            }
            self.cls_token.copy_(f.get_tensor("model.cls_token").float())
        self.sub.load_state_dict(sub_sd, strict=True)
        self.conformer.load_state_dict(conf_sd, strict=True)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def __deepcopy__(self, memo: dict[int, Any]) -> "CachedMuQ25HzBackbone":
        memo[id(self)] = self
        return self

    @torch.no_grad()
    def forward(self, wav_48k: torch.Tensor) -> torch.Tensor:
        mono_48k = 0.5 * (wav_48k[:, 0] + wav_48k[:, 1]).float()  # [B, L]
        t_25hz = mono_48k.shape[-1] // SAMPLES_PER_FRAME
        wav_24k = torchaudio.functional.resample(mono_48k, SAMPLE_RATE, MUQ_SAMPLE_RATE)
        target_24k = t_25hz * 960
        if wav_24k.shape[-1] < target_24k:
            wav_24k = F.pad(wav_24k, (0, target_24k - wav_24k.shape[-1]))
        else:
            wav_24k = wav_24k[:, :target_24k]

        wav_pad = F.pad(wav_24k, (1024, 1024 - self.hop_24k))  # exact 4*T Mel frames @ 100 Hz
        mel_db = self.amp_to_db(self.mel_24k(wav_pad))[:, :, : 4 * t_25hz]
        mel_norm = ((mel_db - self.mel_mean) / self.mel_std).unsqueeze(1)

        param_dtype = next(self.conformer.parameters()).dtype
        x = self.sub(mel_norm.to(param_dtype))  # [B, T, 1024]
        cls = self.cls_token.to(param_dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        h = self.conformer(torch.cat([cls, x], dim=1)).last_hidden_state[:, 1 : t_25hz + 1, :]
        return h.float()


class CachedWhisper50HzBackbone(nn.Module):
    """Frozen offline Whisper encoder (`16 kHz` -> exact `50.000 Hz` `[B, 2 * T, d_w]`)."""

    def __init__(
        self,
        model_id_or_path: str | Path = DEFAULT_WHISPER_REPO,
        hf_cache_root: Path = HF_HUB_CACHE_ROOT,
        whisper_pt_root: Path = OPENAI_WHISPER_CACHE_ROOT,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id_or_path)
        self.backend_type: str = ""
        self.pt_encoder: nn.Module | None = None
        self._ct2_model: Any = None
        self._ct2_snap_dir: str = ""

        spec = str(model_id_or_path)
        pt_map = {
            "openai/whisper-small": "small.pt",
            "whisper-small": "small.pt",
            "small": "small.pt",
            "openai/whisper-base": "base.pt",
            "base": "base.pt",
            "openai/whisper-large-v3": "large-v3.pt",
            "large-v3": "large-v3.pt",
        }

        # 1) Try HF Hub snapshot (Transformers WhisperModel or CTranslate2 faster-whisper) strictly offline
        snap: Path | None = None
        try:
            snap = resolve_hf_snapshot_offline(spec, cache_root=hf_cache_root)
        except Exception:
            snap = None

        if snap is not None and (snap / "model.bin").is_file() and (snap / "vocabulary.json").is_file():
            import ctranslate2

            cfg = json.loads((snap / "config.json").read_text(encoding="utf-8")) if (snap / "config.json").is_file() else {}
            pre = (
                json.loads((snap / "preprocessor_config.json").read_text(encoding="utf-8"))
                if (snap / "preprocessor_config.json").is_file()
                else {}
            )
            self._ct2_snap_dir = str(snap)
            self._ct2_model = ctranslate2.models.Whisper(self._ct2_snap_dir, device="cpu", compute_type="int8")
            # Probe exact encoder width once offline on CPU
            self.n_mels = int(pre.get("feature_size", 128 if "large-v3" in spec else 80))
            probe = ctranslate2.StorageView.from_array(np.zeros((1, self.n_mels, 3000), dtype=np.float32))
            self.output_dim = int(np.array(self._ct2_model.encode(probe)).shape[-1])
            self.backend_type = "ctranslate2"
        elif snap is not None and ((snap / "model.safetensors").is_file() or (snap / "pytorch_model.bin").is_file()):
            from transformers import WhisperModel

            wm = WhisperModel.from_pretrained(str(snap), local_files_only=True)
            self.pt_encoder = wm.encoder.eval()
            self.n_mels = int(wm.config.num_mel_bins)
            self.output_dim = int(wm.config.d_model)
            self.backend_type = "transformers"
        elif spec in pt_map and (whisper_pt_root / pt_map[spec]).is_file():
            import whisper

            name = pt_map[spec].removesuffix(".pt")
            wm = whisper.load_model(name, device="cpu", download_root=str(whisper_pt_root))
            self.pt_encoder = wm.encoder.eval()
            self.n_mels = int(wm.dims.n_mels)
            self.output_dim = int(wm.dims.n_audio_state)
            self.backend_type = "openai_whisper_pt"
        elif Path(spec).is_file() and str(spec).endswith(".pt"):
            import whisper

            wm = whisper.load_model(str(spec), device="cpu")
            self.pt_encoder = wm.encoder.eval()
            self.n_mels = int(wm.dims.n_mels)
            self.output_dim = int(wm.dims.n_audio_state)
            self.backend_type = "openai_whisper_pt"
        else:
            # Fallback to cached Systran/faster-whisper-large-v3 in HF hub if default alias was requested
            snap_fw = resolve_hf_snapshot_offline(DEFAULT_WHISPER_REPO, cache_root=hf_cache_root)
            import ctranslate2

            self._ct2_snap_dir = str(snap_fw)
            self._ct2_model = ctranslate2.models.Whisper(self._ct2_snap_dir, device="cpu", compute_type="int8")
            self.n_mels = 128
            self.output_dim = 1280
            self.backend_type = "ctranslate2"

        if self.pt_encoder is not None:
            for p in self.pt_encoder.parameters():
                p.requires_grad_(False)

        fb_np, _ = build_mel_filterbank_np(WHISPER_SAMPLE_RATE, 400, self.n_mels, fmin=0.0, fmax=8000.0)
        self.register_buffer("mel_fb_16k", torch.from_numpy(fb_np), persistent=False)
        self.register_buffer("win_400", torch.hann_window(400, dtype=torch.float32), persistent=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> "CachedWhisper50HzBackbone":
        memo[id(self)] = self
        return self

    def _compute_whisper_mel_100hz(self, wav_48k: torch.Tensor) -> tuple[torch.Tensor, int]:
        mono_48k = 0.5 * (wav_48k[:, 0] + wav_48k[:, 1]).float()
        t_25hz = mono_48k.shape[-1] // SAMPLES_PER_FRAME
        wav_16k = torchaudio.functional.resample(mono_48k, SAMPLE_RATE, WHISPER_SAMPLE_RATE)
        target_16k = t_25hz * 640
        if wav_16k.shape[-1] < target_16k:
            wav_16k = F.pad(wav_16k, (0, target_16k - wav_16k.shape[-1]))
        else:
            wav_16k = wav_16k[:, :target_16k]

        wav_pad = F.pad(wav_16k, (200, 200 - 160))  # exact 4*T Mel frames @ 100 Hz (hop=160)
        stft = torch.stft(wav_pad, n_fft=400, hop_length=160, win_length=400, window=self.win_400, center=False, return_complex=True)
        magnitudes = stft.abs().square()[:, :, : 4 * t_25hz]
        mel_spec = torch.matmul(self.mel_fb_16k, magnitudes)
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        max_per_ex = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, max_per_ex - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec, t_25hz

    @torch.no_grad()
    def forward(self, wav_48k: torch.Tensor) -> torch.Tensor:
        mel, t_25hz = self._compute_whisper_mel_100hz(wav_48k)  # [B, n_mels, 4*T]
        total_mel = mel.shape[-1]
        target_50hz = 2 * t_25hz
        chunks_out: list[torch.Tensor] = []

        for start in range(0, total_mel, 3000):
            seg = mel[:, :, start : start + 3000]
            seg_mel_len = seg.shape[-1]
            seg_50_len = seg_mel_len // 2
            if self.backend_type == "ctranslate2":
                import ctranslate2

                seg_pad = F.pad(seg, (0, 3000 - seg_mel_len)) if seg_mel_len < 3000 else seg
                sv = ctranslate2.StorageView.from_array(np.ascontiguousarray(seg_pad.detach().cpu().numpy()))
                h_np = np.array(self._ct2_model.encode(sv), dtype=np.float32)[:, :seg_50_len, :]
                chunks_out.append(torch.from_numpy(h_np).to(device=wav_48k.device))
            elif self.backend_type == "openai_whisper_pt":
                assert self.pt_encoder is not None
                enc = self.pt_encoder
                p_dtype = next(enc.parameters()).dtype
                x = F.gelu(enc.conv1(seg.to(p_dtype)))
                x = F.gelu(enc.conv2(x)).permute(0, 2, 1)
                x = (x + enc.positional_embedding[: x.shape[1]].to(p_dtype))
                for blk in enc.blocks:
                    x = blk(x)
                chunks_out.append(enc.ln_post(x)[:, :seg_50_len, :].float())
            else:
                assert self.pt_encoder is not None
                seg_pad = F.pad(seg, (0, 3000 - seg_mel_len)) if seg_mel_len < 3000 else seg
                p_dtype = next(self.pt_encoder.parameters()).dtype
                h = self.pt_encoder(seg_pad.to(p_dtype)).last_hidden_state[:, :seg_50_len, :].float()
                chunks_out.append(h)

        return torch.cat(chunks_out, dim=1)[:, :target_50hz, :]


class StubAudioFrontEnd(nn.Module):
    """Lightweight deterministic frozen front-end ONLY for fast `use_stub_backbones=True` CPU tests."""

    def __init__(self, muq_dim: int = 1024, whisper_dim: int = 1280) -> None:
        super().__init__()
        self.muq_dim = muq_dim
        self.whisper_dim = whisper_dim
        gen = torch.Generator(device="cpu").manual_seed(20261215)
        w_muq = torch.randn(muq_dim, 256, 4, generator=gen) * (1.0 / math.sqrt(256 * 4))
        w_wh = torch.randn(whisper_dim, 256, 2, generator=gen) * (1.0 / math.sqrt(256 * 2))
        self.register_buffer("w_muq", w_muq, persistent=False)
        self.register_buffer("w_wh", w_wh, persistent=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> "StubAudioFrontEnd":
        memo[id(self)] = self
        return self

    @torch.no_grad()
    def forward(self, ms_mel_100hz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = ms_mel_100hz.float()
        f_muq = F.conv1d(m, self.w_muq.to(m.device), stride=4).transpose(1, 2)
        f_wh = F.conv1d(m, self.w_wh.to(m.device), stride=2).transpose(1, 2)
        return f_muq, f_wh


def _resolve_safetensors_file(path_or_dir: str | Path) -> Path:
    p = Path(path_or_dir)
    if p.is_file():
        return p
    if p.name.endswith(".safetensors") and p.parent.is_dir():
        for alt in (p.parent / "weights.safetensors", p.parent / "model.safetensors"):
            if alt.is_file():
                return alt
    if p.is_dir():
        for cand in (p / "weights.safetensors", p / "model.safetensors", p / "semantic_tokenizer_v2.safetensors"):
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Safetensors checkpoint not found at: {p}")


def load_dit_simvq_c64_and_proj(
    dit_path: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load frozen `C_64` `(32768, 64)` and `P_dit` `(2048, 64)` from ACE DiT checkpoint (`R^2=0.9927`)."""
    st_path = _resolve_safetensors_file(dit_path or (models_root() / "dit"))
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        ek = (
            "model.embeddings.ace_music_token_embed.weight"
            if "model.embeddings.ace_music_token_embed.weight" in keys
            else "embeddings.ace_music_token_embed.weight"
        )
        pk = (
            "model.embeddings.ace_music_token_proj.weight"
            if "model.embeddings.ace_music_token_proj.weight" in keys
            else "embeddings.ace_music_token_proj.weight"
        )
        e_dit = f.get_tensor(ek).float()
        p_dit = f.get_tensor(pk).float()

    if e_dit.shape == (MUSIC_VOCAB_SIZE, 64) and p_dit.shape == (2048, 64):
        return e_dit.contiguous(), p_dit.contiguous()

    # Exact uncentered QR-SVD factorization of E_eff = E_dit @ P_dit.T into rank-64 isometric subspace
    q_p, r_p = torch.linalg.qr(p_dit, mode="reduced")  # q_p: [2048, D], r_p: [D, D]
    m_mat = e_dit @ r_p.T                              # [32768, D]
    _, eigvecs = torch.linalg.eigh(m_mat.T @ m_mat)
    v_64 = eigvecs[:, -64:].flip(1)                    # [D, 64]
    # Deterministic column sign canonicalization across CPU/GPU LAPACK implementations
    max_idx = v_64.abs().argmax(dim=0, keepdim=True)
    signs = torch.sign(v_64.gather(0, max_idx))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    v_64 = v_64 * signs
    c_64 = (m_mat @ v_64).contiguous()                 # [32768, 64]
    p_64 = (q_p @ v_64).contiguous()                   # [2048, 64]
    return c_64, p_64


def load_lm_music_embeddings(lm_path: str | Path | None = None) -> torch.Tensor:
    """Load frozen `E_lm_music = lm_embed[248077:280845]` `(32768, 2048)` in BF16 from ACE LM checkpoint."""
    st_path = _resolve_safetensors_file(lm_path or (models_root() / "lm"))
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        k = next(
            name
            for name in (
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
                "embed_tokens.weight",
                "lm_head.weight",
            )
            if name in keys
        )
        sl = f.get_slice(k)
        shape = sl.get_shape()
        if shape[0] >= MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE:
            emb = sl[MUSIC_ID_OFFSET : MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE]
        elif shape[0] == MUSIC_VOCAB_SIZE:
            emb = f.get_tensor(k)
        else:
            raise ValueError(f"Unexpected LM embedding shape {shape} in {st_path}")
    return emb.to(torch.bfloat16).contiguous()


def load_drafter_markov_weights(
    drafter_path: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load frozen `markov_w1` `(32768, 256)` and `markov_w2` `(32768, 256)` from DSpark drafter."""
    st_path = _resolve_safetensors_file(drafter_path or (models_root() / "drafter"))
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        k1 = "markov_head.markov_w1.weight" if "markov_head.markov_w1.weight" in keys else "markov_w1"
        k2 = "markov_head.markov_w2.weight" if "markov_head.markov_w2.weight" in keys else "markov_w2"

        def _extract_32k(key_name: str) -> torch.Tensor:
            t = f.get_tensor(key_name)
            if t.shape == (256, MUSIC_VOCAB_SIZE):
                t = t.T
            if t.shape[0] >= MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE:
                t = t[MUSIC_ID_OFFSET : MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE]
            elif t.shape[0] == 32801:
                t = t[33 : 33 + MUSIC_VOCAB_SIZE]
            elif t.shape[0] != MUSIC_VOCAB_SIZE:
                raise ValueError(f"Unexpected Markov weight shape {tuple(t.shape)} for {key_name}")
            return t.to(torch.bfloat16).contiguous()

        return _extract_32k(k1), _extract_32k(k2)


class DilatedConvNeXt1D(nn.Module):
    """1D Dilated ConvNeXt residual block (`kernel_size=7`)."""

    def __init__(self, dim: int = 768, dilation: int = 1, kernel_size: int = 7, pw_dim: int = 768) -> None:
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, pw_dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(pw_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x_bt: torch.Tensor) -> torch.Tensor:
        r = self.dw(x_bt.transpose(1, 2)).transpose(1, 2)
        r = self.gamma * self.pw2(self.act(self.pw1(self.norm(r))))
        return x_bt + r


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D // 2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class RoPEBiTransformerBlock(nn.Module):
    """Bidirectional Pre-Norm RoPE Transformer block (`dim=768, heads=12, ffn=2048`)."""

    def __init__(
        self,
        dim: int = 768,
        heads: int = 12,
        kv_heads: int = 4,
        ffn_dim: int = 2048,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.norm1 = _RMSNorm(dim)
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)

        self.norm2 = _RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_1d(q, cos, sin)
        k = _apply_rope_1d(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, enable_gqa=(self.kv_heads != self.heads))
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, t, -1))
        return x + self.ffn(self.norm2(x))


def viterbi_beam_markov_decode(
    logits: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    beam_size: int = 64,
    lambda_markov: float = 0.15,
    repeat_penalty: float = 0.4,
) -> torch.Tensor:
    """Fast Top-K (`K=64`) `DSpark` Rank-256 Markov Viterbi decoder returning `(B, T)` `int64` tokens."""
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    b, t_len, vocab = logits.shape
    if t_len == 0:
        return torch.empty((b, 0), dtype=torch.int64, device=logits.device)
    if t_len == 1 or beam_size <= 1:
        return logits.argmax(dim=-1).to(torch.int64)

    k = min(int(beam_size), vocab)
    lg_f32 = logits.float()
    top_v, emit_i = torch.topk(lg_f32, k=k, dim=-1, sorted=False)
    emit_v = top_v - torch.logsumexp(lg_f32, dim=-1, keepdim=True)  # exact log P_emit(c_t | x)

    flat_idx = emit_i.reshape(-1)
    w1_f = markov_w1.to(device=logits.device, dtype=lg_f32.dtype)
    w2_f = markov_w2.to(device=logits.device, dtype=lg_f32.dtype)
    w1_c = w1_f.index_select(0, flat_idx).view(b, t_len, k, -1)
    w2_c = w2_f.index_select(0, flat_idx).view(b, t_len, k, -1)

    # Single fused batched GEMM for all T-1 adjacent frame pairs: [B, T-1, K_prev, K_curr]
    raw_m = torch.matmul(w1_c[:, :-1], w2_c[:, 1:].transpose(-1, -2))
    log_p_markov = raw_m - torch.logsumexp(raw_m, dim=-1, keepdim=True)
    same_mask = (emit_i[:, :-1].unsqueeze(3) == emit_i[:, 1:].unsqueeze(2)).to(lg_f32.dtype)
    trans = float(lambda_markov) * log_p_markov - float(repeat_penalty) * same_mask

    ev_np = emit_v.detach().cpu().numpy()
    tr_np = trans.detach().cpu().numpy()
    dp = ev_np[:, 0, :].copy()
    bp = np.empty((b, t_len - 1, k), dtype=np.int64)
    b_ar = np.arange(b)[:, None]
    k_ar = np.arange(k)[None, :]
    for step in range(t_len - 1):
        sc = dp[:, :, None] + tr_np[:, step]
        ix = sc.argmax(axis=1)
        bp[:, step] = ix
        dp = sc[b_ar, ix, k_ar] + ev_np[:, step + 1]

    path = np.empty((b, t_len), dtype=np.int64)
    cur = dp.argmax(axis=-1)
    path[:, t_len - 1] = cur
    b_1d = np.arange(b)
    for step in range(t_len - 2, -1, -1):
        cur = bp[b_1d, step, cur]
        path[:, step] = cur

    rel_path = torch.from_numpy(path).to(device=logits.device, dtype=torch.int64)
    return emit_i.gather(2, rel_path.unsqueeze(2)).squeeze(2).to(torch.int64)


class AceSemanticTokenizerV2(nn.Module):
    """`hk32k` `25.000 Hz` Semantic Audio Tokenizer (`MuQ + Whisper + MS-Mel + z_ref -> Dual Heads + Viterbi`)."""

    MUSIC_ID_OFFSET = MUSIC_ID_OFFSET
    MUSIC_VOCAB_SIZE = MUSIC_VOCAB_SIZE

    def __init__(
        self,
        *,
        dim: int = 768,
        conv_dilations: Sequence[int] = (1, 2, 4, 8, 1, 2),
        n_transformer_layers: int = 4,
        heads: int = 12,
        kv_heads: int = 2,
        ffn_dim: int = 2048,
        conv_pw_dim: int = 384,
        z_dropout_prob: float = 0.40,
        rope_base: float = 10_000.0,
        muq_repo: str = DEFAULT_MUQ_REPO,
        whisper_repo: str = DEFAULT_WHISPER_REPO,
        use_stub_backbones: bool = False,
        stub_whisper_dim: int = 1280,
        dit_path: str | Path | None = None,
        lm_path: str | Path | None = None,
        drafter_path: str | Path | None = None,
        skip_checkpoint_init: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.conv_dilations = tuple(int(d) for d in conv_dilations)
        self.n_transformer_layers = int(n_transformer_layers)
        self.heads = int(heads)
        self.kv_heads = int(kv_heads)
        self.ffn_dim = int(ffn_dim)
        self.conv_pw_dim = int(conv_pw_dim)
        self.z_dropout_prob = float(z_dropout_prob)
        self.rope_base = float(rope_base)
        self.muq_repo = str(muq_repo)
        self.whisper_repo = str(whisper_repo)
        self.use_stub_backbones = bool(use_stub_backbones)

        if self.use_stub_backbones:
            self.muq_backbone = None
            self.whisper_backbone = None
            self.stub_frontend = StubAudioFrontEnd(muq_dim=1024, whisper_dim=int(stub_whisper_dim))
            muq_dim = 1024
            whisper_dim = int(stub_whisper_dim)
        else:
            self.stub_frontend = None
            self.muq_backbone = CachedMuQ25HzBackbone(self.muq_repo)
            self.whisper_backbone = CachedWhisper50HzBackbone(self.whisper_repo)
            muq_dim = self.muq_backbone.output_dim
            whisper_dim = self.whisper_backbone.output_dim
        self.whisper_dim = whisper_dim

        # Sample-synchronous 25.000 Hz multi-stream front-end stems
        self.muq_norm = nn.LayerNorm(muq_dim, eps=1e-6)
        self.whisper_down = nn.Conv1d(whisper_dim, 512, kernel_size=3, stride=2, padding=1)
        self.whisper_norm = nn.LayerNorm(512, eps=1e-6)
        self.mel_down = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
        )
        self.mel_norm = nn.LayerNorm(256, eps=1e-6)
        self.z_proj = nn.Linear(128, 256)
        self.z_norm = nn.LayerNorm(256, eps=1e-6)

        total_in = muq_dim + 512 + 256 + 256
        self.input_proj = nn.Linear(total_in, self.dim)
        self.input_norm = nn.LayerNorm(self.dim, eps=1e-6)

        # Sequence backbone: 6x DilatedConvNeXt1D + 4x RoPE Bidirectional Transformer
        self.conv_blocks = nn.ModuleList(
            [DilatedConvNeXt1D(self.dim, dilation=d, kernel_size=7, pw_dim=self.conv_pw_dim) for d in self.conv_dilations]
        )
        self.transformer_blocks = nn.ModuleList(
            [
                RoPEBiTransformerBlock(self.dim, heads=self.heads, kv_heads=self.kv_heads, ffn_dim=self.ffn_dim)
                for _ in range(self.n_transformer_layers)
            ]
        )
        self.out_norm = _RMSNorm(self.dim)

        head_dim = self.dim // self.heads
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        # Dual Output Heads (Head A: Rank-64 SimVQ; Head B: Tied E_lm[248077:280845])
        self.head_c64 = nn.Linear(self.dim, 64)
        self.log_temp_simvq = nn.Parameter(torch.tensor(math.log(20.0)))
        self.head_lm = nn.Linear(self.dim, 2048)
        self.log_temp_lm = nn.Parameter(torch.tensor(0.0))
        self.logit_alpha = nn.Parameter(torch.tensor(0.0))

        if skip_checkpoint_init:
            c64 = torch.zeros((MUSIC_VOCAB_SIZE, 64), dtype=torch.float32)
            p_dit = torch.zeros((2048, 64), dtype=torch.float32)
            e_lm = torch.zeros((MUSIC_VOCAB_SIZE, 2048), dtype=torch.bfloat16)
            m_w1 = torch.zeros((MUSIC_VOCAB_SIZE, 256), dtype=torch.bfloat16)
            m_w2 = torch.zeros((MUSIC_VOCAB_SIZE, 256), dtype=torch.bfloat16)
            c64_norm = torch.zeros((MUSIC_VOCAB_SIZE, 64), dtype=torch.float32)
        else:
            c64, p_dit = load_dit_simvq_c64_and_proj(dit_path)
            e_lm = load_lm_music_embeddings(lm_path)
            m_w1, m_w2 = load_drafter_markov_weights(drafter_path)
            c64_norm = F.normalize(c64, dim=-1)

        self.register_buffer("c64", c64)
        self.register_buffer("c64_norm", c64_norm)
        self.register_buffer("p_dit", p_dit)
        self.register_buffer("e_lm_music", e_lm)
        self.register_buffer("markov_w1", m_w1)
        self.register_buffer("markov_w2", m_w2)
        self._e_lm_cpu_fp32: torch.Tensor | None = None

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _rope_cos_sin(self, t_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(t_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.rope_inv_freq.to(device))
        return freqs.cos().to(dtype).view(1, 1, t_len, -1), freqs.sin().to(dtype).view(1, 1, t_len, -1)

    def _format_z_ref(self, z_ref: torch.Tensor | None, b: int, t_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if z_ref is None:
            return torch.zeros((b, t_len, 256), device=device, dtype=dtype)
        z = z_ref.to(device=device, dtype=dtype)
        if z.ndim == 2:
            z = z.unsqueeze(0)
        # Support both [B, 128, T] (SpecEncoder4096V3DualEar output) and [B, T, 128]
        if z.shape[1] == 128 and (z.shape[2] == t_len or z.shape[2] != 128):
            z = z.transpose(1, 2)
        if z.shape[1] < t_len:
            z = F.pad(z, (0, 0, 0, t_len - z.shape[1]))
        elif z.shape[1] > t_len:
            z = z[:, :t_len, :]
        z_feat = self.z_norm(self.z_proj(z))
        if self.training and self.z_dropout_prob > 0.0:
            keep = (torch.rand((b, 1, 1), device=device) >= self.z_dropout_prob).to(dtype)
            z_feat = z_feat * keep
        return z_feat

    def _compute_lm_logits(self, h_lm: torch.Tensor) -> torch.Tensor:
        scale_lm = self.log_temp_lm.exp().clamp(0.05, 50.0)
        if h_lm.device.type == "cpu":
            if self._e_lm_cpu_fp32 is None:
                self._e_lm_cpu_fp32 = self.e_lm_music.float()
            return scale_lm * F.linear(h_lm.float(), self._e_lm_cpu_fp32)
        return scale_lm * F.linear(h_lm.to(self.e_lm_music.dtype), self.e_lm_music).float()

    def extract_frontend_25hz(self, wav_48k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Loudness-normalize `wav_48k` and extract synchronous `(f_muq [B,T,1024], f_wh_50 [B,2T,d_w], ms_mel [B,256,4T], T)`."""
        if wav_48k.ndim == 2:
            wav_48k = wav_48k.unsqueeze(0)
        if wav_48k.shape[1] == 1:
            wav_48k = wav_48k.expand(-1, 2, -1)
        rem = wav_48k.shape[-1] % SAMPLES_PER_FRAME
        if rem != 0:
            wav_48k = F.pad(wav_48k, (0, SAMPLES_PER_FRAME - rem))
        t_len = wav_48k.shape[-1] // SAMPLES_PER_FRAME

        wav_norm = normalize_loudness_48k(wav_48k)
        ms_mel = compute_mid_side_mel_100hz(wav_norm)  # [B, 256, 4*T]
        if self.use_stub_backbones:
            assert self.stub_frontend is not None
            f_muq, f_wh_50 = self.stub_frontend(ms_mel)
        else:
            assert self.muq_backbone is not None and self.whisper_backbone is not None
            f_muq = self.muq_backbone(wav_norm)
            f_wh_50 = self.whisper_backbone(wav_norm)
        return f_muq[:, :t_len, :], f_wh_50[:, : 2 * t_len, :], ms_mel[:, :, : 4 * t_len], t_len

    def forward_from_frontend(
        self,
        f_muq: torch.Tensor,
        f_wh_50: torch.Tensor,
        ms_mel_100: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        *,
        soft_temp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Run trainable 25 Hz fusion + `6x DilatedConvNeXt1D` + `4x RoPE Bi-Transformer` + Dual Heads."""
        p_dtype = self.input_proj.weight.dtype
        b, t_len, _ = f_muq.shape

        h_muq = self.muq_norm(f_muq.to(p_dtype))
        h_wh = self.whisper_norm(self.whisper_down(f_wh_50.to(p_dtype).transpose(1, 2)).transpose(1, 2)[:, :t_len, :])
        h_mel = self.mel_norm(self.mel_down(ms_mel_100.to(p_dtype)).transpose(1, 2)[:, :t_len, :])
        if self.training:
            mel_keep = (torch.rand((b, 1, 1), device=f_muq.device) >= 0.50).to(p_dtype)
            h_mel = h_mel * mel_keep
        h_z = self._format_z_ref(z_ref, b, t_len, f_muq.device, p_dtype)

        x = self.input_norm(self.input_proj(torch.cat([h_muq, h_wh, h_mel, h_z], dim=-1)))
        for c_blk in self.conv_blocks:
            x = c_blk(x)
        cos, sin = self._rope_cos_sin(t_len, x.device, x.dtype)
        for t_blk in self.transformer_blocks:
            x = t_blk(x, cos, sin)
        h_out = self.out_norm(x)

        z_64 = self.head_c64(h_out).float()  # [B, T, 64]
        temp_inv = self.log_temp_simvq.float().exp().clamp(1.0, 100.0)
        logits_simvq = temp_inv * torch.matmul(F.normalize(z_64, dim=-1), self.c64_norm.float().T)
        logits_lm = self._compute_lm_logits(self.head_lm(h_out))

        alpha = torch.sigmoid(self.logit_alpha.float())
        logits = alpha * logits_lm + (1.0 - alpha) * logits_simvq
        soft_music_h = self.compute_soft_music_h(logits, soft_temp=soft_temp)
        return {
            "logits": logits,
            "logits_simvq": logits_simvq,
            "logits_lm": logits_lm,
            "z_64": z_64,
            "soft_music_h": soft_music_h,
            "alpha": alpha,
        }

    def compute_soft_music_h(self, logits: torch.Tensor, soft_temp: float = 1.0) -> torch.Tensor:
        """Compute continuous DiT injection `soft_music_h = F.linear(probs @ C_64, P_dit)` `(B, T, 2048)`."""
        probs = F.softmax(logits.float() / max(float(soft_temp), 1e-4), dim=-1)
        soft_c64 = torch.matmul(probs, self.c64.float())  # [B, T, 64]
        return F.linear(soft_c64, self.p_dit.float())     # [B, T, 2048]

    def forward(
        self,
        wav_48k: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        *,
        soft_temp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        f_muq, f_wh_50, ms_mel, _ = self.extract_frontend_25hz(wav_48k)
        return self.forward_from_frontend(f_muq, f_wh_50, ms_mel, z_ref=z_ref, soft_temp=soft_temp)

    @torch.inference_mode()
    def decode_viterbi_beam(
        self,
        wav_or_logits: torch.Tensor | None = None,
        *,
        logits: torch.Tensor | None = None,
        z_ref: torch.Tensor | None = None,
        beam_size: int = 64,
        lambda_markov: float = 0.15,
        repeat_penalty: float = 0.4,
        soft_temp: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode `(tokens_int64 [B, T], soft_music_h [B, T, 2048])` via `DSpark` Markov Viterbi-Beam-64."""
        if logits is None:
            if wav_or_logits is None:
                raise ValueError("Provide either wav_48k or logits to decode_viterbi_beam")
            if wav_or_logits.ndim == 3 and wav_or_logits.shape[-1] == MUSIC_VOCAB_SIZE:
                logits = wav_or_logits
            else:
                # Chunk long full-length songs (> 25s / 625 frames) with 32-frame overlap-trim so MuQ/Whisper stay <3 GiB VRAM
                w_in = wav_or_logits.unsqueeze(0) if wav_or_logits.ndim == 2 else wav_or_logits
                total_f = w_in.shape[-1] // SAMPLES_PER_FRAME
                if total_f > 600:
                    logits_chunks = []
                    cur = 0
                    chunk_f, trim_f = 512, 32
                    interior = chunk_f - 2 * trim_f
                    while cur < total_f:
                        end_i = min(total_f, cur + interior)
                        ws = max(0, cur - trim_f)
                        we = min(total_f, end_i + trim_f)
                        out_c = self.forward(w_in[:, :, ws * SAMPLES_PER_FRAME : we * SAMPLES_PER_FRAME], z_ref=None, soft_temp=soft_temp)
                        cl = cur - ws
                        cr = cl + (end_i - cur)
                        logits_chunks.append(out_c["logits"][:, cl:cr, :])
                        cur = end_i
                    logits = torch.cat(logits_chunks, dim=1)
                else:
                    out = self.forward(w_in, z_ref=z_ref, soft_temp=soft_temp)
                    logits = out["logits"]
                    soft_h = out["soft_music_h"]
                    tokens = viterbi_beam_markov_decode(
                        logits, self.markov_w1, self.markov_w2, beam_size=beam_size, lambda_markov=lambda_markov, repeat_penalty=repeat_penalty
                    )
                    return tokens, soft_h

        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        tokens = viterbi_beam_markov_decode(
            logits, self.markov_w1, self.markov_w2, beam_size=beam_size, lambda_markov=lambda_markov, repeat_penalty=repeat_penalty
        )
        soft_h = self.compute_soft_music_h(logits, soft_temp=soft_temp)
        return tokens, soft_h

    @torch.inference_mode()
    def encode_tokens(
        self,
        wav_48k: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        *,
        beam_size: int = 64,
        lambda_markov: float = 0.15,
        repeat_penalty: float = 0.4,
    ) -> torch.Tensor:
        tokens, _ = self.decode_viterbi_beam(
            wav_48k, z_ref=z_ref, beam_size=beam_size, lambda_markov=lambda_markov, repeat_penalty=repeat_penalty
        )
        return tokens

    @torch.inference_mode()
    def encode(
        self,
        wav_48k: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        *,
        beam_size: int = 64,
        lambda_markov: float = 0.15,
        repeat_penalty: float = 0.4,
        soft_temp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        tokens, soft_h = self.decode_viterbi_beam(
            wav_48k, z_ref=z_ref, beam_size=beam_size, lambda_markov=lambda_markov, repeat_penalty=repeat_penalty, soft_temp=soft_temp
        )
        return {
            "codes": tokens,
            "tokens": tokens,
            "lm_token_ids": tokens + MUSIC_ID_OFFSET,
            "soft_music_h": soft_h,
        }

    @torch.inference_mode()
    def encode_reference_string(
        self,
        audio_or_path: str | Path | torch.Tensor,
        z_ref: torch.Tensor | None = None,
        max_seconds: float | None = None,
    ) -> str:
        dev = self.input_proj.weight.device
        wav = load_audio_48k_stereo(audio_or_path, max_seconds=max_seconds).to(dev) if isinstance(audio_or_path, (str, Path)) else audio_or_path.to(dev)
        tokens, _ = self.decode_viterbi_beam(wav, z_ref=z_ref)
        return format_reference_tokens(tokens[0])

    @torch.inference_mode()
    def understand_audio(
        self,
        audio_or_path: str | Path | torch.Tensor,
        *,
        lm_runner: Any = None,
        max_new_tokens: int = 1024,
        max_seconds: float | None = None,
    ) -> dict[str, Any]:
        dev = self.input_proj.weight.device
        wav = load_audio_48k_stereo(audio_or_path, max_seconds=max_seconds).to(dev) if isinstance(audio_or_path, (str, Path)) else audio_or_path.to(dev)
        tokens, _ = self.decode_viterbi_beam(wav)
        tok_list = tokens[0].cpu().tolist()
        if lm_runner is not None and hasattr(lm_runner, "understand_tokens"):
            return dict(lm_runner.understand_tokens(tok_list, max_new_tokens=max_new_tokens))
        if callable(lm_runner):
            raw = str(lm_runner(build_understand_prompt(tok_list), max_new_tokens=max_new_tokens))
            return parse_understand_output(raw)
        return {"music_tokens": tok_list, "understand_prompt": build_understand_prompt(tok_list)}

    @staticmethod
    def format_reference_tokens(tokens_1d: Sequence[int] | torch.Tensor | np.ndarray) -> str:
        return format_reference_tokens(tokens_1d)

    def _exportable_state_dict(self) -> dict[str, torch.Tensor]:
        skip_prefixes = ("muq_backbone.", "whisper_backbone.", "stub_frontend.")
        bf16_buffers = {"e_lm_music", "markov_w1", "markov_w2"}
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith(skip_prefixes):
                continue
            t = v.detach().cpu()
            t = t.to(torch.bfloat16) if k in bf16_buffers else t.float()
            out[k] = t.contiguous()
        return out

    def export_pretrained(self, export_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> tuple[Path, Path]:
        out = Path(export_dir)
        out.mkdir(parents=True, exist_ok=True)
        st_path = out / "semantic_tokenizer_v2.safetensors"
        cfg_path = out / "semantic_tokenizer_v2_config.json"
        save_file(self._exportable_state_dict(), str(st_path))
        cfg: dict[str, Any] = {
            "arch": "AceSemanticTokenizerV2",
            "model_type": "acemusic_semantic_tokenizer_v2",
            "sample_rate": SAMPLE_RATE,
            "frame_rate_hz": 25.0,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "vocab_size": MUSIC_VOCAB_SIZE,
            "music_id_offset": MUSIC_ID_OFFSET,
            "dim": self.dim,
            "conv_dilations": list(self.conv_dilations),
            "n_transformer_layers": self.n_transformer_layers,
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "ffn_dim": self.ffn_dim,
            "conv_pw_dim": self.conv_pw_dim,
            "z_dropout_prob": self.z_dropout_prob,
            "rope_base": self.rope_base,
            "muq_repo": self.muq_repo,
            "whisper_repo": self.whisper_repo,
            "whisper_dim": self.whisper_dim,
            "use_stub_backbones": self.use_stub_backbones,
        }
        if extra_meta:
            cfg.update(extra_meta)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path, cfg_path

    @classmethod
    def from_export(
        cls,
        export_dir_or_file: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        use_stub_backbones: bool | None = None,
    ) -> "AceSemanticTokenizerV2":
        p = Path(export_dir_or_file)
        if p.is_file():
            st_path = p
            cfg_path = next(
                (
                    c
                    for c in (
                        p.with_name("semantic_tokenizer_config.json"),
                        p.with_name("semantic_tokenizer_v2_config.json"),
                        p.with_name("config.json"),
                    )
                    if c.is_file()
                ),
                p.with_name("semantic_tokenizer_config.json"),
            )
        else:
            st_path = next(
                (
                    c
                    for c in (
                        p / "semantic_tokenizer_25hz.safetensors",
                        p / "semantic_tokenizer_v2.safetensors",
                        p / "model.safetensors",
                    )
                    if c.is_file()
                ),
                p / "semantic_tokenizer_25hz.safetensors",
            )
            cfg_path = next(
                (
                    c
                    for c in (
                        p / "semantic_tokenizer_config.json",
                        p / "semantic_tokenizer_v2_config.json",
                        p / "config.json",
                    )
                    if c.is_file()
                ),
                p / "semantic_tokenizer_config.json",
            )

        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        stub = bool(cfg.get("use_stub_backbones", False)) if use_stub_backbones is None else bool(use_stub_backbones)
        model = cls(
            dim=int(cfg.get("dim", 768)),
            conv_dilations=cfg.get("conv_dilations", [1, 2, 4, 8, 1, 2]),
            n_transformer_layers=int(cfg.get("n_transformer_layers", 4)),
            heads=int(cfg.get("heads", 12)),
            kv_heads=int(cfg.get("kv_heads", 2)),
            ffn_dim=int(cfg.get("ffn_dim", 2048)),
            conv_pw_dim=int(cfg.get("conv_pw_dim", 384)),
            z_dropout_prob=float(cfg.get("z_dropout_prob", 0.40)),
            rope_base=float(cfg.get("rope_base", 10_000.0)),
            muq_repo=str(cfg.get("muq_repo", DEFAULT_MUQ_REPO)),
            whisper_repo=str(cfg.get("whisper_repo", DEFAULT_WHISPER_REPO)),
            use_stub_backbones=stub,
            stub_whisper_dim=int(cfg.get("whisper_dim", 1280)),
            skip_checkpoint_init=True,
        )
        loaded = load_file(str(st_path), device="cpu")
        expected_sha = cfg.get("upstream_lm_embed_sha256") or cfg.get("upstream_lm_embed_sha256_16")
        if expected_sha and "e_lm_music" in loaded:
            import hashlib
            import warnings
            from .paths import resolve_lm_dir

            lm_dir = resolve_lm_dir()
            lm_sf = (lm_dir / "model.safetensors") if lm_dir is not None else None
            if lm_sf is not None and lm_sf.is_file():
                try:
                    from safetensors import safe_open

                    with safe_open(str(lm_sf), framework="pt", device="cpu") as f_lm:
                        keys_lm = set(f_lm.keys())
                        ek = next(
                            (
                                k
                                for k in (
                                    "model.language_model.embed_tokens.weight",
                                    "model.embed_tokens.weight",
                                    "embed_tokens.weight",
                                )
                                if k in keys_lm
                            ),
                            None,
                        )
                        if ek is not None:
                            sl = f_lm.get_slice(ek)
                            if sl.get_shape()[0] >= MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE:
                                emb_sl = sl[MUSIC_ID_OFFSET : MUSIC_ID_OFFSET + MUSIC_VOCAB_SIZE]
                                full_h = hashlib.sha256(
                                    emb_sl.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
                                ).hexdigest()
                                cmp_h = full_h[: len(expected_sha)]
                                if cmp_h != expected_sha:
                                    warnings.warn(
                                        f"Local ACE-Music-V1-Flash LM music embedding digest ({cmp_h}) differs from "
                                        f"expected ({expected_sha}).",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                except Exception as exc:
                    warnings.warn(f"Failed verifying LM music embedding digest at {lm_sf}: {exc}", RuntimeWarning, stacklevel=2)
        missing, unexpected = model.load_state_dict(loaded, strict=False)
        bad_missing = [k for k in missing if not k.startswith(("muq_backbone.", "whisper_backbone.", "stub_frontend."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing[:6]}, unexpected={unexpected[:6]}")
        model._e_lm_cpu_fp32 = None
        model.eval().to(device=device)
        # Keep frozen BF16 buffers in BF16 for exact reload fidelity while casting trainable params if requested
        if dtype != torch.float32:
            for p_param in model.parameters():
                if p_param.requires_grad:
                    p_param.data = p_param.data.to(dtype)
        return model

    from_pretrained = from_export


__all__ = [
    "AceSemanticTokenizerV2",
    "CachedMuQ25HzBackbone",
    "CachedWhisper50HzBackbone",
    "DilatedConvNeXt1D",
    "MUSIC_ID_OFFSET",
    "MUSIC_VOCAB_SIZE",
    "RoPEBiTransformerBlock",
    "SAMPLES_PER_FRAME",
    "UNDERSTAND_SYSTEM_PROMPT",
    "build_understand_prompt",
    "compute_mid_side_mel_100hz",
    "format_reference_tokens",
    "load_audio_48k_stereo",
    "load_dit_simvq_c64_and_proj",
    "load_drafter_markov_weights",
    "load_lm_music_embeddings",
    "normalize_loudness_48k",
    "normalize_reference_field",
    "parse_understand_output",
    "viterbi_beam_markov_decode",
]
