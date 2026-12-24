"""ACE Music Studio CLI (`python -m acemusic.studio.cli`).

Subcommands:
  - `download`  : Download companion checkpoints (`spec_encoder_4096`, `spec_refiner_4096`, `semantic_tokenizer_25hz`) from Hugging Face.
  - `doctor`    : Verify Studio, upstream Flash, and optional RVC/RoFormer model files.
  - `enroll`    : Enroll a voice reference clip or folder into `VoiceBankV2`.
  - `generate`  : Full-song generation with optional post-generation 4-stem 48 kHz RVC v2 vocal conversion and `-14 LUFS` mastering.
  - `cover`     : Local song-to-song stem vocal conversion (`stem_svc`, `sweetspot_key`) or `FlowEdit` / reference restyling.
  - `inpaint`   : Section replacement (`[--start-sec t_a --end-sec t_b]`) using `AceSpecEncoderV2` latents, bidirectional DiT inpainting, and a `25 ms` raised-cosine splice.
  - `extend`    : External track continuation via `Session.fork_external`.
  - `understand`: Reverse audio metadata, ABC lead-sheet, and lyric extraction.
  - `ui`        : Launch the local Gradio Studio web interface (`127.0.0.1:7860`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import scipy.ndimage
import scipy.signal
import soundfile as sf
import torch

from . import golden_ear as ges_mod
from . import tokenizer_32k as tok_mod
from .audio_gates import compute_si_sdr_np
from .paths import models_root, outputs_root, resolve_lm_dir, studio_models_dir
from .refiner.gpu_lease import GPULease
from .restore import restore_file
from .voicebank_v2 import MAJOR_KEY_NAMES, MINOR_KEY_NAMES, VoiceBankV2, decode_audio_48k_stereo, estimate_f0_and_hnr

SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME_25HZ = 1920
STUDIO_HF_REPO = "Luni/ACE-Music-V1-Flash-Studio"
STUDIO_HF_FILES = (
    "spec_encoder_4096.safetensors",
    "spec_encoder_config.json",
    "spec_refiner_4096.safetensors",
    "refiner_config.json",
    "semantic_tokenizer_25hz.safetensors",
    "semantic_tokenizer_config.json",
)
SUBCOMMANDS = (
    "download",
    "doctor",
    "enroll",
    "train-voice",
    "analyze",
    "audition",
    "mix",
    "reroll",
    "generate",
    "cover",
    "inpaint",
    "extend",
    "understand",
    "ui",
)


# ---------------------------------------------------------------------------
# Studio Weight Resolution, `download`, & `doctor` Diagnostics
# ---------------------------------------------------------------------------


TOKENIZER_BACKBONE_REPOS = (
    ("OpenMuQ/MuQ-large-msd-iter", "0d5ab2c324a0d546fb4b120e12d60292cd1a28fc"),
    ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
)


def download_studio_models(
    repo_id: str = STUDIO_HF_REPO,
    revision: str | None = None,
    with_rvc_base: bool = False,
    with_tokenizer_backbones: bool = True,
) -> dict[str, Any]:
    """Download published Studio weights, configs, and tokenizer backbones from Hugging Face."""
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download

    dst_dir = studio_models_dir()
    dst_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    for fname in STUDIO_HF_FILES:
        cached = Path(hf_hub_download(repo_id=repo_id, filename=fname, revision=revision))
        out_p = dst_dir / fname
        if cached.resolve() != out_p.resolve():
            shutil.copy2(cached, out_p)
        downloaded.append(str(out_p))

    backbones_info: dict[str, str] = {}
    if with_tokenizer_backbones:
        from .semantic_inverter_v2 import HF_HUB_CACHE_ROOT

        for b_repo, b_rev in TOKENIZER_BACKBONE_REPOS:
            snap_p = snapshot_download(repo_id=b_repo, revision=b_rev, cache_dir=str(HF_HUB_CACHE_ROOT))
            backbones_info[b_repo] = str(snap_p)

    rvc_base_info: dict[str, str] | None = None
    if with_rvc_base:
        from .rvc_v2_48k import ensure_rvc_base_models

        rvc_base_info = {k: str(v) for k, v in ensure_rvc_base_models().items()}

    return {
        "repo_id": repo_id,
        "revision": revision or "main",
        "studio_models_dir": str(dst_dir),
        "downloaded_files": downloaded,
        "tokenizer_backbones": backbones_info or None,
        "rvc_base_models": rvc_base_info,
    }


def doctor_studio_environment(strict_load: bool = False) -> dict[str, Any]:
    """Check presence (and optional `strict=True` loadability) of all Studio & upstream weights."""
    s_dir = studio_models_dir()
    m_root = models_root()

    enc_p = next(
        (p for p in (s_dir / "spec_encoder_4096.safetensors", s_dir / "ace_spec_encoder_v2.safetensors") if p.is_file()),
        None,
    )
    ref_p = next(
        (p for p in (s_dir / "spec_refiner_4096.safetensors", s_dir / "refiner.safetensors") if p.is_file()),
        None,
    )
    tok_p = next(
        (
            p
            for p in (
                s_dir / "semantic_tokenizer_25hz.safetensors",
                s_dir / "semantic_inverter_v2" / "semantic_tokenizer_v2.safetensors",
            )
            if p.is_file()
        ),
        None,
    )
    tok_cfg_p = (
        next(
            (
                c
                for c in (
                    tok_p.with_name("semantic_tokenizer_config.json"),
                    tok_p.with_name("semantic_tokenizer_v2_config.json"),
                )
                if c.is_file()
            ),
            None,
        )
        if tok_p is not None
        else None
    )

    lm_dir = resolve_lm_dir(m_root)
    from .semantic_inverter_v2 import DEFAULT_MUQ_REPO, DEFAULT_WHISPER_REPO, HF_HUB_CACHE_ROOT

    def _hf_cached(repo_id: str) -> str | None:
        snaps = HF_HUB_CACHE_ROOT / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if snaps.is_dir():
            dirs = sorted(d for d in snaps.iterdir() if d.is_dir())
            if dirs:
                return str(dirs[-1])
        return None

    muq_snap = _hf_cached(DEFAULT_MUQ_REPO)
    whisper_snap = _hf_cached(DEFAULT_WHISPER_REPO)

    components: dict[str, Any] = {
        "spec_encoder_4096": {"present": enc_p is not None, "path": str(enc_p) if enc_p else None},
        "spec_refiner_4096": {
            "present": ref_p is not None and ref_p.with_name("refiner_config.json").is_file(),
            "path": str(ref_p) if ref_p else None,
        },
        "semantic_tokenizer_25hz": {
            "present": tok_p is not None and tok_cfg_p is not None,
            "path": str(tok_p) if tok_p else None,
            "config": str(tok_cfg_p) if tok_cfg_p else None,
            "muq_backbone_present": muq_snap is not None,
            "whisper_backbone_present": whisper_snap is not None,
        },
        "upstream_flash_base": {
            "lm_present": lm_dir is not None,
            "lm_path": str(lm_dir) if lm_dir is not None else None,
            "dit_present": (m_root / "dit" / "config.json").is_file(),
            "decoder_present": (m_root / "decoder" / "config.json").is_file(),
        },
    }

    if strict_load:
        if enc_p is not None:
            from .ace_spec_encoder_v2 import AceSpecEncoderV2

            m_enc = AceSpecEncoderV2.from_pretrained(enc_p, device="cpu")
            components["spec_encoder_4096"]["strict_loaded_params"] = sum(p.numel() for p in m_enc.parameters())
        if ref_p is not None and ref_p.with_name("refiner_config.json").is_file():
            from .spec_refiner_universal import SpecRefinerUniversal4096

            m_ref = SpecRefinerUniversal4096.from_export(ref_p, device="cpu")
            components["spec_refiner_4096"]["strict_loaded_params"] = sum(p.numel() for p in m_ref.parameters())
        if tok_p is not None and tok_cfg_p is not None:
            from .semantic_inverter_v2 import AceSemanticTokenizerV2

            has_real_backbones = (muq_snap is not None) and (whisper_snap is not None)
            m_tok = AceSemanticTokenizerV2.from_export(tok_p, device="cpu", use_stub_backbones=not has_real_backbones)
            components["semantic_tokenizer_25hz"]["strict_loaded_params"] = sum(p.numel() for p in m_tok.parameters()) + sum(
                b.numel() for b in m_tok.buffers()
            )
            components["semantic_tokenizer_25hz"]["real_backbones_loaded"] = has_real_backbones

    all_studio_ok = all(components[k]["present"] for k in ("spec_encoder_4096", "spec_refiner_4096", "semantic_tokenizer_25hz"))
    return {
        "studio_models_dir": str(s_dir),
        "models_root": str(m_root),
        "studio_weights_ready": all_studio_ok,
        "install_hint": None if all_studio_ok else f"Run `python -m acemusic.studio.cli download` to fetch weights from {STUDIO_HF_REPO}",
        "components": components,
    }


def lazy_load_spec_encoder(device: str | torch.device = "cpu"):
    """Load `AceSpecEncoderV2` (`spec_encoder_4096.safetensors`), falling back cleanly to `SpecEncoder4096V2`."""
    import warnings

    cand_ace_v2: list[Path] = []
    if env_se := os.environ.get("ACEMUSIC_SPEC_ENCODER_PATH", "").strip():
        cand_ace_v2.append(Path(env_se))
    cand_ace_v2.extend(
        [
            studio_models_dir() / "spec_encoder_4096.safetensors",
            studio_models_dir() / "ace_spec_encoder_v2.safetensors",
        ]
    )
    for p in cand_ace_v2:
        if p.is_file():
            from .ace_spec_encoder_v2 import AceSpecEncoderV2

            return AceSpecEncoderV2.from_pretrained(p, device=device), "AceSpecEncoderV2"

    warnings.warn(
        f"spec_encoder_4096.safetensors not found in {studio_models_dir()}; run `python -m acemusic.studio.cli download`.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None, "unavailable"


def lazy_load_universal_refiner(device: str | torch.device = "cpu"):
    """Load `SpecRefinerUniversal4096` (`spec_refiner_4096.safetensors` + `refiner_config.json`)."""
    import warnings

    cand_univ: list[Path] = []
    if env_ru := os.environ.get("ACEMUSIC_REFINER_UNIVERSAL_DIR", "").strip():
        cand_univ.append(Path(env_ru))
    cand_univ.extend(
        [
            studio_models_dir() / "spec_refiner_4096.safetensors",
            studio_models_dir() / "refiner.safetensors",
            studio_models_dir() / "refiner_universal",
            models_root() / "decoder",
        ]
    )
    for p in cand_univ:
        if p.is_dir():
            sf_p = p / "spec_refiner_4096.safetensors"
            if not sf_p.is_file():
                sf_p = p / "refiner.safetensors"
        else:
            sf_p = p
        cfg_p = sf_p.with_name("refiner_config.json")
        if sf_p.is_file() and cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if cfg.get("arch") == "SpecRefinerUniversal4096":
                    from .spec_refiner_universal import SpecRefinerUniversal4096

                    return SpecRefinerUniversal4096.from_export(sf_p, device=device), "SpecRefinerUniversal4096"
            except Exception as exc:
                warnings.warn(f"Failed loading SpecRefinerUniversal4096 from {sf_p}: {exc}", RuntimeWarning, stacklevel=2)
                continue

    warnings.warn(
        f"spec_refiner_4096.safetensors not found in {studio_models_dir()}; run `python -m acemusic.studio.cli download`.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None, "none"


def lazy_load_semantic_tokenizer(device: str | torch.device = "cpu"):
    """Load `AceSemanticTokenizerV2` (`semantic_tokenizer_25hz.safetensors` + `semantic_tokenizer_config.json`)."""
    import warnings

    cand_paths: list[Path] = []
    if env_st := os.environ.get("ACEMUSIC_SEMANTIC_TOK_V2_DIR", "").strip():
        cand_paths.append(Path(env_st))
    cand_paths.extend(
        [
            studio_models_dir() / "semantic_tokenizer_25hz.safetensors",
            studio_models_dir() / "semantic_inverter_v2" / "semantic_tokenizer_v2.safetensors",
        ]
    )
    ckpt = next((p for p in cand_paths if p.is_file() or (p.is_dir() and any(p.glob("*.safetensors")))), None)
    if ckpt is not None:
        try:
            from .semantic_inverter_v2 import AceSemanticTokenizerV2

            return AceSemanticTokenizerV2.from_export(ckpt, device=device), "AceSemanticTokenizerV2"
        except Exception as exc:
            warnings.warn(f"Failed loading AceSemanticTokenizerV2 from {ckpt}: {exc}", RuntimeWarning, stacklevel=2)

    tok_v1 = studio_models_dir() / "audio_tokenizer_32k.pt"
    if tok_v1.is_file():
        return tok_v1, "audio_tokenizer_32k"

    warnings.warn(
        f"semantic_tokenizer_25hz.safetensors not found in {studio_models_dir()}; run `python -m acemusic.studio.cli download`.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None, "unavailable"


def lazy_load_vocal_ref_encoder(device: str | torch.device = "cpu"):
    """Placeholder hook: in-DiT vocal timbre conditioning is unshipped in stock Flash; Studio uses 4-stem 48 kHz RVC v2."""
    _ = device
    return None, "not_shipped"


# ---------------------------------------------------------------------------
# Surgical Waveform Splice, Best-of-8 Suffix Scoring, & Antithetic FlowEdit
# ---------------------------------------------------------------------------


def surgical_raised_cosine_splice_48k(
    wav_orig: np.ndarray | torch.Tensor,
    wav_inpaint: np.ndarray | torch.Tensor,
    start_sec: float,
    end_sec: float,
    sr: int = SAMPLE_RATE,
    fade_sec: float = 0.025,
) -> np.ndarray | torch.Tensor:
    """Sample-exact `25 ms` raised-cosine splice preserving bit-exact `0.0` diff outside `[t_a-fade, t_b+fade]`.

    Outside `[ceil((t_a - fade_sec)*sr), floor((t_b + fade_sec)*sr)]`, the returned array is an untouched
    bit-for-bit copy of `wav_orig` (`max_abs_diff == 0.0`, `SI-SDR == +inf dB`), while Both fade ramps have
    vanishing first derivatives `w'(0) = w'(1) = 0` so zero boundary clicks can ever occur.
    """
    if end_sec <= start_sec:
        raise ValueError(f"end_sec ({end_sec}) must exceed start_sec ({start_sec})")
    is_tensor = isinstance(wav_orig, torch.Tensor)
    orig_np = wav_orig.detach().cpu().numpy() if is_tensor else np.asarray(wav_orig)
    inp_np = wav_inpaint.detach().cpu().numpy() if isinstance(wav_inpaint, torch.Tensor) else np.asarray(wav_inpaint)

    n_samples = orig_np.shape[-1]
    if inp_np.shape[-1] < n_samples:
        pad_width = [(0, 0)] * (inp_np.ndim - 1) + [(0, n_samples - inp_np.shape[-1])]
        inp_np = np.pad(inp_np, pad_width)
    elif inp_np.shape[-1] > n_samples:
        inp_np = inp_np[..., :n_samples]

    i0 = max(0, int(math.ceil((start_sec - fade_sec) * sr)))
    i1 = max(i0, min(n_samples, int(round(start_sec * sr))))
    i2 = max(i1, min(n_samples, int(round(end_sec * sr))))
    i3 = max(i2, min(n_samples, int(math.floor((end_sec + fade_sec) * sr))))

    # Start from an exact bit-copy of wav_orig: [:i0] and [i3:] are NEVER touched!
    out = orig_np.copy()

    len_in = i1 - i0
    if len_in > 0:
        u_in = np.linspace(0.0, 1.0, len_in, endpoint=True, dtype=np.float64)
        w_in = (0.5 * (1.0 - np.cos(np.pi * u_in))).astype(orig_np.dtype)
        out[..., i0:i1] = (1.0 - w_in) * orig_np[..., i0:i1] + w_in * inp_np[..., i0:i1]

    if i2 > i1:
        out[..., i1:i2] = inp_np[..., i1:i2]

    len_out = i3 - i2
    if len_out > 0:
        u_out = np.linspace(0.0, 1.0, len_out, endpoint=True, dtype=np.float64)
        w_out = (0.5 * (1.0 + np.cos(np.pi * u_out))).astype(orig_np.dtype)
        out[..., i2:i3] = (1.0 - w_out) * orig_np[..., i2:i3] + w_out * inp_np[..., i2:i3]

    if is_tensor:
        return torch.from_numpy(out).to(device=wav_orig.device, dtype=wav_orig.dtype)
    return out


def select_best_of_k_suffix_inpaint(
    prefix_tokens: Sequence[int],
    candidate_spans: Sequence[Sequence[int]],
    suffix_tokens: Sequence[int],
    logprob_fn: Callable[[list[int], list[int]], float] | None = None,
    suffix_horizon: int = 64,
    expected_span_len: int | None = None,
) -> tuple[int, list[int], list[float]]:
    """Best-of-K (`K=8`) Suffix-Bridged Token Scoring `log P_LM(c_{b:b+64} | c_{:a}, c_hat_{a:b})`.

    Selects the inpainted token sequence `k*` whose terminal phrasing bridges with highest likelihood
    into the fixed post-edit continuation `c_{b : b + suffix_horizon}`.
    """
    if not candidate_spans:
        raise ValueError("candidate_spans must contain at least 1 candidate sequence")

    pfx = [int(t) for t in prefix_tokens]
    sfx = [int(t) for t in suffix_tokens[: max(1, suffix_horizon)]]
    scores: list[float] = []

    for cand_raw in candidate_spans:
        cand = [int(t) for t in cand_raw]
        if not cand:
            scores.append(-1e9)
            continue
        if logprob_fn is not None:
            sc = float(logprob_fn(pfx + cand, sfx))
        else:
            # Markov / DSpark boundary & repetition regularity log-score when running without GPU LM
            seam_left = abs(cand[0] - pfx[-1]) / 32768.0 if pfx else 0.0
            seam_right = abs(sfx[0] - cand[-1]) / 32768.0 if sfx else 0.0
            repeats = sum(1 for i in range(1, len(cand)) if cand[i] == cand[i - 1]) / max(1, len(cand))
            len_pen = (
                abs(len(cand) - expected_span_len) / float(max(1, expected_span_len))
                if expected_span_len is not None
                else 0.0
            )
            sc = -(2.0 * seam_left + 3.5 * seam_right + 5.0 * repeats + 1.5 * len_pen)
        scores.append(round(sc, 6))

    best_idx = int(np.argmax(scores))
    return best_idx, [int(t) for t in candidate_spans[best_idx]], scores


@torch.inference_mode()
def fireflow_midpoint_invert(
    velocity_src_fn: Callable[[torch.Tensor, float], torch.Tensor],
    z_src: torch.Tensor,
    steps: int = 8,
    t_max: float = 0.72,
) -> torch.Tensor:
    """8-step FireFlow second-order midpoint ODE inversion `t: 0 -> t_max`, returning implied noise `eps`."""
    t_end = max(float(t_max), 1e-4)
    z = z_src.float().clone()
    dt = t_end / float(max(1, steps))
    for k in range(steps):
        t0 = k * dt
        t_mid = t0 + 0.5 * dt
        v0 = velocity_src_fn(z, max(t0, 1e-4)).float()
        z_mid = z + 0.5 * dt * v0
        v_mid = velocity_src_fn(z_mid, t_mid).float()
        z = z + dt * v_mid
    # Convert terminal state z_{t_max} = (1 - t_max) * z_0 + t_max * eps into exact implied noise eps
    return (z - (1.0 - t_end) * z_src.float()) / t_end


@torch.inference_mode()
def antithetic_flowedit_ode(
    velocity_src_fn: Callable[[torch.Tensor, float], torch.Tensor],
    velocity_tgt_fn: Callable[[torch.Tensor, float], torch.Tensor],
    z_src: torch.Tensor,
    steps: int = 24,
    t_max: float = 0.72,
    antithetic_pairs: int = 1,
    seed: int = 202612,
    inverted_noise_lock: torch.Tensor | None = None,
) -> torch.Tensor:
    """Antithetic `FlowEdit` ODE trajectory editing on `SpecEncoder-v3` `128-D` `25 Hz` latents.

    Integrates `dz_edit = E_{(+eps, -eps)}[v_tgt(z_t^tgt, t) - v_src(z_t^src, t)] * (-dt)` from `t_max -> 0`,
    canceling first-order stochastic variance while preserving rhythm, groove, and chord structure.
    """
    z_src_f = z_src.float()
    z_fe = z_src_f.clone()
    ts = np.linspace(float(t_max), 0.0, steps + 1)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for i in range(steps):
        t_cur = float(ts[i])
        dt = float(ts[i] - ts[i + 1])  # positive step toward t = 0
        v_diff_acc = torch.zeros_like(z_fe)
        n_evals = 0

        if inverted_noise_lock is not None:
            eps_list = [inverted_noise_lock.to(device=z_fe.device, dtype=torch.float32)]
        else:
            eps_list = []
            for _ in range(max(1, antithetic_pairs)):
                eps_pos = torch.randn(z_fe.shape, generator=gen, dtype=torch.float32).to(z_fe.device)
                eps_list.append(eps_pos)
                eps_list.append(-eps_pos)

        for eps in eps_list:
            zt_src = (1.0 - t_cur) * z_src_f + t_cur * eps
            zt_tgt = z_fe + zt_src - z_src_f
            v_s = velocity_src_fn(zt_src, t_cur).float()
            v_t = velocity_tgt_fn(zt_tgt, t_cur).float()
            v_diff_acc = v_diff_acc + (v_t - v_s)
            n_evals += 1

        v_delta = v_diff_acc / float(max(1, n_evals))
        z_fe = z_fe - dt * v_delta
    return z_fe


# ---------------------------------------------------------------------------
# ACE Service, Reference Profiling, & Mastering Helpers
# ---------------------------------------------------------------------------


def _ace_url() -> str:
    return os.environ.get("ACEMUSIC_SERVICE_URL", "http://127.0.0.1:23765").rstrip("/")


def _ace_bin() -> str:
    if env := os.environ.get("ACEMUSIC_BIN"):
        return env
    found = shutil.which("acemusic")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "acemusic"
    return str(fallback) if fallback.is_file() else "acemusic"


def _ace_http(method: str, path: str, payload: dict | None = None, timeout: float = 60.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{_ace_url()}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read()
        if "application/json" in ctype:
            return json.loads(raw.decode("utf-8"))
        return raw


def start_ace_service(loop_depth: int = 3) -> None:
    env = os.environ.copy()
    cu13 = (
        Path(sys.executable).resolve().parent.parent
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cu13"
    )
    env.setdefault("ACEMUSIC_ENCODER_BITS", "0")
    env.setdefault("ACEMUSIC_DIT_ERG", "1")
    env.setdefault("ACEMUSIC_DUAL_CFG", "1")
    env.setdefault("ACEMUSIC_ENABLE_REFINER", "1")
    if cu13.is_dir():
        env.setdefault("CUDA_HOME", str(cu13))
    subprocess.run([_ace_bin(), "service", "start", "--loop-depth", str(loop_depth)], env=env, check=True)
    for _ in range(90):
        try:
            info = _ace_http("GET", "/api/info", timeout=5.0)
            if isinstance(info, dict) and info.get("readiness") == "ready":
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("ACE service did not become ready within 180s")


def stop_ace_service() -> None:
    subprocess.run([_ace_bin(), "service", "stop"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        try:
            _ace_http("GET", "/api/identity", timeout=2.0)
            time.sleep(1.0)
        except Exception:
            break


def export_lufs14_24bit_flac(
    wav_2xL: np.ndarray,
    dst_flac: Path,
    dst_mp3: Path | None = None,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.15,
) -> dict[str, float]:
    """Zero-overshoot `4x` true-peak lookahead BS.1770-4 `-14.0 LUFS` + `-1.15 dBTP` 24-bit FLAC (+ 320k MP3) masterer."""
    import pyloudnorm as pyln

    dst_flac.parent.mkdir(parents=True, exist_ok=True)
    meter = pyln.Meter(SAMPLE_RATE)
    x = np.asarray(wav_2xL, dtype=np.float64)
    x_ch_last = x.T if (x.ndim == 2 and x.shape[0] == 2) else x
    in_lufs = float(meter.integrated_loudness(x_ch_last)) if len(x_ch_last) >= int(0.45 * SAMPLE_RATE) else -20.0
    if not math.isfinite(in_lufs) or in_lufs <= -65.0:
        in_lufs = -20.0
    eff_ceil_db = min(float(ceiling_dbtp), -1.10)
    ceil_lin = 10.0 ** (eff_ceil_db / 20.0)

    # Cap linear makeup gain on high-crest dynamic/orchestral/boom-bap tracks so transients lose at most ~2.8 dB
    up4_in = scipy.signal.resample_poly(x_ch_last, 4, 1, axis=0)
    tp_48_in = np.max(np.abs(up4_in).reshape(len(x_ch_last), 4, -1), axis=(1, 2))
    p998_tp_db = 20.0 * math.log10(max(float(np.percentile(tp_48_in, 99.8)), 1e-9))
    want_gain_db = float(np.clip(target_lufs - in_lufs, -20.0, 22.0))
    max_safe_gain_db = (eff_ceil_db - p998_tp_db) + 3.2
    applied_gain_db = min(want_gain_db, max_safe_gain_db)
    y = x_ch_last * (10.0 ** (applied_gain_db / 20.0))

    # True 4x oversampled C1 lookahead + bass-safe dual release (never modulates 40-80 Hz sub-bass half-cycles!)
    up4 = scipy.signal.resample_poly(y, 4, 1, axis=0)
    tp_48 = np.max(np.abs(up4).reshape(len(y), 4, -1), axis=(1, 2))
    if float(np.max(tp_48)) > ceil_lin:
        req = np.maximum(1.0, tp_48 / ceil_lin)
        look_dil = scipy.ndimage.maximum_filter1d(req, size=int(0.006 * SAMPLE_RATE))
        rel_fast = scipy.ndimage.gaussian_filter1d(look_dil, sigma=int(0.012 * SAMPLE_RATE))
        rel_slow = scipy.ndimage.maximum_filter1d(rel_fast, size=int(0.065 * SAMPLE_RATE))
        rel_slow = scipy.ndimage.gaussian_filter1d(rel_slow, sigma=int(0.035 * SAMPLE_RATE))
        denom = np.maximum(np.maximum(rel_fast, 0.85 * rel_slow), req)
        y = y / denom[:, None]
        # Second micro-trim if polyphase reconstruction created any residual inter-sample overshoot
        tp_post = float(np.max(np.abs(scipy.signal.resample_poly(y, 4, 1, axis=0))))
        if tp_post > ceil_lin:
            y = y * (ceil_lin / tp_post)

    final_lufs = float(meter.integrated_loudness(y)) if len(y) >= int(0.45 * SAMPLE_RATE) else target_lufs
    # Add 24-bit TPDF dither (+-1 LSB at 2^-23)
    dither = (np.random.default_rng(2026).random(y.shape) - np.random.default_rng(2027).random(y.shape)) * (2.0 ** -23)
    y_out = np.clip(y + dither, -0.999, 0.999).astype(np.float32)
    sf.write(str(dst_flac), y_out, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
    if dst_mp3 is not None:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(dst_flac), "-b:a", "320k", str(dst_mp3)],
            check=True,
        )
    return {"input_lufs": round(in_lufs, 2), "output_lufs": round(final_lufs, 2)}


def profile_reference_audio(ref_path: Path, use_gpu_inversion: bool = False) -> dict:
    wav, sr = ges_mod.load_audio_stereo_48k(ref_path, target_sr=SAMPLE_RATE)
    yodel_m = ges_mod.detect_yodel_register_flips(wav, sr=sr)
    f0 = yodel_m.median_f0_hz
    if f0 >= 210.0:
        vocal_hint = "clear expressive female vocals, close-mic studio presence"
    elif f0 >= 155.0:
        vocal_hint = "expressive tenor/androgynous lead vocals, close-mic studio presence"
    elif f0 > 55.0:
        vocal_hint = "deep resonant male lead vocals, close-mic chest resonance"
    else:
        vocal_hint = "clear close-mic lead vocals"

    mono = 0.5 * (wav[0] + wav[1])
    hop = SAMPLES_PER_FRAME_25HZ  # 25 Hz
    n_frames = len(mono) // hop
    est_bpm = None
    if n_frames >= 100:
        env = np.sqrt(np.mean(mono.numpy()[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
        flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
        flux = flux - np.mean(flux)
        ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
        lags = np.arange(8, min(20, len(ac)))
        if len(lags) > 0 and np.max(ac[lags]) > 0:
            best_lag = int(lags[int(np.argmax(ac[lags]))])
            est_bpm = round(60.0 * 25.0 / best_lag)

    tok_ckpt = studio_models_dir() / "audio_tokenizer_32k.pt"
    tok_summary = None
    if tok_ckpt.is_file():
        try:
            dev = "cuda" if (use_gpu_inversion and torch.cuda.is_available()) else "cpu"
            bundle = tok_mod.encode_external_audio_file(
                ref_path,
                ckpt_path=tok_ckpt,
                max_seconds=12.0,
                use_decoder_inversion=(dev == "cuda"),
                device=dev,
            )
            tok_summary = {
                "frames_25hz": bundle.num_frames_25hz,
                "unique_hk32k_codes": int(torch.unique(bundle.codes_32k).numel()),
                "sample_lm_token_ids": bundle.lm_token_ids[:12].tolist(),
                "latent_source": bundle.latent_source,
            }
        except Exception as exc:
            tok_summary = {"error": str(exc)[:160]}

    return {
        "path": str(ref_path),
        "duration_sec": round(wav.shape[1] / sr, 2),
        "median_f0_hz": round(f0, 1),
        "voiced_hnr_db": round(yodel_m.mean_voiced_hnr_db, 1),
        "estimated_bpm": est_bpm,
        "inferred_vocal_prompt_hint": vocal_hint,
        "hk32k_tokenizer_probe": tok_summary,
    }


def render_ace_candidates(
    caption: str,
    lyrics: str,
    duration: int | None,
    bpm: int | None,
    keyscale: str | None,
    seeds: list[int],
    work_dir: Path,
    steps: int = 32,
    cfg_scale: float = 1.6,
    extra_session_fields: dict[str, Any] | None = None,
) -> list[tuple[int, str, Path]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    session_ids: list[tuple[int, str]] = []
    for seed in seeds:
        body: dict[str, Any] = {
            "caption": caption,
            "lyrics": lyrics,
            "seed": seed,
            "batch": 1,
            "concurrency": min(len(seeds), 4),
            "abc": False,
            "streaming": False,
            "sampler": "midpoint",
            "steps": steps,
            "shift": 0.65,
            "cfg_scale": cfg_scale,
            "sampling": {
                "plan": {"temperature": 0.65},
                "music": {"temperature": 0.85, "top_k": 60, "top_p": 0.92, "penalty": 1.07, "window": 48},
            },
        }
        if duration:
            body["duration"] = duration
        if bpm:
            body["bpm"] = int(bpm)
        if keyscale:
            body["keyscale"] = keyscale
        if extra_session_fields:
            body.update(extra_session_fields)
        resp = _ace_http("POST", "/api/sessions", body)
        session_ids.append((seed, resp["id"]))

    results: list[tuple[int, str, Path]] = []
    pending = dict(session_ids)
    versions_dir = outputs_root() / "versions"
    t0 = time.monotonic()
    while pending and (time.monotonic() - t0 < 1500.0):
        for seed, sid in list(pending.items()):
            st = _ace_http("GET", f"/api/sessions/{sid}")
            status = st.get("status")
            if status == "complete":
                dst = work_dir / f"candidate_seed_{seed}.flac"
                raw_f32 = versions_dir / sid / "audio.f32"
                if raw_f32.is_file() and raw_f32.stat().st_size >= 8:
                    pcm = np.fromfile(raw_f32, dtype="<f4").reshape(-1, 2)
                    peak = float(np.max(np.abs(pcm))) if len(pcm) else 0.0
                    if peak > 0.995:
                        pcm = pcm * (0.995 / peak)
                    sf.write(str(dst), pcm, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                else:
                    flac_bytes = _ace_http("GET", f"/api/sessions/{sid}/flac", timeout=120.0)
                    dst.write_bytes(flac_bytes)
                results.append((seed, sid, dst))
                del pending[seed]
            elif status == "failed":
                del pending[seed]
        if pending:
            time.sleep(2.0)
    return results


def constant_linear_bs1770_master(
    src_flac: Path,
    dst_flac: Path,
    dst_mp3: Path,
    target_i: float = -14.0,
    target_tp: float = -1.0,
    mp3_kbps: int = 320,
) -> dict:
    """2-pass constant-linear BS.1770-4 gain + 4x oversampled `-1.0 dBTP` true-peak ceiling (zero AGC hiss pumping)."""
    wav_2xL = decode_audio_48k_stereo(src_flac)
    res = export_lufs14_24bit_flac(
        wav_2xL,
        dst_flac=dst_flac,
        dst_mp3=None,
        target_lufs=target_i,
        ceiling_dbtp=min(target_tp, -1.05),
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(dst_flac), "-b:a", f"{mp3_kbps}k", str(dst_mp3)],
        check=True,
    )
    return {
        "measured_lufs": res["input_lufs"],
        "output_lufs": res["output_lufs"],
        "applied_linear_gain_db": round(res["output_lufs"] - res["input_lufs"], 2),
    }


def _estimate_key_bpm_timesig_dsp(wav_2xL: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
    """Deterministic Krumhansl-Schmuckler 24-key chroma + onset autocorrelation BPM & Time Signature analyzer."""
    mono = 0.5 * (wav_2xL[0] + wav_2xL[1]).astype(np.float64)
    hop = 1920  # 25 Hz
    n_f = len(mono) // hop
    bpm = 120
    timesig = "4/4"
    if n_f >= 48:
        env = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-16)
        flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
        flux_z = flux - np.mean(flux)
        ac = np.correlate(flux_z, flux_z, mode="full")[len(flux_z) - 1 :]
        lags = np.arange(8, min(22, len(ac)))
        if len(lags) > 0 and float(np.max(ac[lags])) > 1e-12:
            best_lag = int(lags[int(np.argmax(ac[lags]))])
            bpm = int(round(60.0 * 25.0 / best_lag))
            if best_lag * 4 < len(ac) and ac[best_lag * 3] > 1.12 * ac[best_lag * 4]:
                timesig = "3/4"

    # Chroma folding across 65 Hz .. 2000 Hz via 8192-pt FFT
    n_fft = 8192
    if len(mono) >= n_fft:
        win = np.hanning(n_fft)
        starts = np.linspace(0, len(mono) - n_fft, num=min(48, max(1, (len(mono) - n_fft) // 4096 + 1)), dtype=int)
        mag = np.mean([np.abs(np.fft.rfft(mono[s : s + n_fft] * win)) for s in starts], axis=0)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        valid = (freqs >= 65.0) & (freqs <= 2000.0)
        midi = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
        pcs = np.round(midi).astype(int) % 12
        chroma = np.zeros(12, dtype=np.float64)
        np.add.at(chroma, pcs, mag[valid] ** 2)
    else:
        chroma = np.ones(12, dtype=np.float64)

    ks_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    ks_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    chroma_n = (chroma - chroma.mean()) / (chroma.std() + 1e-9)
    maj_n = (ks_maj - ks_maj.mean()) / ks_maj.std()
    min_n = (ks_min - ks_min.mean()) / ks_min.std()

    best_score = -1e9
    best_key = "C major"
    for root_pc in range(12):
        s_maj = float(np.dot(chroma_n, np.roll(maj_n, root_pc)))
        s_min = float(np.dot(chroma_n, np.roll(min_n, root_pc)))
        if s_maj > best_score:
            best_score, best_key = s_maj, MAJOR_KEY_NAMES[root_pc]
        if s_min > best_score:
            best_score, best_key = s_min, MINOR_KEY_NAMES[root_pc]

    return {"bpm": bpm, "keyscale": best_key, "timesignature": timesig}


def understand_audio_file(
    audio_path: str | Path,
    out_dir: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Reverse audio understanding: `song -> JSON & Markdown` (`BPM, Key, Time Signature, Caption, ABC, Lyrics`)."""
    p = Path(audio_path).expanduser().resolve()
    wav = decode_audio_48k_stereo(p)
    dur_s = round(wav.shape[-1] / float(SAMPLE_RATE), 2)
    dsp_meta = _estimate_key_bpm_timesig_dsp(wav, sr=SAMPLE_RATE)
    f0_arr, hnr_db, v_ratio = estimate_f0_and_hnr(wav, sr=SAMPLE_RATE)

    tag_title, tag_lyrics, tag_comment = p.stem, "", ""
    try:
        from tinytag import TinyTag

        t = TinyTag.get(str(p))
        tag_title = t.title or tag_title
        tag_lyrics = getattr(t, "extra", {}).get("lyrics", "") or ""
        tag_comment = t.comment or ""
    except Exception:
        pass

    tok_obj, tok_backend = lazy_load_semantic_tokenizer(device=device)
    lm_result: dict[str, Any] = {}
    if tok_obj is not None and hasattr(tok_obj, "understand_audio"):
        try:
            lm_result = dict(tok_obj.understand_audio(p))
        except Exception as exc:
            lm_result = {"backend_note": f"{type(exc).__name__}: {exc}"}

    whisper_lyrics = ""
    whisper_error: str | None = None
    if not lm_result.get("lyrics") and not tag_lyrics and v_ratio >= 0.12 and str(device) != "cpu":
        try:
            import whisper

            w_pt = Path.home() / ".cache" / "whisper" / "small.pt"
            if w_pt.is_file():
                w_mod = whisper.load_model(str(w_pt), device=str(device))
                mono16 = scipy.signal.resample_poly(0.5 * (wav[0] + wav[1]), 1, 3).astype(np.float32)
                w_out = w_mod.transcribe(mono16, fp16=(str(device) != "cpu"), beam_size=1, condition_on_previous_text=False)
                whisper_lyrics = (w_out.get("text") or "").strip()
                del w_mod
        except Exception as exc:
            import warnings

            whisper_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Whisper lyric fallback failed during understand: {whisper_error}", RuntimeWarning, stacklevel=2)
            whisper_lyrics = ""

    bpm = int(lm_result.get("bpm") or dsp_meta["bpm"])
    keyscale = str(lm_result.get("keyscale") or dsp_meta["keyscale"])
    timesig = str(lm_result.get("timesignature") or dsp_meta["timesignature"])
    abc_key = keyscale.replace(" minor", "m").replace(" major", "")
    abc_sheet = str(
        lm_result.get("abc")
        or f"X:1\nT:{tag_title}\nM:{timesig}\nL:1/8\nQ:1/4={bpm}\nK:{abc_key}\n|: z8 | z8 | z8 | z8 :|"
    )
    vocal_desc = "with expressive vocals" if v_ratio >= 0.18 else "instrumental arrangement"
    caption = str(
        lm_result.get("caption")
        or tag_comment
        or f"Studio stereo production ({keyscale}, {bpm} BPM, {timesig}) {vocal_desc}"
    )
    lyrics = str(lm_result.get("lyrics") or tag_lyrics or whisper_lyrics or ("[Instrumental]" if v_ratio < 0.12 else "[Detected Vocal Track]"))

    result = {
        "source_path": str(p),
        "duration_sec": dur_s,
        "bpm": bpm,
        "keyscale": keyscale,
        "timesignature": timesig,
        "caption": caption,
        "abc": abc_sheet,
        "lyrics": lyrics,
        "vocal_activity_ratio": round(v_ratio, 3),
        "median_f0_hz": round(float(np.median(f0_arr)), 2) if len(f0_arr) else 0.0,
        "voiced_hnr_db": round(hnr_db, 2),
        "tokenizer_backend": tok_backend,
        "whisper_error": whisper_error,
    }
    if out_dir is not None:
        od = Path(out_dir).expanduser().resolve()
        od.mkdir(parents=True, exist_ok=True)
        (od / "understand_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        md = (
            f"# Audio Understanding Report: `{p.name}`\n\n"
            f"- **Duration:** `{dur_s}s` | **BPM:** `{bpm}` | **Key:** `{keyscale}` | **Time Signature:** `{timesig}`\n"
            f"- **Caption:** {caption}\n\n"
            f"## ABC Lead-Sheet\n```abc\n{abc_sheet}\n```\n\n"
            f"## Lyrics\n```text\n{lyrics}\n```\n"
        )
        (od / "understand_report.md").write_text(md, encoding="utf-8")
    return result


def _fork_runtime_python() -> str:
    if env_py := os.environ.get("ACEMUSIC_RUNTIME_PYTHON"):
        if Path(env_py).is_file():
            return env_py
    rt_root = Path.home() / ".local" / "share" / "acemusic" / "runtime"
    if rt_root.is_dir():
        cands = sorted(rt_root.glob("*/venv/bin/python3"))
        if cands:
            return str(cands[-1])
    return sys.executable


def _resolve_vocal_adapter_dir() -> str | None:
    cands: list[Path] = []
    if env_vr := os.environ.get("ACEMUSIC_VOCAL_REF_DIR", "").strip():
        cands.append(Path(env_vr))
    cands.append(studio_models_dir() / "vocal_ref")
    for cand in cands:
        if (cand / "vocal_ref_dit.safetensors").is_file():
            return str(cand)
    return None


def run_fork_pipeline_sessions(
    sessions: list[Any],
    logs_dir: Path,
    *,
    enable_refiner: bool = True,
) -> None:
    """Run one or more `Session` objects directly through our fork's `Pipeline` (zero stock CLI bottleneck!)."""
    from ..backend import add_model_arguments, worker_commands
    from ..pipeline import Pipeline

    fork_root = str(Path(__file__).resolve().parents[2])
    prev_env = {
        k: os.environ.get(k)
        for k in (
            "PYTHONPATH",
            "ACEMUSIC_ENABLE_REFINER",
            "ACEMUSIC_PARK_ENCODERS",
            "ACEMUSIC_LOOP_DEPTH",
            "ACEMUSIC_ENCODER_BITS",
            "ACEMUSIC_KEEP_CAPTION",
        )
    }
    os.environ["PYTHONPATH"] = f"{fork_root}:{prev_env['PYTHONPATH']}" if prev_env["PYTHONPATH"] else fork_root
    os.environ["ACEMUSIC_ENABLE_REFINER"] = "1" if enable_refiner else "0"
    os.environ["ACEMUSIC_PARK_ENCODERS"] = "1"
    # Quality-first 40-layer D=3 looped LM + full-precision FP16/BF16 text/lyric encoders + user-caption lock!
    os.environ.setdefault("ACEMUSIC_LOOP_DEPTH", "3")
    os.environ.setdefault("ACEMUSIC_ENCODER_BITS", "0")
    os.environ.setdefault("ACEMUSIC_KEEP_CAPTION", "1")

    rt_py = _fork_runtime_python()
    p_args_parser = argparse.ArgumentParser(add_help=False)
    add_model_arguments(p_args_parser)
    w_argv = [
        "--models",
        str(models_root()),
        "--backend",
        "pytorch",
        "--ar-python",
        rt_py,
        "--audio-python",
        rt_py,
    ]
    drafter_dir = models_root() / "drafter"
    if (drafter_dir / "config.json").is_file():
        w_argv.extend(["--drafter", str(drafter_dir)])
    w_ns = p_args_parser.parse_args(w_argv)
    free_mib = 32_000
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            free_mib = int(free_b // (1024 * 1024))
        except Exception:
            free_mib = 18_000
    staged = os.environ.get("ACEMUSIC_STAGED") == "1" or free_mib < 23_000
    cmds = worker_commands(w_ns)
    pipe = Pipeline(cmds, logs_dir, staged=staged, quiet=True)
    try:
        for sess in sessions:
            pipe.run(sess)
    finally:
        pipe.close()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_svc_3stem_cover(
    source_flac: Path,
    v_prof: Any,
    out_dir: Path,
    semitone_shift: int = 0,
    pitch_mode: str = "auto_comfort",
    svc_variant: str = "auto",
    harmony_mode: str = "auto",
    lead_gain_db: float = 0.0,
    delivery_style: str = "sung",
    skip_mastering: bool = False,
) -> tuple[Path | None, dict[str, Any]]:
    """Invoke unified 3-Stem Karaoke De-Harmony + 48 kHz RVC v2 + Studio Vocal Mix Bus."""
    from .cover_pipeline import run_stem_svc_engine

    svc_work = out_dir / "_svc_3stem"
    svc_work.mkdir(parents=True, exist_ok=True)
    res = run_stem_svc_engine(
        source_mix_path=source_flac,
        v_prof=v_prof,
        out_dir=svc_work,
        pitch_mode=pitch_mode,
        manual_semitone_shift=int(semitone_shift),
        svc_variant=svc_variant,
        harmony_mode=harmony_mode,
        lead_gain_db=lead_gain_db,
        delivery_style=delivery_style,
        skip_mastering=skip_mastering,
    )
    cand_p = Path(res["outputs"]["unmastered_wav"] if skip_mastering else res["outputs"]["flac"])
    return (cand_p if cand_p.is_file() else None), res


_RAP_INTENT_RE = re.compile(
    r"\b(rap|rapping|rapper|hip[- ]?hop|boom[- ]?bap|trap|drill|grime|freestyle|diss\s+track|bars|mc|spoken\s+word)\b",
    re.IGNORECASE,
)
_INST_INTENT_RE = re.compile(
    r"\b(instrumental|no\s+vocals?|without\s+vocals?|karaoke\s+backing|study\s+beat|lo[- ]?fi\s+beat|orchestral\s+score|ost\b|ambient\s+drone)\b",
    re.IGNORECASE,
)
_SCAT_HALLUCINATION_RE = re.compile(r"\b(?:la|da|do|du|na|ba|di|ra){3,}\b", re.IGNORECASE)


def _map_lyrics_to_duck_quacks(lyrics_text: str) -> str:
    """Syllable-preserving 'Quack! Quack? Quack?!' mapper when generating songs for `animal_nonphonetic` (Duck) voices."""
    if not lyrics_text.strip() or lyrics_text.strip() == "[Instrumental]":
        return lyrics_text
    low = lyrics_text.lower()
    if low.count("quack") >= 4:
        return lyrics_text
    out_lines: list[str] = []
    for ln in lyrics_text.splitlines():
        s = ln.strip()
        if not s or (s.startswith("[") and s.endswith("]")):
            out_lines.append(ln)
            continue
        words = re.findall(r"[A-Za-z']+|[^A-Za-z'\s]+", s)
        q_tokens: list[str] = []
        w_idx = 0
        for tok in words:
            if re.match(r"^[A-Za-z']+$", tok):
                # Estimate English vowel-cluster syllables (1..3)
                n_syl = max(1, min(3, len(re.findall(r"[aeiouyAEIOUY]+", tok))))
                base = "Quack" if w_idx == 0 else "quack"
                q_word = "-".join([base] + ["quack"] * (n_syl - 1))
                q_tokens.append(q_word)
                w_idx += 1
            else:
                if q_tokens:
                    q_tokens[-1] = q_tokens[-1] + tok
        line_q = " ".join(q_tokens)
        if line_q and line_q[-1] not in ".!?":
            line_q += "!" if (len(out_lines) % 2 == 1) else "?"
        out_lines.append(line_q)
    return "\n".join(out_lines)


def _score_candidate_lyric_cleanliness(cand_flac: Path, target_lyrics: str, is_instrumental: bool) -> float:
    """Penalty (0.0 = clean, >0 = scatting/vocal-bleed defect) via fast Whisper check on candidate audio."""
    try:
        from .cover_pipeline import transcribe_vocal_lyrics_sections

        tx = transcribe_vocal_lyrics_sections(cand_flac, device_str=("cuda" if torch.cuda.is_available() else "cpu"))
        clean_tx = re.sub(r"\[[^\]]+\]", " ", tx or "").strip()
        if is_instrumental:
            n_words = len(re.findall(r"[A-Za-z]{3,}", clean_tx))
            return 2.5 if n_words >= 5 else 0.0
        if _SCAT_HALLUCINATION_RE.search(clean_tx) and not _SCAT_HALLUCINATION_RE.search(target_lyrics or ""):
            return 1.6
        is_quack_song = (target_lyrics or "").lower().count("quack") >= 4
        if not is_quack_song and target_lyrics and len(clean_tx.split()) < 3 and len(target_lyrics.split()) >= 12:
            return 1.2
    except Exception:
        pass
    return 0.0


def _text_or_file(val: str | None) -> str:
    s = (val or "").strip()
    if not s or "\n" in s or len(s) > 240:
        return s
    try:
        p_cand = Path(s)
        if p_cand.is_file():
            return p_cand.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return s


def run_generate_workflow(args: argparse.Namespace) -> dict[str, Any]:
    from ..lm.contract import is_instrumental_lyric
    from ..options import validate_options
    from ..session import Session
    from .voicebank_v2 import MINOR_KEY_NAMES

    raw_out = getattr(args, "out_dir", None)
    if not raw_out:
        slug = re.sub(r"[^a-z0-9]+", "_", (_text_or_file(args.prompt) or "song").lower()).strip("_")[:28]
        out_dir = (outputs_root() / f"gen_{int(time.time())}_{slug}").resolve()
    else:
        out_dir = Path(raw_out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    caption = _text_or_file(args.prompt)
    lyrics = _text_or_file(args.lyrics)
    voice_spec = getattr(args, "voice", None) or getattr(args, "voice_ref", None)

    # Smart Intent Detection: Instrumental vs Rap/Spoken vs Singing vs Animal Novelty
    effective_instrumental = bool(getattr(args, "instrumental", False)) or (
        not lyrics.strip() and not voice_spec and bool(_INST_INTENT_RE.search(caption))
    )
    if effective_instrumental:
        if not lyrics.strip() or not is_instrumental_lyric(lyrics):
            lyrics = "[Instrumental]"
    is_rap_intent = (not effective_instrumental) and bool(_RAP_INTENT_RE.search(f"{caption}\n{lyrics}"))
    delivery_style = "rap" if is_rap_intent else "sung"

    enable_refiner = bool(getattr(args, "refiner", False))
    voice_mode = str(getattr(args, "voice_mode", "svc_3stem") or "svc_3stem").lower()
    keyscale = getattr(args, "keyscale", None)
    vb_root = getattr(args, "voicebank_dir", None)
    report: dict[str, Any] = {
        "models_root": str(models_root()),
        "out_dir": str(out_dir),
        "enable_refiner": enable_refiner,
        "voice_mode": voice_mode,
        "effective_instrumental": effective_instrumental,
        "delivery_style": delivery_style,
        "references": {},
    }

    extra_fields: dict[str, Any] = dict(getattr(args, "extra_session_fields", None) or {})
    v_prof = None
    if voice_spec and not effective_instrumental:
        vb = VoiceBankV2(root_dir=vb_root)
        v_prof = vb.resolve_or_enroll(voice_spec, device="cpu")
        report["references"]["voice_profile_v2"] = v_prof.to_dict()
        archetype = getattr(v_prof, "voice_archetype", "human")
        if archetype == "animal_nonphonetic" and lyrics and lyrics != "[Instrumental]":
            lyrics = _map_lyrics_to_duck_quacks(lyrics)
            report["duck_quack_lyrics_mapped"] = True
        if not keyscale:
            if is_rap_intent:
                # Anchor rap key to natural chest speech tonic (0st tessitura shift!)
                midi_sp = 69.0 + 12.0 * math.log2(max(v_prof.median_f0_hz, 60.0) / 440.0)
                keyscale = MINOR_KEY_NAMES[int(round(midi_sp)) % 12]
            else:
                keyscale = v_prof.recommended_keyscale
            report["auto_locked_keyscale"] = keyscale
        if "vocal" not in caption.lower() and "voice" not in caption.lower() and "rap" not in caption.lower():
            if is_rap_intent:
                rap_hint = (
                    "rhythmic punchy male chest-voice rap vocals, crisp fast plosive articulation, dry close-mic hip-hop flow"
                    if v_prof.voice_gender == "male"
                    else "rhythmic punchy female rap vocals, crisp fast plosive articulation, dry close-mic hip-hop flow"
                )
                caption = f"{caption.rstrip('. ')}. {rap_hint}"
            else:
                caption = f"{caption.rstrip('. ')}. {v_prof.ace_vocal_prompt}"
        elif is_rap_intent and "close-mic" not in caption.lower():
            caption = f"{caption.rstrip('. ')}. crisp punchy chest-voice rap flow, clear consonant articulation, dry close-mic presence"
        if voice_mode in ("native_dit", "hybrid"):
            extra_fields["vocal_ref_safetensors"] = v_prof.vocalref_safetensors
            if adap_dir := _resolve_vocal_adapter_dir():
                extra_fields["vocal_adapter_dir"] = adap_dir

    bpm = getattr(args, "bpm", None)
    if getattr(args, "beat_ref", None):
        bp = Path(args.beat_ref)
        b_prof = profile_reference_audio(bp, use_gpu_inversion=False)
        report["references"]["beat_ref"] = b_prof
        if bpm is None and b_prof.get("estimated_bpm"):
            bpm = int(b_prof["estimated_bpm"])

    report["effective_caption"] = caption
    report["bpm"] = bpm
    report["keyscale"] = keyscale

    use_cuda = torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
    lease_ctx = GPULease(holder="acemusic-studio") if use_cuda else _null_ctx()
    already_refined_in_worker = False
    with lease_ctx:
        if getattr(args, "existing_mix", None):
            raw_copy = work_dir / "input_mix.flac"
            w_in = decode_audio_48k_stereo(args.existing_mix)
            sf.write(str(raw_copy), w_in.T, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
            candidates = [(0, "existing", raw_copy)]
        else:
            n_cands = max(1, int(args.candidates))
            seeds = [int(args.seed) + i * 10007 for i in range(n_cands)]
            sess_root = work_dir / "sessions"
            sess_root.mkdir(parents=True, exist_ok=True)
            sessions: list[Session] = []
            eff_steps = max(2, int(args.steps))
            if eff_steps % 2 == 1:
                eff_steps += 1
            for seed in seeds:
                raw_opts: dict[str, Any] = {
                    "caption": caption,
                    "lyrics": lyrics,
                    "seed": seed,
                    "abc": bool(extra_fields.get("score")),
                    "streaming": False,
                    "sampler": "midpoint",
                    "steps": eff_steps,
                    "shift": 0.78,
                    "cfg_scale": float(args.cfg_scale),
                    "enable_refiner": enable_refiner,
                    "sampling": {
                        "plan": {"temperature": 0.60, "top_k": 30, "top_p": 0.90, "penalty": 1.0, "window": 0},
                        "music": {"temperature": 0.88, "top_k": 80, "top_p": 0.94, "penalty": 1.12, "window": 80},
                    },
                }
                if effective_instrumental or is_instrumental_lyric(lyrics):
                    raw_opts["language"] = "zxx"
                if args.duration and int(args.duration) > 0:
                    raw_opts["duration"] = float(args.duration)
                if bpm and int(bpm) > 0:
                    raw_opts["bpm"] = int(bpm)
                if keyscale:
                    raw_opts["keyscale"] = keyscale
                raw_opts.update(extra_fields)
                val_opts = validate_options(raw_opts)
                if extra_fields.get("reference_tokens") is not None:
                    val_opts["reference_tokens"] = extra_fields["reference_tokens"]
                sessions.append(Session(sess_root, val_opts))

            run_fork_pipeline_sessions(sessions, work_dir / "logs", enable_refiner=enable_refiner)
            already_refined_in_worker = enable_refiner
            candidates = []
            for sess in sessions:
                if sess.status == "complete" and sess.pcm.is_file() and sess.pcm.stat().st_size >= 8:
                    pcm = np.fromfile(sess.pcm, dtype="<f4").reshape(-1, 2)
                    peak = float(np.max(np.abs(pcm))) if len(pcm) else 0.0
                    if peak > 0.995:
                        pcm = pcm * (0.995 / peak)
                    dst = work_dir / f"candidate_seed_{sess.options['seed']}.flac"
                    sf.write(str(dst), pcm, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                    candidates.append((int(sess.options["seed"]), sess.id, dst))

        if not candidates:
            raise RuntimeError("No audio candidates were produced.")

        dev_str = "cuda" if use_cuda else "cpu"
        expect_yodel = ("yodel" in caption.lower()) or ("hol-la-di" in lyrics.lower())
        scorer = ges_mod.GoldenEarScorer(device=dev_str)
        scored = []
        for seed, sid, c_path in candidates:
            rep = scorer.score_file(c_path, expect_yodel=expect_yodel)
            scat_pen = _score_candidate_lyric_cleanliness(c_path, lyrics, effective_instrumental) if (use_cuda and len(candidates) > 1) else 0.0
            d = rep.to_dict()
            d["seed"] = seed
            d["session_id"] = sid
            d["lyric_cleanliness_penalty"] = scat_pen
            d["selection_score"] = round(rep.ges - scat_pen, 4)
            scored.append(((rep.passed_hard_gate, rep.ges - scat_pen), rep.ges, c_path, d))
        del scorer
        if use_cuda:
            torch.cuda.empty_cache()

        scored.sort(key=lambda x: x[0], reverse=True)
        _, winner_ges, winner_path, _ = scored[0]
        report["candidates_scored"] = [x[3] for x in scored]
        report["winner_raw_ges"] = winner_ges

        raw_save = out_dir / "01_ace_winner_raw.flac"
        shutil.copy2(winner_path, raw_save)

        stage_input = raw_save
        if (not effective_instrumental) and v_prof is not None and voice_mode in ("svc_3stem", "hybrid"):
            if not use_cuda:
                raise RuntimeError("Voice conversion (`--voice`) requires a CUDA GPU.")
            req_pm = str(getattr(args, "pitch_mode", "auto_comfort") or "auto_comfort")
            eff_pm = "auto_octave" if (is_rap_intent or (keyscale and req_pm == "auto_comfort")) else req_pm
            svc_out, svc_meta = _run_svc_3stem_cover(
                raw_save,
                v_prof,
                work_dir,
                semitone_shift=int(getattr(args, "semitone_shift", 0)),
                pitch_mode=eff_pm,
                svc_variant=str(getattr(args, "svc_variant", "auto") or "auto"),
                harmony_mode=str(getattr(args, "harmony_mode", "auto") or "auto"),
                lead_gain_db=float(getattr(args, "lead_gain_db", 0.0)),
                delivery_style=delivery_style,
                skip_mastering=True,
            )
            if svc_out is not None:
                stage_input = svc_out
                already_refined_in_worker = False
                report["svc_3stem_applied"] = True
                report["svc_3stem_telemetry"] = svc_meta

        restored_stage = work_dir / "02_restored.wav"
        if enable_refiner and not already_refined_in_worker:
            refiner_mod, ref_name = lazy_load_universal_refiner(device=dev_str)
            report["refiner_backend"] = ref_name
            if refiner_mod is not None:
                wav_raw = torch.from_numpy(decode_audio_48k_stereo(stage_input)).to(dev_str)
                wav_ref = refiner_mod.refine_waveform(wav_raw, chunk_stft_frames=512, use_cpu_pocketfft=True).cpu().numpy()
                sf.write(str(restored_stage), wav_ref.T, SAMPLE_RATE, subtype="FLOAT")
            else:
                shutil.copy2(stage_input, restored_stage)
        else:
            report["refiner_backend"] = "SpecRefinerUniversal4096 (in-worker)" if enable_refiner else "disabled (raw Stock_ACE_Flash)"
            shutil.copy2(stage_input, restored_stage)

        final_flac = out_dir / "final_master_24bit_48k.flac"
        final_mp3 = out_dir / "final_master_320k.mp3"
        report["mastering"] = constant_linear_bs1770_master(restored_stage, final_flac, final_mp3)

    cpu_scorer = ges_mod.GoldenEarScorer(device="cpu")
    report["final_master_ges"] = cpu_scorer.score_file(final_flac, expect_yodel=expect_yodel).to_dict()
    report["post_gen_advisories"] = analyze_post_gen_advisories(
        final_flac, raw_flac=raw_save, svc_meta=report.get("svc_3stem_telemetry")
    )
    report["outputs"] = {
        "ace_raw_winner_flac": str(raw_save),
        "final_master_flac": str(final_flac),
        "final_master_mp3": str(final_mp3),
    }
    shutil.rmtree(work_dir, ignore_errors=True)
    (out_dir / "studio_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def analyze_post_gen_advisories(
    final_flac: Path,
    raw_flac: Path | None = None,
    svc_meta: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Detect post-generation edge-cases (muffled backing stem drop, metallic cymbal wash, octave-snap mismatch)
    and return actionable knob guidance so users know exactly what to tweak or reroll.
    """
    advisories: list[dict[str, str]] = []
    try:
        wav_fin, sr = sf.read(str(final_flac), dtype="float32", always_2d=True)
    except Exception:
        return advisories

    mono_fin = wav_fin.mean(axis=1)
    win = 2 * sr
    n_wins = len(mono_fin) // win

    # 1. Mid-track muffle / backing-choir drop check (compares final_master against pre-SVC raw_flac when available)
    if raw_flac is not None and raw_flac.is_file() and n_wins >= 3:
        try:
            wav_raw, sr_r = sf.read(str(raw_flac), dtype="float32", always_2d=True)
            if sr_r == sr and len(wav_raw) >= n_wins * win:
                mono_raw = wav_raw.mean(axis=1)
                freqs = np.fft.rfftfreq(win, 1.0 / sr)
                hi_mask = (freqs >= 3000.0) & (freqs <= 12000.0)
                lo_mask = (freqs >= 100.0) & (freqs <= 1000.0)
                worst_drop_db = 0.0
                worst_sec = 0
                for i in range(n_wins):
                    s_r = mono_raw[i * win : (i + 1) * win]
                    s_f = mono_fin[i * win : (i + 1) * win]
                    if 20.0 * np.log10(float(np.sqrt(np.mean(s_r * s_r)) + 1e-12)) < -30.0:
                        continue
                    sp_r = np.abs(np.fft.rfft(s_r)) + 1e-12
                    sp_f = np.abs(np.fft.rfft(s_f)) + 1e-12
                    tilt_r = 20.0 * np.log10(float(np.sqrt(np.mean(sp_r[hi_mask] ** 2)) / (np.sqrt(np.mean(sp_r[lo_mask] ** 2)) + 1e-12)))
                    tilt_f = 20.0 * np.log10(float(np.sqrt(np.mean(sp_f[hi_mask] ** 2)) / (np.sqrt(np.mean(sp_f[lo_mask] ** 2)) + 1e-12)))
                    drop = tilt_r - tilt_f
                    if drop > worst_drop_db:
                        worst_drop_db = drop
                        worst_sec = i * 2
                if worst_drop_db >= 4.8:
                    advisories.append(
                        {
                            "code": "muffle_or_backing_drop",
                            "timestamp_sec": f"{worst_sec}s",
                            "message": (
                                f"High-band / choir energy dropped {worst_drop_db:.1f} dB around {worst_sec}s after stem isolation "
                                "(`lead_only` muted backing choir stabs or hype shouts). Switch Harmony Mode -> "
                                "`original_harmonies` in the Live Stem Mixer (0.2s CPU) or use raw instrumental mix."
                            ),
                        }
                    )
        except Exception:
            pass

    # 2. Metallic / washy cymbal & percussion transient smear check (`6-14 kHz` band)
    if len(mono_fin) >= 4 * sr:
        sos_cym = scipy.signal.butter(4, [6000.0, 14000.0], btype="bandpass", fs=sr, output="sos")
        cym = scipy.signal.sosfiltfilt(sos_cym, mono_fin)
        cym_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(cym * cym)) + 1e-12))
        if cym_rms_db > -38.0:
            env = np.abs(cym)
            kurt = float(np.mean((env - np.mean(env)) ** 4) / (np.var(env) ** 2 + 1e-12))
            sp_c = np.abs(np.fft.rfft(mono_fin[: min(len(mono_fin), 16 * sr)])) + 1e-12
            f_c = np.fft.rfftfreq(min(len(mono_fin), 16 * sr), 1.0 / sr)
            band = sp_c[(f_c >= 6000.0) & (f_c <= 14000.0)]
            sfm_hi = float(np.exp(np.mean(np.log(band))) / np.mean(band)) if len(band) else 0.0
            if sfm_hi > 0.52 and kurt < 4.5:
                advisories.append(
                    {
                        "code": "metallic_cymbal_wash",
                        "timestamp_sec": "global",
                        "message": (
                            f"Smeared metallic high-hat / brushed-cymbal texture detected (6-14 kHz SFM={sfm_hi:.2f}, "
                            f"transient crest kurtosis={kurt:.1f}). Re-roll with a new seed, enable `--refiner`, "
                            "or soften cymbal/brush prompt tags."
                        ),
                    }
                )

    # 3. Extreme octave-snap / vocal cadence mismatch check
    if svc_meta:
        p_plan = svc_meta.get("pitch_plan") or {}
        v_shift = int(p_plan.get("vocal_semitone_shift") or 0)
        v_sc = (svc_meta.get("variants_scored") or [{}])[0]
        conv_med = float(v_sc.get("converted_median_f0_hz") or p_plan.get("expected_median_f0_hz") or 0.0)
        cos_sim = float(v_sc.get("campplus_speaker_cos") or 1.0)
        d_style = str(svc_meta.get("delivery_style") or "sung")
        if v_shift <= -10 and conv_med > 0.0 and conv_med < 126.0 and d_style == "rap":
            advisories.append(
                {
                    "code": "extreme_octave_snap",
                    "timestamp_sec": "vocal",
                    "message": (
                        f"Auto-octave snapped rap vocal {v_shift} semitones down to {conv_med:.0f} Hz (sub-chest register). "
                        "For spoken/rap voices, switch Pitch Mode -> `manual` with `-4` to `-6` semitones so vocal "
                        "formants stay in natural speaking range without shifting the 808s/beat."
                    ),
                }
            )
        elif cos_sim < 0.68:
            advisories.append(
                {
                    "code": "low_speaker_likeness",
                    "timestamp_sec": "vocal",
                    "message": (
                        f"Moderate speaker similarity ({cos_sim:.2f}). Try auditioning +/-2..5 semitones in Step 2 "
                        "or enrolling cleaner dry solo reference clips (30-90s)."
                    ),
                }
            )
    return advisories


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def run_cover_workflow(args: argparse.Namespace) -> dict[str, Any]:
    """Run Multi-Mode Song-to-Song / Voice-Reference Cover (`stem_svc`, `sweetspot_key`, `ace_reimagine`/`reimagine`, `faithful_remix`/`faithful`)."""
    from .cover_pipeline import (
        ingest_cover_source,
        run_stem_svc_engine,
        separate_or_load_stems_48k,
        transcribe_vocal_lyrics_sections,
    )

    raw_out = getattr(args, "out_dir", None)
    if not raw_out:
        slug = re.sub(r"[^a-z0-9]+", "_", f"{args.voice or 'cover'}_{Path(str(args.source)).stem}".lower()).strip("_")[:28]
        out_dir = (outputs_root() / f"cover_{int(time.time())}_{slug}").resolve()
    else:
        out_dir = Path(raw_out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path, ingest_meta = ingest_cover_source(args.source)
    wav_src = decode_audio_48k_stereo(src_path)
    mode = str(args.mode).strip().lower()
    enable_refiner = bool(getattr(args, "refiner", False))
    voice_mode = str(getattr(args, "voice_mode", "svc_3stem") or "svc_3stem").lower()
    semitone_shift = int(getattr(args, "semitone_shift", 0))
    svc_variant = str(getattr(args, "svc_variant", "auto") or "auto")

    vb = VoiceBankV2(root_dir=getattr(args, "voicebank_dir", None))
    v_prof = vb.resolve_or_enroll(args.voice, device="cpu") if getattr(args, "voice", None) else None

    use_cuda = torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
    dev = torch.device("cuda" if use_cuda else "cpu")
    lease_ctx = GPULease(holder="acemusic-cover") if use_cuda else _null_ctx()

    # Mode 1 & Mode 2: Direct Stem-SVC (`stem_svc` w/ smart_deadzone or auto_octave) or `sweetspot_key` (instrumental + vocal key transpose)
    if mode in ("stem_svc", "sweetspot_key") and v_prof is not None and use_cuda:
        p_mode = "sweetspot_key" if mode == "sweetspot_key" else str(getattr(args, "pitch_mode", "smart_deadzone") or "smart_deadzone")
        with lease_ctx:
            svc_res = run_stem_svc_engine(
                source_mix_path=src_path,
                v_prof=v_prof,
                out_dir=out_dir,
                pitch_mode=p_mode,
                manual_semitone_shift=semitone_shift,
                svc_variant=svc_variant,
                harmony_mode=str(getattr(args, "harmony_mode", "auto") or "auto"),
                lead_gain_db=float(getattr(args, "lead_gain_db", 0.0)),
            )
            if enable_refiner:
                ref_mod, ref_name = lazy_load_universal_refiner(device=dev)
                if ref_mod is not None:
                    w_raw = torch.from_numpy(decode_audio_48k_stereo(svc_res["outputs"]["flac"])).to(dev)
                    w_ref = ref_mod.refine_waveform(w_raw).cpu().numpy()
                    export_lufs14_24bit_flac(w_ref, Path(svc_res["outputs"]["flac"]), Path(svc_res["outputs"]["mp3"]))
                    svc_res["refiner_backend"] = ref_name
        svc_res["mode"] = mode
        svc_res["source_ingest"] = ingest_meta
        svc_res["voice"] = v_prof.to_dict()
        (out_dir / "cover_report.json").write_text(json.dumps(svc_res, indent=2) + "\n", encoding="utf-8")
        return svc_res

    with lease_ctx:
        enc_mod, enc_name = lazy_load_spec_encoder(device=dev)
        tok_mod_v2, tok_name = lazy_load_semantic_tokenizer(device=dev)
        ref_mod, ref_name = lazy_load_universal_refiner(device=dev) if enable_refiner else (None, "disabled")

        n_frames = wav_src.shape[-1] // SAMPLES_PER_FRAME_25HZ
        n_samp = n_frames * SAMPLES_PER_FRAME_25HZ
        wav_trim = wav_src[:, :n_samp]

        if mode == "faithful" and v_prof is not None and voice_mode == "svc_3stem" and use_cuda and (args.prompt in ("", "High-fidelity studio cover", "High-fidelity studio vocal cover")):
            svc_out, svc_meta = _run_svc_3stem_cover(
                src_path,
                v_prof,
                out_dir,
                semitone_shift=semitone_shift,
                svc_variant=svc_variant,
                harmony_mode=str(getattr(args, "harmony_mode", "auto") or "auto"),
                lead_gain_db=float(getattr(args, "lead_gain_db", 0.0)),
            )
            if svc_out is None:
                raise RuntimeError("Faithful vocal conversion produced no output audio.")
            wav_svc = decode_audio_48k_stereo(svc_out)
            wav_out = ref_mod.refine_waveform(torch.from_numpy(wav_svc).to(dev)).cpu().numpy() if ref_mod is not None else wav_svc
        elif mode in ("faithful", "faithful_remix") and enc_mod is not None and (models_root() / "dit" / "weights.safetensors").is_file() and use_cuda:
            import gc
            from ..backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
            from ..backend.pytorch.dit import AceMusicFlashDiT

            flowedit_wav_in = wav_trim
            if mode == "faithful_remix" and v_prof is not None and voice_mode in ("svc_3stem", "hybrid"):
                inst_sep_48k, _, _, _ = separate_or_load_stems_48k(src_path, device=dev)
                flowedit_wav_in = inst_sep_48k.numpy()[:, :n_samp]

            if tok_mod_v2 is None or not hasattr(tok_mod_v2, "encode_tokens"):
                raise FileNotFoundError(
                    "semantic_tokenizer_25hz.safetensors (plus MuQ/Whisper backbones) is required for FlowEdit remixing; "
                    "run `python -m acemusic.studio.cli download`."
                )
            codes = tok_mod_v2.encode_tokens(torch.from_numpy(flowedit_wav_in).unsqueeze(0).to(dev))[0][:n_frames].cpu().tolist()
            del tok_mod_v2
            gc.collect()
            torch.cuda.empty_cache()

            if hasattr(enc_mod, "encode_full_song_overlap"):
                z_src = enc_mod.encode_full_song_overlap(torch.from_numpy(flowedit_wav_in).unsqueeze(0).to(dev))[0].T.contiguous()
            else:
                z_src = enc_mod.encode(torch.from_numpy(flowedit_wav_in).unsqueeze(0).to(dev))[0].T.contiguous()
            del enc_mod
            gc.collect()
            torch.cuda.empty_cache()

            dit = AceMusicFlashDiT(models_root() / "dit", device=dev)

            vocal_ref_h = None
            is_inst_restyle = mode == "faithful_remix" and v_prof is not None and voice_mode in ("svc_3stem", "hybrid")
            if v_prof is not None and not is_inst_restyle:
                adap_dir = _resolve_vocal_adapter_dir()
                vocal_ref_h = dit.resolve_vocal_reference(
                    vocal_ref_safetensors=v_prof.vocalref_safetensors,
                    vocal_adapter_dir=adap_dir,
                    lora_scale=1.0,
                )

            lyr_txt = "[Instrumental]" if is_inst_restyle else (_text_or_file(args.lyrics) or "[Instrumental]")
            src_cond = {"caption": "Original studio instrumental arrangement" if is_inst_restyle else "Original studio recording", "lyrics": lyr_txt, "duration_seconds": n_samp / SAMPLE_RATE, "vocal_language": "zxx" if is_inst_restyle else "en"}
            tgt_cap = _text_or_file(args.prompt) or "Studio music cover"
            if v_prof is not None and not is_inst_restyle:
                tgt_cap = f"{tgt_cap.rstrip('. ')}. {v_prof.ace_vocal_prompt}"
            elif is_inst_restyle and "instrumental" not in tgt_cap.lower():
                tgt_cap = f"{tgt_cap.rstrip('. ')}, clean studio instrumental backing arrangement"
            tgt_cond = {"caption": tgt_cap, "lyrics": lyr_txt, "duration_seconds": n_samp / SAMPLE_RATE, "vocal_language": "zxx" if is_inst_restyle else "en"}

            (p_src, l_src), _ = dit._conditions(src_cond)
            (p_tgt, l_tgt), _ = dit._conditions(tgt_cond)
            padded = n_frames + (n_frames % 2)
            src_pad = dit.silence.repeat(math.ceil(padded / len(dit.silence)), 1)[:padded]
            codes_t = torch.as_tensor(codes + codes[-1:] * (padded - n_frames), dtype=torch.long, device=dev)
            cmask = (torch.arange(padded, device=dev) < n_frames).long()

            def _vel_src(zt: torch.Tensor, raw_t: float) -> torch.Tensor:
                zf = torch.cat((zt, src_pad[n_frames:].float()), dim=0)
                if getattr(dit, "vocal_lora", None) is not None:
                    dit.vocal_lora.set_scale(0.0)
                return dit.model.forward(
                    zf, src_pad, cmask, codes_t, torch.tensor([raw_t], device=dev), p_src, l_src, vocal_ref_tokens=None, num_vocal_tokens=1
                ).float()[:n_frames]

            def _vel_tgt(zt: torch.Tensor, raw_t: float) -> torch.Tensor:
                zf = torch.cat((zt, src_pad[n_frames:].float()), dim=0)
                if getattr(dit, "vocal_lora", None) is not None:
                    dit.vocal_lora.set_scale(1.0 if vocal_ref_h is not None else 0.0)
                v_c = dit.model.forward(
                    zf,
                    src_pad,
                    cmask,
                    codes_t,
                    torch.tensor([raw_t], device=dev),
                    p_tgt,
                    l_tgt,
                    vocal_ref_tokens=vocal_ref_h,
                ).float()[:n_frames]
                v_s = _vel_src(zt, raw_t)
                return v_s + float(args.cfg_scale) * (v_c - v_s)

            eff_cfg = min(float(args.cfg_scale), 1.42) if is_inst_restyle else float(args.cfg_scale)
            eff_tmax = min(float(args.strength), 0.56) if is_inst_restyle else float(args.strength)
            inv_lock = (
                fireflow_midpoint_invert(_vel_src, z_src, steps=8, t_max=eff_tmax)
                if getattr(args, "fireflow_inversion", False)
                else None
            )

            def _vel_tgt_smooth(zt: torch.Tensor, raw_t: float) -> torch.Tensor:
                zf = torch.cat((zt, src_pad[n_frames:].float()), dim=0)
                if getattr(dit, "vocal_lora", None) is not None:
                    dit.vocal_lora.set_scale(1.0 if vocal_ref_h is not None else 0.0)
                v_c = dit.model.forward(
                    zf, src_pad, cmask, codes_t, torch.tensor([raw_t], device=dev), p_tgt, l_tgt, vocal_ref_tokens=vocal_ref_h
                ).float()[:n_frames]
                v_s = _vel_src(zt, raw_t)
                return v_s + eff_cfg * (v_c - v_s)

            z_edit = antithetic_flowedit_ode(
                _vel_src,
                _vel_tgt_smooth,
                z_src,
                steps=args.steps,
                t_max=eff_tmax,
                antithetic_pairs=1,
                seed=args.seed,
                inverted_noise_lock=inv_lock,
            )
            del dit
            gc.collect()
            torch.cuda.empty_cache()
            prev_ref_env = os.environ.get("ACEMUSIC_ENABLE_REFINER")
            os.environ["ACEMUSIC_ENABLE_REFINER"] = "1" if enable_refiner else "0"
            try:
                flash_dec = AceMusicFlashAudioDecoder(models_root() / "decoder", dev)
                wav_out = flash_dec.decode(z_edit).T.contiguous().cpu().numpy()[:, :n_samp]
                del flash_dec
                gc.collect()
                torch.cuda.empty_cache()
            finally:
                if prev_ref_env is None:
                    os.environ.pop("ACEMUSIC_ENABLE_REFINER", None)
                else:
                    os.environ["ACEMUSIC_ENABLE_REFINER"] = prev_ref_env

            if is_inst_restyle and v_prof is not None:
                sos_lp = scipy.signal.butter(3, 135.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
                sos_hp = scipy.signal.butter(3, 135.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
                wav_out = (
                    scipy.signal.sosfiltfilt(sos_lp, flowedit_wav_in, axis=-1)
                    + scipy.signal.sosfiltfilt(sos_hp, wav_out, axis=-1)
                ).astype(np.float32)
                remix_inst_flac = out_dir / "_flowedit_restyle_inst_48k.flac"
                sf.write(str(remix_inst_flac), np.clip(wav_out.T, -0.995, 0.995), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                svc_res = run_stem_svc_engine(
                    source_mix_path=src_path,
                    v_prof=v_prof,
                    out_dir=out_dir,
                    pitch_mode=str(getattr(args, "pitch_mode", "smart_deadzone") or "smart_deadzone"),
                    manual_semitone_shift=semitone_shift,
                    svc_variant=svc_variant,
                    harmony_mode=str(getattr(args, "harmony_mode", "auto") or "auto"),
                    lead_gain_db=float(getattr(args, "lead_gain_db", 0.0)),
                    override_instrumental_48k_path=remix_inst_flac,
                )
                remix_inst_flac.unlink(missing_ok=True)
                svc_res["mode"] = mode
                svc_res["source_ingest"] = ingest_meta
                svc_res["flowedit_prompt"] = tgt_cap
                (out_dir / "cover_report.json").write_text(json.dumps(svc_res, indent=2) + "\n", encoding="utf-8")
                return svc_res
        elif mode in ("reimagine", "ace_reimagine") and use_cuda:
            if enc_mod is not None:
                del enc_mod
            ref_tokens_str = "none"
            if tok_mod_v2 is not None and hasattr(tok_mod_v2, "encode_reference_string"):
                ref_tokens_str = tok_mod_v2.encode_reference_string(src_path)
                del tok_mod_v2
                torch.cuda.empty_cache()

            _, dry_lead_reim, _, stem_c_dir = separate_or_load_stems_48k(src_path, device=dev)
            reim_lyrics = _text_or_file(args.lyrics)
            if not reim_lyrics:
                lead_stem_f = stem_c_dir / "dry_lead_44k.wav"
                if not lead_stem_f.is_file():
                    lead_stem_f = stem_c_dir / "dry_lead_44k.flac"
                reim_lyrics = transcribe_vocal_lyrics_sections(lead_stem_f, device_str="cuda")

            src_f0_arr, _, src_vr = estimate_f0_and_hnr(dry_lead_reim.numpy(), sr=44100)
            del dry_lead_reim
            src_f0 = float(np.median(src_f0_arr)) if (len(src_f0_arr) and src_vr >= 0.08) else 0.0
            auto_oct = 0
            if v_prof is not None and src_f0 > 65.0 and v_prof.target_singing_f0_hz > 65.0:
                auto_oct = max(-1, min(1, int(round(math.log2(v_prof.target_singing_f0_hz / src_f0)))))

            reim_extra: dict[str, Any] = {}
            if ref_tokens_str and ref_tokens_str != "none":
                reim_extra["reference_tokens"] = ref_tokens_str
            if auto_oct != 0:
                reim_extra["score_octaves"] = auto_oct

            gen_ns = argparse.Namespace(
                prompt=_text_or_file(args.prompt) or "Reimagined studio cover",
                lyrics=reim_lyrics,
                instrumental=False,
                voice=args.voice,
                voice_ref=None,
                voice_mode=voice_mode,
                refiner=enable_refiner,
                semitone_shift=semitone_shift,
                pitch_mode=str(getattr(args, "pitch_mode", "auto_octave") or "auto_octave"),
                svc_variant=svc_variant,
                harmony_mode=str(getattr(args, "harmony_mode", "auto") or "auto"),
                lead_gain_db=float(getattr(args, "lead_gain_db", 0.0)),
                beat_ref=str(src_path),
                bpm=None,
                keyscale=v_prof.recommended_keyscale if v_prof else None,
                duration=int(round(wav_src.shape[-1] / SAMPLE_RATE)),
                candidates=max(1, int(getattr(args, "candidates", 3))),
                seed=args.seed,
                steps=max(48, int(args.steps)),
                cfg_scale=args.cfg_scale,
                existing_mix=None,
                voicebank_dir=getattr(args, "voicebank_dir", None),
                extra_session_fields=reim_extra,
                out_dir=str(out_dir),
            )
            rep = run_generate_workflow(gen_ns)
            rep["cover_mode"] = mode
            rep["source_ingest"] = ingest_meta
            rep["auto_score_octaves"] = auto_oct
            rep["transcribed_lyrics_used"] = bool(not _text_or_file(args.lyrics))
            rep["reference_tokens_preview"] = ref_tokens_str[:84]
            (out_dir / "studio_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            return rep
        else:
            raise RuntimeError(
                f"Cover mode '{mode}' requires a CUDA GPU, ACE-Music-V1-Flash weights, and spec_encoder_4096.safetensors. "
                "Run `python -m acemusic.studio.cli doctor` to check missing components."
            )

    dst_flac = out_dir / f"cover_{mode}_24bit_48k.flac"
    dst_mp3 = out_dir / f"cover_{mode}_320k.mp3"
    lufs_info = export_lufs14_24bit_flac(wav_out, dst_flac, dst_mp3)
    report = {
        "mode": mode,
        "voice_mode": voice_mode,
        "source": str(src_path),
        "source_ingest": ingest_meta,
        "voice": v_prof.to_dict() if v_prof else None,
        "encoder_backend": enc_name,
        "tokenizer_backend": tok_name,
        "refiner_backend": ref_name,
        "fireflow_inversion": bool(getattr(args, "fireflow_inversion", False)),
        "mastering": lufs_info,
        "outputs": {"flac": str(dst_flac), "mp3": str(dst_mp3)},
    }
    (out_dir / "cover_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_inpaint_workflow(args: argparse.Namespace) -> dict[str, Any]:
    """Surgical `[t_a, t_b]` replacement: Real tokenization + Best-of-K suffix scoring + bidirectional DiT + `25 ms` exact splice."""
    raw_out = getattr(args, "out_dir", None)
    if not raw_out:
        slug = re.sub(r"[^a-z0-9]+", "_", f"{args.voice or 'cover'}_{Path(str(args.source)).stem}".lower()).strip("_")[:28]
        out_dir = (outputs_root() / f"cover_{int(time.time())}_{slug}").resolve()
    else:
        out_dir = Path(raw_out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(args.source).expanduser().resolve()
    wav_orig = decode_audio_48k_stereo(src_path)
    total_sec = wav_orig.shape[-1] / float(SAMPLE_RATE)
    t_a = max(0.0, float(args.start_sec))
    t_b = min(total_sec, float(args.end_sec))
    if t_b <= t_a:
        raise ValueError(f"Invalid inpaint range [{t_a}, {t_b}] for {total_sec:.2f}s track")

    frame_a = int(round(t_a * 25.0))
    frame_b = max(frame_a + 2, int(round(t_b * 25.0)))
    total_frames = max(frame_b + 2, wav_orig.shape[-1] // SAMPLES_PER_FRAME_25HZ)
    span_len = frame_b - frame_a
    k_cands = int(getattr(args, "best_of_k", 8))
    enable_refiner = bool(getattr(args, "refiner", False))
    voice_mode = str(getattr(args, "voice_mode", "svc_3stem") or "svc_3stem").lower()
    rng = np.random.default_rng(int(args.seed))

    use_cuda = torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
    dev = torch.device("cuda" if use_cuda else "cpu")
    tok_backend_used = "cpu_dryrun"

    if getattr(args, "replacement_audio", None):
        base_tokens = [0] * total_frames
        best_k, suffix_scores = 0, [0.0]
        wav_candidate = decode_audio_48k_stereo(args.replacement_audio)
    elif use_cuda and (models_root() / "dit" / "weights.safetensors").is_file():
        with GPULease(holder="acemusic-inpaint"):
            import gc
            from ..backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
            from ..backend.pytorch.dit import AceMusicFlashDiT
            from ..session import Session
            from .cover_pipeline import transcribe_vocal_lyrics_sections

            # Focused local context window [t_a - 12s .. t_b + 12s] gives exact local lyric alignment & fast O(1) VRAM!
            ctx_pad_sec = 12.0
            win_t0 = math.floor(max(0.0, t_a - ctx_pad_sec) * 25.0) / 25.0
            win_t1 = math.ceil(min(total_sec, t_b + ctx_pad_sec) * 25.0) / 25.0
            win_f0 = int(round(win_t0 * 25.0))
            win_f1 = max(win_f0 + 4, int(round(win_t1 * 25.0)))
            rel_fa = max(0, frame_a - win_f0)
            rel_fb = rel_fa + span_len
            win_frames = max(rel_fb + 2, win_f1 - win_f0)
            win_s0 = win_f0 * SAMPLES_PER_FRAME_25HZ
            win_ns = win_frames * SAMPLES_PER_FRAME_25HZ

            raw_win = wav_orig[:, win_s0 : win_s0 + win_ns]
            if raw_win.shape[-1] < win_ns:
                raw_win = np.pad(raw_win, ((0, 0), (0, win_ns - raw_win.shape[-1])))
            wav_t = torch.from_numpy(raw_win).unsqueeze(0).to(dev)

            enc_mod, _ = lazy_load_spec_encoder(device=dev)
            if enc_mod is None:
                raise FileNotFoundError(
                    "spec_encoder_4096.safetensors is required for inpainting; run `python -m acemusic.studio.cli download`."
                )
            flash_dec_for_enc = AceMusicFlashAudioDecoder(models_root() / "decoder", dev)
            if hasattr(enc_mod, "encode_full_song_overlap"):
                z_ctx = enc_mod.encode_full_song_overlap(wav_t, spec_decoder=flash_dec_for_enc.model)[0].T.contiguous()
            else:
                z_ctx = enc_mod.encode(wav_t)[0].T.contiguous()
            del enc_mod, flash_dec_for_enc
            torch.cuda.empty_cache()

            tok_mod_v2, tok_backend_used = lazy_load_semantic_tokenizer(device=dev)
            if tok_mod_v2 is not None and hasattr(tok_mod_v2, "logits_from_latents"):
                base_tokens = tok_mod_v2.logits_from_latents(z_ctx).argmax(dim=-1).cpu().tolist()
                del tok_mod_v2
            elif tok_mod_v2 is not None and hasattr(tok_mod_v2, "encode_tokens"):
                base_tokens = tok_mod_v2.encode_tokens(wav_t)[0].cpu().tolist()
                del tok_mod_v2
            else:
                base_tokens = [0] * win_frames
            gc.collect()
            torch.cuda.empty_cache()

            new_lyr = _text_or_file(args.lyrics)
            pre_lyr, post_lyr = "", ""
            if rel_fa >= 25:
                pre_p = out_dir / "_inp_pre_tmp.wav"
                sf.write(str(pre_p), raw_win[:, : rel_fa * SAMPLES_PER_FRAME_25HZ].T, SAMPLE_RATE)
                pre_t = transcribe_vocal_lyrics_sections(pre_p, device_str="cuda")
                pre_p.unlink(missing_ok=True)
                pre_lyr = "" if pre_t == "[Instrumental]" else pre_t
            if win_frames - rel_fb >= 25:
                post_p = out_dir / "_inp_post_tmp.wav"
                sf.write(str(post_p), raw_win[:, rel_fb * SAMPLES_PER_FRAME_25HZ :].T, SAMPLE_RATE)
                post_t = transcribe_vocal_lyrics_sections(post_p, device_str="cuda")
                post_p.unlink(missing_ok=True)
                post_lyr = "" if post_t == "[Instrumental]" else post_t

            v_prof_inp = VoiceBankV2(root_dir=getattr(args, "voicebank_dir", None)).resolve_or_enroll(args.voice, device="cpu") if getattr(args, "voice", None) else None
            inp_cap = _text_or_file(args.prompt) or "Studio music section"
            if v_prof_inp is not None and "vocal" not in inp_cap.lower() and "voice" not in inp_cap.lower():
                inp_cap = f"{inp_cap.rstrip('. ')}. {v_prof_inp.ace_vocal_prompt}"

            clean_new_lines = [ln.strip() for ln in (new_lyr or "").splitlines() if ln.strip() and not (ln.strip().startswith("[") and ln.strip().endswith("]"))]
            seamless_new_lyr = "\n".join(clean_new_lines) if clean_new_lines else new_lyr
            cand_spans: list[list[int]] = []
            if seamless_new_lyr and seamless_new_lyr != "[Instrumental]" and rel_fa >= 4:
                dsp_m = _estimate_key_bpm_timesig_dsp(raw_win, sr=SAMPLE_RATE)
                lm_sess_dir = out_dir / "_inp_lm_sessions"
                lm_sess_dir.mkdir(parents=True, exist_ok=True)
                lm_lyrics = (f"{pre_lyr.rstrip()}\n{seamless_new_lyr}" if pre_lyr else f"[Verse]\n{seamless_new_lyr}").strip()
                n_lm_cands = max(1, k_cands)
                lm_branches = []
                for ki in range(n_lm_cands):
                    b_in = Session.fork_external(
                        lm_sess_dir,
                        pcm=raw_win[:, : rel_fa * SAMPLES_PER_FRAME_25HZ].T,
                        latent=z_ctx[:rel_fa].cpu().numpy(),
                        music_tokens=base_tokens[:rel_fa],
                        caption=inp_cap,
                        lyrics=lm_lyrics,
                        bpm=dsp_m["bpm"],
                        keyscale=dsp_m["keyscale"],
                        timesignature=dsp_m["timesignature"],
                        extend_seconds=(span_len / 25.0) + 3.0,
                        seed=int(args.seed) + ki * 37,
                        options={"music": False, "streaming": True},
                    )
                    lm_branches.append(b_in)
                gc.collect()
                torch.cuda.empty_cache()
                run_fork_pipeline_sessions(lm_branches, out_dir / "_inp_lm_logs", enable_refiner=False)
                shutil.rmtree(out_dir / "_inp_lm_logs", ignore_errors=True)
                for b_in in lm_branches:
                    mt = b_in.state.get("music_tokens", [])
                    gen_sp = mt[rel_fa : rel_fa + span_len]
                    if len(gen_sp) >= max(4, span_len // 2):
                        if len(gen_sp) < span_len:
                            gen_sp = gen_sp + base_tokens[rel_fa + len(gen_sp) : rel_fb]
                        cand_spans.append(gen_sp[:span_len])
                shutil.rmtree(lm_sess_dir, ignore_errors=True)

            if not cand_spans:
                cand_spans = [base_tokens[rel_fa:rel_fb]]

            best_k, winning_span, suffix_scores = select_best_of_k_suffix_inpaint(
                prefix_tokens=base_tokens[:rel_fa],
                candidate_spans=cand_spans,
                suffix_tokens=base_tokens[rel_fb : rel_fb + 64],
                expected_span_len=span_len,
            )
            inpainted_tokens = base_tokens[:rel_fa] + winning_span + base_tokens[rel_fb:]
            inpaint_mask = [False] * rel_fa + [True] * span_len + [False] * (len(inpainted_tokens) - rel_fb)

            gc.collect()
            torch.cuda.empty_cache()
            dit = AceMusicFlashDiT(models_root() / "dit", device=dev)

            vocal_ref_h = None
            if v_prof_inp is not None and voice_mode in ("native_dit", "hybrid"):
                vocal_ref_h = dit.resolve_vocal_reference(
                    vocal_ref_safetensors=v_prof_inp.vocalref_safetensors,
                    vocal_adapter_dir=_resolve_vocal_adapter_dir(),
                    lora_scale=1.0,
                )

            full_win_lyrics = "\n".join(x for x in (pre_lyr.rstrip(), seamless_new_lyr or "[Instrumental]", post_lyr.lstrip()) if x).strip() or "[Instrumental]"
            cond = {"caption": inp_cap, "lyrics": full_win_lyrics, "duration_seconds": win_ns / SAMPLE_RATE, "vocal_language": "en"}
            z_out, _ = dit.generate(
                inpainted_tokens,
                cond,
                z_ctx[: max(1, rel_fa)],
                seed=args.seed + best_k,
                redo=0,
                steps=args.steps,
                scale=min(float(args.cfg_scale), 1.5),
                sampler="midpoint",
                full_context=True,
                inpaint_mask=inpaint_mask,
                context_latents=z_ctx,
                vocal_ref_h=vocal_ref_h,
            )
            del dit
            gc.collect()
            torch.cuda.empty_cache()
            if enable_refiner:
                ref_mod, _ = lazy_load_universal_refiner(device=dev)
                if ref_mod is None:
                    raise FileNotFoundError(
                        "--refiner requested, but spec_refiner_4096.safetensors is missing; run `python -m acemusic.studio.cli download`."
                    )
            flash_dec = AceMusicFlashAudioDecoder(models_root() / "decoder", dev)
            win_wav_cand = flash_dec.decode(z_out).T.contiguous().cpu().numpy()[:, :win_ns]
            del flash_dec
            if enable_refiner and ref_mod is not None:
                win_wav_cand = ref_mod.refine_waveform(torch.from_numpy(win_wav_cand).to(dev)).cpu().numpy()[:, :win_ns]
                del ref_mod
            gc.collect()
            torch.cuda.empty_cache()

            if v_prof_inp is not None and voice_mode in ("svc_3stem", "hybrid"):
                span_wav = out_dir / "_inp_span_raw_48k.flac"
                sf.write(str(span_wav), np.clip(win_wav_cand.T, -0.995, 0.995), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                svc_span_out, _ = _run_svc_3stem_cover(span_wav, v_prof_inp, out_dir / "_inp_svc", pitch_mode="auto_octave")
                span_wav.unlink(missing_ok=True)
                if svc_span_out is not None and svc_span_out.is_file():
                    w_conv = decode_audio_48k_stereo(svc_span_out)[:, :win_ns]
                    s_rel0 = rel_fa * SAMPLES_PER_FRAME_25HZ
                    s_rel1 = min(win_ns, rel_fb * SAMPLES_PER_FRAME_25HZ)
                    r_ctx = float(np.sqrt(np.mean(raw_win[:, : max(SAMPLE_RATE, s_rel0)] ** 2) + 1e-12))
                    r_cnv = float(np.sqrt(np.mean(w_conv[:, s_rel0:s_rel1] ** 2) + 1e-12))
                    w_conv = w_conv * min(1.6, max(0.6, r_ctx / max(r_cnv, 1e-5)))
                    win_wav_cand[:, : w_conv.shape[-1]] = w_conv
                shutil.rmtree(out_dir / "_inp_svc", ignore_errors=True)

            wav_candidate = wav_orig.copy()
            copy_len = min(win_wav_cand.shape[-1], wav_candidate.shape[-1] - win_s0)
            wav_candidate[:, win_s0 : win_s0 + copy_len] = win_wav_cand[:, :copy_len]
    else:
        raise RuntimeError(
            "Inpainting without `--replacement-audio` requires a CUDA GPU and installed ACE-Music-V1-Flash weights "
            f"in {models_root() / 'dit'}. Run `python -m acemusic.studio.cli doctor`."
        )

    # 3. Sample-exact 25 ms raised-cosine waveform splice (bit-exact 0.0 diff outside [t_a-0.025, t_b+0.025]!)
    fade_s = float(getattr(args, "splice_ms", 25.0)) / 1000.0
    wav_spliced = surgical_raised_cosine_splice_48k(wav_orig, wav_candidate, start_sec=t_a, end_sec=t_b, sr=SAMPLE_RATE, fade_sec=fade_s)

    i_left = max(0, int(math.ceil((t_a - fade_s) * SAMPLE_RATE)))
    i_right = min(wav_orig.shape[-1], int(math.floor((t_b + fade_s) * SAMPLE_RATE)))
    outside_orig = np.concatenate([wav_orig[:, :i_left], wav_orig[:, i_right:]], axis=-1)
    outside_spliced = np.concatenate([wav_spliced[:, :i_left], wav_spliced[:, i_right:]], axis=-1)
    max_outside_diff = float(np.max(np.abs(outside_orig - outside_spliced))) if outside_orig.size else 0.0
    outside_sisdr = float("inf") if max_outside_diff == 0.0 else compute_si_sdr_np(outside_spliced, outside_orig)

    dst_exact_wav = out_dir / "inpainted_sample_exact_48k.wav"
    sf.write(str(dst_exact_wav), wav_spliced.T, SAMPLE_RATE, subtype="FLOAT")
    dst_flac = out_dir / "inpainted_master_24bit_48k.flac"
    dst_mp3 = out_dir / "inpainted_master_320k.mp3"
    sf.write(str(dst_flac), np.clip(wav_spliced.T, -0.999, 0.999), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(dst_flac), "-b:a", "320k", str(dst_mp3)], check=True)

    # Export focused [t_a - 6s .. t_b + 6s] excerpt with LOCKED linear gain so outside regions stay bit-exact!
    ex_t0 = max(0.0, t_a - 6.0)
    ex_t1 = min(total_sec, t_b + 6.0)
    ex_i0, ex_i1 = int(round(ex_t0 * SAMPLE_RATE)), int(round(ex_t1 * SAMPLE_RATE))
    orig_excerpt_flac = out_dir / "excerpt_before_inpaint.flac"
    orig_excerpt_mp3 = out_dir / "excerpt_before_inpaint.mp3"
    inp_excerpt_flac = out_dir / "excerpt_after_inpaint.flac"
    inp_excerpt_mp3 = out_dir / "excerpt_after_inpaint.mp3"
    ex_orig = wav_orig[:, ex_i0:ex_i1]
    ex_spl = wav_spliced[:, ex_i0:ex_i1]
    import pyloudnorm as pyln

    ex_meter = pyln.Meter(SAMPLE_RATE)
    ex_lufs = float(ex_meter.integrated_loudness(ex_orig.T)) if ex_orig.shape[-1] >= int(0.45 * SAMPLE_RATE) else -14.0
    ex_gain = 10.0 ** (np.clip(-14.0 - (ex_lufs if math.isfinite(ex_lufs) and ex_lufs > -60.0 else -14.0), -12.0, 12.0) / 20.0)
    ex_peak = max(float(np.max(np.abs(ex_orig))) * ex_gain, float(np.max(np.abs(ex_spl))) * ex_gain, 1e-8)
    if ex_peak > 0.88:
        ex_gain *= 0.88 / ex_peak
    sf.write(str(orig_excerpt_flac), np.clip((ex_orig * ex_gain).T, -0.999, 0.999).astype(np.float32), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
    sf.write(str(inp_excerpt_flac), np.clip((ex_spl * ex_gain).T, -0.999, 0.999).astype(np.float32), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(orig_excerpt_flac), "-b:a", "320k", str(orig_excerpt_mp3)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(inp_excerpt_flac), "-b:a", "320k", str(inp_excerpt_mp3)], check=True)

    report = {
        "source": str(src_path),
        "start_sec": t_a,
        "end_sec": t_b,
        "excerpt_window_sec": [round(ex_t0, 2), round(ex_t1, 2)],
        "edit_offset_in_excerpt_sec": [round(t_a - ex_t0, 2), round(t_b - ex_t0, 2)],
        "tokenizer_backend": tok_backend_used,
        "splice_fade_ms": round(fade_s * 1000.0, 2),
        "best_of_k": k_cands,
        "winning_candidate_idx": best_k,
        "suffix_scores": suffix_scores,
        "outside_max_abs_diff": max_outside_diff,
        "outside_sisdr_db": "+inf" if math.isinf(outside_sisdr) else round(outside_sisdr, 2),
        "outputs": {
            "sample_exact_wav": str(dst_exact_wav),
            "master_flac": str(dst_flac),
            "excerpt_before_flac": str(orig_excerpt_flac),
            "excerpt_before_mp3": str(orig_excerpt_mp3),
            "excerpt_after_flac": str(inp_excerpt_flac),
            "excerpt_after_mp3": str(inp_excerpt_mp3),
        },
    }
    (out_dir / "inpaint_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_extend_workflow(args: argparse.Namespace) -> dict[str, Any]:
    """Sliding-Context Windowed Streaming Continuation (`Session.fork_external` -> `Pipeline.render_window`).

    - Cuts into live playing music BEFORE any fade-out tail (unless `--cut-sec` is explicitly provided).
    - Feeds a `<= 48.0s` active sliding-context window into `Session.fork_external` (`streaming=True`,
      natural `<|im_end|>`) so long 3-4 minute songs never exhaust lyrics or emit post-EOS static noise!
    - Applies `3-Stem YingMusic-SVC` on the newly composed section when `--voice` is set, then splices onto
      the full original song at `cut_samples` with a `35 ms` raised-cosine crossfade.
    """
    from ..session import Session

    raw_out = getattr(args, "out_dir", None)
    if not raw_out:
        slug = re.sub(r"[^a-z0-9]+", "_", f"{args.voice or 'cover'}_{Path(str(args.source)).stem}".lower()).strip("_")[:28]
        out_dir = (outputs_root() / f"cover_{int(time.time())}_{slug}").resolve()
    else:
        out_dir = Path(raw_out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(args.source).expanduser().resolve()
    wav_src = decode_audio_48k_stereo(src_path)
    src_dur = round(wav_src.shape[-1] / float(SAMPLE_RATE), 2)
    extra_sec = float(args.extend_sec)
    enable_refiner = bool(getattr(args, "refiner", False))
    voice_mode = str(getattr(args, "voice_mode", "svc_3stem") or "svc_3stem").lower()

    use_cuda = torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
    sess_root = out_dir / "_sessions"
    sess_root.mkdir(parents=True, exist_ok=True)

    dsp_meta = _estimate_key_bpm_timesig_dsp(wav_src, sr=SAMPLE_RATE)

    # Locate active musical cut-point BEFORE any final outro fade-out so the continuation starts from full energy!
    explicit_cut = getattr(args, "cut_sec", None)
    if explicit_cut is not None and float(explicit_cut) > 0:
        cut_sec = min(src_dur, max(2.0, float(explicit_cut)))
    elif src_dur > 24.0:
        hop = SAMPLE_RATE  # 1.0s blocks
        n_blocks = wav_src.shape[-1] // hop
        block_db = [
            20.0 * math.log10(float(np.sqrt(np.mean(wav_src[:, b * hop : (b + 1) * hop] ** 2) + 1e-16)))
            for b in range(n_blocks)
        ]
        ref_db = float(np.percentile(block_db[: max(4, n_blocks - 4)], 75)) if len(block_db) >= 6 else -18.0
        min_active_db = max(-19.5, ref_db - 2.2)
        max_back_blocks = min(46, max(4, int(src_dur * 0.28)))
        cut_b = min(n_blocks, max(12, n_blocks - 16)) if src_dur > 48.0 else n_blocks
        while cut_b > max(8, n_blocks - max_back_blocks) and block_db[cut_b - 1] < min_active_db:
            cut_b -= 1
        cut_sec = float(cut_b)
    else:
        cut_sec = src_dur

    trim_tail_sec = max(0.0, src_dur - cut_sec)
    cut_samples_full = min(wav_src.shape[-1], int(round(cut_sec * SAMPLE_RATE)) // SAMPLES_PER_FRAME_25HZ * SAMPLES_PER_FRAME_25HZ)
    cut_sec = round(cut_samples_full / float(SAMPLE_RATE), 2)

    # Extract <= 48.0s active musical sliding context ending at cut_samples_full
    max_ctx_samples = int(48.0 * SAMPLE_RATE) // SAMPLES_PER_FRAME_25HZ * SAMPLES_PER_FRAME_25HZ
    ctx_start_sample = max(0, cut_samples_full - max_ctx_samples)
    wav_ctx = wav_src[:, ctx_start_sample:cut_samples_full]
    ctx_flac = sess_root / "_sliding_context_48k.flac"
    sf.write(str(ctx_flac), wav_ctx.T, SAMPLE_RATE, format="FLAC", subtype="PCM_24")

    v_prof = None
    ext_caption = _text_or_file(args.prompt) or "Seamless studio continuation"
    ext_opts: dict[str, Any] = {
        "streaming": True,
        "enable_refiner": enable_refiner,
        "sampler": "midpoint",
        "steps": 32,
        "shift": 0.65,
        "cfg_scale": 1.6,
    }
    if getattr(args, "voice", None):
        v_prof = VoiceBankV2(root_dir=getattr(args, "voicebank_dir", None)).resolve_or_enroll(args.voice, device="cpu")
        if "vocal" not in ext_caption.lower() and "voice" not in ext_caption.lower():
            ext_caption = f"{ext_caption.rstrip('. ')}. {v_prof.ace_vocal_prompt}"
        if voice_mode in ("native_dit", "hybrid"):
            ext_opts["vocal_ref_safetensors"] = v_prof.vocalref_safetensors
            if adap_dir := _resolve_vocal_adapter_dir():
                ext_opts["vocal_adapter_dir"] = adap_dir

    # Target net new audio = extra_sec + trim_tail_sec (+6s natural cadence headroom)
    req_extend_sec = extra_sec + trim_tail_sec + 6.0

    lease_ctx = GPULease(holder="acemusic-extend") if use_cuda else _null_ctx()
    fork_session_id = None
    rendered_via_pipeline = False
    svc_applied_on_tail = False
    wav_ext: np.ndarray | None = None

    try:
        with lease_ctx:
            user_ext_lyr = _text_or_file(args.lyrics)
            if use_cuda and user_ext_lyr and user_ext_lyr != "[Instrumental]":
                from .cover_pipeline import transcribe_vocal_lyrics_sections

                ctx_lyr = transcribe_vocal_lyrics_sections(ctx_flac, device_str="cuda")
                if ctx_lyr and ctx_lyr != "[Instrumental]":
                    ctx_lyr = ctx_lyr.replace("[Outro]", "[Verse]").replace("[End]", "[Verse]")
                    eff_ext_lyrics = f"{ctx_lyr}\n\n{user_ext_lyr}"
                else:
                    eff_ext_lyrics = user_ext_lyr
            else:
                eff_ext_lyrics = user_ext_lyr or "[Instrumental]"

            n_ext_cands = 3 if (use_cuda and (models_root() / "dit" / "weights.safetensors").is_file()) else 1
            base_branch = Session.fork_external(
                sess_root,
                audio_path=ctx_flac,
                caption=ext_caption,
                lyrics=eff_ext_lyrics,
                bpm=dsp_meta["bpm"],
                keyscale=v_prof.recommended_keyscale if (v_prof is not None and voice_mode == "native_dit") else dsp_meta["keyscale"],
                timesignature=dsp_meta["timesignature"],
                extend_seconds=req_extend_sec,
                seed=int(args.seed),
                options=ext_opts,
            )
            ext_branches = [base_branch]
            if n_ext_cands > 1:
                shared_pcm = wav_ctx.T
                shared_lat = base_branch.timeline.latent.copy()
                shared_toks = list(base_branch.state["music_tokens"])
                for bi in range(1, n_ext_cands):
                    ext_branches.append(
                        Session.fork_external(
                            sess_root,
                            pcm=shared_pcm,
                            latent=shared_lat,
                            music_tokens=shared_toks,
                            caption=ext_caption,
                            lyrics=eff_ext_lyrics,
                            bpm=dsp_meta["bpm"],
                            keyscale=v_prof.recommended_keyscale if (v_prof is not None and voice_mode == "native_dit") else dsp_meta["keyscale"],
                            timesignature=dsp_meta["timesignature"],
                            extend_seconds=req_extend_sec,
                            seed=int(args.seed) + bi * 23,
                            options=ext_opts,
                        )
                    )
            branch = ext_branches[0]
            fork_session_id = branch.id
            ctx_cut_samples = int(len(branch.timeline.latent) * SAMPLES_PER_FRAME_25HZ)
            orig_cut_samples = ctx_start_sample + ctx_cut_samples

            if use_cuda and (models_root() / "dit" / "weights.safetensors").is_file():
                import gc

                gc.collect()
                torch.cuda.empty_cache()
                run_fork_pipeline_sessions(ext_branches, out_dir / "_logs", enable_refiner=enable_refiner)
                min_goal_samples = int(round((extra_sec + trim_tail_sec) * 0.78 * SAMPLE_RATE))
                best_b = None
                best_score = -1e9
                for b_cand in ext_branches:
                    if b_cand.status == "complete" and b_cand.pcm.is_file() and b_cand.pcm.stat().st_size > (ctx_cut_samples + SAMPLE_RATE * 2) * 8:
                        n_tot = b_cand.pcm.stat().st_size // 8
                        gen_n = n_tot - ctx_cut_samples
                        pcm_c = np.memmap(b_cand.pcm, dtype="<f4", mode="r", shape=(n_tot, 2))
                        tail_m = np.asarray(pcm_c[ctx_cut_samples : min(n_tot, ctx_cut_samples + 16 * SAMPLE_RATE), 0], dtype=np.float32)
                        del pcm_c
                        spec = np.abs(np.fft.rfft(tail_m)) + 1e-12
                        hf_pct = 100.0 * float(np.sum(spec[int(len(spec) * 6000 / 24000) :] ** 2) / np.sum(spec ** 2))
                        if hf_pct > 12.0:
                            continue
                        dur_pen = 0.0 if gen_n >= min_goal_samples else -10.0 * ((min_goal_samples - gen_n) / float(SAMPLE_RATE))
                        sc = dur_pen - 0.15 * abs(gen_n / float(SAMPLE_RATE) - req_extend_sec) - 0.2 * hf_pct
                        if sc > best_score:
                            best_score = sc
                            best_b = b_cand
                if best_b is not None:
                    branch = best_b
                    fork_session_id = branch.id
                if branch.status == "complete" and branch.pcm.is_file() and branch.pcm.stat().st_size > (ctx_cut_samples + SAMPLE_RATE * 2) * 8:
                    pcm_branch = np.fromfile(branch.pcm, dtype="<f4").reshape(-1, 2).T.copy()
                    if v_prof is not None and voice_mode in ("svc_3stem", "hybrid"):
                        pad_pre = min(ctx_cut_samples, 6 * SAMPLE_RATE)
                        tail_raw = pcm_branch[:, ctx_cut_samples - pad_pre :]
                        tail_in_flac = out_dir / "_ext_tail_raw_48k.flac"
                        try:
                            sf.write(str(tail_in_flac), np.clip(tail_raw.T, -0.995, 0.995), SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                            svc_tail_out, _ = _run_svc_3stem_cover(tail_in_flac, v_prof, out_dir / "_ext_svc", pitch_mode="auto_octave")
                        finally:
                            tail_in_flac.unlink(missing_ok=True)
                        if svc_tail_out is not None and svc_tail_out.is_file():
                            w_tail_svc = decode_audio_48k_stereo(svc_tail_out)
                            r_pre_orig = float(np.sqrt(np.mean(wav_src[:, max(0, orig_cut_samples - 12 * SAMPLE_RATE) : orig_cut_samples] ** 2) + 1e-12))
                            tail_post = w_tail_svc[:, pad_pre : min(w_tail_svc.shape[-1], pad_pre + 16 * SAMPLE_RATE)]
                            r_post_svc = float(np.sqrt(np.mean((tail_post if tail_post.shape[-1] >= SAMPLE_RATE else w_tail_svc) ** 2) + 1e-12))
                            w_tail_svc = w_tail_svc * min(1.8, max(0.45, r_pre_orig / max(r_post_svc, 1e-5)))
                            pcm_branch = np.concatenate([pcm_branch[:, : ctx_cut_samples - pad_pre], w_tail_svc], axis=-1)
                            svc_applied_on_tail = True
                        shutil.rmtree(out_dir / "_ext_svc", ignore_errors=True)

                    valley_offset = 0
                    search_back = min(int(1.2 * SAMPLE_RATE), max(0, orig_cut_samples - SAMPLE_RATE * 2), max(0, ctx_cut_samples - SAMPLE_RATE * 2))
                    if search_back >= int(0.2 * SAMPLE_RATE):
                        hop_v = int(0.02 * SAMPLE_RATE)
                        win_v = int(0.06 * SAMPLE_RATE)
                        best_e = 1e9
                        for off in range(-search_back, 0, hop_v):
                            s_orig = wav_src[:, orig_cut_samples + off - win_v : orig_cut_samples + off]
                            s_br = pcm_branch[:, ctx_cut_samples + off - win_v : ctx_cut_samples + off]
                            e = float(np.mean(s_orig ** 2) + np.mean(s_br ** 2))
                            if e < best_e:
                                best_e = e
                                valley_offset = off
                    c_orig = orig_cut_samples + valley_offset
                    c_br = ctx_cut_samples + valley_offset
                    fade = min(int(0.38 * SAMPLE_RATE), c_orig // 4, (pcm_branch.shape[-1] - c_br) // 4)
                    if fade > 0:
                        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade, dtype=np.float32)))
                        seam = (1.0 - w)[None, :] * wav_src[:, c_orig - fade : c_orig] + w[None, :] * pcm_branch[:, c_br - fade : c_br]
                        wav_ext = np.concatenate([wav_src[:, : c_orig - fade], seam, pcm_branch[:, c_br:]], axis=-1)
                    else:
                        wav_ext = np.concatenate([wav_src[:, :c_orig], pcm_branch[:, c_br:]], axis=-1)
                    rendered_via_pipeline = True
                else:
                    raise RuntimeError("External continuation failed: no branch produced valid continuation audio.")
            else:
                raise RuntimeError(
                    "External continuation (`extend`) requires a CUDA GPU and ACE-Music-V1-Flash weights; "
                    "run `python -m acemusic.studio.cli doctor`."
                )
    finally:
        shutil.rmtree(out_dir / "_logs", ignore_errors=True)
        shutil.rmtree(out_dir / "_ext_svc", ignore_errors=True)
        ctx_flac.unlink(missing_ok=True)
        shutil.rmtree(sess_root, ignore_errors=True)
    dst_flac = out_dir / "extended_master_24bit_48k.flac"
    dst_mp3 = out_dir / "extended_master_320k.mp3"
    lufs_info = export_lufs14_24bit_flac(wav_ext, dst_flac, dst_mp3)

    # Export focused [-12s .. +33s] seam preview clip so listeners hear the exact continuation seam immediately!
    seam_p0 = max(0, cut_samples_full - int(12.0 * SAMPLE_RATE))
    seam_p1 = min(wav_ext.shape[-1], cut_samples_full + int(35.0 * SAMPLE_RATE))
    seam_flac = out_dir / "seam_preview_45s.flac"
    seam_mp3 = out_dir / "seam_preview_45s.mp3"
    export_lufs14_24bit_flac(wav_ext[:, seam_p0:seam_p1], seam_flac, seam_mp3)

    report = {
        "source": str(src_path),
        "source_duration_sec": src_dur,
        "cut_sec": cut_sec,
        "sliding_context_sec": round((cut_samples_full - ctx_start_sample) / float(SAMPLE_RATE), 2),
        "extend_sec": extra_sec,
        "total_duration_sec": round(wav_ext.shape[-1] / float(SAMPLE_RATE), 2),
        "seam_offset_in_preview_sec": round((cut_samples_full - seam_p0) / float(SAMPLE_RATE), 2),
        "used_session_fork_external": True,
        "rendered_via_pipeline": rendered_via_pipeline,
        "svc_applied_on_tail": svc_applied_on_tail,
        "fork_session_id": fork_session_id,
        "mastering": lufs_info,
        "outputs": {
            "flac": str(dst_flac),
            "mp3": str(dst_mp3),
            "seam_preview_flac": str(seam_flac),
            "seam_preview_mp3": str(seam_mp3),
        },
    }
    (out_dir / "extend_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _add_common_gen_args(p: argparse.ArgumentParser, prompt_required: bool = True) -> None:
    p.add_argument("--prompt", required=prompt_required, default="Studio music production", help="Style & instrumentation caption")
    p.add_argument("--lyrics", default="", help="Lyrics / section tags (or path to .txt file)")
    p.add_argument("--instrumental", action="store_true")
    p.add_argument("--voice", default=None, help="Enrolled VoiceBankV2 voice name, WAV/MP3/FLAC, or clip folder")
    p.add_argument("--voice-ref", default=None, help="Legacy alias for --voice")
    p.add_argument("--voice-mode", choices=("svc_3stem",), default="svc_3stem", help="Post-generation stem vocal conversion pipeline")
    p.add_argument("--pitch-mode", choices=("auto_comfort", "smart_deadzone", "auto_octave", "sweetspot_key", "manual"), default="auto_comfort", help="Pitch alignment strategy")
    p.add_argument("--svc-variant", choices=("auto", "rvc_v2"), default="rvc_v2")
    p.add_argument("--harmony-mode", choices=("auto", "converted_doubles", "original_harmonies", "lead_only"), default="auto")
    p.add_argument("--lead-gain-db", type=float, default=0.0, help="Vocal mix trim relative to studio vocal target (dB)")
    p.add_argument("--semitone-shift", type=int, default=0, help="Additional manual semitone offset (default 0)")
    p.add_argument("--refiner", action=argparse.BooleanOptionalAction, default=False, help="Enable optional SpecRefiner-4096 upper-band pass (default: off)")
    p.add_argument("--beat-ref", default=None, help="Optional beat/style reference audio file")
    p.add_argument("--bpm", type=int, default=None)
    p.add_argument("--keyscale", default=None, help="Override musical keyscale (auto-locked from --voice tessitura if omitted)")
    p.add_argument("--duration", type=int, default=None, help="Optional duration in seconds (default: None = full uncapped song)")
    p.add_argument("--candidates", type=int, default=3)
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--cfg-scale", type=float, default=1.65)
    p.add_argument("--existing-mix", default=None, help="Run Studio voice/mastering on an existing audio file")
    p.add_argument("--voicebank-dir", default=None, help="Optional custom VoiceBankV2 directory")
    p.add_argument("--out-dir", default=None, help="Output directory for FLAC, MP3, and JSON report (auto-created if omitted)")


def build_studio_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="acemusic studio", description="ACE Music Studio CLI.")
    sub = ap.add_subparsers(dest="subcommand")

    # 0a. download
    p_dl = sub.add_parser("download", help=f"Download Studio weights & configs from Hugging Face ({STUDIO_HF_REPO})")
    p_dl.add_argument("--repo-id", default=STUDIO_HF_REPO, help="Hugging Face model repository ID")
    p_dl.add_argument("--revision", default=None, help="Optional git commit hash or tag to pin")
    p_dl.add_argument("--with-rvc-base", action="store_true", help="Also pre-download 48 kHz RVC v2 base assets (ContentVec, RMVPE, f0G48k)")
    p_dl.add_argument(
        "--with-tokenizer-backbones",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also pre-download MuQ and Whisper-large-v3 backbones for AceSemanticTokenizerV2 (default: enabled)",
    )

    # 0b. doctor
    p_doc = sub.add_parser("doctor", help="Inspect Studio & upstream weight paths and verify checkpoint integrity")
    p_doc.add_argument("--strict-load", action="store_true", help="Instantiate and strict-load all Studio checkpoints on CPU")

    # 1. enroll
    p_enr = sub.add_parser("enroll", help="Enroll single clip or multi-shot folder + .srt/.vtt/.txt into VoiceBankV2")
    p_enr.add_argument("--source", default=None, help="Audio file or folder of 1..50 character clips")
    p_enr.add_argument("--voice-name", default=None, help="Profile name in VoiceBankV2")
    p_enr.add_argument("--subtitles", default=None, help="Optional .srt / .vtt / .json / .txt subtitle path")
    p_enr.add_argument("--delivery-mode", choices=("auto", "spoken", "sung"), default="auto")
    p_enr.add_argument("--scale-mode", choices=("auto", "minor", "major"), default="auto")
    p_enr.add_argument("--train-rvc", action=argparse.BooleanOptionalAction, default=True, help="Train 48 kHz RVC v2 voice automatically")
    p_enr.add_argument("--force", action="store_true", help="Force RVC v2 retraining even when a cached model exists")
    p_enr.add_argument("--voicebank-dir", default=None)
    p_enr.add_argument("--list", action="store_true", help="List enrolled VoiceBankV2 profiles")

    # 1b. train-voice (Dedicated 48 kHz RVC v2 + FAISS index)
    p_trv = sub.add_parser("train-voice", help="Train dedicated 48 kHz RVC v2 character model + FAISS index (~2-3m)")
    p_trv.add_argument("--voice", required=True, help="Enrolled VoiceBankV2 voice name or audio file/folder")
    p_trv.add_argument("--steps", type=int, default=550)
    p_trv.add_argument("--force", action="store_true")
    p_trv.add_argument("--voicebank-dir", default=None)

    # 1c. analyze (Step 1 of Staged Studio Loop)
    p_ana = sub.add_parser("analyze", help="Analyze song vs voice range & output recommended presets (<2s cached)")
    p_ana.add_argument("--source", required=True, help="Local audio file (WAV/FLAC/MP3)")
    p_ana.add_argument("--voice", required=True, help="Target VoiceBankV2 voice name or file")
    p_ana.add_argument("--voicebank-dir", default=None)

    # 1d. audition (Step 2 of Staged Studio Loop: 18s Chorus Preview)
    p_aud = sub.add_parser("audition", help="Render 2-3 fast 18-second Chorus Audition takes (~6s) before full render")
    p_aud.add_argument("--source", required=True, help="Local audio file (WAV/FLAC/MP3)")
    p_aud.add_argument("--voice", required=True, help="Target VoiceBankV2 voice name or file")
    p_aud.add_argument("--start-sec", type=float, default=None, help="Optional chorus start timestamp (auto-detected if omitted)")
    p_aud.add_argument("--duration-sec", type=float, default=18.0)
    p_aud.add_argument("--voicebank-dir", default=None)
    p_aud.add_argument("--out-dir", required=True)

    # 1e. mix (Step 3 Live <0.25s Stem Mixer)
    p_mix = sub.add_parser("mix", help="Re-mix cached stems (<0.25s CPU, zero GPU wait): vocal volume, harmonies, reverb, compression")
    p_mix.add_argument("--project-dir", required=True, help="Output directory of a rendered cover/song containing _mix_cache")
    p_mix.add_argument("--harmony-mode", choices=("auto", "converted_doubles", "original_harmonies", "lead_only"), default="auto")
    p_mix.add_argument("--lead-gain-db", type=float, default=0.0)
    p_mix.add_argument("--reverb-wet-db", type=float, default=-18.0)
    p_mix.add_argument("--comp-amount", type=float, default=0.65)
    p_mix.add_argument("--duck-db", type=float, default=1.8)

    # 1f. reroll (Step 3 Surgical 3s Vocal Glitch Fixer)
    p_rr = sub.add_parser("reroll", help="Re-convert ONLY [start_sec..end_sec] of the vocal stem (~3s) to fix a glitchy bar")
    p_rr.add_argument("--project-dir", required=True)
    p_rr.add_argument("--start-sec", type=float, required=True)
    p_rr.add_argument("--end-sec", type=float, required=True)
    p_rr.add_argument("--svc-variant", choices=("rvc_v2", "ying_blend", "ying_zeroshot"), default="rvc_v2")
    p_rr.add_argument("--extra-semitone-shift", type=int, default=0)
    p_rr.add_argument("--voicebank-dir", default=None)

    # 2. generate
    p_gen = sub.add_parser("generate", help="Full-song generation (-14 LUFS 24-bit FLAC, 3-Stem SVC default)")
    _add_common_gen_args(p_gen, prompt_required=True)

    # 3. cover
    p_cov = sub.add_parser("cover", help="Multi-Mode Local Song-to-Song Remix / Cover (local audio file only)")
    p_cov.add_argument("--source", required=True, help="Local input audio file (WAV/FLAC/MP3)")
    p_cov.add_argument(
        "--mode",
        choices=("stem_svc", "sweetspot_key", "ace_reimagine", "faithful_remix", "faithful", "reimagine"),
        default="stem_svc",
        help="Cover method: stem_svc (exact original instrumental), sweetspot_key (key-matched), ace_reimagine, or faithful_remix",
    )
    p_cov.add_argument("--voice", default=None, help="Target VoiceBankV2 voice name or audio file/folder")
    p_cov.add_argument("--voice-mode", choices=("svc_3stem",), default="svc_3stem")
    p_cov.add_argument("--pitch-mode", choices=("smart_deadzone", "auto_octave", "auto_comfort", "sweetspot_key", "manual"), default="smart_deadzone")
    p_cov.add_argument("--svc-variant", choices=("auto", "rvc_v2", "ying_blend", "ying_zeroshot", "finetuned", "zeroshot", "best_of_both"), default="auto")
    p_cov.add_argument("--harmony-mode", choices=("auto", "converted_doubles", "original_harmonies", "lead_only"), default="auto")
    p_cov.add_argument("--lead-gain-db", type=float, default=0.0)
    p_cov.add_argument("--semitone-shift", type=int, default=0)
    p_cov.add_argument("--refiner", action=argparse.BooleanOptionalAction, default=False)
    p_cov.add_argument("--prompt", default="High-fidelity studio cover")
    p_cov.add_argument("--lyrics", default="")
    p_cov.add_argument("--strength", type=float, default=0.72, help="FlowEdit t_max trajectory edit depth (0..1)")
    p_cov.add_argument("--fireflow-inversion", action="store_true", help="Enable 8-step FireFlow midpoint inversion lock")
    p_cov.add_argument("--candidates", type=int, default=3)
    p_cov.add_argument("--steps", type=int, default=48)
    p_cov.add_argument("--cfg-scale", type=float, default=1.65)
    p_cov.add_argument("--seed", type=int, default=202612)
    p_cov.add_argument("--voicebank-dir", default=None)
    p_cov.add_argument("--out-dir", default=None)

    # 4. inpaint
    p_inp = sub.add_parser("inpaint", help="Surgical mid-song [t_a, t_b] lyric/section replacement (Best-of-8 + 25ms splice)")
    p_inp.add_argument("--source", required=True, help="Original song WAV/FLAC/MP3")
    p_inp.add_argument("--start-sec", type=float, required=True, help="Inpaint start timestamp t_a (seconds)")
    p_inp.add_argument("--end-sec", type=float, required=True, help="Inpaint end timestamp t_b (seconds)")
    p_inp.add_argument("--prompt", default="Studio section replacement")
    p_inp.add_argument("--lyrics", default="", help="Replacement lyrics / section tag")
    p_inp.add_argument("--voice", default=None, help="Optional VoiceBankV2 voice for inpainted section")
    p_inp.add_argument("--voice-mode", choices=("svc_3stem",), default="svc_3stem")
    p_inp.add_argument("--refiner", action=argparse.BooleanOptionalAction, default=False)
    p_inp.add_argument("--best-of-k", type=int, default=8, help="Suffix-bridged candidate count K (default 8)")
    p_inp.add_argument("--splice-ms", type=float, default=25.0, help="Raised-cosine splice half-window (ms)")
    p_inp.add_argument("--replacement-audio", default=None, help="Optional pre-rendered replacement WAV")
    p_inp.add_argument("--steps", type=int, default=48)
    p_inp.add_argument("--cfg-scale", type=float, default=1.55)
    p_inp.add_argument("--seed", type=int, default=202612)
    p_inp.add_argument("--voicebank-dir", default=None)
    p_inp.add_argument("--out-dir", default=None)

    # 5. extend
    p_ext = sub.add_parser("extend", help="Seamless external MP3/FLAC continuation via sliding-context Session.fork_external")
    p_ext.add_argument("--source", required=True, help="External MP3/FLAC/WAV song")
    p_ext.add_argument("--extend-sec", type=float, default=30.0)
    p_ext.add_argument("--cut-sec", type=float, default=None, help="Optional explicit cut point (seconds); auto-trims fade tail if omitted")
    p_ext.add_argument("--prompt", default="Seamless studio song continuation")
    p_ext.add_argument("--lyrics", default="")
    p_ext.add_argument("--voice", default=None)
    p_ext.add_argument("--voice-mode", choices=("svc_3stem",), default="svc_3stem")
    p_ext.add_argument("--refiner", action=argparse.BooleanOptionalAction, default=False)
    p_ext.add_argument("--seed", type=int, default=202612)
    p_ext.add_argument("--voicebank-dir", default=None)
    p_ext.add_argument("--out-dir", default=None)

    # 6. understand
    p_und = sub.add_parser("understand", help="Reverse audio understanding -> BPM, Key, TimeSig, Caption, ABC, Lyrics")
    p_und.add_argument("source", help="Input audio file")
    p_und.add_argument("--out-dir", default=None, help="Optional directory to save understand_report.{json,md}")

    # 7. ui
    p_ui = sub.add_parser("ui", help="Launch dark-mode Gradio 6 Studio Web App (127.0.0.1:7860, autoplay=False)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve legacy flat CLI compatibility: `--prompt ... --out-dir ...` maps transparently to `generate`
    if effective_argv and effective_argv[0] not in SUBCOMMANDS and effective_argv[0] not in ("-h", "--help"):
        effective_argv = ["generate", *effective_argv]

    ap = build_studio_parser()
    args = ap.parse_args(effective_argv)
    cmd = args.subcommand

    if cmd == "download":
        print(
            json.dumps(
                download_studio_models(
                    repo_id=args.repo_id,
                    revision=args.revision,
                    with_rvc_base=args.with_rvc_base,
                    with_tokenizer_backbones=args.with_tokenizer_backbones,
                ),
                indent=2,
            )
        )
    elif cmd == "doctor":
        print(json.dumps(doctor_studio_environment(strict_load=args.strict_load), indent=2))
    elif cmd == "enroll":
        vb = VoiceBankV2(root_dir=args.voicebank_dir)
        if args.list:
            print(json.dumps(vb.list_voices(), indent=2))
            return
        if not args.source:
            ap.error("`enroll` requires `--source <path>` or `--list`")
        prof = vb.enroll(
            source=args.source,
            voice_name=args.voice_name,
            subtitle_path=args.subtitles,
            delivery_mode=args.delivery_mode,
            preferred_scale_mode=args.scale_mode,
        )
        out_payload = prof.to_dict()
        if getattr(args, "train_rvc", True):
            if not (torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""):
                raise RuntimeError("`enroll --train-rvc` requires a CUDA GPU; pass `--no-train-rvc` on CPU-only hosts.")
            from .rvc_v2_48k import ensure_rvc_v2_voice_trained

            out_payload["rvc_v2"] = ensure_rvc_v2_voice_trained(
                prof, device=torch.device("cuda"), force_retrain=bool(getattr(args, "force", False))
            )
        print(json.dumps(out_payload, indent=2))
    elif cmd == "train-voice":
        from .rvc_v2_48k import ensure_rvc_v2_voice_trained

        vb = VoiceBankV2(root_dir=args.voicebank_dir)
        prof = vb.resolve_or_enroll(args.voice, device="cpu")
        meta = ensure_rvc_v2_voice_trained(prof, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), total_steps=args.steps, force_retrain=args.force)
        print(json.dumps(meta, indent=2))
    elif cmd == "analyze":
        from .cover_pipeline import analyze_cover_and_recommend

        print(json.dumps(analyze_cover_and_recommend(args.source, args.voice, voicebank_dir=args.voicebank_dir), indent=2))
    elif cmd == "audition":
        from .cover_pipeline import audition_chorus_takes

        print(json.dumps(audition_chorus_takes(args.source, args.voice, args.out_dir, start_sec=args.start_sec, duration_sec=args.duration_sec, voicebank_dir=args.voicebank_dir), indent=2))
    elif cmd == "mix":
        from .cover_pipeline import mix_project_stems_fast

        print(
            json.dumps(
                mix_project_stems_fast(
                    args.project_dir,
                    harmony_mode=args.harmony_mode,
                    lead_gain_db=args.lead_gain_db,
                    reverb_wet_db=args.reverb_wet_db,
                    comp_amount=args.comp_amount,
                    duck_db=args.duck_db,
                ),
                indent=2,
            )
        )
    elif cmd == "reroll":
        from .cover_pipeline import reroll_vocal_region_fast

        print(
            json.dumps(
                reroll_vocal_region_fast(
                    args.project_dir,
                    start_sec=args.start_sec,
                    end_sec=args.end_sec,
                    svc_variant=args.svc_variant,
                    extra_semitone_shift=args.extra_semitone_shift,
                    voicebank_dir=args.voicebank_dir,
                ),
                indent=2,
            )
        )
    elif cmd == "generate":
        rep = run_generate_workflow(args)
        print(json.dumps(rep.get("outputs", {}), indent=2))
    elif cmd == "cover":
        rep = run_cover_workflow(args)
        print(json.dumps(rep.get("outputs", {}), indent=2))
    elif cmd == "inpaint":
        rep = run_inpaint_workflow(args)
        print(json.dumps(rep, indent=2))
    elif cmd == "extend":
        rep = run_extend_workflow(args)
        print(json.dumps(rep.get("outputs", {}), indent=2))
    elif cmd == "understand":
        rep = understand_audio_file(args.source, out_dir=args.out_dir)
        print(json.dumps(rep, indent=2))
    elif cmd == "ui":
        from .gradio_app import launch_studio_ui

        launch_studio_ui(host=args.host, port=args.port, share=args.share)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
