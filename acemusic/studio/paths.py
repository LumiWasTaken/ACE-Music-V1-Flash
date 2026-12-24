"""Portable XDG & settings.json path resolution for ACE Music Studio (zero hardcoded host paths)."""

from __future__ import annotations

import json
import os
from pathlib import Path


def config_dir() -> Path:
    if env := os.environ.get("ACEMUSIC_CONFIG_DIR"):
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "acemusic"


def data_dir() -> Path:
    if env := os.environ.get("ACEMUSIC_DATA_DIR"):
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "acemusic"


def cache_dir() -> Path:
    if env := os.environ.get("ACEMUSIC_CACHE_DIR"):
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "acemusic"


def read_settings() -> dict:
    cfg_file = config_dir() / "settings.json"
    if cfg_file.is_file():
        try:
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def models_root() -> Path:
    if env := os.environ.get("ACEMUSIC_MODELS_DIR"):
        return Path(env).expanduser().resolve()
    settings = read_settings()
    if models := settings.get("models"):
        return Path(models).expanduser().resolve()
    return data_dir() / "models"


def studio_models_dir() -> Path:
    if env := os.environ.get("ACEMUSIC_STUDIO_MODELS_DIR"):
        return Path(env).expanduser().resolve()
    return models_root() / "studio"


def outputs_root() -> Path:
    if env := os.environ.get("ACEMUSIC_OUTPUTS_DIR"):
        return Path(env).expanduser().resolve()
    return data_dir() / "outputs"


def resolve_lm_dir(root: Path | None = None) -> Path | None:
    """Resolve the installed Flash language model directory across BF16 and quantized layouts."""
    m_root = root or models_root()
    settings = read_settings()
    if target := settings.get("music_drafter_target"):
        p = Path(target).expanduser()
        if (p / "config.json").is_file():
            return p.resolve()
    for sub in ("lm", "lm-int8", "lm-int4", "lm-fp8", "lm-mxfp8"):
        cand = m_root / sub
        if (cand / "config.json").is_file():
            return cand.resolve()
    return None
