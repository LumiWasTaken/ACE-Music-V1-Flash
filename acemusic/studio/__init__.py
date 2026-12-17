"""ACE-Music-Studio inference subpackage."""

from __future__ import annotations

from typing import Any

from .paths import cache_dir, config_dir, data_dir, models_root, outputs_root, studio_models_dir

__all__ = [
    "ContentVec768Extractor",
    "SynthesizerTrnMs768NSFsid",
    "cache_dir",
    "coherence_hpss_shaper",
    "config_dir",
    "convert_vocal_rvc_v2",
    "data_dir",
    "models_root",
    "outputs_root",
    "restore_file",
    "studio_models_dir",
]


def __getattr__(name: str) -> Any:
    if name in ("coherence_hpss_shaper", "restore_file"):
        from . import restore

        return getattr(restore, name)
    if name == "convert_vocal_rvc_v2":
        from .rvc_v2_48k import convert_vocal_stem_rvc_v2_48k

        return convert_vocal_stem_rvc_v2_48k
    if name in ("ContentVec768Extractor", "SynthesizerTrnMs768NSFsid"):
        from . import rvc_v2_48k

        return getattr(rvc_v2_48k, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
