"""Platform checks for headless model processes, before loading their libraries."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys


def noninteractive_dll_errors():
    """Return DLL load errors to the caller, including in child processes.

    On Windows, probing an incompatible optional TorchCodec/FFmpeg DLL can open
    a system dialog in a worker with no UI. The loader must be able to try the
    next version. Required libraries still fail and report the error to stderr.
    """
    if sys.platform != "win32":
        return
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    fail_critical_errors = 0x0001  # SEM_FAILCRITICALERRORS
    kernel.SetErrorMode(kernel.GetErrorMode() | fail_critical_errors)


def _flashinfer_compiler():
    """Follow FlashInfer's explicit compiler, toolkit, PATH and default precedence."""
    if compiler := os.getenv("FLASHINFER_NVCC"):
        return compiler
    if root := os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH"):
        return str(Path(root) / "bin" / "nvcc")
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def configure_flashinfer_sampler():
    """Avoid compiling FlashInfer sampling with an nvcc that rejects --compress-mode."""
    setting = "VLLM_USE_FLASHINFER_SAMPLER"
    if sys.platform != "linux" or setting in os.environ or importlib.util.find_spec("flashinfer") is None:
        return
    compiler = _flashinfer_compiler()
    try:
        # Probe the compiler itself. A driver's reported CUDA version may differ
        # from the toolkit selected by the AppImage's host environment.
        result = subprocess.run(
            [compiler, "--help"], stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if result.returncode or b"--gpu-architecture" not in result.stdout or b"--compress-mode" in result.stdout:
        return
    os.environ[setting] = "0"
    print(f"{compiler} lacks --compress-mode. Using the native vLLM sampler.", file=sys.stderr)
