"""Opt-in file-lock GPU lease utility."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path


def query_free_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


_HELD_LOCKS: dict[tuple[int, str], int] = {}


class GPULease:
    """Reentrant exclusive O_EXCL file lease when ACEMUSIC_GPU_LOCK_FILE is configured."""

    def __init__(self, holder: str = "acemusic-studio", min_free_mib: int | None = None, timeout_s: float = 900.0):
        self.holder = holder
        self.min_free_mib = int(os.environ.get("ACEMUSIC_MIN_FREE_MIB", "0")) if min_free_mib is None else int(min_free_mib)
        self.timeout_s = timeout_s
        skip = os.environ.get("ACEMUSIC_SKIP_GPU_LOCK") == "1"
        self.lock_path = None if skip else (Path(p).resolve() if (p := os.environ.get("ACEMUSIC_GPU_LOCK_FILE")) else None)
        self.skip = skip
        self.acquired = False
        self._reentrant_key: tuple[int, str] | None = None

    def __enter__(self) -> "GPULease":
        if self.skip:
            return self
        if self.lock_path is not None:
            key = (os.getpid(), str(self.lock_path))
            if _HELD_LOCKS.get(key, 0) > 0:
                _HELD_LOCKS[key] += 1
                self._reentrant_key = key
                return self
            t0 = time.monotonic()
            payload = f"{self.holder} pid={os.getpid()} ts={int(time.time())}\n".encode()
            while True:
                try:
                    fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    os.write(fd, payload)
                    os.close(fd)
                    self.acquired = True
                    _HELD_LOCKS[key] = 1
                    self._reentrant_key = key
                    break
                except FileExistsError:
                    if time.monotonic() - t0 > self.timeout_s:
                        raise TimeoutError(f"Timed out waiting for {self.lock_path}")
                    time.sleep(2.0)
        try:
            if self.min_free_mib > 0 and shutil.which("nvidia-smi"):
                t_vram = time.monotonic()
                while query_free_vram_mib() < self.min_free_mib:
                    if time.monotonic() - t_vram > 240.0:
                        raise TimeoutError(
                            f"GPU free memory stayed below {self.min_free_mib} MiB for >240s"
                        )
                    time.sleep(2.0)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._reentrant_key is not None:
            rem = _HELD_LOCKS.get(self._reentrant_key, 1) - 1
            if rem > 0:
                _HELD_LOCKS[self._reentrant_key] = rem
                self._reentrant_key = None
                return False
            _HELD_LOCKS.pop(self._reentrant_key, None)
            self._reentrant_key = None
        if self.acquired and self.lock_path is not None:
            try:
                self.lock_path.unlink(missing_ok=True)
            finally:
                self.acquired = False
        return False
