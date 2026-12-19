"""Probe the selected compiler and Windows error handling without a GPU."""

import ctypes
import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from acemusic.host import worker_startup as startup


class WorkerStartup(unittest.TestCase):
    def test_windows_worker_preserves_existing_error_mode(self):
        kernel = Mock()
        kernel.GetErrorMode.return_value = 0x8000
        with patch.object(ctypes, "WinDLL", create=True, return_value=kernel), patch("sys.platform", "win32"):
            startup.noninteractive_dll_errors()
        kernel.SetErrorMode.assert_called_once_with(0x8001)

    def test_other_hosts_never_call_windows_api(self):
        with patch.object(ctypes, "WinDLL", create=True) as dll, patch("sys.platform", "linux"):
            startup.noninteractive_dll_errors()
        dll.assert_not_called()

    def test_compiler_precedence(self):
        with patch.dict(os.environ, {}, clear=True), patch("shutil.which", return_value="/usr/bin/nvcc"):
            self.assertEqual(startup._flashinfer_compiler(), "/usr/bin/nvcc")
            os.environ.update(CUDA_PATH="/sdk", CUDA_HOME="/toolkit")
            self.assertEqual(startup._flashinfer_compiler(), os.path.join("/toolkit", "bin", "nvcc"))
            os.environ["FLASHINFER_NVCC"] = "/custom/compiler"
            self.assertEqual(startup._flashinfer_compiler(), "/custom/compiler")

    def test_only_a_compiler_missing_the_flag_switches_sampler(self):
        for help_text, disabled in (
            (b"--gpu-architecture --compress-mode", False),
            (b"--gpu-architecture --compress-all", True),
            (b"unknown wrapper", False),
            (FileNotFoundError(), False),
            (subprocess.TimeoutExpired("nvcc", 3), False),
        ):
            with (
                self.subTest(output=help_text),
                patch.dict(os.environ, {"CUDA_HOME": "/sdk"}, clear=True),
                patch("sys.platform", "linux"),
                patch("importlib.util.find_spec", return_value=object()),
                patch("subprocess.run") as run,
            ):
                if isinstance(help_text, Exception):
                    run.side_effect = help_text
                else:
                    run.return_value = subprocess.CompletedProcess([], 0, stdout=help_text)
                startup.configure_flashinfer_sampler()
                self.assertEqual(run.call_args.args[0], [os.path.join("/sdk", "bin", "nvcc"), "--help"])
                self.assertEqual(os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"), "0" if disabled else None)

    def test_skip_probe_for_explicit_settings_or_unrelated_runtimes(self):
        for platform, installed, setting in (
            ("linux", True, "1"),
            ("linux", True, "0"),
            ("linux", False, None),
            ("win32", True, None),
            ("darwin", True, None),
        ):
            with (
                self.subTest(platform=platform, installed=installed, setting=setting),
                patch.dict(os.environ, {}, clear=True),
                patch("sys.platform", platform),
                patch("importlib.util.find_spec", return_value=object() if installed else None),
                patch("subprocess.run") as run,
            ):
                if setting:
                    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = setting
                startup.configure_flashinfer_sampler()
                run.assert_not_called()
                self.assertEqual(os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"), setting)
