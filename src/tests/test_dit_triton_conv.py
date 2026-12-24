"""Unit tests for the gated Triton ``causal_conv1d`` swap in ``dit_tower``."""

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("the PyTorch environment provides torch")

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from acemusic.backend.pytorch import dit_tower  # noqa: E402


class TritonCausalConv1dGateTest(unittest.TestCase):
    def setUp(self):
        self._orig_fn = dit_tower.qwen.causal_conv1d_fn
        self._orig_installed = dit_tower._fla_conv_installed
        dit_tower._fla_conv_installed = False

    def tearDown(self):
        dit_tower.qwen.causal_conv1d_fn = self._orig_fn
        dit_tower._fla_conv_installed = self._orig_installed

    def _fake_fla(self, *, legacy=False):
        calls = []

        def fake_causal_conv1d(x, *, weight, bias=None, activation=None, backend=None):
            calls.append((x.shape, backend, activation))
            return x, None

        sub = "convolution" if legacy else "causal_conv1d"
        fake_causal_conv1d.__module__ = f"fla.modules.{sub}"
        fla_mod = types.ModuleType("fla")
        fla_modules = types.ModuleType("fla.modules")
        fla_sub = types.ModuleType(f"fla.modules.{sub}")
        fla_sub.causal_conv1d = fake_causal_conv1d
        setattr(fla_modules, sub, fla_sub)
        fla_mod.modules = fla_modules
        modules = {
            "fla": fla_mod,
            "fla.modules": fla_modules,
            f"fla.modules.{sub}": fla_sub,
        }
        if legacy:
            modules["fla.modules.causal_conv1d"] = None
        return modules, calls

    def test_non_blackwell_cuda_and_rocm_are_untouched_by_default(self):
        cuda = torch.device("cuda", 0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACEMUSIC_FLA_CAUSAL_CONV1D", None)
            with mock.patch.object(dit_tower, "find_spec", return_value=None):
                for cap in ((8, 0), (8, 9), (9, 0)):
                    with (
                        mock.patch.object(torch.version, "hip", None),
                        mock.patch("torch.cuda.get_device_capability", return_value=cap),
                    ):
                        self.assertFalse(dit_tower.install_fla_causal_conv1d(cuda), cap)
                # ROCm with major 12 (RDNA4) must not be treated as Blackwell CUDA.
                with (
                    mock.patch.object(torch.version, "hip", "6.2"),
                    mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)),
                ):
                    self.assertFalse(dit_tower.install_fla_causal_conv1d(cuda))

    def test_blackwell_installs_by_default_and_env_switch_controls_opt_out_and_opt_in(self):
        cuda = torch.device("cuda", 0)
        fake_modules, _ = self._fake_fla()

        # Opt-out on Blackwell.
        with (
            mock.patch.dict(os.environ, {"ACEMUSIC_FLA_CAUSAL_CONV1D": "0"}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=None),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            self.assertFalse(dit_tower.install_fla_causal_conv1d(cuda))
            self.assertIs(dit_tower.qwen.causal_conv1d_fn, self._orig_fn)

        # Default ON on Blackwell when compiled causal_conv1d is absent.
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=None),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            os.environ.pop("ACEMUSIC_FLA_CAUSAL_CONV1D", None)
            self.assertTrue(dit_tower.install_fla_causal_conv1d(cuda))
            self.assertEqual(
                dit_tower.kernel_name(dit_tower.qwen.causal_conv1d_fn),
                "fla.modules.causal_conv1d.causal_conv1d",
            )

        # Reset and verify opt-in on Ada (sm_89).
        dit_tower.qwen.causal_conv1d_fn = self._orig_fn
        dit_tower._fla_conv_installed = False
        with (
            mock.patch.dict(os.environ, {"ACEMUSIC_FLA_CAUSAL_CONV1D": "1"}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=None),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            self.assertTrue(dit_tower.install_fla_causal_conv1d(cuda))

        # Compiled causal_conv1d always wins over the Triton swap.
        dit_tower.qwen.causal_conv1d_fn = self._orig_fn
        dit_tower._fla_conv_installed = False
        with (
            mock.patch.dict(os.environ, {"ACEMUSIC_FLA_CAUSAL_CONV1D": "1"}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=object()),
            mock.patch.object(torch.version, "hip", None),
            mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            self.assertFalse(dit_tower.install_fla_causal_conv1d(cuda))

    def test_cpu_fallback_works_even_when_original_kernel_was_none(self):
        cuda = torch.device("cuda", 0)
        fake_modules, _ = self._fake_fla()
        dit_tower.qwen.causal_conv1d_fn = None
        with (
            mock.patch.dict(os.environ, {"ACEMUSIC_FLA_CAUSAL_CONV1D": "1"}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=None),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            self.assertTrue(dit_tower.install_fla_causal_conv1d(cuda))
            x = torch.randn(1, 4, 8)
            w = torch.randn(4, 3)
            b = torch.randn(4)
            actual = dit_tower.qwen.causal_conv1d_fn(x, w, bias=b, activation="silu")
            expected = F.silu(F.conv1d(x, w.unsqueeze(1), b, padding=2, groups=4)[..., :8])
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_legacy_fla_modules_convolution_import_still_works(self):
        cuda = torch.device("cuda", 0)
        legacy_modules, _ = self._fake_fla(legacy=True)
        with (
            mock.patch.dict(os.environ, {"ACEMUSIC_FLA_CAUSAL_CONV1D": "1"}, clear=False),
            mock.patch.object(dit_tower, "find_spec", return_value=None),
            mock.patch.dict(sys.modules, legacy_modules),
        ):
            self.assertTrue(dit_tower.install_fla_causal_conv1d(cuda))
            self.assertEqual(
                dit_tower.kernel_name(dit_tower.qwen.causal_conv1d_fn),
                "fla.modules.convolution.causal_conv1d",
            )


if __name__ == "__main__":
    unittest.main()
