"""Which Flash model class the vLLM worker registers on ROCm, and what happens without the AMD backbone."""

from pathlib import Path
import re
import unittest
from unittest.mock import patch

from acemusic.backend.pytorch.lm import AMD_ARCHITECTURE, NATIVE_ARCHITECTURE, amd_backbone_available, rocm_architecture

ROCM_LOOP = Path(__file__).resolve().parents[1].parent / "acemusic" / "backend" / "pytorch" / "lm_loop_rocm.py"


class RocmArchitectureTest(unittest.TestCase):
    def test_rocm_takes_the_amd_backbone_when_this_vllm_ships_it(self):
        with patch("acemusic.backend.pytorch.lm.amd_backbone_available", return_value=True):
            self.assertEqual(rocm_architecture(), AMD_ARCHITECTURE)

    def test_rocm_falls_back_to_the_native_adapter_without_the_amd_backbone(self):
        """A ROCm vLLM older than 0.34 has no vllm.models.qwen3_5, so that class does not exist."""
        with patch("acemusic.backend.pytorch.lm.amd_backbone_available", return_value=False):
            self.assertEqual(rocm_architecture(), NATIVE_ARCHITECTURE)

    def test_the_two_architectures_are_different_names(self):
        self.assertNotEqual(AMD_ARCHITECTURE, NATIVE_ARCHITECTURE)


class BackboneProbeTest(unittest.TestCase):
    def test_a_module_with_a_spec_counts_as_available(self):
        with patch("importlib.util.find_spec", return_value=object()) as spec:
            self.assertTrue(amd_backbone_available())
        spec.assert_called_once_with("vllm.models.qwen3_5.amd.model")

    def test_no_spec_counts_as_absent(self):
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(amd_backbone_available())

    def test_a_missing_parent_package_is_absent_rather_than_an_error(self):
        """find_spec imports the parents, and raises when one of them is not there."""
        for error in (ModuleNotFoundError("vllm.models"), ImportError("vllm"), ValueError("__spec__ is None")):
            with self.subTest(error=type(error).__name__):
                with patch("importlib.util.find_spec", side_effect=error):
                    self.assertFalse(amd_backbone_available())

    def test_the_probe_answers_on_this_machine_without_raising(self):
        """Whatever is installed here: the answer is a bool, never an exception."""
        self.assertIn(amd_backbone_available(), (True, False))


class LoopSourceTest(unittest.TestCase):
    def test_the_amd_class_exists_only_where_the_backbone_imported(self):
        """The reason the fallback is needed: without the import there is no class to register."""
        source = ROCM_LOOP.read_text(encoding="utf-8")
        guard = re.search(r"^if amd_qwen35 is not None:$", source, flags=re.M)
        self.assertIsNotNone(guard, "lm_loop_rocm no longer guards on the backbone import")
        definition = re.search(r"^(\s*)class AceAmdFlashLoop2\b", source, flags=re.M)
        self.assertIsNotNone(definition, "lm_loop_rocm no longer defines AceAmdFlashLoop2")
        self.assertGreater(definition.start(), guard.start(), "the class moved out of the guard")
        self.assertTrue(definition.group(1), "the class is no longer indented under the guard")


if __name__ == "__main__":
    unittest.main()
