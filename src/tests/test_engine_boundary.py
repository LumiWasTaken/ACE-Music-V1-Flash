"""Check ownership and recovery without loading model weights."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from acemusic.engine import Computation, Executor
from acemusic.options import validate_options


class EngineBoundary(unittest.TestCase):
    def test_child_diagnostics_cannot_corrupt_the_supervisor_pipe(self):
        # Exercise the real descriptors in a subprocess, leaving the test runner alone.
        script = """
import os
import subprocess
import sys
from acemusic.engine import protocol_output

with protocol_output() as output:
    os.write(1, b'native log\\n')
    subprocess.run([sys.executable, '-c', 'print("worker log")'], check=True)
    print('{"version":1}', file=output)
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.splitlines(), ['{"version":1}'])
        self.assertIn("native log", result.stderr)
        self.assertIn("worker log", result.stderr)

    def test_playback_can_read_committed_audio_during_a_slow_export(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = Executor(SimpleNamespace(out=Path(directory), fixed_window=False), lambda _: None)
            song = executor.root / "song"
            song.mkdir()
            samples = np.arange(32, dtype="<f4").reshape(-1, 2)
            samples.tofile(song / "audio.f32")
            request = {
                "id": "song",
                "samples": len(samples),
                "track": False,
                "start": 2,
                "end": 8,
                "file": "range.f32",
            }

            # Keep the export lock occupied until the independent playback read completes.
            # Release it before joining the worker even when the regression times out.
            with ThreadPoolExecutor(max_workers=1) as playback:
                with executor.media_lock:
                    reply = playback.submit(executor.handle, "pcm", request).result(timeout=5)
            self.assertEqual((song / reply["file"]).read_bytes(), samples[2:8].tobytes())

    def test_pcm_ranges_reuse_gain_only_for_the_same_recording(self):
        from acemusic import audio_output

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory), fixed_window=False)
            executor = Executor(args, lambda _: None)
            song = executor.root / "song"
            song.mkdir()
            recording = song / "audio.f32"
            audio = np.random.default_rng(0).normal(0, 0.1, (96000, 2)).astype("<f4")
            audio.tofile(recording)

            def read(start, samples, track=True):
                request = {
                    "id": "song",
                    "samples": samples,
                    "track": track,
                    "start": start,
                    "end": start + 48000,
                    "file": "range.f32",
                }
                executor.handle("pcm", request)
                return np.fromfile(song / "range.f32", dtype="<f4").reshape(-1, 2)

            gain = audio_output.track_gain
            measured = []

            def measure(samples):
                # Holding the memmap in a mock's call history would prevent replacement on Windows.
                measured.append(len(samples))
                return gain(samples)

            with patch.object(audio_output, "track_gain", measure):
                np.testing.assert_array_equal(read(0, len(audio), track=False), audio[:48000])
                self.assertEqual(measured, [])
                read(0, len(audio))
                expected = audio_output.processed_range(audio, 48000, 96000, gain(audio))
                np.testing.assert_array_equal(read(48000, len(audio)), expected)
                self.assertEqual(measured, [96000])

                # A different committed prefix or a replacement recording needs a new gain.
                read(0, 48000)
                self.assertEqual(measured, [96000, 48000])
                replacement = song / "replacement.f32"
                (audio * 2).tofile(replacement)
                replacement.replace(recording)
                read(0, len(audio))
                self.assertEqual(measured, [96000, 48000, 96000])

    def test_playback_blocks_match_a_single_range_with_filter_tails(self):
        from acemusic import audio_output as output

        audio = np.random.default_rng(7).standard_normal((40123, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory, patch.object(output, "BLOCK", 8192):
            path = Path(directory) / "range.f32"
            for start, end in [(0, len(audio)), (93, 25731), (37, 37)]:
                for gain in (None, 0.75):
                    expected = audio[start:end] if gain is None else output.processed_range(audio, start, end, gain)
                    with patch.object(output, "soft_clip", wraps=output.soft_clip) as clip:
                        output.write_pcm_range(audio, path, start, end, gain)
                        for call in clip.call_args_list:
                            self.assertLessEqual(len(call.args[0]), output.BLOCK + 2 * output.CONTEXT)
                    self.assertEqual(path.read_bytes(), expected.astype("<f4").tobytes())

            with patch.object(output, "soft_clip", side_effect=RuntimeError("decode error")):
                with self.assertRaisesRegex(RuntimeError, "decode error"):
                    output.write_pcm_range(audio, path, 0, len(audio), 1.0)
            self.assertFalse(path.exists())

    def test_measurements_are_forwarded_without_changing_computation(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = []
            computation = Computation(
                Path(directory),
                validate_options({"caption": "Test"}),
                "a" * 32,
                "b" * 32,
                facts.append,
            )
            computation.state = {"stage": "music", "ids": [1, 2], "music_tokens": [1, 2]}
            computation.emit("lm_progress", stage="music", tokens=2, seconds=0.5)
            self.assertEqual(computation.state, {"stage": "music", "ids": [1, 2], "music_tokens": [1, 2]})
            self.assertEqual(facts[-1]["kind"], "progress")
            self.assertEqual(facts[-1]["data"]["tokens"], 2)
            self.assertEqual(facts[-1]["data"]["seconds"], 0.5)
            self.assertIn("elapsed", facts[-1]["data"])

    def test_checkpoint_has_computation_only_and_no_python_event_log(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = []
            root = Path(directory)
            computation = Computation(
                root,
                validate_options({"caption": "Test"}),
                "a" * 32,
                "b" * 32,
                facts.append,
            )
            computation.emit("status", status="running")
            computation.state = {"stage": "music", "ids": [], "music_tokens": []}
            computation.status = "paused"
            computation.save()
            with np.load(computation.checkpoint, allow_pickle=False) as saved:
                metadata = json.loads(saved["metadata"].item())
            self.assertNotIn("status", metadata)
            self.assertFalse((computation.directory / "events.jsonl").exists())
            self.assertFalse((computation.directory / "state.npz").exists())
            self.assertEqual([fact["kind"] for fact in facts], ["started", "checkpoint", "finished"])
            self.assertEqual([fact["sequence"] for fact in facts], [1, 2, 3])
            self.assertEqual(metadata["attempt"], "b" * 32)

    def test_restore_reports_inconsistent_audio_without_trimming_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = Computation(
                root,
                validate_options({"caption": "Test"}),
                "a" * 32,
                "b" * 32,
                lambda _: None,
            )
            original.state = {"stage": "plan", "ids": []}
            original.save()
            original.pcm.write_bytes(b"\0" * 16)
            resumed = Computation(root, original.options, original.id, "c" * 32, lambda _: None)
            with self.assertRaisesRegex(ValueError, "stored PCM length does not match the saved cursor"):
                resumed.load(original.checkpoint.name)
            self.assertEqual(resumed.pcm.read_bytes(), b"\0" * 16)
            self.assertEqual(resumed.checkpoint.name, "compute-" + "c" * 32 + ".npz")

    def test_legacy_checkpoint_uses_original_restore_validation(self):
        from acemusic.session import Session

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = Session(root, validate_options({"caption": "Legacy"}))
            original.state = {"stage": "plan", "ids": []}
            original.status = "paused"
            original.emit("status", status="paused", samples=0)
            original.save()
            before = {path.name: path.read_bytes() for path in original.directory.iterdir()}
            computation = Computation(root, original.options, original.id, "b" * 32, lambda _: None)
            computation.load("state.npz")
            self.assertEqual(computation.state, original.state)
            self.assertEqual(
                before,
                {path.name: path.read_bytes() for path in original.directory.iterdir()},
            )
            original.pcm.write_bytes(b"\0" * 16)
            for restore in (
                lambda: Session.restore(root, original.id),
                lambda: computation.load("state.npz"),
            ):
                with self.assertRaisesRegex(ValueError, "stored PCM length does not match the saved cursor"):
                    restore()

    def test_engine_does_not_import_the_python_business_service(self):
        import ast
        import acemusic.engine as engine

        tree = ast.parse(Path(engine.__file__).read_text())
        forbidden = {"workbench", "server", "settings", "prompts"}
        imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertFalse(imports & forbidden)


if __name__ == "__main__":
    unittest.main()
