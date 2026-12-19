"""A bad decoder burst must not set the listening level for the entire recording."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile

from acemusic import audio_output as output


class ListeningOutput(unittest.TestCase):
    def test_outlier_does_not_silence_playback_or_exports(self):
        rate = output.RATE
        wave = 0.25 * np.sin(2 * np.pi * 440 * np.arange(3 * rate) / rate)
        audio = np.column_stack((wave, wave)).astype("<f4")
        clean_gain = output.track_gain(audio)
        # Same peak and length as #177. The first second is completely healthy.
        audio[rate : rate + 4092] = 2.427922033e34
        audio.setflags(write=False)
        gain = output.track_gain(audio)
        self.assertAlmostEqual(gain / clean_gain, 1, delta=0.05)
        expected = output.processed_range(audio, 0, len(audio), gain)
        self.assertGreater(np.max(np.abs(expected[:rate])), 0.1)
        with TemporaryDirectory() as folder:
            for kind in output.FORMATS:
                with self.subTest(kind=kind):
                    path = Path(folder) / f"tone.{kind}"
                    self.assertEqual(output.write_audio(audio, path, kind), gain)
                    result, actual_rate = soundfile.read(path)
                    self.assertEqual(actual_rate, rate)
                    self.assertEqual(result.shape, audio.shape)
                    self.assertGreater(np.max(np.abs(result[:rate])), 0.1)
                    if kind != "mp3":
                        np.testing.assert_allclose(result, expected, atol=2e-7)

    def test_seek_and_block_edges_share_the_same_repair(self):
        boundary = output.BLOCK
        audio = np.zeros((boundary + output.RATE, 2), dtype="<f4")
        audio[:, 1] = 0.125
        audio[boundary - 3, 0] = -0.75
        audio[boundary - 2 : boundary + 3, 0] = [np.nan, np.inf, 1e34, -1e34, -np.inf]
        audio[boundary + 3, 0] = 0.75
        clean = audio.copy()
        clean[boundary - 2 : boundary + 3, 0] = [-0.5, -0.25, 0, 0.25, 0.5]
        self.assertEqual(output.track_gain(audio), output.track_gain(clean))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "play.f32"
            for gain in (None, 0.5):
                output.write_pcm_range(audio, path, 0, len(audio), gain)
                actual = np.fromfile(path, dtype="<f4").reshape(-1, 2)
                expected = clean if gain is None else output.processed_range(clean, 0, len(clean), gain)
                np.testing.assert_array_equal(actual, expected)
                output.write_pcm_range(audio, path, boundary, boundary + 1, gain)
                self.assertEqual(path.read_bytes(), expected[boundary].tobytes())

    def test_corruption_at_the_edges_and_inside_a_seek(self):
        audio = np.full((output.MAX_GAP + 2, 2), 0.5, dtype="<f4")
        audio[0, 0] = np.inf
        audio[-1, 1] = np.nan
        repaired = output._listening_samples(audio, 0, len(audio))
        self.assertEqual(repaired[0, 0], 0.25)
        self.assertEqual(repaired[-1, 1], 0.25)
        audio[1:-1, 0] = 1e33
        audio[0, 0] = 0.5
        np.testing.assert_array_equal(output._listening_samples(audio, 100, 101), [[0.5, 0.5]])

    def test_reject_unrecoverable_audio_before_replacing_a_file(self):
        for audio in (np.full((10, 2), np.inf), np.full((output.MAX_GAP + 2, 2), 1e20)):
            with TemporaryDirectory() as folder:
                path = Path(folder) / "existing.wav"
                path.write_bytes(b"original")
                with self.assertRaisesRegex(ValueError, "Corrupt decoder PCM at 0.0000"):
                    output.write_audio(audio, path, "wav")
                self.assertEqual(path.read_bytes(), b"original")

    def test_healthy_samples_do_not_need_a_copy(self):
        audio = np.array([[1.5, -2.5], [-0.75, 0.125]], dtype="<f4")
        self.assertTrue(np.shares_memory(audio, output._listening_samples(audio, 0, len(audio))))

    def test_raw_export_skips_soft_clip_and_preserves_linear_ratios(self):
        rate = output.RATE
        t = np.arange(rate, dtype=np.float32) / rate
        # Peak at 0.90 sits well above the -2 dBFS (~0.794) soft_clip knee, so raw=True must stay strictly linear.
        wave = 0.90 * np.sin(2 * np.pi * 440 * t)
        audio = np.column_stack((wave, 0.45 * wave)).astype("<f4")
        with TemporaryDirectory() as folder:
            for kind in ("flac", "wav"):
                path = Path(folder) / f"linear.{kind}"
                self.assertEqual(output.write_audio(audio, path, kind, raw=True), 1.0)
                result, _ = soundfile.read(path)
                np.testing.assert_allclose(result, audio, atol=2e-6)

            hot = (audio * 2.0).astype("<f4")  # peak 1.80 -> scaled linearly to 0.98
            hot_path = Path(folder) / "hot.flac"
            gain = output.write_audio(hot, hot_path, "flac", raw=True)
            self.assertAlmostEqual(gain, 0.98 / 1.80, places=5)
            result_hot, _ = soundfile.read(hot_path)
            np.testing.assert_allclose(result_hot, hot * gain, atol=2e-6)
