# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Compare the ROCm decoder head with the original convolution, without model weights."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class DecoderTileTest(unittest.TestCase):
    def test_output_and_workspace_bound(self):
        import torch

        from acemusic.backend.pytorch.audio_decoder_model import _tiled_output_conv

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(56)
            conv = torch.nn.Conv2d(4, 2, 7, padding=3)
            for rows in (1, 32, 33, 64, 65, 101):
                with self.subTest(rows=rows):
                    # A strided batch also checks the contiguous copy made for each tile.
                    z = torch.randn(2, 4, rows, 34)[:, :, :, ::2]
                    expected = conv(z)
                    sizes = []
                    hook = conv.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[2]))
                    try:
                        actual = _tiled_output_conv(conv, z)
                    finally:
                        hook.remove()
                    self.assertLessEqual(max(sizes), 32 + 6)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_cpu_istft_with_tensor_window(self):
        import torch

        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

        dec = AceMusicFlashAudioDecoder.__new__(AceMusicFlashAudioDecoder)
        dec.device = torch.device("cpu")
        dec.half = False
        dec.chunk = 4
        dec.samples_per_latent = 1920
        dec.window = torch.hann_window(4096)
        dec.cpu_istft = True
        dec.model = lambda x: (torch.zeros(1, 2, 16, 2048), torch.zeros(1, 2, 16, 2048))
        dec.forward = dec.model

        latent = torch.zeros(4, 128)
        for cpu_window in (torch.hann_window(4096), None):
            with self.subTest(cpu_window_is_none=cpu_window is None):
                dec.cpu_window = cpu_window
                out = dec._decode_chunk(latent)
                self.assertEqual(tuple(out.shape), (4 * 1920, 2))

    def test_iter_pcm_chunk_crossfade_preserves_length_and_streaming_parity(self):
        import torch

        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

        dec = AceMusicFlashAudioDecoder.__new__(AceMusicFlashAudioDecoder)
        dec.device = torch.device("cpu")
        dec.half = False
        dec.chunk = 8
        dec.overlap = 4
        dec.samples_per_latent = 1920
        dec.chunk_crossfade = 2048
        dec.window = torch.hann_window(4096)
        dec.cpu_istft = False
        dec._envelope = False
        dec._ultrasonic_taper = None
        dec._suppress_taper = False
        dec.refiner = None

        # Synthetic chunk decoder whose output depends on chunk start so raw seams would jump by +1.0
        calls = []

        def fake_decode_chunk(lat):
            val = float(lat[0, 0].item())
            calls.append(val)
            return torch.full((len(lat) * 1920, 2), val, dtype=torch.float32)

        dec._decode_chunk = fake_decode_chunk

        total_frames = 18
        latent = torch.arange(total_frames, dtype=torch.float32).unsqueeze(1).expand(total_frames, 128).contiguous()
        full = dec.decode(latent, start_sample=0)
        self.assertEqual(tuple(full.shape), (total_frames * 1920, 2))

        # Verify smooth raised-cosine crossfade at chunk 0 -> chunk 1 seam (frame 6 = sample 11520)
        seam = (dec.chunk - dec.overlap // 2) * 1920
        max_step = float((full[seam - 4 : seam + 2052, 0].diff().abs()).max().item())
        self.assertLess(max_step, 0.01)

        # Streaming first_piece + remainder decode must match full decode bit-for-bit
        first = next(dec.iter_pcm(latent, start_sample=0))
        rest = dec.decode(latent, start_sample=len(first))
        stitched = torch.cat([first, rest], dim=0)
        torch.testing.assert_close(stitched, full, rtol=1e-6, atol=1e-6)
