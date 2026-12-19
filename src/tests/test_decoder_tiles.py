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
