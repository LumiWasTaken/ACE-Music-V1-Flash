# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Bit-exactness tests for FlowText2Music ODE hoisting and zero-sync packing/extraction."""

import importlib.util
import unittest

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("the PyTorch environment provides torch")

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from acemusic.backend.pytorch.dit_model import (  # noqa: E402
    FlowText2Music,
    extract_audio_segments_flat,
    pack_per_sample_flat_audio_optional_t,
)


class _DummyTransformer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.seen = []

    def positions(self, length, dtype):
        return (
            torch.arange(length, dtype=dtype).unsqueeze(0),
            torch.arange(length, dtype=dtype).unsqueeze(0),
        )

    def forward(self, packed, positions, *, reverse, audio_start):
        self.seen.append((tuple(packed.shape), audio_start, reverse.clone()))
        return self.proj(packed[:, reverse])[:, reverse]


def _reference_forward(model, value, source, chunk_mask, music_tokens, time, prompt, lyric):
    """Original FlowText2Music.forward using pack_per_sample_flat_audio_optional_t + extract_audio_segments_flat."""
    dtype = model.proj_in.weight.dtype
    length = len(value)
    device = value.device
    pos = torch.arange(length, device=device)
    table = model.embeddings.time_embed
    marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
    target_emb = model.target_proj(value.to(dtype))
    src_emb = model.src_proj(source.to(dtype))
    mask_emb = model.embeddings.mask_embed(chunk_mask)
    time_emb = table(marks)
    audio_4d_flat = torch.cat([target_emb, src_emb, mask_emb, time_emb], dim=-1)
    audio_h = F.linear(audio_4d_flat, model.proj_in.weight[:, :, 0], model.proj_in.bias)
    music_h = model.embeddings.ace_music_token_proj(model.embeddings.ace_music_token_embed(music_tokens))
    audio_h = audio_h + music_h

    prompt_h = model.prompt_proj(prompt)
    lyric_h = model.lyric_proj(lyric)
    vocal = model.vocal_ref_encoder.null_token.to(prompt_h.dtype)
    time_h = model.t_embed(time).unsqueeze(1)
    prompt_lens = torch.tensor([prompt_h.shape[1]], device=device)
    lyric_lens = torch.tensor([lyric_h.shape[1]], device=device)
    audio_lens = torch.tensor([length], device=device)
    packed, pos_ids = pack_per_sample_flat_audio_optional_t(
        prompt_h, lyric_h, vocal, time_h, audio_h, prompt_lens, lyric_lens, audio_lens
    )
    positions = model.transformer.positions(packed.shape[1], packed.dtype)
    hidden = model.transformer(packed, positions, reverse=pos_ids[0].flip(0), audio_start=packed.shape[1] - length)
    audio_out = extract_audio_segments_flat(
        hidden, prompt_lens, lyric_lens, audio_lens, num_pt_tokens=1, num_vocal_tokens=1
    )
    return model._project_velocity_fp32(audio_out)


class DitFastpathBitExactTest(unittest.TestCase):
    def _build_model(self, dtype):
        torch.manual_seed(42)
        hidden, text_width = 32, 16
        state = {
            "embeddings.mask_embed.weight": torch.randn(4, hidden, dtype=dtype),
            "embeddings.time_embed.weight": torch.randn(16, hidden, dtype=dtype),
            "embeddings.ace_music_token_embed.weight": torch.randn(64, 24, dtype=dtype),
        }
        model = FlowText2Music(hidden, text_width, state).to(dtype)
        model.transformer = _DummyTransformer(hidden).to(dtype)
        model.eval().requires_grad_(False)
        return model

    def test_prepared_and_unprepared_forward_are_bit_identical_to_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = self._build_model(dtype)
            length = 20
            source = torch.randn(length, 128, dtype=torch.float32)
            chunk_mask = torch.ones(length, dtype=torch.long)
            music_tokens = torch.randint(0, 64, (length,), dtype=torch.long)
            prompt = torch.randn(1, 7, 16, dtype=dtype)
            lyric = torch.randn(1, 11, 16, dtype=dtype)

            window = model.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
            for raw_t in (1.0, 0.75, 0.25, 0.05):
                value = torch.randn(length, 128, dtype=torch.float32)
                time = torch.tensor([raw_t], dtype=torch.float32)
                with torch.inference_mode():
                    model.transformer.seen.clear()
                    ref = _reference_forward(model, value, source, chunk_mask, music_tokens, time, prompt, lyric)
                    ref_seen = list(model.transformer.seen)

                    model.transformer.seen.clear()
                    fast_unprepared = model(value, source, chunk_mask, music_tokens, time, prompt, lyric)
                    unprep_seen = list(model.transformer.seen)

                    model.transformer.seen.clear()
                    fast_prepared = model(value, source, chunk_mask, music_tokens, time, prompt, lyric, prepared=window)
                    prep_seen = list(model.transformer.seen)

                self.assertTrue(torch.equal(fast_unprepared, ref), f"mismatch unprepared ({dtype}, t={raw_t})")
                self.assertTrue(torch.equal(fast_prepared, ref), f"mismatch prepared ({dtype}, t={raw_t})")
                self.assertEqual(unprep_seen[0][:2], ref_seen[0][:2])
                self.assertEqual(prep_seen[0][:2], ref_seen[0][:2])
                self.assertTrue(torch.equal(unprep_seen[0][2], ref_seen[0][2]))
                self.assertTrue(torch.equal(prep_seen[0][2], ref_seen[0][2]))

    def test_meta_device_construction_and_strict_load_succeed(self):
        hidden, text_width = 32, 16
        real = self._build_model(torch.bfloat16)
        state = {k: v.clone() for k, v in real.state_dict().items() if not k.startswith("transformer.")}
        with torch.device("meta"):
            meta_model = FlowText2Music(hidden, text_width, state)
        meta_model.load_state_dict(state, strict=True, assign=True)
        meta_model.transformer = real.transformer
        meta_model.eval()
        self.assertIsNone(meta_model.t_embed._freqs)
        out = meta_model.t_embed(torch.tensor([0.5]))
        self.assertEqual(out.shape, (1, hidden))
        self.assertIsNotNone(meta_model.t_embed._freqs)


if __name__ == "__main__":
    unittest.main()
