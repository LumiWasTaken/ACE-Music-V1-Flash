# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Inference components of the DiT flow model.

The release takes one music token per audio frame, two text embeddings and the
learned null vocal reference. The solver calls the same conditional forward
for a complete song or for the valid portion of a streaming window.
"""

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self._freqs = None

    def freqs(self, device: torch.device, max_period: int = 10000) -> torch.Tensor:
        """Cached sinusoidal frequencies on ``device`` (same CPU-computed bits as the reference)."""
        cached = self._freqs
        if cached is not None and cached.device == device and max_period == 10000:
            return cached
        half = self.frequency_embedding_size // 2
        computed = torch.exp(
            -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=device)
        if max_period == 10000 and not torch.compiler.is_compiling():
            self._freqs = computed
        return computed

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000, freqs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        half = dim // 2
        if freqs is None:
            freqs = torch.exp(
                -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size, freqs=self.freqs(t_flat.device))
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb.reshape(*original_shape, -1)


def compute_per_sample_reverse_idx(sample_lens: torch.Tensor) -> torch.Tensor:
    """Compute exact per-sample reversal indices for flat-packed multi-sample sequences.

    Satisfies the exact involution ``reverse_idx[reverse_idx] == torch.arange(total_len)``
    with zero cross-sample index bleed across heterogeneous ``sample_lens``.
    """
    device = sample_lens.device
    sample_lens = sample_lens.to(device=device, dtype=torch.long)
    total_len = int(sample_lens.sum().item())
    if total_len == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    positions = torch.arange(total_len, device=device, dtype=torch.long)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]
    return sample_starts[sample_ids] + (sample_lens[sample_ids] - 1 - rel_pos)


def compute_left_padded_reverse_idx(valid_lens: torch.Tensor, max_len: int) -> torch.Tensor:
    """Compute `[B, max_len]` involution reversing valid tokens `[pad_b : max_len]` while keeping `[0 : pad_b]` fixed."""
    device = valid_lens.device
    valid_lens = valid_lens.to(device=device, dtype=torch.long)
    pad_lens = (max_len - valid_lens).clamp_min(0)  # [B]
    cols = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)  # [1, max_len]
    is_valid = cols >= pad_lens.unsqueeze(1)
    flipped = (max_len - 1 - cols) + pad_lens.unsqueeze(1)
    return torch.where(is_valid, flipped, cols)


def pack_per_sample_flat_audio_optional_t(
    prompt_h: torch.Tensor,
    lyric_h: torch.Tensor,
    vocal_ref_h: Optional[torch.Tensor],
    t_h: Optional[torch.Tensor],
    audio_h_flat: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
    *,
    return_reverse_idx: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pack `[prompt, lyric, optional vocal-ref, optional t-token, audio]` per sample.

    Args:
        prompt_h: ``[1, sum(prompt_lens), H]`` packed prompt hidden states.
        lyric_h: ``[1, sum(lyric_lens), H]`` packed lyric hidden states.
        vocal_ref_h: ``[N, V, H]`` per-sample vocal-reference tokens, or None.
        t_h: ``[N, T, H]`` per-sample timestep tokens, or None (block_adaln).
        audio_h_flat: ``[sum(audio_lens_patched), H]`` packed audio patches.
        prompt_lens, lyric_lens, audio_lens_patched: ``[N]`` per-sample lengths.

    Returns:
        ``(packed [1, total_len, H], position_ids [1, total_len])``; position ids
        restart at 0 for each sample, which is how packed attention finds the
        sample boundaries.
    """
    device = audio_h_flat.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    num_vocal_tokens = 0 if vocal_ref_h is None else vocal_ref_h.shape[1]
    num_t_tokens = 0 if t_h is None else t_h.shape[1]

    # Step 1: per-output-position sample id and position relative to that sample's start.
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_t_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    prompt_starts = torch.cumsum(prompt_lens, dim=0) - prompt_lens
    lyric_starts = torch.cumsum(lyric_lens, dim=0) - lyric_lens
    audio_starts = torch.cumsum(audio_lens_patched, dim=0) - audio_lens_patched

    total_len = int(sample_lens.sum().item())
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]

    # Step 2: classify every output position into its segment.
    p_len = prompt_lens[sample_ids]
    l_len = lyric_lens[sample_ids]
    text_end = p_len + l_len
    vocal_end = text_end + num_vocal_tokens
    t_end = vocal_end + num_t_tokens

    is_prompt = rel_pos < p_len
    is_lyric = (rel_pos >= p_len) & (rel_pos < text_end)
    is_vocal = (rel_pos >= text_end) & (rel_pos < vocal_end)
    is_t = (rel_pos >= vocal_end) & (rel_pos < t_end)
    is_audio = rel_pos >= t_end

    # Step 3: concatenate all sources into one table and compute a gather index into it,
    # so the whole packing is a single vectorized gather (no per-sample Python loop).
    vocal_flat = (
        audio_h_flat.new_empty((0, audio_h_flat.shape[-1]))
        if vocal_ref_h is None
        else vocal_ref_h.reshape(-1, vocal_ref_h.shape[-1])
    )
    t_flat = audio_h_flat.new_empty((0, audio_h_flat.shape[-1])) if t_h is None else t_h.reshape(-1, t_h.shape[-1])
    source = torch.cat([prompt_h[0], lyric_h[0], vocal_flat, t_flat, audio_h_flat], dim=0)
    prompt_offset = 0
    lyric_offset = prompt_h.shape[1]
    vocal_offset = lyric_offset + lyric_h.shape[1]
    t_offset = vocal_offset + vocal_flat.shape[0]
    audio_offset = t_offset + t_flat.shape[0]

    source_idx = torch.empty(total_len, device=device, dtype=torch.long)
    source_idx[is_prompt] = prompt_offset + prompt_starts[sample_ids[is_prompt]] + rel_pos[is_prompt]
    source_idx[is_lyric] = lyric_offset + lyric_starts[sample_ids[is_lyric]] + rel_pos[is_lyric] - p_len[is_lyric]
    if vocal_ref_h is not None:
        source_idx[is_vocal] = (
            vocal_offset + sample_ids[is_vocal] * num_vocal_tokens + rel_pos[is_vocal] - text_end[is_vocal]
        )
    if t_h is not None:
        source_idx[is_t] = t_offset + sample_ids[is_t] * num_t_tokens + rel_pos[is_t] - vocal_end[is_t]
    source_idx[is_audio] = audio_offset + audio_starts[sample_ids[is_audio]] + rel_pos[is_audio] - t_end[is_audio]

    packed = source[source_idx].unsqueeze(0)
    position_ids = rel_pos.unsqueeze(0)
    if return_reverse_idx:
        reverse_idx = sample_starts[sample_ids] + (sample_lens[sample_ids] - 1 - rel_pos)
        return packed, position_ids, reverse_idx
    return packed, position_ids


def extract_audio_segments_flat(
    packed_out: torch.Tensor,
    prompt_lens: torch.Tensor,
    lyric_lens: torch.Tensor,
    audio_lens_patched: torch.Tensor,
    num_pt_tokens: int = 1,
    num_vocal_tokens: int = 0,
) -> torch.Tensor:
    """Inverse of pack_per_sample_flat_audio; returns [Total_audio_patches, hidden].

    Vectorized: assigns each packed position to its sample via `bucketize` on sample start offsets,
    then keeps the positions after that sample's prompt, lyric, vocal and pt tokens.
    `num_vocal_tokens` must match the number of vocal-reference tokens packed before pt (default 0).
    """
    device = packed_out.device
    prompt_lens = prompt_lens.to(device=device, dtype=torch.long)
    lyric_lens = lyric_lens.to(device=device, dtype=torch.long)
    audio_lens_patched = audio_lens_patched.to(device=device, dtype=torch.long)
    sample_lens = prompt_lens + lyric_lens + audio_lens_patched + num_vocal_tokens + num_pt_tokens
    sample_starts = torch.cumsum(sample_lens, dim=0) - sample_lens
    total_len = int(sample_lens.sum().item())
    if total_len == 0:
        return packed_out.new_empty((0, packed_out.shape[-1]))
    positions = torch.arange(total_len, device=device)
    sample_ids = torch.bucketize(positions, sample_starts[1:], right=True)
    rel_pos = positions - sample_starts[sample_ids]
    audio_start = prompt_lens[sample_ids] + lyric_lens[sample_ids] + num_vocal_tokens + num_pt_tokens
    is_audio = rel_pos >= audio_start
    return packed_out[0, positions[is_audio]]


class FlowText2Music(nn.Module):
    """The in-context timestep, final-norm, patch-one path used by Flash."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric):
        """Precompute the ODE-invariant projections, embeddings, RoPE and reverse index once per window."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_tail = torch.cat([src_emb, mask_emb, time_emb], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))

        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        prefix_h = torch.cat([prompt_h, lyric_h, vocal], dim=1)
        total_len = prefix_h.shape[1] + 1 + length
        positions = self.transformer.positions(total_len, prefix_h.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)
        self.t_embed.freqs(device)
        return prefix_h, static_tail, music_h, positions, reverse

    def _resolve_vocal_tokens_single(
        self,
        vocal_ref_tokens: Optional[torch.Tensor],
        num_vocal_tokens: Optional[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Resolve `[1, V, hidden]` vocal tokens, preserving `V = 1` stock behavior when inactive."""
        if vocal_ref_tokens is not None:
            v = vocal_ref_tokens.unsqueeze(0) if vocal_ref_tokens.ndim == 2 else vocal_ref_tokens
            return v.to(device=device, dtype=dtype)
        default_v = (
            int(num_vocal_tokens)
            if num_vocal_tokens is not None
            else int(getattr(self.vocal_ref_encoder, "active_num_tokens", 1))
        )
        null_base = self.vocal_ref_encoder.null_token.to(device=device, dtype=dtype)
        if null_base.shape[1] == default_v:
            return null_base
        if null_base.shape[1] == 1:
            return null_base.expand(1, default_v, -1).contiguous()
        return null_base[:, :1, :].expand(1, default_v, -1).contiguous()

    def _project_velocity_fp32(self, audio_out: torch.Tensor) -> torch.Tensor:
        """FP32 output bottleneck: eliminates the 31.7 dB BF16 truncation floor on rank-128 velocity output."""
        p_out_b = None if self.proj_out.bias is None else self.proj_out.bias.float()
        f_b = None if self.flow_head.bias is None else self.flow_head.bias.float()
        depatched = F.linear(audio_out.float(), self.proj_out.weight[:, :, 0].T.float(), p_out_b)
        return F.linear(depatched, self.flow_head.weight.float(), f_b)

    def forward(
        self,
        value,
        source,
        chunk_mask,
        music_tokens,
        time,
        prompt,
        lyric,
        *,
        vocal_ref_tokens: Optional[torch.Tensor] = None,
        num_vocal_tokens: Optional[int] = None,
        soft_music_h: Optional[torch.Tensor] = None,
        soft_music_alpha: float = 0.0,
        prepared=None,
    ):
        """Run the forward at one ODE time on one song, including its padded tail."""
        dtype = self.proj_in.weight.dtype
        if vocal_ref_tokens is None and num_vocal_tokens is None and (soft_music_h is None or float(soft_music_alpha) <= 0.0) and int(getattr(self.vocal_ref_encoder, "active_num_tokens", 1)) == 1:
            length = len(value)
            prefix_h, static_tail, music_h, positions, reverse = (
                prepared if prepared is not None else self.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
            )
            target_emb = self.target_proj(value.to(dtype))
            audio_4d_flat = torch.cat([target_emb, static_tail], dim=-1)
            audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
            time_h = self.t_embed(time).unsqueeze(1)
            packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
            hidden = self.transformer(packed, positions, reverse=reverse, audio_start=packed.shape[1] - length)
            audio_out = hidden[0, -length:]
            depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
            return self.flow_head(depatched)
        length = len(value)
        device = value.device
        pos = torch.arange(length, device=device)
        # Each call starts at the training silence prefix. Time IDs mark every fifth frame.
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        target_emb = self.target_proj(value.to(dtype))
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        audio_4d_flat = torch.cat([target_emb, src_emb, mask_emb, time_emb], dim=-1)
        # These are the patch_size == 1 branches of the native patchifier and depatchifier.
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias)
        discrete_music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        alpha = float(soft_music_alpha)
        if soft_music_h is not None and alpha > 0.0:
            sm_h = soft_music_h[0] if soft_music_h.ndim == 3 else soft_music_h
            music_h = (1.0 - alpha) * discrete_music_h + alpha * sm_h.to(device=device, dtype=discrete_music_h.dtype)
        else:
            music_h = discrete_music_h
        audio_h = audio_h + music_h

        prompt_h = self.prompt_proj(prompt.to(dtype))
        lyric_h = self.lyric_proj(lyric.to(dtype))
        vocal = self._resolve_vocal_tokens_single(vocal_ref_tokens, num_vocal_tokens, device, prompt_h.dtype)
        v_count = int(vocal.shape[1])
        time_h = self.t_embed(time).unsqueeze(1)
        prompt_lens = torch.tensor([prompt_h.shape[1]], device=device)
        lyric_lens = torch.tensor([lyric_h.shape[1]], device=device)
        audio_lens = torch.tensor([length], device=device)
        packed, _, reverse_idx = pack_per_sample_flat_audio_optional_t(
            prompt_h,
            lyric_h,
            vocal,
            time_h,
            audio_h,
            prompt_lens,
            lyric_lens,
            audio_lens,
            return_reverse_idx=True,
        )
        if v_count == 1:
            positions = self.transformer.positions(packed.shape[1], packed.dtype)
        else:
            p_l = int(prompt_h.shape[1] + lyric_h.shape[1])
            pos_1d = torch.cat(
                [
                    torch.arange(p_l, device=device, dtype=torch.long),
                    torch.full((v_count,), p_l, device=device, dtype=torch.long),
                    torch.arange(p_l + 1, p_l + 2 + length, device=device, dtype=torch.long),
                ]
            )
            positions = self.transformer.positions_batched(pos_1d.unsqueeze(0), packed.dtype)
        hidden = self.transformer(packed, positions, reverse=reverse_idx, audio_start=packed.shape[1] - length)
        audio_out = extract_audio_segments_flat(
            hidden, prompt_lens, lyric_lens, audio_lens, num_pt_tokens=1, num_vocal_tokens=v_count
        )
        return self._project_velocity_fp32(audio_out)

    def forward_batched(
        self,
        value: torch.Tensor,
        source: torch.Tensor,
        chunk_mask: torch.Tensor,
        music_tokens: torch.Tensor,
        time: torch.Tensor,
        prompts: Union[torch.Tensor, Sequence[torch.Tensor]],
        lyrics: Union[torch.Tensor, Sequence[torch.Tensor]],
        *,
        vocal_ref_tokens: Optional[Union[torch.Tensor, Sequence[Optional[torch.Tensor]]]] = None,
        num_vocal_tokens: Optional[int] = None,
        soft_music_h: Optional[torch.Tensor] = None,
        soft_music_alpha: float = 0.0,
        prompt_lens: Optional[torch.Tensor] = None,
        lyric_lens: Optional[torch.Tensor] = None,
        audio_lens: Optional[torch.Tensor] = None,
        erg_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """True `dim=0` batched DiT forward `[B, L_max, H]` -> `[B, T_max, 128]` with 0.0 GDN cross-sample bleed."""
        dtype = self.proj_in.weight.dtype
        device = value.device

        if isinstance(prompts, (list, tuple)):
            batch_size = len(prompts)
        else:
            batch_size = int(prompts.shape[0])
        if batch_size < 1:
            raise ValueError("forward_batched requires batch_size >= 1")

        # Broadcast single-song audio/time inputs across B guidance branches when unbatched
        val_b = value.unsqueeze(0).expand(batch_size, -1, -1) if value.ndim == 2 else value
        src_b = source.unsqueeze(0).expand(batch_size, -1, -1) if source.ndim == 2 else source
        cmask_b = chunk_mask.unsqueeze(0).expand(batch_size, -1) if chunk_mask.ndim == 1 else chunk_mask
        codes_b = music_tokens.unsqueeze(0).expand(batch_size, -1) if music_tokens.ndim == 1 else music_tokens
        time_b = time.expand(batch_size) if time.numel() == 1 else time.reshape(batch_size)

        t_max = int(val_b.shape[1])
        if audio_lens is None:
            aud_lens = torch.full((batch_size,), t_max, device=device, dtype=torch.long)
            all_audio_equal = True
        else:
            aud_lens = audio_lens.to(device=device, dtype=torch.long)
            all_audio_equal = bool((aud_lens == t_max).all())

        pos = torch.arange(t_max, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        target_emb = self.target_proj(val_b.to(dtype))
        src_emb = self.src_proj(src_b.to(dtype))
        mask_emb = self.embeddings.mask_embed(cmask_b)
        time_emb = table(marks).unsqueeze(0).expand(batch_size, -1, -1)
        audio_4d = torch.cat([target_emb, src_emb, mask_emb, time_emb], dim=-1)
        audio_h_all = F.linear(audio_4d, self.proj_in.weight[:, :, 0], self.proj_in.bias)

        disc_music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(codes_b))
        alpha = float(soft_music_alpha)
        if soft_music_h is not None and alpha > 0.0:
            sm_b = soft_music_h.unsqueeze(0).expand(batch_size, -1, -1) if soft_music_h.ndim == 2 else soft_music_h
            music_h = (1.0 - alpha) * disc_music_h + alpha * sm_b.to(device=device, dtype=disc_music_h.dtype)
        else:
            music_h = disc_music_h
        audio_h_all = audio_h_all + music_h

        # Project prompts & lyrics
        def _proj_cond(conds, lens_opt, proj_layer):
            if isinstance(conds, torch.Tensor) and lens_opt is None:
                c_b = conds.expand(batch_size, -1, -1) if conds.shape[0] == 1 and batch_size > 1 else conds
                h_b = proj_layer(c_b.to(device=device, dtype=dtype))
                c_lens = torch.full((batch_size,), int(h_b.shape[1]), device=device, dtype=torch.long)
                return h_b, None, c_lens, True
            if isinstance(conds, torch.Tensor):
                c_lens = lens_opt.to(device=device, dtype=torch.long)
                pieces = [conds[b, : int(c_lens[b].item())] for b in range(batch_size)]
            else:
                pieces = [c[0] if c.ndim == 3 else c for c in conds]
                c_lens = (
                    lens_opt.to(device=device, dtype=torch.long)
                    if lens_opt is not None
                    else torch.tensor([int(p.shape[0]) for p in pieces], device=device, dtype=torch.long)
                )
                pieces = [pieces[b][: int(c_lens[b].item())] for b in range(batch_size)]
            flat_in = torch.cat([p.to(device=device, dtype=dtype) for p in pieces], dim=0)
            flat_out = proj_layer(flat_in)
            splits = list(torch.split(flat_out, [int(x) for x in c_lens.tolist()], dim=0))
            equal = bool((c_lens == c_lens[0]).all())
            h_3d = torch.stack(splits, dim=0) if equal else None
            return h_3d, splits, c_lens, equal

        prm_3d, prm_list, prm_lens, prm_eq = _proj_cond(prompts, prompt_lens, self.prompt_proj)
        lyr_3d, lyr_list, lyr_lens, lyr_eq = _proj_cond(lyrics, lyric_lens, self.lyric_proj)

        # Resolve consistent V across all B samples so cond/uncond audio_start RoPE never shifts
        if num_vocal_tokens is not None:
            v_count = int(num_vocal_tokens)
        elif isinstance(vocal_ref_tokens, torch.Tensor):
            v_count = int(vocal_ref_tokens.shape[1] if vocal_ref_tokens.ndim == 3 else vocal_ref_tokens.shape[0])
        elif isinstance(vocal_ref_tokens, (list, tuple)):
            non_null = [v for v in vocal_ref_tokens if v is not None]
            if non_null:
                v0 = non_null[0]
                v_count = int(v0.shape[1] if v0.ndim == 3 else v0.shape[0])
            else:
                v_count = int(getattr(self.vocal_ref_encoder, "active_num_tokens", 1))
        else:
            v_count = int(getattr(self.vocal_ref_encoder, "active_num_tokens", 1))

        null_base = self.vocal_ref_encoder.null_token.to(device=device, dtype=dtype)
        null_row = (
            null_base[0, :1, :].expand(v_count, -1).contiguous()
            if null_base.shape[1] != v_count
            else null_base[0].contiguous()
        )
        if vocal_ref_tokens is None:
            vocal_b = null_row.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        elif isinstance(vocal_ref_tokens, torch.Tensor):
            vt = vocal_ref_tokens.unsqueeze(0) if vocal_ref_tokens.ndim == 2 else vocal_ref_tokens
            vocal_b = (
                vt.expand(batch_size, -1, -1).to(device=device, dtype=dtype).contiguous()
                if vt.shape[0] == 1 and batch_size > 1
                else vt.to(device=device, dtype=dtype).contiguous()
            )
        else:
            v_rows = []
            for item in vocal_ref_tokens:
                if item is None:
                    v_rows.append(null_row)
                else:
                    ir = item[0] if item.ndim == 3 else item
                    v_rows.append(ir.to(device=device, dtype=dtype))
            vocal_b = torch.stack(v_rows, dim=0)

        time_h = self.t_embed(time_b).reshape(batch_size, 1, -1).to(dtype)

        if prm_eq and lyr_eq and all_audio_equal:
            assert prm_3d is not None and lyr_3d is not None
            packed = torch.cat([prm_3d, lyr_3d, vocal_b, time_h, audio_h_all], dim=1)
            l_tot = int(packed.shape[1])
            if v_count == 1:
                pos_1d = torch.arange(l_tot, device=device, dtype=torch.long)
            else:
                p_l = int(prm_3d.shape[1] + lyr_3d.shape[1])
                pos_1d = torch.cat(
                    [
                        torch.arange(p_l, device=device, dtype=torch.long),
                        torch.full((v_count,), p_l, device=device, dtype=torch.long),
                        torch.arange(p_l + 1, p_l + 2 + t_max, device=device, dtype=torch.long),
                    ]
                )
            pos_ids_2d = pos_1d.unsqueeze(0).expand(batch_size, l_tot)
            positions = self.transformer.positions_batched(pos_ids_2d, packed.dtype)
            rev_1d = torch.arange(l_tot, device=device, dtype=torch.long).flip(0)
            audio_start = l_tot - t_max
            hidden = self.transformer(
                packed,
                positions,
                mask=None,
                reverse=rev_1d,
                audio_start=audio_start,
                erg_scale=erg_scale,
            )
            return self._project_velocity_fp32(hidden[:, audio_start:, :])

        # General heterogeneous-length path: left-pad per sample so GDN starts cleanly at state 0
        valid_lens = prm_lens + lyr_lens + v_count + 1 + aud_lens
        l_max = int(valid_lens.max().item())
        pad_lens = l_max - valid_lens
        packed = torch.zeros((batch_size, l_max, audio_h_all.shape[-1]), device=device, dtype=dtype)
        mask_2d = torch.zeros((batch_size, l_max), device=device, dtype=torch.bool)
        pos_ids_2d = torch.zeros((batch_size, l_max), device=device, dtype=torch.long)

        for b in range(batch_size):
            p_h = prm_3d[b] if prm_3d is not None else prm_list[b]  # type: ignore[index]
            l_h = lyr_3d[b] if lyr_3d is not None else lyr_list[b]  # type: ignore[index]
            a_len = int(aud_lens[b].item())
            seq_b = torch.cat([p_h, l_h, vocal_b[b], time_h[b], audio_h_all[b, :a_len]], dim=0)
            pad_b = int(pad_lens[b].item())
            v_len = int(valid_lens[b].item())
            packed[b, pad_b:] = seq_b
            mask_2d[b, pad_b:] = True
            if v_count == 1:
                pos_ids_2d[b, pad_b:] = torch.arange(v_len, device=device, dtype=torch.long)
            else:
                p_l = int(p_h.shape[0] + l_h.shape[0])
                pos_ids_2d[b, pad_b:] = torch.cat(
                    [
                        torch.arange(p_l, device=device, dtype=torch.long),
                        torch.full((v_count,), p_l, device=device, dtype=torch.long),
                        torch.arange(p_l + 1, p_l + 2 + a_len, device=device, dtype=torch.long),
                    ]
                )

        positions = self.transformer.positions_batched(pos_ids_2d, packed.dtype)
        rev_2d = compute_left_padded_reverse_idx(valid_lens, l_max)
        audio_start_arg: Union[int, torch.Tensor] = (l_max - t_max) if all_audio_equal else (l_max - aud_lens)
        hidden = self.transformer(
            packed,
            positions,
            mask=mask_2d,
            reverse=rev_2d,
            audio_start=audio_start_arg,
            erg_scale=erg_scale,
        )

        if all_audio_equal:
            return self._project_velocity_fp32(hidden[:, l_max - t_max :, :])

        out_vel = torch.zeros((batch_size, t_max, 128), device=device, dtype=torch.float32)
        for b in range(batch_size):
            a_len = int(aud_lens[b].item())
            if a_len > 0:
                out_vel[b, :a_len] = self._project_velocity_fp32(hidden[b, l_max - a_len : l_max])
        return out_vel
