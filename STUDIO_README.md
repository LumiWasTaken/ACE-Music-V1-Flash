# ACE-Music-Studio (`SpecEncoder-4096` + Local Editing & Stem Workbench)

> **Local Community Derivative Notice:** This repository is a local, open-source derivative built for the community-licensed weights of **[ACE Music](https://acemusic.ai)** (`ACE Music v1 Flash`). It runs offline on local hardware — **this is not the hosted `acemusic.ai` cloud service**, and it is **not affiliated with, sponsored by, or endorsed by TimeDomain, Inc.**
>
> *ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*

Local audio-to-latent encoding, section inpainting, track continuation, and optional post-generation stem vocal conversion built on [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) (`v0.4.0`).

- **Companion Checkpoints & Audio Card:** [`huggingface.co/Luni/ACE-Music-V1-Flash-Studio`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio)
- **Interactive A/B Demo Player:** [`huggingface.co/spaces/Luni/ACE-Music-Studio`](https://huggingface.co/spaces/Luni/ACE-Music-Studio)
- **ComfyUI Custom Nodes:** [`github.com/LumiWasTaken/ComfyUI-ACE-Music-V1-Flash-Studio`](https://github.com/LumiWasTaken/ComfyUI-ACE-Music-V1-Flash-Studio)

---

## Audio Demo Showcase (`demo_01` – `demo_16`)

> **Interactive A/B Player:** Compare Before/After pairs synchronously at the same timestamp in the **[ACE-Music-Studio Space](https://huggingface.co/spaces/Luni/ACE-Music-Studio)** or listen inline on the **[Hugging Face Model Card](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio)**.

### Part 1 — Full-Song Flash ACE & Multilingual Showcase

- **[▶ `demo_01.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_01.mp3) — Neon Outrun Horizon**  
  *1980s Analog Outrun Synthwave* · `Instrumental` · `112 BPM` · `2:30` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_02.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_02.mp3) — East Coast Midnight Loop**  
  *1990s Jazz-Piano Boom-Bap Hip-Hop* · `English (EN)` · `94 BPM` · `2:25` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_03.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_03.mp3) — Golden Brass Arena**  
  *Orchestral Stadium Brass & 808 Trap* · `English (EN)` · `138 BPM` · `2:19` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_04.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_04.mp3) — Coastal Highway Starlight**  
  *1980s Midnight City-Pop & Synth-Funk* · `English (EN)` · `108 BPM` · `2:29` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_05.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_05.mp3) — Tokyo Bay Express**  
  *1980s Japanese Midnight City-Pop* · `Japanese (JA / 日本語)` · `108 BPM` · `2:30` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_06.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_06.mp3) — Northern Dawn Choir**  
  *Symphonic Choir & Brass Orchestral Anthem* · `Russian (RU / Русский)` · `92 BPM` · `2:30` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_07.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_07.mp3) — Kling, Glöckchen Snowhop**  
  *Upbeat Holiday Big-Band Swing-Pop* · `Bilingual (EN / DE)` · `128 BPM` · `2:22` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_08.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_08.mp3) — Schildkröte — Shield Toad**  
  *Indie Chiptune Synth-Pop* · `Bilingual (EN / DE)` · `124 BPM` · `2:19` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_09.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_09.mp3) — Northern Fjords Overture**  
  *Cinematic Symphonic String & Horn Score* · `Instrumental` · `96 BPM` · `2:35` · *Full-Song Master (-14 LUFS)*
- **[▶ `demo_10.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_10.mp3) — Fireside Snowfall Trio**  
  *Intimate Acoustic Piano & Double-Bass Jazz* · `Instrumental` · `88 BPM` · `2:25` · *Full-Song Master (-14 LUFS)*

### Part 2 — SpecEncoder-4096 Latent Inversion Roundtrip (Before vs After)

- **[▶ `demo_11.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_11.mp3) — Velvet Archtop Groove (Original)**  
  *Lo-Fi Jazz Guitar & Rhodes* · `Instrumental` · `82 BPM` · `2:50` · *Before — Original 48 kHz Stereo Audio*
- **[▶ `demo_12.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_12.mp3) — Velvet Archtop Groove (Inverted Roundtrip)**  
  *Lo-Fi Jazz Guitar & Rhodes* · `Instrumental` · `82 BPM` · `2:50` · *After — SpecEncoder-4096 (25 Hz) -> Frozen Decoder*
- **[▶ `demo_13.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_13.mp3) — Bamboo Garden Dawn (Original)**  
  *Acoustic Shakuhachi Flute & Koto* · `Instrumental` · `65 BPM` · `3:29` · *Before — Original 48 kHz Stereo Audio*
- **[▶ `demo_14.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_14.mp3) — Bamboo Garden Dawn (Inverted Roundtrip)**  
  *Acoustic Shakuhachi Flute & Koto* · `Instrumental` · `65 BPM` · `3:29` · *After — SpecEncoder-4096 (25 Hz) -> Frozen Decoder*

### Part 3 — SpecRefiner-4096 Upper-Band Pass (Before vs After)

- **[▶ `demo_15.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_15.mp3) — Sunset Cruiser (Stock Decoder)**  
  *Analog Outrun Synthwave* · `Instrumental` · `104 BPM` · `3:14` · *Before — Stock SpecDecoder Output*
- **[▶ `demo_16.mp3`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio/resolve/main/demos/demo_16.mp3) — Sunset Cruiser (SpecRefiner-4096)**  
  *Analog Outrun Synthwave* · `Instrumental` · `104 BPM` · `3:14` · *After — SpecRefiner-4096 (> 4.5 kHz Mid/Side Pass)*

---

## What This Fork Adds (and Current Architectural Scope)

Stock `ACE-Music-V1-Flash` (`v0.4.0`) ships a looped `Qwen3.5` music language model, a `25 Hz` `128-channel` flow-matching DiT, and a decode-only `48 kHz` stereo `SpecDecoder`. Default generation behavior in `acemusic` matches upstream `v0.4.0` while adding opt-in `ACEMUSIC_UNLIMITED_TEXT=1` support, NVIDIA Blackwell Triton `causal_conv1d` acceleration when the compiled `causal_conv1d` wheel is absent, `20.5–22.5 kHz` raised-cosine ultrasonic carrier tapering with `2048`-sample chunk seam crossfading, slope-detrended static quality gating, and `?raw=1` linear export.

`acemusic.studio` adds:

- **`SpecEncoder-4096` (`AceSpecEncoderV2`, `84.15M` parameters):** Maps `48 kHz` stereo waveforms directly into the frozen `SpecDecoder`'s `128-D @ 25 Hz` latent space (`78.1M` dual-resolution STFT + `SnakeBeta` + RoPE base encoder, plus a `6.0M` closed-loop spectral residual corrector active whenever `spec_decoder` is supplied).
- **Waveform Editing (`FlowEdit`, `inpaint`, `extend`):** Latent restyling, section replacement (`inpaint` with `25 ms` raised-cosine waveform crossfade leaving samples outside `[t_a - 25ms, t_b + 25ms]` unmodified), and external audio continuation (`Session.fork_external`).
- **`SemanticTokenizer-25Hz` (`AceSemanticTokenizerV2`, `115.84M` total / `22.2M` trained adapter parameters):** Predicts `25 Hz` discrete `<|00000|>..<|32767|>` structural reference tokens using `OpenMuQ/MuQ-large-msd-iter`, `openai/whisper-large-v3`, and frozen upstream `ACE-Music-V1-Flash` token tables (`93.6M` elements).
- **`SpecRefiner-4096` (`SpecRefinerUniversal4096`, `23.50M` parameters, opt-in `--refiner` / `ACEMUSIC_SPEC_REFINER=1`):** Leaves STFT bins `0..384` (`< 4.5 kHz`) unmodified (`~72.5 dB` iSTFT roundtrip SI-SDR) and applies a bounded Mid mask (`[0.03, 1.00]`, `-30 dB` floor) plus width-headroom-gated odd-equivariant Mid-to-Side quadrature rotation above `4.5 kHz` (`1,000`-step checkpoint; disabled by default).
- **Post-Generation Stem Vocal Pipeline (External to ACE DiT):**
  > **Transparency Note on Voice Conversion:** Stock `ACE-Music-V1-Flash` ships only a single static `[2048]` learned null vector in its DiT vocal-reference slot (`model.vocal_ref_encoder.null_token`), so the base DiT itself never sees a target voice. All vocal timbre conversion in `acemusic.studio` currently runs **outside ACE** as a post-generation pipeline: stem separation (`MelBandRoFormer`, with automatic `torchaudio` `HDemucs` fallback) -> `48 kHz RVC v2` (`ContentVec` + `RMVPE`) -> stem remix. In-DiT vocal conditioning via LoRA adaptation of the DiT layers is experimental work in progress and is not shipped here.

---

## Installation & Downloading Checkpoints

```bash
# 1. Install base package + Studio dependencies
pip install -e ".[pytorch,studio]"

# 2. Download the 3 companion Studio checkpoints + configs from Hugging Face
python -m acemusic.studio.cli download

# (Optional) Pre-download 48 kHz RVC v2 base weights (ContentVec, RMVPE, f0G48k)
python -m acemusic.studio.cli download --with-rvc-base

# 3. Verify all Studio and upstream ACE-Music-V1-Flash paths & strict loadability
python -m acemusic.studio.cli doctor --strict-load
```

### Required & Optional Models Checked by `doctor`

- **Upstream `ACE-Music/ACE-Music-V1-Flash` (`~/.cache/acemusic/models/`):** `lm/`, `dit/`, `decoder/` (installed via `acemusic setup`).
- **Companion Studio Checkpoints (`Luni/ACE-Music-V1-Flash-Studio` -> `~/.cache/acemusic/models/studio/`):**
  - `spec_encoder_4096.safetensors` + `spec_encoder_config.json`
  - `spec_refiner_4096.safetensors` + `refiner_config.json`
  - `semantic_tokenizer_25hz.safetensors` + `semantic_tokenizer_config.json` (downloads `OpenMuQ/MuQ-large-msd-iter` and `openai/whisper-large-v3` on first use)
- **Optional RVC v2 Vocal Pipeline (`--with-rvc-base`):**
  - `lj1995/VoiceConversionWebUI` (`f0G48k.pth`, `f0D48k.pth`, `rmvpe.pt`) & `lengyue233/content-vec-best`
  - Optional `MelBandRoFormer` vocal/karaoke/dereverb checkpoints under `studio/separator/` (falls back with an explicit warning to `torchaudio` `HDEMUCS_HIGH_MUSDB_PLUS` when absent).

---

## Ballpark Timings (Modern CUDA GPU, BF16)

- **`SpecEncoder-4096` Stereo Latent Inversion (`~3 min` track, 1-pass):** `< 0.5 s`
- **`SpecRefiner-4096` Upper-Band Pass (`~3 min` track):** `< 0.5 s`
- **Full-Song Generation (`~2.5 min` track, `48` steps, warm engine):** `~25 s`
- **Voice Enrollment + `48 kHz RVC v2` Fine-Tune (`~30–45 s` clean refs):** `~35 s`
- **Stem Separation + `48 kHz RVC v2` Vocal Conversion (`~3.5 min` track):** `~28 s` (`~9 s` with cached stems)
- **Cached Stem Re-Mix (`acemusic.studio.cli mix`, CPU):** `~0.2 s`

---

## Quickstart & Reproducible Evaluation

```bash
# Launch local Gradio Studio UI (requires checking the Rights & Consent box for uploads)
python -m acemusic.studio.cli ui --host 127.0.0.1 --port 7860

# Generate an instrumental or vocal track
python -m acemusic.studio.cli generate \
  --instrumental \
  --prompt "1980s analog outrun synthwave, Juno arpeggios, gated drums" \
  --out-dir ./outputs/synthwave_demo

# Surgical section inpainting (local file only)
python -m acemusic.studio.cli inpaint \
  --source ./outputs/synthwave_demo/final_studio_master_24bit_48k.flac \
  --start-sec 24.0 --end-sec 34.0 \
  --prompt "Melodic electric guitar solo" \
  --out-dir ./outputs/inpaint_demo

# Run objective roundtrip SI-SDR / Multi-Resolution STFT evaluation on a folder of audio
python -m acemusic.studio.eval_checkpoints --audio-dir ./eval_tracks --device cuda
```

---

## Tuning Notes & Known Edge-Cases

- **Backing Choir Stabs Sound Quieter After Stem Conversion:** `lead_only` mutes the backing vocal stem to avoid duet bleed. Switch `--harmony-mode original_harmonies` via `acemusic.studio.cli mix` (`~0.2 s` on CPU).
- **Spoken / Rap Reference Timbre Sounds Too Deep:** `auto_octave` shifts in whole `±12` semitone octaves for sung key lock; for rap/spoken delivery use `--pitch-mode manual --semitone-shift -5`.
- **Washy High-Band Cymbals on Certain Seeds:** Check `post_gen_advisories` in `studio_report.json` to re-roll the seed or test `--refiner`.

---

## License, Attribution & Acceptable Use Notice

- **Local Community Derivative & Attribution:** Built on the community-licensed weights of **[ACE Music](https://acemusic.ai)** (`ACE Music v1 Flash`) as an offline local workflow. Not affiliated with or endorsed by TimeDomain, Inc.
- **Copyright Notice (§3.3):** *ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*
- **Dual Licensing (Code vs. Weights):**
  - **Source Code (`acemusic/`):** **Apache License 2.0** (`LICENSE`). Modified upstream files carry `# Notice of Modification:` headers per Apache-2.0 §4(b) and Community License §3.2.
  - **Model Weights & Model Derivatives:** **[ACE Music v1 Flash Community License Agreement](LICENSE-WEIGHTS)** (`LICENSE-WEIGHTS` & `NOTICE`). Offering a commercial hosted music-generation service or exceeding the §4.2 revenue threshold requires a separate commercial agreement from TimeDomain, Inc. (`support@acemusic.ai`).
- **Acceptable Use & Voice Consent (§5 & Exhibit A):**
  1. **No Unconsented Voice Imitation:** Only use your own voice, your own original songs, or audio for which you hold explicit legal permission. Never imitate any real singer or person without their prior consent.
  2. **Model Training Restriction:** Do not use the Licensed Works or Outputs to train unrelated AI models.
  3. **`"AS IS"` Disclaimer:** Provided **"AS IS"** without warranties of any kind.
