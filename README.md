### ACE-Music-Studio Extension (`SpecEncoder-4096` • `SpecRefiner-4096` • `SemanticTokenizer-25Hz`)

> **Local Community Derivative Notice:** This repository is a local, open-source derivative built for the community-licensed weights of **[ACE Music](https://acemusic.ai)** (`ACE Music v1 Flash`). It runs offline on local hardware — **this is not the hosted `acemusic.ai` cloud service**, and it is **not affiliated with, sponsored by, or endorsed by TimeDomain, Inc.**
>
> *ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*

- **Full Studio Documentation, CLI, Architecture & 16 Audio Demos:** **[`STUDIO_README.md`](STUDIO_README.md)**
- **Checkpoints & Inline Audio Card:** [`huggingface.co/Luni/ACE-Music-V1-Flash-Studio`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio)
- **Synchronized A/B Browser Player:** [`huggingface.co/spaces/Luni/ACE-Music-Studio`](https://huggingface.co/spaces/Luni/ACE-Music-Studio)
- **ComfyUI Custom Nodes:** [`github.com/LumiWasTaken/ComfyUI-ACE-Music-V1-Flash-Studio`](https://github.com/LumiWasTaken/ComfyUI-ACE-Music-V1-Flash-Studio)
- **Setup:** `pip install -e ".[pytorch,studio]"` then `python -m acemusic.studio.cli download` and `python -m acemusic.studio.cli doctor --strict-load`

---

<p align="center"><img src="docs/images/flash-logo.jpg" alt="ACE Music v1 Flash" width="160"></p>
<h1 align="center">ACE Music V1 Flash</h1>
<h3 align="center">Loop Is All You Need for SOTA Music Generation</h3>
<p align="center">
    <a href="https://acemusic.ai"><img src="https://img.shields.io/badge/ACE%20Music-acemusic.ai-111111" alt="ACE Music"></a>
    <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Space"></a>
    <a href="https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/ModelScope-model-624AFF?logo=modelscope&logoColor=white" alt="ModelScope"></a>
    <a href="https://acemusic.ai/acemusic-v1-flash/"><img src="https://img.shields.io/badge/Project-page-2EA44F" alt="Project page"></a>
    <a href="https://ace-music.github.io/ACE-Music-V1-Flash/"><img src="https://img.shields.io/badge/Docs-guide-EA580C" alt="Documentation"></a>
    <a href="https://discord.gg/PeWDxrkdj7"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

English · [简体中文](docs/i18n/zh/README.md) · [日本語](docs/i18n/ja/README.md) · [한국어](docs/i18n/ko/README.md)

**ACE Music v1 Flash** is the edition of ACE Music v1 trained specifically for local inference; ACE Music v1 is ranked first on [AA](https://artificialanalysis.ai/music/leaderboard/vocals). Flash combines fast inference with the highest scores for song quality and prompt adherence among the open-weight models we compared on [WSB](https://huggingface.co/datasets/m-a-p/WildSongBench) and [ASB](docs/RESULTS.md#ace-song-bench-asb). It is built on [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) modified into a [**looped transformer**](https://arxiv.org/abs/2610.23036), and it streams whole songs on your own machine faster than they play. Open source, free, local first. If you would rather not install anything, try it online at [acemusic.ai](https://acemusic.ai/acemusic-v1-flash/).

<p align="center">
  <a href="docs/MODELS.md"><b>Models</b></a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#docs"><b>Docs</b></a>
</p>

<p align="center">
  <img src="docs/images/overview.png" alt="WildSongBench overall index against time to first audio for eleven systems: Flash is the fastest, and every system except Mureka 9 is both slower and lower" width="56%">
  <a href="https://artificialanalysis.ai/music/leaderboard/vocals"><img src="docs/images/aa-vocal-leaderboard.png" alt="Artificial Analysis vocal leaderboard, 3 December 2026: the hosted ACE Music v1 is first with Elo 1158" width="41%"></a>
</p>

<p align="center">
  <img src="docs/images/app-page.webp" alt="Write a description and lyrics, press Generate, listen while the song is still being made and see its score" width="100%">
</p>

<p align="center">
  <a href="docs/APP.md#the-studio"><img src="docs/images/studio-page.png" alt="The Studio: a song split into stems on one timeline, with the bass notes open in the piano roll" width="32%"></a>
  <a href="docs/APP.md#spin-new-songs-one-after-another"><img src="docs/images/spin.webp" alt="Spin: start from a disc, add City Pop and a saxophone, and the next song follows" width="32%"></a>
  <a href="docs/APP.md#music-videos"><img src="docs/images/music-video.webp" alt="Scenes from one music video, drawn from the song itself" width="32%"></a>
</p>

<p align="center">📖 More features and step-by-step guides: <a href="https://ace-music.github.io/ACE-Music-V1-Flash/"><b>documentation site</b></a></p>

<a id="models"></a>

The desktop app supports [audio models for songs, speech and sound effects](docs/MODELS.md) in one workspace.

### What Flash can do

- 🎤 **A whole song from one prompt.** Up to 10 minutes of 48 kHz stereo, sung in 30 languages or instrumental, from a description and optional lyrics.
- ⚡ **You hear it while it is written.** First audio after 4.4 s on an RTX 5090 and 10.7 s on an M5 Max; a 3 min 40 s song is finished in 55 s.
- 💻 **Your hardware is enough.** Apple silicon, NVIDIA, AMD, Vulkan or CPU, down to an 8 GB laptop GPU.
- 🎼 **The score is yours to edit.** Flash can write melody and chords in ABC notation first, follow your changes, and cover a song you give it. Move the vocal by an octave or transpose the whole score for a different voice.
- 🎚️ **Stems, MIDI and new voices.** Split any song, yours or uploaded, into vocals, drums, bass and more with audio.cpp models. See the [Studio guide](docs/APP.md#the-studio).
- 📻 **Spin.** New songs one after another. Change the genre, instruments, mood, voice or lyrics while you listen. See the [Spin guide](docs/APP.md#spin-new-songs-one-after-another).
- 🖼️ **Artwork.** Draw a song's cover on your computer with one of 39 image models. See [Artwork](docs/APP.md#artwork).
- 🎬 **Music videos.** 41 themes drawn from the song itself, or clips made by a video model on your computer or an online service, saved as MP4 in 16:9, 9:16 or 1:1. See [Music videos](docs/APP.md#music-videos).
- 🎛️ **Plan · JSON** Preview a Flash plan before making audio. Edit the description, language, tempo, key, meter and duration. Save the inputs as JSON to reuse them later.
- 🧰 **One program for every use.** `acemusic` is a desktop app, a web page, a command line, a background service with an HTTP API, and an agent skill.

## Install

**Download the app.** The [latest release](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest) has installers: `.dmg` for macOS, setup `.exe` or `.msi` for Windows, `.deb`, `.rpm` or `.AppImage` for Linux. The first launch picks the configuration for your GPU and downloads the models. Direct downloads of the newest version: [macOS (Apple silicon)](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-macOS-arm64.dmg) · [Windows](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Windows-x64-setup.exe) · [Linux AppImage](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Linux-x86_64.AppImage). The app then updates itself.

**First launch on macOS**

1. Open the `.dmg`, drag **ACE Music** to **Applications**, then open it from there.
2. If macOS can’t verify the app and you trust the download, go to **System Settings → Privacy & Security**, scroll down and click **Open Anyway**. On macOS 14, you can also right-click **ACE Music** in Finder and choose **Open**.

If macOS says the app is **damaged**, delete that copy and download it again from the official release above. [Apple’s guide](https://support.apple.com/en-us/102445)

**Or install from a terminal.** One line installs the program, its Python environment and the models for your GPU:

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

Then make a song from one of the 200 built-in examples (`acemusic examples` lists them), or from your own description:

```sh
acemusic run --example 009 -o duet.flac
acemusic run "your description of the song" --lyrics-file lyrics.txt -o song.flac
```

The first run starts a background service. Open http://127.0.0.1:23765 for the page: it plays the song as it arrives, shows its score and keeps every version.

📖 **[Install guide](docs/INSTALL.md)**: what each machine needs (about 13 GB of disk, from 8 GB of GPU memory), every backend and precision, and installing from source.

In **Prompts**, filter examples by source, language or style. Selecting an example changes the description and lyrics only. The volume control in the play bar adjusts playback without changing exported audio.

## Evaluation

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/quality-dark.svg">
    <img src="docs/images/quality-light.svg" alt="SongBench mean on WildSongBench for ten open-weight models: Flash is highest at 6.582, then YuE2 at 6.494" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/control-dark.svg">
    <img src="docs/images/control-light.svg" alt="Q3O prompt adherence on WildSongBench for ten open-weight models: Flash is highest at 4.791, then YuE2 at 4.682" width="49%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Time to first audio and real-time factor on eleven machines; every one is faster than real time" width="100%">
</picture>

- **Overall.** On WildSongBench, Flash has the fastest first audio and the highest overall index of any open-weight model: 83.28, averaging the quality and text-alignment indices computed as in the YuE2 paper. Only Mureka 9 scores higher (83.94), and it takes 16 s to start. The inputs are in [Results](docs/RESULTS.md#quality-and-speed-overview).
- **Quality.** On WildSongBench, the benchmark of the YuE2 paper, Flash has the highest SongBench score of the open-weight models: 6.582, ahead of YuE2 at 6.494.
- **Control.** Flash also follows its prompt most closely: 4.791 on Q3O, where Qwen3-Omni rates how well each song matches its description. No system in the YuE2 paper's tables, hosted or open, scores higher.
- **Speed.** Every machine we measured writes a song faster than it plays, from 8 times faster on an RTX 5090 to 1.2 times on a 16 GB Radeon.

[Results](docs/RESULTS.md) has every table, including all rows of the YuE2 paper. [Reproduce the results](docs/REPRODUCE.md) lists the prompts, seeds and scorers.

## Architecture

**The looped transformer.** The language model is Qwen3.5 2B with its 24 layers used as 32, in the prelude–recurrent block–coda layout of [Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036). The middle 8 layers, the recurrent block, run twice per token by default. The same weights support one, two or three passes. Before each pass an input write mixes the prelude's output into the state kept from the previous pass, so the second pass refines the first. Flash gets the depth of a larger model for the weights and memory of a smaller one, which is what lets it run on a laptop.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/loop-dark.svg">
  <img src="docs/images/loop-light.svg" alt="One token passes the eight prelude layers, the eight recurrent-block layers twice, and the eight coda layers" width="100%">
</picture>

<p align="center"><sub>One token (the dot) passes the 8 prelude layers, the 8 recurrent-block layers twice (orange), and the 8 coda layers.</sub></p>

**Passes through the recurrent block.** The default is two passes. The weights were trained at all three depths. The WildSongBench mean is 6.463, 6.484 and 6.509 at one, two and three passes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/second-pass-dark.svg">
  <img src="docs/images/second-pass-light.svg" alt="WildSongBench results with one, two and three passes: SongBench mean 6.463, 6.484 and 6.509; Q3O 4.787, 4.741 and 4.756; SongBench musicality 5.629, 5.658 and 5.677" width="100%">
</picture>

<p align="center"><sub>Same weights and decoder, 192 prompts with a score, two candidates per prompt. <a href="docs/RESULTS.md#passes-through-the-core">Every metric</a>.</sub></p>

**From a prompt to audio.** Three models run in a chain, and the audio is streamed while the song is still being written:

- **The looped language model** writes a plan, an optional score in ABC notation, then 25 music tokens per second.
- **DSpark**, a draft model, proposes several tokens at once; the language model keeps the ones it would have sampled.
- **A 2B DiT and a convolutional decoder** turn tokens into audio one 30.72 s window at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
  <img src="docs/images/pipeline-light.svg" alt="Description and lyrics pass the language model, the DiT and the audio decoder; streamed windows overlap" width="100%">
</picture>

<p align="center"><sub>Orange: the language model and what it writes. Blue: the DiT and the audio decoder. Bottom: streaming windows; light blue is rendered again so each window continues the last.</sub></p>

[How it works](docs/HOW_IT_WORKS.md) has the details.

## Usage

| Command | What it does |
| --- | --- |
| `acemusic run DESCRIPTION` | make a song; `--lyrics-file`, `--duration`, `--seed`, `--abc` (write a score first), `--cover SONG_OR_FILE`, `-o FILE` |
| `acemusic examples` | 200 example prompts in 30 languages; use one with `run --example ID` |
| `acemusic list` / `show SONG` | the library, and one song's plan, lyrics and score |
| `acemusic retake SONG --at 30` | keep the first 30 s and write the rest again |
| `acemusic export SONG -o song.mp3` | save a song as FLAC, MP3, WAV, AAC (`.m4a`), Opus or Ogg Vorbis (`.ogg`) |
| `acemusic separate SONG -o stems/` | split a song into stems with an installed audio.cpp model |
| `acemusic picture SONG` | draw artwork for a song with an installed image model |
| `acemusic service start` / `stop` | load the models in the background, or release them |
| `acemusic profile` | benchmark this computer |
| `acemusic update` | check whether a newer release is published |

Coding agents can install and drive `acemusic` through the bundled skill, [skills/acemusic](skills/acemusic/SKILL.md):

```sh
npx skills add ACE-Music/ACE-Music-V1-Flash
```

In Claude Code: `/plugin marketplace add ACE-Music/ACE-Music-V1-Flash`, then `/plugin install acemusic@acemusic`. For Gemini: `gemini skills install https://github.com/ACE-Music/ACE-Music-V1-Flash.git --path skills/acemusic`.

In the app, **Settings** › **AI assistants** does this for ChatGPT, Claude, Cursor and Gemini CLI with one click.

## Docs

The same guides are easier to browse and search on the [documentation site](https://ace-music.github.io/ACE-Music-V1-Flash/).

| Document | What it covers |
| --- | --- |
| [Install and models](docs/INSTALL.md) | every machine and precision, the 8 GB mode, installing from source, where the models go |
| [Optional audio.cpp backend](docs/AUDIOCPP.md) | local GGUF models for music, speech and sound effects, build selection and rollback |
| [Image models with sd.cpp](docs/SDCPP.md) | artwork models, your own weights, engine versions and rollback |
| [Moore Threads GPUs](docs/MUSA.md) | preparing a MUSA environment by hand: PyTorch, vLLM and MATE, and the precisions the card runs |
| [Command line](docs/CLI.md) and the [command reference](skills/acemusic/references/cli.md) | every command by task, and every option |
| [App guide](docs/APP.md) and [desktop client](docs/desktop.md) | the page and the desktop app: making, editing and covering songs, Spin, the Studio, artwork, music videos, the library, settings |
| [HTTP API](docs/API.md) | every request the service accepts, with examples |
| [Covers](docs/COVER.md) | following a recording or an ABC score |
| [Writing prompts](docs/PROMPTING.md) | how to write the description and lyrics, and the settings that override them |
| [How it works](docs/HOW_IT_WORKS.md) | the three models, the looped transformer, streaming |
| [Results](docs/RESULTS.md) and [reproducing them](docs/REPRODUCE.md) | every quality and speed table, the YuE2 paper's rows, prompts, seeds and scorers |
| [Benchmark your machine](docs/PROFILE.md) | `acemusic profile` and how to read it |
| [Hygon DCU](docs/HYGON_DCU.md) | preparing a DTK environment by hand: PyTorch, Triton and vLLM, and the precisions the card runs |
| [Development](docs/DEVELOPMENT.md) | building from source, the folders, tests and the internal interfaces |
| [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md) | the work this model builds on, and the licences of the code it includes |

## License

The source code in this repository is licensed under the [Apache License 2.0](LICENSE). Flash weights are released under the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE). Third-party components retain their respective licenses, listed in [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md). [Model packages and licenses](docs/catalog/models.md)

## Citation

If Flash is useful in your work, please cite it:

```BibTeX
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```

Flash builds on looped transformers, Qwen3.5, DSpark, YuE2, εar-VAE2, SheetSage2, ACE-Step 1.5 and others: see [Acknowledgements and third-party code](docs/ACKNOWLEDGEMENTS.md).

## Star History

<a href="https://www.star-history.com/?repos=ace-music%2Face-music-v1-flash&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
 </picture>
</a>
