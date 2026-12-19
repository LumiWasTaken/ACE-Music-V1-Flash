# Changelog

English · [简体中文](i18n/zh/docs/CHANGELOG.md) · [日本語](i18n/ja/docs/CHANGELOG.md) · [한국어](i18n/ko/docs/CHANGELOG.md)

Notable changes to ACE Music V1 Flash. Versions follow [Semantic Versioning](https://semver.org).

<a id="unreleased"></a>

## 0.3.2

- Playback and WAV, FLAC and MP3 exports interpolate corrupt stretches of up to 100 ms per channel. Longer gaps report their location. The original recording stays intact.
- Desktop exports now allow up to 30 minutes for the service to prepare the file before the transfer begins.
- Editing a piano roll note preserves the pitch of later notes affected by its accidental. Drop an exported inputs JSON file on the page to reuse the settings.
- On Linux, Flash uses native vLLM sampling when the detected CUDA compiler lacks `--compress-mode`. Windows asks the system to return DLL load errors to the worker without a blocking dialog.
- When a model switch fails and the previous selection is restored, the page shows a notice and the service log path when available.
- On ROCm, Flash falls back to the native Qwen3.5 adapter when vLLM lacks the AMD implementation. This lets Flash start on builds such as vLLM 0.33 for Hygon DCUs.
- The new [Hygon DCU guide](HYGON_DCU.md) covers manual setup and song generation on Linux with DTK 26.10 or 26.04.

## 0.3.1

- Playback processes finished audio in four-second blocks to keep temporary memory use down. On NVIDIA GPUs, low-VRAM mode reuses decoder buffers within each request and releases unused blocks when the request ends.
- The player skips redundant waveform and library updates. The playback bar now glows steadily while a song plays.
- Browsers that reject 48 kHz output or cannot load the audio worklet can fall back to the device sample rate or buffered playback. Seeking in buffered mode reuses audio already received. Waiting for playback permission no longer stalls song updates.
- When a batch returns incomplete results, affected songs now report an error instead of leaving the queue waiting. Audio Retake reads only the prefix and overlap it needs.
- Flash accounts for the selected NVIDIA card when choosing a plan. NanoVLLM now rounds the window penalty like PyTorch on CUDA.
- Playback no longer queues behind exports or score transcription. If Web Audio is silent, open the system player on a completed or stopped song to listen to an MP3.
- Narrow touch screens keep playback controls in view. Controls use the selected language while the score renderer loads. Uploaded songs show their duration and any tempo, meter and key available in the score.

## 0.3.0

- Create songs, speech and sound effects in one workspace. Browse the optional audio.cpp catalog by family, language and size. Review licenses before downloading and in the model menu.
- Resolve common downloads offline and use the macOS system proxy. Keep compatible custom builds when reopening Setup. Switching interface language preserves drafts and voice choices.
- Reduce motion in Settings. Cancelling Flash or ACE-Step 1.5 now sends the complete request ID to vLLM.
- When updating, wait for the local service port to close even if the model stops answering during shutdown. If shutdown fails, the dialog shows the command error.
- Windows waits for the service process to exit before replacing its executable. If installation fails, choose **Check for Updates** before quitting to retry without downloading again.

**Upgrading on Windows** — If an older version stops at 100%, quit ACE Music and run the [0.3.0 installer](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/v0.3.0/ACE-Music-Windows-x64-setup.exe) over your existing installation. The new updater takes effect after you install 0.3.0.

## 0.2.2

- Change the vocal octave of a cover while keeping the accompaniment in place, or transpose the whole score. SheetSage2 releases unused Metal buffers during long transcriptions on Apple silicon.
- Choose where to save desktop audio before encoding begins. Cancelling skips the export. The desktop app saves JSON inputs directly, fixing an invalid HTTP address error on Windows. The delete button stays visible in compact libraries.
- Upgrading the CLI preserves models and settings. Native startup checks that a nearby Python installation actually contains ACE Music.
- Downloads use the saved model and folder, reuse compatible local MLX weights and report missing files. Manual MLX precision works with automatic tuning turned off.
- On Windows, the Flash worker tests long vLLM cache paths before warmup. If only the long rename fails, it uses regular compilation without vLLM AOT.
- Desktop updates can download automatically after you opt in. Quitting with the service still running defers installation.

## 0.2.1

- Load a local LoRA adapter for Flash, YuE2 or ACE-Step 1.0 / 1.5. Adjust its strength or remove it from Compose.
- Preview a Flash plan without generating audio. Edit its six fields in Compose, or use `acemusic plan` and `acemusic run --plan`.
- Save and import JSON inputs for original Flash songs. Import checks the active LoRA and fills the form without starting a song.
- Retry stalled Flash music generation from the last good tokens. Split the final PyTorch decoder convolution into smaller blocks on ROCm to limit its temporary memory.
- Improve Windows song deletion, multi-GPU selection, startup on 8 GB Turing GPUs, decoder precision selection and seeking during playback. Retakes keep the original loop depth.

## 0.2.0

- Install YuE2, ACE-Step 1.5 and ACE-Step 1.0 alongside Flash. Switch installed models from Compose and configure them in Settings.
- Filter prompts by source, check generation progress and see which model made each song. Uploaded tracks have their own label. Adjust playback volume independently of exports.
- Reduce memory use on Apple silicon and Intel GPUs and reuse work during PyTorch audio generation.
- Improve service recovery, FFmpeg discovery on macOS and startup from Linux AppImages. The local API now rejects requests from other sites.

## 0.1.2

- Settings shows the active backend, hardware and memory limits. You can adjust the audio budget and vLLM cache, and see when launch arguments override saved limits. Editing the form preserves manual drafter and audio compilation choices.
- Use `acemusic profile --save report.json` to save a benchmark with its launch settings. CUDA memory readings now work when PyTorch reports a GPU UUID without its prefix.
- Generate a cover from the transcribed score of an uploaded song. Playback controls follow the selected song during replay, switching and stopping. Stranded queue entries can be deleted after a restart.
- Turing GPUs such as the T4 and RTX 20 series use FP16 by default. Transformers now receives the cache argument supported by the installed version.
- The planning stage excludes music tokens on vLLM, nano-vLLM and Transformers. Audio prefetch failures report the original error and cancel the pending language model request.

## 0.1.1

- Added desktop updates and a CLI update check. Apple silicon downloads the MLX-quantized language model. The audio decoder converts to FP16 before transfer to the GPU.

## 0.1.0

- The `acemusic` program: command line, background service, web page, library and HTTP API.
- One-line install for macOS, Linux and Windows (`install.sh`, `install.ps1`).
- Three backends: MLX on Apple silicon, vLLM and PyTorch on NVIDIA and AMD GPUs, C++ on llama.cpp and ggml for other devices.
- Streaming generation, scores in ABC notation, covers from a transcribed score, retakes, and FLAC, MP3 and WAV export.
- `acemusic profile` to benchmark a computer, and an agent skill in `skills/acemusic`.
