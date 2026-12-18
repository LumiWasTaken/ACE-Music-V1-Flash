# Hygon DCU (DTK)

English · [简体中文](i18n/zh/docs/HYGON_DCU.md) · [日本語](i18n/ja/docs/HYGON_DCU.md) · [한국어](i18n/ko/docs/HYGON_DCU.md)

DTK is Hygon's compute platform, a ROCm derivative; DAS is the matching set of PyTorch, Triton and kernel wheels. This page prepares a DTK environment for ACE Music V1 Flash on Linux x86-64 and runs the whole pipeline — language model, DiT and audio decoder — on one card, writing 48 kHz stereo. It was checked on a **BW accelerator (gfx936, 80 compute units, 64 GB)** in two environments: DTK 26.10 with CPython 3.12, PyTorch 2.13 and vLLM 0.33, and DTK 26.04 with CPython 3.11 and PyTorch 2.9.

Nothing here uses uv, and there is no lock file to follow: the DTK wheels come from Hygon's own package indexes and are pinned to one Python version and one PyTorch build, so they are installed with pip into a virtual environment you own.

The service does not prepare this environment for you. `acemusic setup` installs the locked NVIDIA CUDA environment and has nothing to install here; prepare the environment below, then point `ACEMUSIC_PYTHON` at its interpreter.

Three things decide how the card is used, and the first two are not independent on this card:

- **Backend.** vLLM's DTK 26.10 build is the faster of the two and is what the speed numbers below lead with. The captured-graph runtime (`--lm-backend nanovllm`) needs no vLLM at all — only a DAS PyTorch and Triton — and is the route to take on a DTK 26.04 image, or anywhere the vLLM wheels are out of reach.
- **Precision.** **The best precision differs by backend, which is the one result here likely to surprise.** On vLLM, bfloat16 is fastest and INT4 is 50% slower; on the captured-graph runtime, INT4 is 33% faster than bfloat16. Same card, same checkpoint — what differs is whose 4-bit kernel runs. Pick the precision for the backend, not the other way round. INT8 does not load at all on vLLM here.
- **Audio mode.** Streaming starts the audio at 28 s and finishes the song at 77 s; `--whole-song` is silent until 71 s and finishes there. The 8% is what the early start costs, on every song, and whether it is worth paying depends on whether anyone is listening while the song renders.

## What you need

The versions this page was checked with. Within a route, keep every DTK wheel on the same PyTorch build: the wheel's local version segment names it (`...torch2130...`), and a mismatch installs cleanly and fails much later, on a real device.

| Component | With vLLM | Captured-graph runtime |
| --- | --- | --- |
| Accelerator | BW (gfx936), 64 GB | the same |
| Toolkit | DTK 26.10 | DTK 26.04 (`/opt/dtk`) |
| Python | CPython 3.12 | CPython 3.11 |
| PyTorch | `2.13.0+dtk2610` | `2.9.0+das.opt1.dtk2604`, HIP 6.3.26093 |
| Triton | `3.7.0+dtk2610.torch2130` | `3.3.0+das.opt1.dtk2604.torch290` |
| vLLM | `0.33.0+dtk2610.torch2130` | not used |
| HCU adapter | `hcu_adapter` 0.5.22, `hcu_vllm_das_plugin` 0.33.0 | not used |
| Attention | `flash_attn` 2.8.4 (DTK build) | `flash_attn` 2.8.3 (DAS build) |
| DiT gated delta rule | `flash-linear-attention` >= 0.6 | the same |
| Short convolution | `causal_conv1d` **uninstalled** — see below | built from source, worth 11% |

About 10 GB of disk for `lm/`, `dit/` and `decoder/`, plus `lm-int4/` if you want it, plus the environment.

## 1. DTK and the card

Load or install the toolkit and check that the card answers. On a shared machine DTK usually arrives as a module:

```sh
module load compiler/dtk/26.10
hy-smi
python -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
```

The card reports itself as `gfx936:sramecc+:xnack-`, with 80 compute units and 65520 MiB. **The full target id matters**: a kernel compiled for a bare `gfx936` without the matching feature bits is refused at load time rather than falling back, which is the cause of one of the failures below.

## 2. A CPython environment

Each route is published for one CPython version — 3.12 for the DTK 26.10 wheels, 3.11 for the DAS 26.04 ones. Create the environment with that version and activate it, so that every command below, and later the service, use the same interpreter.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On a DTK 26.04 image whose PyTorch is installed system-wide, create it with `--system-site-packages` instead, so the environment inherits that PyTorch rather than resolving one of its own.

## 3. The route with vLLM

The wheels live on Hygon's nightly index. It is a devpi server: packages are under `/<user>/<index>/+simple/<pkg>/`, and the plain `/simple/<pkg>/` path is always empty.

```sh
export DTK_INDEX=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/

python -m pip install --no-deps --index-url "${DTK_INDEX}" \
  torch==2.13.0+dtk2610 triton==3.7.0+dtk2610.torch2130 \
  vllm==0.33.0+dtk2610.torch2130 hcu_adapter hcu_vllm_das_plugin \
  torchvision==0.28.0+dtk2610.torch2130 sgl_kernel==0.1.0+dtk2610.torch2130 \
  flash_attn==2.8.4+dtk2610
```

**`--no-deps` is not optional on any of these.** Without it pip decides that a `+dtk2610` PyTorch does not satisfy some `torch>=X`, pulls a PyPI build with the whole `nvidia-*` CUDA runtime, and the local copy shadows the DTK one. Nothing raises; `torch.cuda.is_available()` simply becomes `False`.

Four distributions are needed that the index does not install for you, and each fails somewhere different:

- **`llguidance` 1.6.0**, not the `>=1.7.0,<1.8.0` vLLM pins. From 1.7.0 its CPython 3.12 wheels are `manylinux_2_31` while these machines run glibc 2.28, so pip falls back to building the Rust source on a host with no cargo. 1.6.0 is still `manylinux_2_28`. Nothing on this path uses guided decoding; the package is only a link in the import chain.
- **`torchvision`**, required rather than avoidable: `qwen3_5.py` imports `qwen3_vl.py`, which imports Transformers' Qwen2-VL image processor, which imports `torchvision.transforms.v2`. Install the DTK build, not the PyPI one. `timm` is *not* needed and should not be installed.
- **`sgl-kernel`**, never imported at all: the HCU adapter's vLLM bridge reads its *distribution metadata* while plugins load, and raises `VllmCompatibilityError: adapter distribution metadata is unavailable: 'sgl-kernel'` when it is missing.
- **`flash_attn`**, for which the index carries no `torch2130` build; the `torch2141` one is the single version mismatch in this stack, and it works.

Only `llguidance` shows up without a card. The other three need a real device: with no card attached `current_platform` is `UnspecifiedPlatform`, the adapter's runtime never initializes and no attention backend is ever chosen.

### The `aillvm` shim

Triton's HCU backend wants `$ROCM_PATH/aillvm`. Where the DTK 26.10 installation does not carry it, `path_to_rocm_llvm()` **prints an error and continues**, falling back to `$ROCM_PATH/llvm` — a different compiler (clang 17 from the driver runtime, against clang 18 from the AI toolchain). The fallback accepts the arguments, returns 0 and produces no `.amdgcn`, so the failure surfaces as a missing temporary file:

```
HSACOError: File operation failed: [Errno 2] No such file or directory: '/tmp/tmpXXXX.amdgcn'
```

That reads like a `/tmp` problem and is not. Build a shim directory whose entries symlink to 26.10, with `aillvm` pointing at a 26.04 installation, and export it. **The directory name must contain `dtk`**, which is what `path_to_rocm_llvm()` tests for:

```sh
export ROCM_PATH=/path/to/dtk-26.10-shim
export HIP_PATH="$ROCM_PATH/hip"
```

### Remove `causal_conv1d`

The index ships `causal_conv1d` for DTK 26.10 and on this card it cannot be loaded: the `.so` names `gfx936` but is built for the bare target, while the card is `gfx936:sramecc+:xnack-`, and the loader refuses it with `hipErrorNoBinaryForGpu`. The DiT falls back on its own, but Transformers 5.20's `modeling_qwen3_5.py` picks the kernel up through a `use_kernel_func_from_hub_with_fallback` decorator that cannot be turned off from code. Uninstalling the package is the only clean switch, and is safe — vLLM carries its own Triton version and nothing declares it as a requirement:

```sh
python -m pip uninstall -y causal_conv1d
```

## 4. The route without vLLM

On a DTK 26.04 image, install the DAS wheels on top of the image's own PyTorch and run the captured-graph runtime. No vLLM, no C++ build and no GGUF conversion.

```sh
PI="-i https://pypi.tuna.tsinghua.edu.cn/simple"
DAS=https://download.sourcefind.cn:65024/directlink/4

pip install $PI "numpy==1.26.4"
pip install $PI "transformers>=5.20" scipy soundfile tinytag loguru \
    "py3langid>=0.3,<0.4" "safetensors>=0.8" pyyaml pytest

curl -ksLO "$DAS/triton/DAS1.8/triton-3.3.0+das.opt1.dtk2604.torch290-cp311-cp311-manylinux_2_28_x86_64.whl"
curl -ksLO "$DAS/flash_attn/DAS1.8/flash_attn-2.8.3+das.opt1.dtk2604.torch290-cp311-cp311-manylinux_2_28_x86_64.whl"
pip install --no-deps ./triton-*.whl ./flash_attn-*.whl

pip install $PI "flash-linear-attention>=0.6"
pip install $PI --no-deps compressed-tensors

pip install $PI --force-reinstall --no-deps "numpy==1.26.4"
```

Four of those lines are load-bearing and each is explained under [Troubleshooting](#12-troubleshooting): the numpy pin, every `--no-deps`, `pytest`, and the final re-check that nothing dragged numpy to 2.x.

`causal_conv1d` has no cp311 wheel for this DTK line, and its source build fails on a version probe that reads `HIP version` out of `hipcc --version`, which this toolchain does not print — the probe returns `None` and `None < Version("6.0")` raises. A six-line fallback to `torch.version.hip` in its `setup.py` fixes it:

```python
import torch as _torch
if _torch.version.hip and "HIP version" not in raw_output:
    major_minor = ".".join(_torch.version.hip.split(".")[:2])
    return "torch.version.hip " + _torch.version.hip, parse(major_minor)
```

```sh
export ROCM_HOME=/opt/dtk ROCM_PATH=/opt/dtk HIP_PATH=/opt/dtk
export PATH=/opt/dtk/bin:$PATH
export PYTORCH_ROCM_ARCH=gfx936 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16
pip install --no-build-isolation --no-deps .
```

Ten minutes, the fallback warnings go to zero, and the music stage gains 11% on a 240-second song. `mamba_ssm` has the identical probe and builds the same way. Note that this is the opposite of the vLLM route, where the same package has to be removed: the source build targets the card's real arch, the published wheel does not.

## 5. This package and the weights

Install from the source directory without dependencies, then add the pure-Python ones; `--no-deps` keeps pip from replacing the DTK stack:

```sh
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install pyyaml soundfile tinytag loguru "transformers>=5.20,<5.21" \
  "safetensors>=0.8" "py3langid>=0.3,<0.4" "flash-linear-attention>=0.6,<0.7" "compressed-tensors>=0.17"
```

Two pins have to be set by hand on the vLLM route: the `pytorch` extra asks for `torch>=2.14` while this vLLM is built against 2.13, and `transformers` has to sit in the 5.20.x window that `>=5.20` here and `<5.21` there leave between them. On CPython 3.11 the package is below the `requires-python` floor and is not pip-installed at all; run it from a checkout through `PYTHONPATH`. Parsing all 88 modules under `acemusic/` with `ast.parse(feature_version=(3, 11))` finds no 3.12-only syntax, so nothing but the metadata check stands in the way.

The weights come from ModelScope. The organization is lower-case `acemusic`; the GitHub spelling `ACE-Music/` returns `record not found` there.

```sh
modelscope download --model acemusic/ACE-Music-V1-Flash --local_dir /path/to/models \
  --include 'lm/*' 'lm-int4/*' 'dit/*' 'decoder/*' 'config.json'
```

`lm/` is 3.66 GB, `dit/` 5.52 GB, `decoder/` 0.67 GB. `drafter/` is not used on this card: see [What we measured and rejected](#what-we-measured-and-rejected).

## 6. Check the stack

```sh
python -c "import torch; print(torch.__file__, torch.version.hip, torch.cuda.is_available())"
python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__, current_platform.is_rocm())"
pip list --format=freeze | grep -E "torch2[0-9]{3}"
```

`torch.version.hip` must not be `None`, and every line of the third command must name the same PyTorch build. On a card the platform prints `HcuPlatform`, with `is_rocm()` true and `is_cuda()` false. A login node is not a substitute: with no card attached the platform is `UnspecifiedPlatform`, `is_rocm()` is false, and three of the four failures above never appear.

## 7. Run

```sh
export ACEMUSIC_PYTHON="$PWD/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ACEMUSIC_ATTENTION_BACKEND=TRITON_ATTN       # vLLM route; needs the change in section 10
export ACEMUSIC_PAUSE_LM_FOR_CONDITION=1            # vLLM route; see below
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FA_SO_PATH="$(ls .venv/lib/python3.*/site-packages/flash_attn_2_cuda*.so | head -1)"
```

On the captured-graph route add the two kernel settings that carry most of its speed; the shipped defaults were tuned on an RX 9060 XT (gfx1200) and are wrong here:

```sh
export ACEMUSIC_NANOVLLM_WARPS=4
export ACEMUSIC_NANOVLLM_CHUNK=2048
```

A single song, and then the resident service — which is what anything but a one-off should use, since loading and releasing the models costs 78 s at `--bits 4` and 190–320 s with `lm-int4`, most of the wall clock on a short song:

```sh
python -m acemusic.generate --models /path/to/models \
  --backend pytorch --lm-backend vllm --bits 16 \
  --caption "Warm piano trio, slow, the feeling of a morning after rain" \
  --duration 240 --seed 100 --out /path/to/songs

acemusic service start --models /path/to/models --out /path/to/songs \
  --backend pytorch --lm-backend vllm
```

Use `--lm-backend nanovllm --bits 4` for the captured-graph route; on Linux the service pins `vllm`, so it has to be asked for explicitly. Add `--whole-song` when nobody is waiting on the first bar — it renders once at the end instead of streaming windows and is 8% cheaper, at the price of no audio until the song is finished ([section 9](#streaming-costs-8)).

`ACEMUSIC_PAUSE_LM_FOR_CONDITION=1` pauses the language model for the few seconds the DiT spends encoding its condition. Without it the prompt encoder produces NaN intermittently under contention; the pause closes the overlap window for those seconds only and keeps streaming for the rest of the song. Three runs with it, zero retries.

## 8. Precision

| | vLLM route | Captured-graph route |
| --- | --- | --- |
| bfloat16 (`lm/`) | **fastest**, RTF 0.404 | RTF 0.388 |
| INT4 (`lm-int4/`) | 50% slower, RTF 0.606 | **fastest**, RTF 0.290 |
| INT8 (`lm-int8/`) | does not load | not measured |
| INT4 packed at load (`--bits 4`) | — | RTF 0.304 |

The inversion is a kernel property, not a card property. vLLM's 4-bit path here resolves to `TritonW4A16LinearKernel`: `RDNA3W4A16LinearKernel` requires gfx1100 and `RDNAHybridW4A16LinearKernel` requires an RDNA target, so a CDNA-class card falls through to the generic Triton kernel, which has no autotune and two hard-coded block-size branches — one for RDNA 3.5, one for MI300 (gfx942, 304 compute units). Neither suits 80. The captured-graph runtime's 4-bit kernel is hand-written in this repository and tuned for the card, and there 4 bits is worth +33%.

`lm-int4` and `--bits 4` differ in scheme as well as speed: `lm-int4` groups every 32 input columns, is asymmetric with a zero point and searches its clipping range by MSE; `--bits 4` is G64, symmetric, min/max. Neither has been compared on song quality on this card, so prefer `lm-int4` behind the resident service on the argument from the scheme, and `--bits 4` for one-off runs where its 78-second load matters.

`lm-int8` does not load at all on the vLLM route. The checkpoint is `uint8b128` at group size 32, and neither WNA16 kernel on this stack will take it: `TritonW4A16LinearKernel` accepts only `uint4b8` and `uint4`, and `ConchLinearKernel` accepts only group sizes −1 and 128 — Marlin and Machete are CUDA-only and absent here. The engine fails in `create_weights` with `ValueError: Failed to find a kernel that can implement the WNA16 linear layer`, and `acemusic profile` reports the row as an `lm_load` error and skips the rest of its group. Re-quantizing at group size 128 would probably satisfy Conch, which objects to the group size rather than to the type, but it is unlikely to be worth the trouble: 4 bits is already 50% behind bfloat16 on this card, so the quantized paths are losing here, not winning.

## 9. Speed

[`acemusic profile`](PROFILE.md) with the four reference songs of `suite-v3.json`, streaming, one request at a time, models loaded once, score written first — the same method as the speed table in [Results](RESULTS.md). The real-time factor is each song's generation seconds over its audio seconds, median of the four. Re-run on `acf7d68` (`main`, 2026-12-15) the whole table moves by under 0.5%, so nothing between that commit and the snapshot these figures were taken on touches this path. The three-patch column is from 2026-12-16, over the full selection the catalog offers on this card — four songs, three precisions, both audio modes — rather than the one corner earlier columns were taken from.

| | vLLM BF16, stock | vLLM BF16, two patches | vLLM BF16, three patches | Captured graph, `lm-int4` tuned |
| --- | --- | --- | --- | --- |
| Real-time factor, median ↓ | 0.458 | 0.426 | **0.404** | 0.445 |
| Whole song, median | 86.4 s | 81.0 s | **76.9 s** | 81.7 s |
| First audio, median | 33.6 s | 29.9 s | **28.1 s** | 32.4 s |
| `plan` | 103.2 tok/s | 112.2 | **118.1** | about 104 |
| `abc` | 104.6 tok/s | 113.0 | **120.4** | 100.6 |
| `music` | 79.4 tok/s | 84.7 | **88.2** | 81.5 |
| Batch speed | 2.19× real time | 2.33× | **2.45×** | 2.23× |

Stock vLLM and the captured-graph runtime are within 3% of each other, in opposite directions on different stages: vLLM leads on the text stages and trails on `music`, where the captured-graph runtime has a hand-written decode attention and AITER is unavailable here. With the three kernel patches of [section 11](#11-three-kernel-patches-worth-carrying), the vLLM route leads on every row. Read the two patched columns against each other rather than against the stock one if you want a patch's own contribution: the songs are the same four, but their generated lengths are not identical between runs, which is why the real-time factor is the row to trust.

Text stages are 28% of generation time on this card against 9% on an M5 Max, and `abc` is 4.9× behind it; the gap is kernel efficiency, not the model. Decode also slows as context grows: 109.5 tok/s on a 30-second song, 79.8 on a 240-second one, 78.1 on a 300-second one, where it has nearly flattened. **Tune and compare at the length you actually generate** — the kernel settings worth +23% on a 30-second song are worth +11% on a 240-second one.

### Streaming costs 8%

Every figure above is streaming. The same four songs rendered once at the end, which is what `--whole-song` does, come out faster on all four:

| BF16, three patches | Streaming | Whole song |
| --- | --- | --- |
| Real-time factor, median ↓ | 0.404 | **0.374** |
| Whole song, median | 76.9 s | **71.3 s** |
| First audio, median | **28.1 s** | 71.3 s |
| `music` | 88.2 tok/s | **118.6** |
| DiT, four songs | 41.0 s | **9.5 s** |
| Decoder, four songs | 46.7 s | **31.1 s** |
| Batch speed | 2.45× real time | **2.66×** |

Per song it is −7.7%, −6.9%, −9.0% and −8.1%, all four in the same direction, so this is not run-to-run spread. Two costs account for it, and both are visible in the report: streaming runs the DiT over overlapping windows at 16 function evaluations each and so does four times the DiT work, and it interrupts the language model at every window, which costs `music` a quarter of its decode rate. `lm-int4` behaves the same way, 0.606 streaming against 0.585 whole.

What streaming buys is the first audio at 28 s instead of 71 s. That is the entire trade, and it is worth stating the other way round as well: **if nobody is waiting on the first bar, `--whole-song` is 8% cheaper.** The resident service streams and has no switch for this.

## 10. What the code does on this card

- `lm.py` registers the AMD architecture whenever `current_platform.is_rocm()`, and that class is defined only where `vllm.models.qwen3_5.amd` exists, a package vLLM first ships in 0.34. On a 0.33 build the architecture cannot resolve. `rocm_architecture()` falls back to the native architecture, which needs only `vllm.model_executor.models.qwen3_5` — present in that tree — and the engine starts.
- `_rocm_attention_backend()` asks for AITER's unified attention only where vLLM can import it, by looking for `aiter/ops/triton/unified_attention`. **That probe is not enough here.** On this stack the module is present, so the probe returns `ROCM_AITER_UNIFIED_ATTN` and the engine then fails with `TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`: vLLM's ROCm AITER backend passes that argument unconditionally, and no `aiter` build for PyTorch 2.13 on this index declares it — the ones that do are built for 2.14 and 2.15 and break the pairing rule. The probe guards against the module moving; this is the signature changing, so it has to look at the signature too. **Until it does, the figures on this page were taken with the backend forced to `TRITON_ATTN`**, which is not something the shipped code can be asked for. AITER is the main reason vLLM beats the captured-graph runtime elsewhere, so this costs about 2%.
- `acemusic profile` could not select `lm-int4` on the captured-graph route until `device.py` learned to check `checkpoint_bits()` the way its vLLM branch already does; without that it silently measures runtime-packed weights instead.
- The benchmark cannot sample device memory on this platform, so its reports show no peak. The weights are under 10 GB against 64, and memory was never a constraint in any run.

## 11. Three kernel patches worth carrying

All three are to vLLM rather than to this project, all three were verified against the unpatched kernel on real shapes, and together they are what the "three patches" column above means. Each is routed rather than substituted: the stock kernel still runs for every shape, precision and card the patch was not measured on.

**W4A16 block size.** The generic Triton W4A16 kernel takes one scale row per K block, so it requires `BLOCK_K <= group_size`, and the checkpoint's group size is 32. Every layer therefore runs `K/32` serial iterations, and time tracks K while ignoring N: a 16 KB layer and a 16 MB layer both cost about 50 us. Indexing the group per k element instead of per block (`g_idx = offs_k // group_size`, scales and zero points fetched as `[BLOCK_K, BLOCK_N]`) removes the constraint; `BLOCK_K` can then be 256, and `BLOCK_N` drops to 16 to fill 80 compute units. Checked on 144 configurations against the original kernel with zero mismatches: 1.8× on the kernel, **INT4 end to end from RTF 0.786 to 0.628**.

**Tall-skinny GEMM.** rocBLAS picks a poor kernel for tall-skinny shapes here — moving the same 25.2 MB takes 21.7 us as `[2048, 6144]` and 52.3 us as `[6144, 2048]`. A twenty-line Triton GEMM, routed by a table of shapes measured at runtime and falling back to rocBLAS for everything else, recovers it: **BF16 end to end from RTF 0.458 to 0.426**, with the output head (280,896 rows, read every token) the largest single contributor.

Two traps are worth repeating, because each produced a wrong answer first. **The shape list must come from the engine, not from the checkpoint**: vLLM fuses gate+up into `[12288, 2048]` and q/k/v into `[8192, 2048]`, so the `[*, 6144]` shapes in the checkpoint header never run. And **decode is not one token per step** — `mtp_num_hidden_layers: 1` means multi-token prediction, so a gate on `n == 1` excludes most real calls.

Do not enable vLLM's `wvSplitK` skinny-GEMM path here. Its `_ON_GFX9` test lists gfx90a, gfx942 and gfx950 and excludes gfx936 on purpose: forcing it on produces a device-side assertion in `skinny_gemms.hip` and then `HSA_STATUS_ERROR_EXCEPTION`.

**Top-k/top-p sampling.** The Triton sampler walks the whole 280,896-entry vocabulary in a single program per row: once to find the maximum, the minimum, the finite count and the outlier set, and once more at the end to apply the mask. One program is 1 compute unit out of 80. Splitting those two passes across 32 programs — a parallel pass that writes per-slice statistics and gathers that slice's outliers, a single small program that combines the statistics and compacts the outliers into one buffer, and a parallel masking pass — takes the kernel from 595 us to 392 us, **1.52×**, and **BF16 end to end from RTF 0.426 to 0.404**. The ternary search and the top-p section between them are left exactly as they are: that part is six hundred lines of tie-breaking detail, so the patched file is generated by text surgery on the stock one at known anchors rather than transcribed. It routes on gfx936 with both `k` and `p` set and a batch of 8 or fewer; everything else goes to the stock kernel untouched.

Two details of the split are load-bearing, and each produced a wrong answer before it produced a right one. **The per-slice outlier capacity has to cover the slice.** 280,896 over 32 slices is 8,778, and a capacity of 8,192 silently drops the overflow in the gather while the compaction still advances by the true count from the statistics — so it writes past the end of the buffer, and on an adversarial input at batch 1 it faults the device. **And the compacted buffer's row stride has to be the vocabulary size**, because the verbatim middle reads `BUFFER + pid * VOCAB_SIZE`; striding by slices × capacity agrees with that only on row 0, and every row above it reads from the wrong offset. Against the stock kernel over 120 combinations — six logit shapes, four batch sizes, five `(k, p)` pairs — the fixed kernel matches on all 120; before the fix it differed on 75, every one of them at batch 2 or above. Rounding the capacity up to the next power of two, 16,384, is worth a further 0.15% by turning one address multiply back into a shift, and costs 8 MB.

Profiling the decode step after the first two patches puts GEMM at 46.5% of GPU time, elementwise kernels and copies at 27.4%, sampling at 9.8%, and attention plus the gated delta rule at only 4.5%. That 9.8% is where the sampler patch came from, and it takes about a third of it back. The elementwise block is unfused because the ROCm backbone subclasses and overrides the `@support_torch_compile` backbone, so TorchInductor never runs — the next item of headroom, and it needs a model change rather than a flag.

## 12. Troubleshooting

- **`pip install` without `--no-deps` silently disables the card.** pip decides a `+dtk`/`+das` PyTorch does not satisfy `torch>=X` and installs a PyPI build with the `nvidia-*` runtime over it. Nothing raises and `torch.cuda.is_available()` becomes `False`. The package being installed is not the signal — DAS builds its own `torchvision` too — the local version segment is. Check `torch.__file__`, `torch.version.hip` and `torch.cuda.is_available()`; to recover, remove every `torch*`, `triton` and `nvidia-*` and reinstall the DTK wheels with `--no-deps`.
- **A wheel built against the wrong PyTorch fails nowhere near the install.** `flash_attn-2.8.4+dtk2610.torch2141` installs cleanly, passes `pip check` and imports on a login node, then fails on a real device with `undefined symbol: _ZN3c104cuda19CUDAErrorLogCaptureC1Ev`. Audit with `pip list --format=freeze | grep -E "torch2[0-9]{3}"` after installing anything.
- **`HSACOError: ... No such file or directory: '/tmp/tmpXXXX.amdgcn'`.** Not a `/tmp` problem — Triton fell back from `aillvm` to `llvm`. Build the shim in [section 3](#the-aillvm-shim).
- **`TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`.** The AITER attention backend against an `aiter` build that predates the argument. Run `TRITON_ATTN` instead.
- **`ValueError: Failed to find a kernel that can implement the WNA16 linear layer`** while loading `lm-int8`. No WNA16 kernel on this stack takes `uint8b128` at group size 32; see [section 8](#8-precision). Use `lm/` or `lm-int4/`.
- **`hipErrorNoBinaryForGpu` from `causal_conv1d`.** The published wheel targets a bare `gfx936` and the card is `gfx936:sramecc+:xnack-`. Uninstall the package on the vLLM route; build it from source on the captured-graph route.
- **`TypeError: 'NoneType' object is not callable` in `lm_plugin.py`.** `is_musa` is present but `None` on this platform; guard with `callable()`.
- **numpy must stay on 1.x on DTK 26.04.** That PyTorch raises `RuntimeError: Numpy is not available` on any `.numpy()` call with numpy 2 installed. Pin 1.26.4 and re-check after every install.
- **`RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`** with `flash_attn` installed. That PyTorch's SDPA locates its own `.so` with `dladdr` and searches the site-packages directory holding it, which is the image's rather than the virtual environment's. Set `FA_SO_PATH` to the file.
- **`ModuleNotFoundError: No module named 'pytest'`.** Three modules of the DAS `flash_attn` import pytest at the top level.
- **`AttributeError: 'Func' object has no attribute '__name__'`** while loading the DiT, on Transformers 5.27 and newer, where `causal_conv1d_fn` resolves to a `Func` object from the kernels library. Current releases carry a fallback to the class name; older checkouts need it. Nothing to do with this card.
- **The first song is slow.** The first run compiles Triton kernels for this card — the very first prefill took 69 seconds for 60 tokens. Every number on this page is from a warm cache, and mixing cold and warm runs produces nonsense.

## What we measured and rejected

Each rejected on a measurement rather than abandoned.

**DSpark speculative decoding, music stage.** Acceptance is 0.18 — the target's top-1 probability averages 0.167, and 95% of the mass needs 75 tokens — which yields 1.22 tokens per round against a block of 8. That is a property of the distribution, not of the card. The drafter's own cost alone exceeds what the round can return.

**DSpark, text stages.** Acceptance on `abc` is a different world: the target's median top-1 probability is 1.000, the drafter agrees 79.7% of the time, and a round is worth 4.65 tokens. It still loses by 4.5×, because the Markov head reads a 280,845 × 256 table — 144 MiB — for every slot in the block.

**Quantizing the output head on the captured-graph route.** The head is 1.07 GiB of bfloat16 read every token, so four bits should have been worth about 1.5×. Measured, it was 1.14× on `abc` and 1.03× on `music`, and flipped 10.2% of top-1 choices on `music`. The shortfall was itself the clue that led to the W4A16 work above.

**Serializing the language model and the audio side (`--staged`).** The contention is real — 115.8 tok/s with the card to itself against 88.2 while the DiT and decoder share it — but serializing costs more than it returns: 129.1 s staged against 69.8 s streamed on a 240-second song. `--staged` keeps its real purpose, which is fitting on a card that cannot hold both at once. `--whole-song` reaches the same uncontended decode rate by a cheaper route — it defers the DiT to the end rather than interleaving it, and one pass over the finished song costs 9.5 s against 41 s of overlapping windows — which is why it wins where `--staged` loses.

**AITER, once it was unblocked.** Two one-line changes make it load, and it measured 2% *slower* than `TRITON_ATTN` here.

**The self-built `causal_conv1d`, on the vLLM route.** Worth 11% on the captured-graph route and nothing measurable on this one: the control run with it installed and the control run without it differ by less than the run-to-run spread.

## Reproducing this

One card, warm caches, and the configuration in [Run](#7-run). `acemusic profile -o report.json` on your own card produces a report in the same shape, and `acemusic profile --show latest --compare ID` puts two of them side by side.

Read a real-time factor only against another one computed the same way. Generation seconds over audio seconds, and the sum of the stage wall clocks over audio seconds, differ by 3–4% on the very same run — wider than several of the differences on this page. Every figure here is the first of the two.
