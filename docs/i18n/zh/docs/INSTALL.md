<a id="install-and-models"></a>

# 安装与模型

[English](../../../INSTALL.md) · 简体中文 · [日本語](../../ja/docs/INSTALL.md) · [한국어](../../ko/docs/INSTALL.md)

[README](../README.md#install) 中提供了一行安装命令。本页介绍各类电脑的运行要求、如何从源码开发、如何打包 `acemusic` 程序，以及模型目录的组织方式。

<a id="what-you-need"></a>

## 运行要求

| 电脑 | 自动选择的后端 | 内存占用实测 |
| --- | --- | --- |
| 搭载 Apple 芯片的 Mac | 三个模型均使用 MLX | 4 位语言模型加草稿模型：7.9 GB。DiT 和音频解码器：17 GB，包含 MLX 的缓冲区缓存。在 M5 Max 上生成一首歌后读取。 |
| NVIDIA GPU，Linux | 语言模型使用 vLLM，DiT 和音频解码器使用 PyTorch | 两个工作进程均常驻 GPU。vLLM 的缓存大小和显存占用比例根据显卡容量设置（`--kv-cache-memory-bytes`、`--gpu-memory-utilization`）。 |
| AMD GPU，Windows | 语言模型使用图捕获运行时，DiT 和音频解码器使用 PyTorch | 4 位语言模型占用 2.5 GiB，在 RX 9060 XT 上使用 ROCm 版 PyTorch 测得；无需编译 C++，也无需转换 GGUF。 |
| AMD GPU，Linux | 语言模型使用 vLLM，DiT 和音频解码器使用 PyTorch | 两个工作进程共用一张显卡。服务根据显卡容量设置 vLLM 的 KV 缓存大小和显存占用比例（16 GiB 显卡上分别为 2 GiB 和 0.5）；`--lm-backend nanovllm` 无需安装 ROCm 版 vLLM wheel 包即可运行。 |
| 海光 DCU，Linux | 语言模型使用 vLLM 的 DTK 构建，DiT 和音频解码器使用 PyTorch | 64 GB 卡上权重 9.9 GB；`--lm-backend nanovllm` 无需安装 DTK 版 vLLM wheel 包即可运行。[步骤与精度](HYGON_DCU.md)。 |
| 摩尔线程 GPU，Linux | 语言模型使用 vLLM 的 MUSA 构建，DiT 和音频解码器使用 PyTorch | 两个工作进程共用一张显卡，并默认使用发布的 DSpark 草稿模型。在 MTT S5000 上语言模型权重 bfloat16 占用 3.95 GiB，FP8 占用 2.49 GiB，另有 2.9 GB 的草稿模型；无需编译 C++，也无需转换 GGUF。[步骤与精度](MUSA.md)。 |
| 显存为 10 GB 的 NVIDIA GPU，Windows 或 Linux | 后端同上，启用 `ACEMUSIC_LOW_VRAM=1` 并使用 INT8 语言模型 | 在 RTX 3080 上同时占用 4.2 GiB + 4.2 GiB |
| 显存为 8 GB 的 GPU | 后端同上，启用 `--staged` | 4.2 GiB，每次只运行一个工作进程（在 RTX 3080 上模拟测试） |
| 其他配置：通过 Vulkan 使用其他 GPU，或使用 CPU | `--backend cpp`（需手动指定） | 在 M5 Max 上启用草稿模型时：语言模型使用 F16 占用 6.6 GB，8 位占用 4.9 GB，4 位占用 4.3 GB；DiT 和音频解码器自身合计占用 5.2 GB，另有最多 4.5 GB 的权重文件内存页，系统可按需回收。其他设备尚未测量。 |

使用 NVIDIA GPU 时，服务会根据显存容量自动选择精度和内存相关开关；在 Apple 芯片上，服务会自动选择流式生成，或先写完整首歌再渲染。`acemusic hardware` 可查看所选配置，[服务指南](../skills/acemusic/references/service.md#launch-configuration-chosen-for-the-gpu)介绍了如何修改。

服务根据平台选择后端：Apple 芯片使用 MLX，其他平台使用 PyTorch，环境中有 vLLM 时会使用 vLLM。`--backend` 和 `--lm-backend` 可覆盖自动选择。C++ 打包流程会构建 Metal、Vulkan 和 CPU 工作进程可执行文件。`--lm-backend transformers` 使用原版 Transformers 运行语言模型，可在 Transformers 支持的任何设备上运行（通过 `--lm-device` 指定，默认依次选择 `cuda`、`mps`、`cpu`），替代 vLLM 或 MLX；这是一个速度较慢、适用范围广的基线，保留了 Transformers 自身的注意力后端选择机制。`--lm-backend nanovllm` 使用手写的 Qwen3.5 主干实现，解码步骤由单个捕获的 HIP 图执行（预填充使用 AOTriton，解码使用读取当前缓存长度的 Triton 内核），加载时将线性层权重打包为 4 位（`--bits 8` 使舍入结果更接近 bfloat16，`--bits 16` 则保留 bfloat16）；在 ROCm 下的 AMD GPU 上，这是最快的选项，在相同权重位宽下速度为 llama.cpp 的 1.2×，并保持相同的采样方案。Windows 上没有适用于 AMD GPU 的 vLLM 构建，因此服务会固定使用 `--lm-backend nanovllm`，无需编译 C++ 或转换 GGUF；Linux 上则固定使用 `--lm-backend vllm`，即下文安装的 ROCm wheel 包。设置 `ACEMUSIC_AUTO_CONFIG=0` 后，所有配置都由你决定；你也仍可按需选择 `--lm-backend nanovllm` 或 `cpp`。自动配置命令 `acemusic setup` 安装的是 CUDA 环境，因此遇到 AMD GPU 时会停止，并提示需要准备的环境（见[在 Windows 上使用 AMD GPU](#amd-gpu-on-windows)）；该安装方式已使用 CPython 3.14 x64、`torch 2.14.0+rocm10.1.0` 和 `rocm-sdk-*` 10.1.0 wheel 包验证。测量结果见后端 README。

摩尔线程 GPU 没有自动配置方案，也没有 `acemusic setup` 路径：服务只识别 NVIDIA、Apple 和 AMD 显卡，因此遇到摩尔线程显卡会停止并指向[摩尔线程 GPU（MUSA）](MUSA.md)。该页说明如何在你自己的环境中用 pip 安装 PyTorch 的 MUSA 构建、vLLM 的 MUSA 构建和 MATE 算子库；本页不提供对应的 uv 或 requirements 步骤。请在该环境中设置 `ACEMUSIC_PYTHON`：服务会自行启动 vLLM 和 PyTorch，并默认使用 `drafter/` 中发布的草稿模型。该平台上 bfloat16 支持最好；FP8 也能运行，MTT S5000 不支持 INT4。

原生客户端使用 uv 准备 Python 环境。开发者需要 Python 3.12 或更高版本（Windows vLLM 需要 3.13，Linux 或 Windows 上的 ROCm 需要 3.14）；构建 CLI 需要 Rust 1.89 或更高版本（桌面应用需要 1.90）。磁盘空间：四个模型目录约占 13 GB，此外还需为推理环境预留空间。

<a id="install"></a>

## 安装

首次安装时，一行命令即可安装 `acemusic` 程序、Python 环境和适合你所用 GPU 的模型。安装路径下已有 CLI 时，脚本仅替换程序，不改动正在运行的服务、设置或模型：

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

然后运行 `acemusic run "Warm jazz piano" -o piano.flac`。脚本位于 [install.sh](../../../../src/tools/install.sh) 和 [install.ps1](../../../../src/tools/install.ps1)；它们会用已发布的校验和验证下载文件，且不会修改 PATH 或 shell 启动文件。

桌面客户端位于 `src/desktop/`，复用现有网页。CLI 和桌面客户端共用一个 Rust 服务和一组由 uv 管理的 Python 环境。原生安装、首次启动、支持的平台和开发构建方法，见[桌面端与环境设置](desktop.md)。

以下步骤面向从源码开发的开发者。

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash.git
cd ACE-Music-V1-Flash
```

接着安装适合你所用电脑的组件。使用 [uv](https://docs.astral.sh/uv/) 时：

| 电脑 | 命令 |
| --- | --- |
| 搭载 Apple 芯片的 Mac | `uv sync --extra mlx` |
| 配有 NVIDIA GPU 的 Linux | `uv sync --extra pytorch --extra vllm` |
| 配有 NVIDIA GPU 的 Windows | `uv sync --extra vllm`（Python 3.13） |
| 配有 AMD GPU 的 Linux | 下方三条命令（Python 3.14） |
| 配有 AMD GPU 的 Windows | 见下文[在 Windows 上使用 AMD GPU](#amd-gpu-on-windows)（Python 3.14） |
| 配有海光 DCU 的 Linux | 无 uv 额外项：先用 pip 准备 DTK 环境，见[海光 DCU](HYGON_DCU.md)（Python 3.12，DTK 26.04 上是 3.11） |
| 配有摩尔线程 GPU 的 Linux | 无 uv 额外项：先用 pip 准备 MUSA 环境，见[摩尔线程 GPU（MUSA）](MUSA.md) |
| C++ 后端 | 运行 `uv sync`，然后安装匹配的[预编译 C++ 程序](../acemusic/backend/README.md#run-the-c-backend)，并准备 GGUF 权重。 |

使用 pip 时也可选择相同的可选依赖组：`pip install -e ".[mlx]"`。

`uv.lock` 通用于 Linux（x86-64 和 aarch64）、搭载 Apple 芯片的 macOS，以及运行 Python 3.13 的 Windows x64。这些平台都有全部依赖项的 wheel 包。`pyproject.toml` 中的 `[tool.uv] environments` 将依赖解析范围限定在这些平台，因为 `torch` 和 `bitsandbytes` 都没有适用于 s390x 和 Intel Mac 的候选包；Intel Mac 不在锁定范围内。在上述平台上，Python 3.12 及更新版本仍可使用。

在配有 AMD GPU 的 Linux 上，先安装本次发布验证过的 ROCm 版 vLLM（会一并安装 ROCm 版 PyTorch），再安装本项目的包，并保留这些已安装的依赖。这是服务在该类电脑上为语言模型选择的运行时：

```sh
uv venv --python 3.14
uv pip install "vllm==0.34.0rc1.dev1108+gf8b29fab4.rocm100" \
  --extra-index-url https://wheels.vllm.ai/rocm/f8b29fab414884206460fe63b983ca34fc6e3e9b/rocm100/
uv sync --inexact
```

命令会自动识别显卡：内核通过 `/sys/class/drm` 提供显卡信息，命令从中读取与测速相同的字段（`vendor`、`mem_info_vram_total`、`product_name`），因此无需事先将 ROCm 工具加入 `PATH`。如果你没有指定 `--backend` 或 `--lm-backend`，服务会固定使用 `--backend pytorch --lm-backend vllm`，并根据显卡容量设置 KV 缓存大小和 vLLM 的显存占用比例；`acemusic hardware` 可查看所选方案。`acemusic setup` 会主动拒绝在这类电脑上运行，因为锁定的依赖环境面向 CUDA。请将 `ACEMUSIC_PYTHON` 指向上述环境，或在 `.venv` 为该环境的源码目录中运行命令。

这些命令只安装 Python 推理包，不会编译或安装 Rust。请另行运行 `cargo build --release --locked` 构建命令行程序。激活 Python 环境后使用 `./target/release/acemusic`，或将 `ACEMUSIC_PYTHON` 显式设为该环境的解释器路径。Windows 上的可执行文件为 `target\release\acemusic.exe`，Python 解释器为 `.venv\Scripts\python.exe`。

<a id="amd-gpu-on-windows"></a>

### 在 Windows 上使用 AMD GPU

Windows 没有 vLLM 构建，因此语言模型使用图捕获运行时，DiT 和解码器使用 PyTorch，二者都依赖 ROCm 版 PyTorch。你需要自行准备该环境：`acemusic setup` 安装的是 NVIDIA CUDA 依赖组，检测到 AMD 显卡后会停止，不会下载，因为锁定的 Windows 依赖解析结果既不包含 ROCm 版 PyTorch，也不包含适用于 Python 3.14 的构建。

本次发布验证过的组合为：`torch 2.14.0+rocm10.1.0`、相同 ROCm 版本的 `torchvision`/`torchaudio`、`rocm-sdk-*` 10.1.0 wheel 包、CPython 3.14 x64，以及 `triton-windows` 3.9。先用适用于你所用显卡的 ROCm wheel 包安装 PyTorch，再将本项目的包安装到同一个环境中：

```sh
uv venv --python 3.14
# install the ROCm build of PyTorch (torch, torchvision, torchaudio) into .venv here
uv pip install -e ".[pytorch]"
```

该可选依赖组会安装 `flash-linear-attention`，用于 DiT 的门控 delta 规则。`causal_conv1d` 为可选组件，可同时用于 DiT 的卷积和语言模型的短卷积；未安装时，两者都会使用较慢的 PyTorch 实现。`src/tools/install_causal_conv1d_rocm_win.py` 可利用环境中的 ROCm SDK 编译该组件。

然后让程序使用这个解释器，并启动服务：

```powershell
$env:ACEMUSIC_PYTHON = "$PWD\.venv\Scripts\python.exe"
./target/release/acemusic.exe service start --models /path/to/models --out /path/to/songs
```

如果你没有指定 `--backend` 或 `--lm-backend`，服务在这类电脑上会固定使用 `--backend pytorch --lm-backend nanovllm`，因此只需准备上述 ROCm 环境；`acemusic hardware` 可查看所选方案。直接运行 `python -m acemusic.generate` 时，则由解释器环境决定：能导入 vLLM 就使用 vLLM，否则在能导入 PyTorch 时使用图捕获运行时。环境检查发生在语言模型加载时：`python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"` 应输出 HIP 版本和 Radeon 显卡名称。

<a id="the-acemusic-program"></a>

### `acemusic` 程序

`acemusic` 是用 Rust 编写的原生程序，与 Python 包分开分发。它提供命令行和服务，负责 HTTP、网页、队列、歌曲状态、曲库、提示词、设置，以及模型进程的启停。模型、模型选项和音频处理在安装了本项目包的 Python 环境中运行。歌曲及其事件保存在 JSON/JSONL 文件中；每首歌的计算文件旁还会保存一个 `session.json`。

```sh
acemusic service start --models /path/to/models --out /path/to/songs
# Once the models are ready, the command returns:
acemusic run "Warm jazz piano" -o piano.flac --json
```

`acemusic setup` 使用 uv 安装匹配的推理环境，期间不会加载模型。本地启动时也会按需准备环境。`ACEMUSIC_PYTHON=/path/to/env/bin/python` 可指定由开发者自行管理的解释器。连接现有服务、查看状态和列出内置示例均不需要本地 Python，也无需配置环境。检测到 AMD GPU 时，程序会拒绝安装 CUDA 环境：Linux 请安装上文的 ROCm 版 vLLM wheel 包，Windows 请按[在 Windows 上使用 AMD GPU](#amd-gpu-on-windows)操作，两种情况都需要设置 `ACEMUSIC_PYTHON`。

构建原生程序需要 Rust 1.89 或更高版本（[rustup](https://rustup.rs)）。最终用户可直接安装预编译程序。运行 `cargo build --release --locked` 后，用 `python src/tools/build_native_archive.py` 打包，再安装归档文件；安装时将校验和文件放在归档文件旁：

```sh
sh src/tools/install.sh --archive /path/to/acemusic-darwin-arm64.tar.gz   # Linux: acemusic-linux-x86_64.tar.gz
sh src/tools/install.sh --rollback      # put back the program the last install replaced
```

Windows 使用包含 `acemusic.exe` 的 zip 归档，由 `install.ps1` 安装（支持 Windows PowerShell 5.1 或 PowerShell 7）：

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Archive C:/path/to/acemusic-windows-amd64.zip
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Rollback
```

在源码目录中运行 `install.ps1` 且不传入 `-Archive` 时，脚本会通过 `cargo build --release --locked` 构建程序（需要 Rust 和 MSVC 构建工具），然后安装构建结果。

两个脚本都会将程序写入 `~/.local/bin`（Windows 为 `%USERPROFILE%/.local/bin`；可通过 `--prefix DIR`、`-Prefix DIR` 或 `ACEMUSIC_INSTALL_DIR` 选择其他目录），保留上一版程序，且不会修改 `PATH`、shell 配置、模型或歌曲。脚本负责安装程序；`acemusic setup` 负责准备 Python 和依赖项。模型文件需另行提供。安装期间正在运行的服务会继续使用启动时的程序，直到服务停止并重新启动。

`acemusic service start` 始终启动一个脱离终端的后台进程。命令等待模型就绪后才交还终端控制权；等待期间按 Ctrl-C 只会退出客户端，服务仍会运行。使用 `acemusic serve` 可在前台查看日志，按 Ctrl-C 可关闭该前台服务。`acemusic service stop` 可停止上述任一模式的服务。

参见[命令参考](../skills/acemusic/references/cli.md)和[服务指南](../skills/acemusic/references/service.md)。

<a id="models"></a>

## 模型

在 Apple 芯片的 Mac 上，Flash、ACE-Step 1.0、1.5 和 YuE2 共用 MLX 环境。源码安装只需 `--extra mlx`，下文各模型的 Torch 依赖仅用于 PyTorch 路径。切换后端直接复用原版权重，无需转换或重复下载。SheetSage2 继续使用独立环境。

在 MLX 自动模式下，ACE-Step 1.5 的 0.6B 语言模型使用 8 位投影层。统一内存低于 24 GiB 时，1.5 分阶段运行。4B 语言模型和 YuE2 在至少 16 GiB 时使用 8 位，小于 16 GiB 则使用 4 位。内存分界为估算值。可用 `--bits 4`、`--bits 8` 或 `--bits 16` 手动指定。量化在内存中完成，音频模型和磁盘文件保持原样。ACE-Step 1.0 没有音乐语言模型。用 `--backend pytorch` 可指定 PyTorch。在 Linux NVIDIA 上，如果已安装 vLLM 环境、可用显存至少 24 GiB，且未手动指定设备或分阶段加载，1.5 可自动使用 vLLM。其余 PyTorch 配置默认使用 Transformers。内置 C++ 后端仅用于 Flash。可选的 [audio.cpp](AUDIOCPP.md) 后端还可运行其他兼容的 GGUF 模型，详见[模型选择指南](MODELS.md)。

所有后端共用一个模型目录：优先使用已保存的设置；未设置时，源码目录中使用 `models/`，软件包安装使用 `~/.local/share/acemusic/models/`。`--models` 可覆盖该设置。你也可以在页面的“文件夹”设置中指定该目录。

要明确指定模型组和 LM 精度，请先启动服务，再生成歌曲：

Flash 默认使用 16 步 midpoint。翻唱需要转谱时，可在首次设置中勾选 SheetSage2 和 MERT，也可运行以下命令。

```sh
acemusic download --sheetsage2
acemusic setup --sheetsage2
```

YuE2 整曲生成后即可播放。创作时可选择旋律与和弦、仅旋律，或跳过 ABC 直接生成。速度、调性和拍号可以写在描述里。

```sh
acemusic setup --model yue2
acemusic service start --model yue2
```

[YuE2 权重](https://github.com/multimodal-art-projection/YuE/blob/main/MODEL_LICENSE)采用 CC BY-NC 4.0，个人创作者另有作品变现许可。PyTorch 源码安装可在原有同步命令中增加 `--extra yue2`。手动安装的设备专用 PyTorch 可以保留，缺少 tiktoken 时单独补装。SheetSage2 沿用独立的 Python 3.11 环境。

可选模型的目标时长留空或填 `-1` 即为自动。YuE2 生成到音乐结束标记为止，最长 360 秒。ACE-Step 1.5 先由语言模型规划时长，再每秒生成 5 个音乐码。ACE-Step 1.0 根据种子在 30 到 240 秒之间随机选择时长。可以设置最大长度，也可以直接填写固定秒数。

**ACE-Step 1.5（可选）**

在桌面端 Setup 里可以单独安装 ACE-Step 1.5，也可以与 Flash 一起安装。默认使用 4B LM、4B（XL）SFT DiT、共享文本编码器和官方 VAE，首次下载约 18.58 GiB。

社区版 [ScragVAE](https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE) 可在 Setup 中选装。使用命令行时，在 `setup` 和 `service start` 后都加上 `--step-vae scragvae`。两个版本分目录存放，安装后可在设置页切换，也可以用 `--step-vae official` 切回官方版。

Setup 从 Hugging Face 下载所选权重。使用 PyTorch 时为 1.5 的各个规格准备同一套独立环境。各环境复用 uv 缓存。用户手动指定的 Python 只做检查，不自动修改。PyTorch 源码安装可在原有同步命令中增加 `--extra step15`。以下命令可以预览下载量、安装并启动服务。

```sh
acemusic download --model ace-step-1.5 --dry-run --json
acemusic setup --model ace-step-1.5
acemusic service start --model ace-step-1.5
```

小语言模型用 `--step-lm 0.6B`。安装时可以重复指定 `--step-dit`，可选 `turbo`、`sft`、`xl-turbo`、`xl-sft`。服务一次加载一个 DiT。Turbo 用 8 步，关闭引导。SFT 用 50 步，引导强度为 7。LM 关闭 CFG。支持 10 到 600 秒的整数时长，留空时由 LM 自动决定。生成 ABC 乐谱和从切点重新生成需要 Flash。

翻唱时，把曲库里的歌拖到「参考歌曲」，或运行 `acemusic run "jazz" --cover song.wav`。ACE-Step 1.5 直接从原曲提取 5 Hz 音乐码，跳过 LM，无需转谱。Flash 和 YuE2 跟随原曲的 ABC 乐谱。如果原曲没有乐谱，可在安装向导中选装 SheetSage2 转谱。ACE-Step 1.0 暂不支持翻唱。

ACE-Step 1.5 可在创作页打开流式试听。CLI 默认流式，使用 `--whole-song` 可改为整曲解码。短歌可能只有一包。1.5 选择 `--staged` 后会先生成全部音乐码，再加载 DiT 分窗解码。

**ACE-Step 1.0（可选）**

在 Setup 勾选，或从设置重新进入 Setup 补装。约需 7.71 GiB 权重。使用 PyTorch 时有独立环境，源码安装加上 `--extra step15 --extra step10`。1.0 没有音乐 LM，由文本编码器和 DiT 整曲生成，支持 10 至 240 秒。歌词采用简化处理，中文转带声调拼音。

```sh
acemusic download --model ace-step-1.0 --dry-run --json
acemusic setup --model ace-step-1.0
acemusic service start --model ace-step-1.0
```

```sh
acemusic service start --models /path/to/models --backend mlx --bits 4
```

MLX 和 PyTorch/vLLM 也支持通过 `--target`、`--drafter`、`--dit` 和 `--decoder` 分别指定各个模型的路径。`run` 使用该服务已经加载的模型。[服务指南](../skills/acemusic/references/service.md)介绍了兼容的权重、各后端支持的精度、端口、设置和关闭方式。`acemusic download` 会从 Hugging Face 或 ModelScope 下载本机配置需要加载的模型。

| 目录 | 内容 |
| --- | --- |
| `lm/` | 语言模型、分词器和循环权重 |
| `drafter/` | 用于加速语言模型的 DSpark 草稿模型 |
| `dit/` | DiT 及其文本分词器 |
| `decoder/` | 音频解码器 |
| `step10/` | ACE-Step 1.0 UMT5, DiT, MusicDCAE, vocoder |
| `step15/` | ACE-Step 1.5 LM, DiT, Qwen3-Embedding, VAE |
| `yue2/`, `yue2/vae/` | YuE2 音频模型、分词表和已校验的推理代码 |
| `sheetsage2/` | 可选的转谱模型和环境 |
| `gguf/` | 转换后供 C++ 后端使用的文件 |

在 Apple 芯片上，MLX 使用完整的 `drafter/`。在 NVIDIA 上，默认 vLLM 配置只使用语言模型生成歌曲。若要启用可选的草稿模型加速，请运行 `acemusic setup --with-drafter`。配置过程会在本地基于完整草稿模型准备音乐词表，并在下次自动启动服务时，为匹配的语言模型启用它。经审查的发布版本在 `drafter/` 中提供了 BF16 草稿模型，供这些精度的目标语言模型使用。

## LoRA

点当前模型旁的 **LoRA ＋**，可前往 Hugging Face 社区。下载匹配的权重后，粘贴服务所在机器上的 `.safetensors` 文件或 PEFT 文件夹的绝对路径。Flash、YuE2 使用 LM LoRA，ACE-Step 1.0 和 1.5 使用 DiT LoRA。1.5 还需匹配模型大小和版本。

一次启用一个标准线性 LoRA。强度默认 1，范围大于 0 且不超过 2。加载和卸载会重启服务，切换模型会卸载 LoRA。历史歌曲会保留 LoRA 标识和强度，续作时需恢复相同的权重和强度。

命令行可用 `acemusic service start --lora /path/to/style.safetensors --lora-scale 0.75` 启动。命令行指定的配置需通过命令行重启修改。Flash 的 C++ 后端还需安装 Python 包 `gguf`。

## Flash 预热失败时

切换模型失败后，应用会恢复上次选择。可在提示或设置中查看服务日志路径。前台运行服务时，请查看终端输出。

- **Linux、NVIDIA。** 如果 FlashInfer 编译采样模块时报 `nvcc fatal: Unknown option '--compress-mode=size'`，先从日志确认编译器路径，用该路径运行 `--version`。Flash 依次检查 `FLASHINFER_NVCC`、`CUDA_HOME`、`CUDA_PATH` 和 `PATH`。若无法自动判断，可在启动新服务前设置 `VLLM_USE_FLASHINFER_SAMPLER=0`，尝试原生采样。手动设置优先。
- **Windows。** 报错提到 `libtorchcodec_core5.dll` 和 `av_channel_layout` 时，在启动程序的终端执行 `where.exe ffmpeg` 和 `where.exe avutil-57.dll`，记录返回路径及 `ffmpeg -version` 的输出。若有多个安装目录，另开终端，仅在该终端的 PATH 中保留一套兼容的 FFmpeg，再启动测试。保留原有 DLL 文件。
