<p align="center"><img src="../../images/flash-logo.jpg" alt="ACE Music v1 Flash" width="160"></p>
<h1 align="center">ACE Music V1 Flash</h1>
<h3 align="center">Loop Is All You Need for SOTA Music Generation</h3>
<p align="center">
    <a href="https://acemusic.ai"><img src="https://img.shields.io/badge/ACE%20Music-acemusic.ai-111111" alt="ACE Music"></a>
    <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Space"></a>
    <a href="https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/ModelScope-model-624AFF?logo=modelscope&logoColor=white" alt="ModelScope"></a>
    <a href="https://acemusic.ai/acemusic-v1-flash/"><img src="https://img.shields.io/badge/Project-page-2EA44F" alt="项目页面"></a>
    <a href="https://discord.gg/PeWDxrkdj7"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

[English](../../../README.md) · 简体中文 · [日本語](../ja/README.md) · [한국어](../ko/README.md)

**ACE Music v1 Flash** 是 ACE Music v1 专为本地推理训练的版本；ACE Music v1 在 [AA](https://artificialanalysis.ai/music/leaderboard/vocals) 榜单上排名第一。Flash 推理速度快，在我们通过 [WSB](https://huggingface.co/datasets/m-a-p/WildSongBench) 和 [ASB](docs/RESULTS.md#ace-song-bench-asb) 对比的开放权重模型中，歌曲质量和提示词遵循度得分均为最高。它以 [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) 为基础，将其改造成[**循环 Transformer**](https://arxiv.org/abs/2610.23036)，能在你自己的电脑上以快于播放的速度流式生成整首歌曲。开源、免费、本地优先。如果你不想安装，也可以在 [acemusic.ai](https://acemusic.ai/acemusic-v1-flash/) 在线体验。

<p align="center">
  <a href="docs/MODELS.md"><b>模型</b></a> ·
  <a href="#install"><b>安装</b></a> ·
  <a href="#evaluation"><b>评估</b></a> ·
  <a href="#architecture"><b>架构</b></a> ·
  <a href="#docs"><b>文档</b></a>
</p>

<p align="center">
  <img src="../../images/overview.png" alt="11 个系统的 WildSongBench 综合指数与首段音频耗时：Flash 首段音频最快，除 Mureka 9 外其余系统都更慢且得分更低" width="56%">
  <a href="https://artificialanalysis.ai/music/leaderboard/vocals"><img src="../../images/aa-vocal-leaderboard.png" alt="Artificial Analysis 人声音乐榜，2026 年 12 月 3 日：在线版 ACE Music v1 以 Elo 1158 排名第一" width="41%"></a>
</p>

<p align="center">
  <img src="../../images/app-page.gif" alt="用 Flash 从描述和歌词开始，调整速度、查看乐谱并导出 MP3" width="100%">
</p>

<p align="center"><a href="docs/APP.md#make-a-song">Flash 创作教程</a> · <a href="docs/APP.md#the-score">编辑乐谱</a> · <a href="docs/APP.md#cover-a-song">翻唱歌曲</a></p>

<a id="models"></a>

桌面应用在同一创作页支持[歌曲、语音和音效等多种音频模型](docs/MODELS.md)。

### Flash 的主要功能

- 🎤 **一条提示词，生成一整首歌。** 根据描述和可选的歌词，生成最长 10 分钟的 48 kHz 立体声歌曲，支持 30 种语言演唱，也可以生成纯音乐。
- ⚡ **边生成边听。** RTX 5090 上 4.4 秒、M5 Max 上 10.7 秒就能听到首段音频；一首 3 分 40 秒的歌只需 55 秒就能生成完毕。
- 💻 **你的电脑就够用。** 支持 Apple 芯片（Apple silicon）、NVIDIA、AMD、Vulkan 或 CPU，最低可在配备 8 GB 显存的笔记本 GPU 上运行。
- 🎼 **乐谱由你修改。** Flash 可以先用 ABC 记谱法写出旋律和和弦，再按你的修改生成音乐，也能翻唱你提供的歌曲。可以只升降人声八度，也可以给整份乐谱移调。
- 🎛️ **Plan · JSON** 生成音频前可先预览 Plan，修改描述、语言、速度、调性、拍号和时长。也可以把创作参数保存为 JSON，之后再导入。
- 🧰 **一个程序，多种用法。** `acemusic` 既是桌面应用、网页和命令行工具，也提供带 HTTP API 的后台服务和智能体技能。

<a id="install"></a>

## 安装

**下载应用。** [最新版本](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest) 提供各平台的安装包：macOS 使用 `.dmg`，Windows 使用 `.exe` 或 `.msi` 安装程序，Linux 使用 `.deb`、`.rpm` 或 `.AppImage`。首次启动时，应用会选择适合你 GPU 的配置并下载模型。直接下载最新版本：[macOS（Apple 芯片）](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-macOS-arm64.dmg) · [Windows](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Windows-x64-setup.exe) · [Linux AppImage](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Linux-x86_64.AppImage)。之后应用会自动更新。

**在 macOS 上首次打开**

1. 打开 `.dmg`，将 **ACE Music** 拖到“应用程序”文件夹，再从该文件夹打开它。
2. 如果 macOS 提示无法验证此应用，确认下载来源可信后，前往“系统设置”→“隐私与安全性”，向下滚动并点按“仍要打开”。在 macOS 14 上，也可以在访达中右键点按 **ACE Music**，选择“打开”。

如果 macOS 提示应用“已损坏”，请删除该副本，从上方的官方发布页重新下载。[查看 Apple 说明](https://support.apple.com/zh-cn/102445)

**也可以从终端安装。** 一条命令即可安装程序、Python 环境和适合你 GPU 的模型：

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

然后，从 200 个内置示例中选一个生成歌曲（运行 `acemusic examples` 可查看列表），或使用你自己的描述：

```sh
acemusic run --example 009 -o duet.flac
acemusic run "your description of the song" --lyrics-file lyrics.txt -o song.flac
```

首次运行会启动后台服务。打开 http://127.0.0.1:23765 进入网页：歌曲生成到哪里就能播放到哪里，还能查看乐谱并保留所有版本。

📖 **[安装指南](docs/INSTALL.md)**：各类电脑的配置要求（约 13 GB 磁盘空间，最低 8 GB 显存）、所有后端与精度选项，以及从源码安装的方法。

在「提示词」中可以按来源、语言和风格筛选示例。点击「使用」只会填入描述和歌词。底部播放栏的音量按钮控制试听音量，不影响导出的音频。

<a id="evaluation"></a>

## 评估

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/quality-dark.svg">
    <img src="../../images/quality-light.svg" alt="十个开放权重模型在 WildSongBench 上的 SongBench 均分：Flash 最高，为 6.582，其次是 YuE2，为 6.494" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/control-dark.svg">
    <img src="../../images/control-light.svg" alt="十个开放权重模型在 WildSongBench 上的 Q3O 提示词遵循度：Flash 最高，为 4.791，其次是 YuE2，为 4.682" width="49%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/speed-dark.svg">
  <img src="../../images/speed-light.svg" alt="十一台电脑的首段音频耗时和实时因子；所有电脑的生成速度均快于播放速度" width="100%">
</picture>

- **质量。** 在 YuE2 论文采用的 WildSongBench 基准上，Flash 的 SongBench 得分在开放权重模型中最高，为 6.582，高于 YuE2 的 6.494。
- **控制。** Flash 的提示词遵循度也最高：Q3O 得分为 4.791。Q3O 使用 Qwen3-Omni 评估每首歌与描述的匹配程度。YuE2 论文表格列出的所有系统中，无论是在线服务还是开放模型，都没有更高的得分。
- **速度。** 所有实测电脑的歌曲生成速度都快于播放速度，从 RTX 5090 上的 8 倍速到 16 GB Radeon 上的 1.2 倍速。

[评测结果](docs/RESULTS.md)列出了所有表格，包括 YuE2 论文中的全部数据行。[复现结果](docs/REPRODUCE.md) 列出了提示词、随机种子和评分工具。

<a id="architecture"></a>

## 架构

**循环 Transformer。** 语言模型基于 Qwen3.5 2B，将 24 层按 32 层来运行。中间 8 层组成核心，每生成一个 token，核心默认运行两遍。同一份权重支持运行一遍、两遍或三遍。每次进入核心前，一个小型循环步骤会将核心即将读取的输入与上一遍保留的状态融合，让第二遍在第一遍的基础上继续细化。这样，Flash 用较小模型的权重规模和内存占用，就能达到较大模型的深度，因此可以在笔记本电脑上运行。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/loop-dark.svg">
  <img src="../../images/loop-light.svg" alt="一个 token 经过 8 个入口层，将 8 个核心层运行两遍，再经过 8 个出口层" width="100%">
</picture>

<p align="center"><sub>一个 token（圆点）经过 8 个入口层，将 8 个核心层（橙色）运行两遍，再经过 8 个出口层。</sub></p>

**核心循环次数。** 默认运行两遍。权重在三种深度下训练。运行一遍、两遍和三遍的 WildSongBench 均分分别为 6.463、6.484 和 6.509。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/second-pass-dark.svg">
  <img src="../../images/second-pass-light.svg" alt="运行一遍、两遍和三遍的 WildSongBench 结果：SongBench 均分为 6.463、6.484 和 6.509；Q3O 为 4.787、4.741 和 4.756；SongBench 音乐性得分为 5.629、5.658 和 5.677" width="100%">
</picture>

<p align="center"><sub>使用相同的权重和解码器，对 192 条提示词进行带乐谱的生成，每条提示词生成两个候选。<a href="docs/RESULTS.md#passes-through-the-core">完整指标</a>。</sub></p>

**从提示词到音频。** 三个模型依次运行，在歌曲还未生成完时就能流式输出音频：

- **循环语言模型**先写出构思和可选的 ABC 乐谱，然后按每秒音频 25 个 token 写出音乐 token。
- **DSpark** 是草稿模型，一次提出多个 token；语言模型保留其中符合自身采样结果的 token。
- **一个 2B DiT 和一个卷积解码器**将 token 转成音频，每次处理一个 30.72 秒的窗口。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/pipeline-dark.svg">
  <img src="../../images/pipeline-light.svg" alt="描述和歌词依次经过语言模型、DiT 和音频解码器；流式生成的窗口相互重叠" width="100%">
</picture>

<p align="center"><sub>橙色：语言模型及其生成的内容。蓝色：DiT 和音频解码器。底部：流式窗口；浅蓝色部分会重新渲染，让每个窗口衔接上一个窗口。</sub></p>

[工作原理](docs/HOW_IT_WORKS.md)介绍了详细流程。

<a id="usage"></a>

## 使用方法

| 命令 | 功能 |
| --- | --- |
| `acemusic run DESCRIPTION` | 生成歌曲；`--lyrics-file`、`--duration`、`--seed`、`--abc`（先生成乐谱）、`--cover SONG_OR_FILE`、`-o FILE` |
| `acemusic examples` | 查看涵盖 30 种语言的 200 条示例提示词；用 `run --example ID` 选择一条生成歌曲 |
| `acemusic list` / `show SONG` | 查看曲库，以及一首歌的构思、歌词和乐谱 |
| `acemusic retake SONG --at 30` | 保留前 30 秒，重新生成后续部分 |
| `acemusic export SONG -o song.mp3` | 将歌曲保存为 FLAC、MP3 或 WAV |
| `acemusic service start` / `stop` | 在后台加载模型，或释放模型 |
| `acemusic profile` | 为这台电脑测速 |

编程智能体可以通过随附的技能 [skills/acemusic](skills/acemusic/guide.md) 安装并调用 `acemusic`：

```sh
npx skills add ACE-Music/ACE-Music-V1-Flash
```

在 Claude Code 中：先运行 `/plugin marketplace add ACE-Music/ACE-Music-V1-Flash`，再运行 `/plugin install acemusic@acemusic`。在 Gemini 中：运行 `gemini skills install https://github.com/ACE-Music/ACE-Music-V1-Flash.git --path skills/acemusic`。

<a id="docs"></a>

## 文档

| 文档 | 内容 |
| --- | --- |
| [安装与模型](docs/INSTALL.md) | 各类电脑与精度选项、8 GB 模式、从源码安装、模型存放位置 |
| [可选的 audio.cpp 后端](docs/AUDIOCPP.md) | 按任务使用本地 GGUF 模型，安装、更新和回退推理后端 |
| [摩尔线程 GPU](docs/MUSA.md) | 手动准备 MUSA 环境：PyTorch、vLLM 与 MATE，以及这张卡支持的精度 |
| [命令行](docs/CLI.md)与[命令参考](skills/acemusic/references/cli.md) | 按任务介绍所有命令，并列出全部选项 |
| [应用指南](docs/APP.md)与[桌面客户端](docs/desktop.md) | 网页和桌面应用：生成、编辑和翻唱歌曲，以及曲库和设置 |
| [HTTP API](docs/API.md) | 服务接受的所有请求及示例 |
| [翻唱](docs/COVER.md) | 跟随原曲音频或 ABC 乐谱翻唱 |
| [提示词写法](docs/PROMPTING.md) | 描述和歌词怎么写，以及可以直接指定、优先于文字的参数 |
| [工作原理](docs/HOW_IT_WORKS.md) | 三个模型、循环 Transformer、流式生成 |
| [评测结果](docs/RESULTS.md)与[结果复现](docs/REPRODUCE.md) | 全部质量与速度表格、YuE2 论文中的数据行、提示词、随机种子和评分工具 |
| [为你的电脑测速](docs/PROFILE.md) | `acemusic profile` 的用法与结果解读 |
| [海光 DCU](docs/HYGON_DCU.md) | 手动准备 DTK 环境：PyTorch、Triton 与 vLLM，以及这张卡支持的精度 |
| [开发](docs/DEVELOPMENT.md) | 从源码构建、目录结构、测试和内部接口 |
| [致谢与第三方代码](docs/ACKNOWLEDGEMENTS.md) | 本模型所依托的工作，以及所含代码的许可证 |

<a id="license"></a>

## 许可证

本仓库的源码采用 [Apache License 2.0](../../../LICENSE)。Flash 权重采用 [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) 发布。第三方组件保留各自的许可证，详见[致谢与第三方代码](docs/ACKNOWLEDGEMENTS.md)。 [模型包与许可](../../catalog/models.md)

<a id="citation"></a>

## 引用

如果 Flash 对你的工作有帮助，请引用：

```BibTeX
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```

Flash 基于循环 Transformer、Qwen3.5、DSpark、YuE2、εar-VAE2、SheetSage2、ACE-Step 1.5 等工作构建，详见[致谢与第三方代码](docs/ACKNOWLEDGEMENTS.md)。

## Star 趋势

<a href="https://www.star-history.com/?repos=ace-music%2Face-music-v1-flash&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
   <img alt="Star 趋势" src="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
 </picture>
</a>
