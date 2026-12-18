---
name: acemusic
description: 通过 `acemusic` 命令行，根据文字描述和可选的歌词，使用 ACE Music V1 Flash 在本地生成完整歌曲（48 kHz 立体声，最长 10 分钟）。也可翻唱现有歌曲（保留旋律与和弦，改变风格与人声）、从指定位置重新生成歌曲，以及管理本地曲库（上传、列出、查看、导出、编辑）。当用户要求制作、创作、生成或翻唱歌曲或纯音乐，或管理 ACE Music 歌曲时使用。不适用于编辑现有音频文件（混音、裁剪、效果处理）、语音或文本转语音。
metadata:
  version: "0.3.1"
  repository: https://github.com/ACE-Music/ACE-Music-V1-Flash
---

<a id="ace-music-make-songs-with-the-acemusic-command"></a>

# ACE Music：使用 `acemusic` 命令创作歌曲

[English](../../../../../skills/acemusic/SKILL.md) · 简体中文 · [日本語](../../../ja/skills/acemusic/guide.md) · [한국어](../../../ko/skills/acemusic/guide.md)

`acemusic` 是本地服务的客户端；该服务与 `ollama` 类似，让音乐模型常驻内存。`service start` 会显式地在后台启动服务，并等待模型就绪。`run` 和 `resume` 可以自动启动本地服务；`ps`、`pause`、`stop` 和 `service stop` 都不会启动服务。内置示例可离线使用。首次启动需要加载模型，耗时数十秒到数分钟。结果写入标准输出，进度写入标准错误，`--json` 输出一个 JSON 结果。操作失败时，退出码为 1，并在标准错误中输出 `Error: …`；参数错误时，退出码为 2。

<a id="before-the-first-song"></a>

## 生成第一首歌曲前

需要 Python 3.12+。支持 Apple 芯片 Mac（MLX）、配备 NVIDIA 或 AMD GPU 的 Linux、配备 NVIDIA GPU 的 Windows（PyTorch 和 vLLM），以及配备 AMD GPU 的 Windows（基于 ROCm PyTorch 的图捕获运行时）。也可使用 C++ 后端，或在 Transformers 支持的任意设备上使用可移植的 Transformers 基线实现（`--lm-backend transformers`）。模型文件约 13 GB。翻唱还需要单独安装 SheetSage2。

1. 检查命令：`acemusic --version`。如果找不到命令，请安装原生 CLI 或桌面发行版；仅安装 Python 包不会安装这个命令。开发者可用 `cargo build --release --locked` 构建。参见仓库 README 和[服务配置](references/service.md)。
2. 检查服务和模型：`acemusic ps --json`。`"readiness": "ready"` 表示可以开始生成歌曲；`"running": false` 表示下次生成时会启动本地服务。如果加载失败，请查看 `~/.config/acemusic/service.log`。
3. 模型和音频目录按以下优先级确定：命令行选项（`service start --models DIR --out DIR`，或前台运行的 `serve`）、已保存的设置、默认值。从源码检出的项目默认使用 `models/` 和 `outputs/`；通过软件包安装时使用 `~/.local/share/acemusic/`。没有权重，服务就无法生成；目前安装过程尚不包含模型下载。

有关模型选择、精度、端口、启动失败或内存占用，请阅读[服务指南](references/service.md)。`serve` 可通过 `--target`、`--drafter`、`--dit` 和 `--decoder` 分别指定路径；`run` 使用已运行服务加载的模型。启动另一个服务前，先检查现有服务：每个服务都会各自加载一份模型。安装此技能只会提供使用说明，CLI 和权重需另外安装。

安装后的 `acemusic` 可执行程序及其 `serve` 命令由 Rust 实现。Python 仍负责模型、超参数和音频计算。服务将记录保存在 JSON/JSONL 文件中，无需数据库。有关模型选择、查找解释器和故障恢复，请阅读[服务配置](references/service.md)。安装此技能会提供使用说明；程序和模型依赖需单独安装。构建原生程序需要 Rust，使用预编译客户端则无需安装 Rust。`acemusic setup` 会使用已有的兼容 uv，或安装一份专用副本，然后准备共享的 Python 环境，期间不加载模型。桌面端使用相同的配置代码。首次配置需要联网；模型需另行准备。该命令安装的是 NVIDIA CUDA 环境，因此在 AMD GPU 上会停止，并提示使用 `ACEMUSIC_PYTHON`：这类机器需要手动配置 ROCm 环境（Windows 参见仓库 README 的 *在 Windows 上使用 AMD GPU* 一节，Linux 参见 ROCm vLLM 命令）。

<a id="make-a-song"></a>

## 生成歌曲

```sh
acemusic run "warm indie folk, fingerpicked acoustic guitar, soft female vocal, 96 BPM" \
  --lyrics-file lyrics.txt --duration 180 -o folk.flac --json
```

- 描述用于指定风格、乐器、情绪、人声和速度。歌词使用 `[Verse]`、`[Chorus]`、`[Bridge]` 等段落标签；生成纯音乐时不提供歌词。
- `--duration` 设置目标时长，单位为秒。超过 600 的值按 600 处理。不指定时由模型决定。模型可能会比要求的时长稍早结束歌曲。
- `-o` 指定文件及其格式（`.flac`、`.mp3`、`.wav`）。不指定 `-o` 时，如果标准输出被重定向，音频本身会写入标准输出（`acemusic run "…" > song.flac`）；如果在终端中运行，文件会以歌曲标题命名。
- 缺少灵感，或用户想要演示时：`acemusic examples` 可列出 200 条示例提示词（可用 `--language ja`、`--style jazz` 筛选），`acemusic run --example 042 -o demo.flac` 可使用其中一条；同时提供的描述或歌词会替换示例中的对应内容。
- 用户想保留的提示词：用 `acemusic prompt save "description" --lyrics-file words.txt --name "…"` 保存（网页的提示词库也会显示），用 `acemusic examples --mine` 列出，用 `acemusic run --example m1a2b3c` 使用，用 `acemusic prompt rm m1a2b3c` 删除。
- `--seed N` 设置采样随机种子。能否复现还取决于模型权重、后端、精度和并发情况；并发生成的一组歌曲不会复现各首单独生成时的 token 序列。`--abc` 会先生成乐谱（ABC 记谱法），再生成音乐。
- 歌曲有乐谱时，保存音频也会保存同名的 `.abc` 文件。可用 `--score-format midi` 或 `--score-format musicxml` 选择其他格式，或用 `--score-output FILE` 指定单独的保存路径。这些选项只选择导出格式；需要生成乐谱时，仍要保留 `--abc`。MIDI/MusicXML 需要可选的转换器，参见[乐谱导出](references/workflows.md#score-exports)。
- `--json` 结果包含 `id`、`title`、`seconds`、`file`、`format`、`plan`（模型构思中的速度、调性、拍号和时长）和 `seed`。保留 `id`，供后续命令使用；也可使用 ID 的前 8 个字符或完整、准确的歌曲标题。
- 保存乐谱文件时，结果还会包含 `score_file` 和 `score_format`。将音频和乐谱这两个路径都提供给用户。歌曲没有乐谱时，不会添加乐谱相关字段。

生成耗时取决于设备、精度、乐谱和渲染模式。估计等待时间时，请参考仓库后端指南中实测过的配置。

<a id="cover-a-song"></a>

## 翻唱歌曲

翻唱保留原曲的旋律与和弦，其他部分重新创作。翻唱需要 SheetSage2 将音频转成乐谱。用 `acemusic sheetsage2` 检查是否已安装；未安装时，命令会输出安装步骤。用户需要申请访问两个 Hugging Face 模型，并接受其非商业使用许可，因此这一步应由用户自行完成。

```sh
acemusic run "jazz trio, upright bass, brushed drums, smoky male vocal" --cover original.mp3 -o jazz.flac --json
```

`--cover` 接受音频文件（会先上传到曲库），也接受曲库中的歌曲。翻唱的时长与原曲相同；未提供歌词时，使用原曲歌词。如果要按已有乐谱生成，请改用 `--score song.abc`。

<a id="change-or-reuse-songs"></a>

## 修改或复用歌曲

| 任务 | 命令 |
| --- | --- |
| 列出曲库中的歌曲 | `acemusic list --json`（`--limit 0` 表示全部） |
| 查看详情、构思、歌词、乐谱 | `acemusic show ID --json`，或 `--lyrics`、`--score`、`--caption` |
| 获取歌曲乐谱（没有乐谱时从音频转谱） | `acemusic score ID -o song.abc` |
| 导出 MIDI 或 MusicXML | `acemusic score ID -o song.mid`，或 `-o song.musicxml` |
| 保留前 30 秒，重新生成其余部分 | `acemusic retake ID --at 30 -o new.flac` |
| 以另一种格式再次保存音频 | `acemusic export ID -o song.mp3` |
| 将音频文件添加到曲库 | `acemusic upload song.mp3 --json`（标题和歌词取自文件标签） |
| 为上传的歌曲填写描述或歌词 | `acemusic edit ID --description "…" --lyrics-file words.txt` |
| 暂停、继续、停止当前歌曲的生成 | `acemusic pause`、`acemusic resume ID -o song.flac`、`acemusic stop` |
| 查看服务正在做什么 | `acemusic ps --json` |
| 在所选后端上用四首歌曲测速 | `acemusic profile --json -o report.json` |
| 在所选后端上比较精度、流式生成和 AR 并发 | `acemusic profile --full --json` |
| 获取或比较测速报告 | `acemusic profile --list` 或 `acemusic profile --show latest --compare ID --json` |
| 查看 M5 Max 的参考实测结果，或导出完整报告 | `acemusic profile --show reference` 或 `acemusic profile --show latest -o report.md` |
| 关闭服务并卸载模型 | `acemusic service stop --json` |

默认一次生成一首歌曲，除非歌曲指定了 `--concurrency N`（2–4）：此时队列中并发度和采样设置相同的新歌曲可一起生成（支持 Apple 芯片，以及使用 vLLM 语言模型的 Linux GPU）。此选项允许请求与其他请求分组，不会创建 N 首歌曲。其他情况下，`run` 会等待轮到自己。要暂停或停止并发生成中的某一首歌曲，请指定其歌曲 ID。歌曲会保留在曲库中，也可通过服务地址下的网页查看（默认地址为 http://127.0.0.1:23765）。

`stop` 停止生成歌曲，服务和模型仍保持加载状态。用户想关闭服务或释放模型内存时，使用 `service stop`；它作用于 `ACEMUSIC_HOST` 指定的服务。该命令请求服务有序清理资源，并等待服务停止响应。`run` 占用终端时，可从另一个终端或通过智能体、脚本执行 `pause ID` / `stop ID`。网页按钮使用相同的按歌曲操作的 HTTP 端点。在 `run` 运行期间按 Ctrl-C，客户端会以退出码 130 退出，并停止生成对应歌曲。有关服务关闭和超时，请阅读[服务指南](references/service.md)。

在脚本中处理输出时，请显式指定音频路径并使用 `--json`；不要在标准输出中混合二进制音频和 JSON。有关结果处理、导出已生成的部分、继续生成和从指定位置重新生成，请阅读[工作流程](references/workflows.md)。

<a id="when-something-fails"></a>

## 出错时

- `Error: could not reach the ACE Music service`：`ACEMUSIC_HOST` 指向了另一台未运行 `acemusic serve` 的机器。
- `The service could not load its models`：查看 `~/.config/acemusic/service.log`；通常是缺少 `models/` 文件夹或内存不足。
- `A cover needs SheetSage2`：按输出的步骤操作，由用户安装。
- 如果歌曲被其他人暂停，`run` 会以退出码 1 结束，并提示使用 `resume`。如果歌曲被停止，则会提示使用 `export` 导出已生成的音频部分。

<a id="more"></a>

## 更多信息

- 模型选择、服务生命周期、设置和故障排查：[references/service.md](references/service.md)
- 生成、翻唱、控制和脚本输出约定：[references/workflows.md](references/workflows.md)
- 所有命令和选项：[references/cli.md](references/cli.md)
- 命令使用的 HTTP API，供直接与服务通信的程序参考：[references/http-api.md](references/http-api.md)
