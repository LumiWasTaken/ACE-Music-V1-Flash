# HTTP API

[English](../../../API.md) · 简体中文 · [日本語](../../ja/docs/API.md) · [한국어](../../ko/docs/API.md)

模型常驻在本地服务中，服务通过这台电脑上的 HTTP 接口响应请求。网页、桌面应用和 `acemusic` 命令都使用本文介绍的 API，因此你自己的程序也能完成它们的所有操作。

- [基础说明](#basics)
- [完整示例](#a-complete-example)
- [服务状态](#service-state)
- [生成歌曲](#make-a-song)
- [跟踪生成进度](#follow-a-song)
- [获取音频](#get-the-audio)
- [控制歌曲](#control-a-song)
- [乐谱与翻唱](#scores-and-covers)
- [曲库](#library)
- [提示词](#prompts)
- [设置](#settings)
- [性能评测](#performance-profile)
- [错误](#errors)

<a id="basics"></a>

## 基础说明

| | |
| --- | --- |
| 地址 | `http://127.0.0.1:23765`。如果其他程序占用了该端口，服务会依次查找下一个空闲端口，最多到 23784；`acemusic ps` 会显示当前使用的地址。 |
| 访问范围 | 服务仅监听这台电脑上的连接，无需登录或密钥。如果要从另一台机器访问，你需要自行转发端口，例如使用 SSH 隧道。 |
| Host 与 Origin | 为了不让浏览器里的网页访问 API，服务只接受 `Host` 为 `localhost`、`127.0.0.1` 或 `[::1]`（任意端口）的请求，并拒绝 `Origin` 来自其他网站的 `POST`。`curl` 等命令行工具和 SSH 隧道（`ssh -L`）无需额外设置。反向代理须发送回环地址的 `Host`，或在服务启动时用 `ACEMUSIC_ALLOWED_HOSTS`（逗号分隔）列出自己的域名。 |
| 方法 | `GET` 用于读取，`POST` 用于修改。不使用其他方法。 |
| 请求体和响应体 | 除音频、图片和上传内容外，请求和响应均为 UTF-8 编码的 JSON。无字段的 `POST` 请求可使用 `{}` 或空请求体。JSON 请求大小上限为 64 kB。 |
| 启动 | API 不会启动服务。使用 `acemusic service start` 或打开桌面应用来启动服务。 |

以下示例使用 `curl` 和 [`jq`](https://jqlang.github.io/jq/)，并将地址保存在变量中：

```sh
ACE=http://127.0.0.1:23765
```

<a id="a-complete-example"></a>

## 完整示例

开始生成一首歌曲，等待生成完成，然后下载。

```sh
ID=$(curl -s -X POST $ACE/api/sessions \
  -d '{"caption": "Warm jazz piano, brushed drums", "duration": 30, "seed": 7}' | jq -r .id)

until [ "$(curl -s $ACE/api/sessions/$ID | jq -r .status)" = complete ]; do sleep 2; done

curl -s $ACE/api/sessions/$ID/flac -o piano.flac
```

下面用 Python 完成相同的操作，并实时打印进度：

```python
import json, time, urllib.request

ACE = "http://127.0.0.1:23765"

def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(ACE + path, data=data)) as reply:
        return json.load(reply)

song = call("/api/sessions", {"caption": "Warm jazz piano, brushed drums", "duration": 30})
seen = 0
while True:
    page = call(f"/api/sessions/{song['id']}/events?since={seen}")
    for event in page["events"]:
        seen = event["seq"]
        if event["event"] == "audio":
            print(f"{event['end'] / 48000:.1f} s of audio")
    if page["status"] in ("complete", "stopped", "failed", "paused"):
        break
    time.sleep(1)

with urllib.request.urlopen(f"{ACE}/api/sessions/{song['id']}/flac") as audio:
    open("piano.flac", "wb").write(audio.read())
```

<a id="service-state"></a>

## 服务状态

### `GET /api/identity`

用于确认该端口上运行的是本服务，区分占用同一端口的其他程序。

```json
{"service": "acemusic", "version": "0.1.0"}
```

### `GET /api/info`

查看服务已加载的内容和当前正在执行的操作。

```json
{
  "readiness": "ready",
  "busy": false,
  "current": null,
  "running": [],
  "queued": [],
  "lm_backend": "mlx",
  "flash_precision": "4-bit",
  "audio_backend": "mlx",
  "audio_device": "gpu",
  "can_initialize": true,
  "warmup_seconds": 8.9,
  "sampling_defaults": {
    "plan":  {"temperature": 1.0, "top_k": 30,  "top_p": 0.9,  "penalty": 1.0,   "window": 0},
    "abc":   {"temperature": 0.7, "top_k": 30,  "top_p": 0.9,  "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2,   "window": 50}
  }
}
```

| 字段 | 含义 |
| --- | --- |
| `readiness` | 模型加载中为 `warming`，就绪为 `ready`，失败为 `failed`；为性能评测启动服务、尚未加载模型时为 `cold` |
| `busy` | 是否正在生成歌曲 |
| `current`, `running` | 正在生成的第一首歌曲的 ID，以及所有正在生成的歌曲的 ID |
| `queued` | 排队等待的歌曲 ID |
| `lm_backend`, `flash_precision` | 语言模型的运行时和精度 |
| `audio_backend`, `audio_device` | DiT 和音频解码器的运行时及设备 |
| `can_initialize` | 此服务是否支持 [`/api/model/initialize`](#post-apimodelinitialize) |
| `sampling_defaults` | 语言模型各阶段的默认采样参数，请求未指定时使用 |

`readiness` 不为 `ready` 时，需要模型的请求会收到状态码 503。

### `GET /api/startup`

查看加载情况：每个模型对应一个条目，包含 `name`、`path`、`backend`、`status`（`loading`、`loaded`、`failed`）、实测耗时 `seconds`，以及失败时的 `error`；还包含各组件的预热耗时 `warmup`（秒）、`hardware`（设备、GPU、总内存和可用内存）、`models_root`、`readiness`，以及截至当前的总耗时 `seconds`。

### `GET /api/launch`

查看检测到的硬件、为其推荐的配置，以及本次启动实际应用的配置。

切换模型失败并恢复上次选择后，响应会包含 `model_restored: true`。可选字段 `log` 给出服务日志路径。适配器加载失败时单独返回 `lora_error`。

```json
{
  "hardware": {"os": "macos", "arch": "aarch64", "ram_bytes": 51539607552, "unified_memory": true,
               "gpus": [{"index": 0, "vendor": "apple", "name": "Apple M5 Max", "total_bytes": 51539607552}]},
  "recommended": {"runtime": "mlx", "tier": "Apple Max and Ultra", "precision": "int4", "staged": false},
  "mode": "auto",
  "applied": {"staged": false},
  "notes": []
}
```

### `GET /api/service/config`

以字符串形式返回服务启动时使用的选项（`models`、`out`、`staged`、`bits`、`backend`、`lm-backend` 等）。`acemusic service start` 会读取这些选项，检查正在运行的服务是否与命令收到的选项一致。

### `POST /api/model/wake`

当 `readiness` 为 `cold` 时开始加载模型。返回 `{"accepted": true}`。

### `POST /api/model/initialize`

用 `{"weight_bits": 4}` 重新加载语言模型，可选择 4、8 或 16 位精度。此接口适用于 MLX 后端，且要求没有正在生成或排队的歌曲。响应状态码为 202，响应体与 `/api/info` 相同；持续读取 `/api/info`，直到 `readiness` 恢复为 `ready`。加载成功的精度会以 `mlx_bits` 保存在设置文件中，下次启动时除非指定 `--bits`，否则会再次加载该精度。

### `POST /api/shutdown`

停止服务并释放模型占用的内存。响应状态码为 202，内容为 `{"shutting_down": true}`。随后，服务停止接收新歌曲，让正在生成的歌曲保存状态，再结束模型进程。请求被接受时，服务未必已经退出；端口拒绝连接时才表示服务已退出。

```sh
curl -s -X POST $ACE/api/shutdown
```

<a id="make-a-song"></a>

## 生成歌曲

### `POST /api/sessions`

开始生成一首歌曲。只有 `caption` 是必填项。

```sh
curl -s -X POST $ACE/api/sessions -d '{
  "caption": "Synth pop, bright female vocal, 118 BPM",
  "lyrics": "[Verse]\nNeon on the water\n\n[Chorus]\nStay a little longer",
  "duration": 150,
  "seed": 42,
  "abc": true
}'
```

```json
{
  "id": "71e7e6b03f0445e683e8959004475084",
  "status": "running",
  "options": {"caption": "Synth pop, bright female vocal, 118 BPM", "duration": 150, "seed": 42, "abc": true},
  "song": {"title": "Synth pop, bright female vocal, 118 BPM", "rating": 0, "workspace": "default",
           "cover": "/api/sessions/71e7e6b03f0445e683e8959004475084/cover?v=draft"},
  "batch": ["71e7e6b03f0445e683e8959004475084"]
}
```

`options` 返回补齐所有默认值后的请求参数。已有其他歌曲正在生成时，`status` 为 `queued`。`batch` 列出本次请求启动的所有歌曲 ID。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `caption` | 文本 | 描述歌曲的声音：风格、乐器、情绪、人声、速度 |
| `lyrics` | 文本 | 带有 `[Verse]` 等段落标签的歌词；生成纯音乐时留空 |
| `duration` | 秒 | 留空表示自动。ACE-Step 和 YuE2 也接受 `-1`。Flash 支持 0.08–600 秒，YuE2 支持 1–360 整秒，ACE-Step 1.5 支持 10–600 整秒，1.0 支持 10–240 整秒。 |
| `yue2_cot` | 文本 | 仅原生 YuE2 使用。`full` 生成旋律与和弦，`melody` 只生成旋律，`off` 跳过 ABC。新歌默认 `full`，提供乐谱时默认 `melody`，有乐谱时不可选 `off`。 |
| `max_duration` | 秒 | 时长上限；较小的 `max_duration` 也会限制 `duration` |
| `seed` | 整数 | 采样随机种子。未提供或为负数时，服务会随机选取一个，并通过 `options.seed` 返回。 |
| `abc` | 布尔值 | `true`：生成音乐前先写乐谱 |
| `music` | 布尔值 | `false`：只生成乐谱，不生成音频 |
| `score` | 文本 | 按提供的 ABC 乐谱生成，省去模型写谱的步骤。乐谱中的速度、调性和拍号会写入构思。 |
| `score_octaves` | -2 到 2 | 先把 `score` 的人声声部整体移动若干个八度，再按它生成，用于换一种嗓音翻唱：`1` 让女声唱男声的歌，`-1` 反过来。歌曲保存的是移动后的乐谱。 |
| `score_semitones` | -12 到 12 | 先把整份 `score` 移调若干个半音再按它生成：调号、所有音符和和弦名一起移动。女声唱男声的歌，常见的是升四度或五度（5 或 7）。 |
| `bpm`, `keyscale`, `timesignature` | 数值、文本、数值 | 覆盖构思中的速度、调性（`"B♭ major"`）和每小节拍数 |
| `streaming` | 布尔值 | Flash 默认开启流式。ACE-Step 1.5 设为 `true` 可开启流式。YuE2 和 ACE-Step 1.0 仅支持整曲生成。 |
| `batch` | 整数 | 要开始生成的歌曲数量，随机种子依次为 `seed`、`seed + 1`、…… |
| `concurrency` | 1 到 4 | 队列中可同时生成的新歌曲数量。默认为 1。 |
| `workspace` | 文本 | 歌曲存入的曲库工作区 ID |
| `sampling` | 对象 | 语言模型各阶段（`plan`、`abc`、`music`）的采样参数，例如 `{"music": {"temperature": 0.9, "top_k": 80}}`。字段包括 `temperature`、`top_k`、`top_p`、`penalty`、`window`。 |
| `sampler`, `steps`, `cfg_scale`, `redo`, `score_batch` | | 依次为 DiT 求解器（`ab3`、`euler16`）、步数、引导强度、窗口衔接处重新计算的帧数，以及每次乐谱更新的小节数。默认值采用经过评测的配置。 |

歌曲的 `status` 为以下值之一：

| 状态 | 含义 |
| --- | --- |
| `created`, `queued` | 已接受，等待处理 |
| `running` | 正在生成 |
| `pausing`, `paused` | 分别表示已请求暂停、已暂停；使用 `resume` 继续生成 |
| `stopped` | 提前结束，已生成的内容会保留 |
| `complete` | 已完成 |
| `failed` | 因错误而结束；最后一个 `error` 事件会说明原因 |

### `GET /api/sessions/{id}`

返回相同的对象，但不含 `batch`：包含 `id`、`status`、`options` 和 `song`（`title`、`rating`、`workspace`、`cover`）。

<a id="follow-a-song"></a>

## 跟踪生成进度

### `GET /api/sessions/{id}/events?since=N`

加上 `&progress=1` 可同时读取最新的 `progress`。当前没有计数或任务已结束时为 `null`。`stage` 取值为 `first_window`（流式首窗音乐 token）、`music`（全曲音乐 token）或 `dit`（本轮扩散步数）。用 `current` 除以 `total` 得到当前阶段的进度。YuE2 自动时长在模型结束前无法确定全曲长度，此时 `total` 为 `null`。进度不占用事件序号。

返回编号 N 之后的事件，每次最多 256 个，同时返回歌曲状态。

```json
{
  "events": [
    {"seq": 1, "event": "status", "status": "running", "seed": 42, "elapsed": 0.0},
    {"seq": 10, "event": "metadata", "elapsed": 1.5,
     "metadata": {"bpm": 118, "keyscale": "A major", "timesignature": 4, "duration": 150,
                  "language": "en", "caption": "…"}},
    {"seq": 23, "event": "audio", "start": 0, "end": 215040, "sample_rate": 48000, "elapsed": 9.7}
  ],
  "status": "running"
}
```

轮询时，将 `since` 设为已收到的最后一个事件的 `seq`。每个事件都包含 `seq`、`event` 和 `id`；对于生成的歌曲，还包含 `elapsed`，表示从歌曲开始生成到该事件的秒数。

| `event` | 字段 | 含义 |
| --- | --- | --- |
| `status` | `status` | 歌曲状态发生变化。第一个状态事件带有 `seed`，最后一个带有 `samples`。 |
| `metadata` | `metadata` | 构思：`bpm`、`keyscale`、`timesignature`、`duration`、`language`、`caption` |
| `abc` | `text` | 当前已生成的乐谱 |
| `abc_final` | `text` | 完整乐谱 |
| `lm_progress` | `stage`, `tokens`, `seconds` | 当前阶段（`plan`、`abc` 或 `music`）已生成的 token 数。每次更新都会替换上一次的数值，不要累加。 |
| `stage_end` | `stage`, `reason`, `seconds`, `tokens` | 一个阶段已结束 |
| `dit`, `decoder` | `start`, `end`, `seconds` | 一个窗口已完成 DiT 或音频解码器处理。`start` 和 `end` 的单位是帧，每秒 25 帧。 |
| `audio` | `start`, `end`, `sample_rate` | 现在可以获取 `start` 到 `end` 的采样数据 |
| `first_pcm` | `samples` | 第一段音频已就绪 |
| `fork` | `source`, `seed` | 这首歌由 `source` 重新生成而来 |
| `warning`, `error` | `message` | |

还可能出现其他事件；忽略无法识别的事件即可。最后一个 `audio` 事件的 `end` 除以 48000，就是当前已生成音频的时长。

<a id="get-the-audio"></a>

## 获取音频

### `GET /api/sessions/{id}/flac`, `/mp3`, `/wav`

以文件形式获取歌曲：48 kHz 立体声，响度统一到 −16 LUFS。适用于已完成、已暂停或已停止的歌曲；后两种情况返回已生成的部分。歌曲尚无音频时，返回状态码 400。

```sh
curl -s $ACE/api/sessions/$ID/mp3 -o song.mp3
```

### `GET /api/sessions/{id}/pcm?start=S&end=E`

获取 S 到 E 的原始采样数据，用于边生成边播放。响应体采用 32 位浮点数、小端字节序、立体声交错排列，采样率为 48 kHz，每个采样帧占 8 字节。单次请求最多覆盖 32 秒（1 536 000 帧），且不能超过最后一个 `audio` 事件的 `end`。

```sh
curl -s "$ACE/api/sessions/$ID/pcm?start=0&end=480000" -o first-10s.f32
ffplay -f f32le -ar 48000 -ch_layout stereo first-10s.f32
```

`mix=preview`（歌曲生成期间的默认值）返回实时生成的音频；`mix=track`（歌曲完成或停止后的默认值）返回按最终响度处理的音频。

### `GET /api/sessions/{id}/cover`

获取歌曲的封面图片。要替换封面，用 `POST` 发送 PNG、JPEG 或 WebP 图片的字节数据，并设置对应的 `Content-Type`。

<a id="control-a-song"></a>

## 控制歌曲

以下接口均接受 `{}`，并返回歌曲对象。

| 请求 | 效果 |
| --- | --- |
| `POST /api/sessions/{id}/pause` | 在下一个安全点暂停。状态先变为 `pausing`，再变为 `paused`。 |
| `POST /api/sessions/{id}/resume` | 继续生成已暂停的歌曲 |
| `POST /api/sessions/{id}/stop` | 结束歌曲生成，保留已生成的内容 |

### `POST /api/sessions/{id}/retake`

开始生成一首新歌，保留当前歌曲的开头，重新生成剩余部分。原歌曲会保留。如果歌曲正在生成，需要先暂停或停止。

| 请求体 | 保留内容 |
| --- | --- |
| `{"seconds": 30, "seed": 43}` | 前 30 秒音频。切点向下取整到完整的音乐 token 边界，每个 token 为 80 ms。 |
| `{"abc_prefix": "X:1\n…", "seed": 43}` | 提供的乐谱开头若干小节 |

响应为新歌曲的对象。其 `fork` 事件会给出来源歌曲和实际切点。

<a id="scores-and-covers"></a>

## 乐谱与翻唱

### `POST /api/sessions/{id}/score`

返回歌曲的乐谱。

```json
{"abc": "X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc|", "source": "song", "seconds": 30.0}
```

如果歌曲生成时带有乐谱，`source` 为 `song`。否则，由 SheetSage2 将音频转成乐谱，响应中会包含 `source: "sheetsage2"`，乐谱会随歌曲保存。歌曲必须已生成完成。未安装 SheetSage2 时，响应状态码为 409，内容为 `{"error": "Install SheetSage2 first", "install": true}`。

<a id="make-a-cover"></a>

### 翻唱

翻唱是按另一首歌的乐谱生成一首新歌：

```sh
ABC=$(curl -s -X POST $ACE/api/sessions/$ID/score | jq -r .abc)
curl -s -X POST $ACE/api/sessions -d "$(jq -n --arg abc "$ABC" \
  '{caption: "Jazz trio, brushed drums, gentle vocal", score: $abc, duration: 30}')"
```

将原曲时长传入 `duration`；要保留原歌词，将其传入 `lyrics`。

<a id="get-apicover-and-post-apicoversetup"></a>

### `GET /api/cover` 和 `POST /api/cover/setup`

`GET /api/cover` 返回 SheetSage2 的设置情况，包含 `ready`、`folder`、`device`、`error`。向 `POST /api/cover/setup` 发送 `{"folder": "/path/to/folder"}`，可检查该文件夹是否包含 `SheetSage2/`、`MERT-v2-FullSong/` 和 `.venv/`，验证成功后会记住该路径。安装方法见 [COVER.md](COVER.md)。

<a id="library"></a>

## 曲库

### `GET /api/sessions`

列出曲库中的歌曲，每页 20 首。

```sh
curl -s "$ACE/api/sessions?q=jazz&sort=newest&offset=0"
```

```json
{
  "sessions": [
    {"id": "71e7e6b03f0445e683e8959004475084", "title": "Evening piano", "caption": "Warm jazz piano",
     "status": "complete", "seconds": 30.0, "seed": 7, "rating": 1, "workspace": "default",
     "updated": 1796208991.9, "cover": "/api/sessions/71e7e6b03f0445e683e8959004475084/cover?v=final"}
  ],
  "more": false
}
```

| 参数 | 含义 |
| --- | --- |
| `source` | 加上 `source=1` 可为每首歌返回 `source`。上传音频返回 `{"upload": true}`，不包含文件名。生成歌曲返回 `model` 和已保存的 `step_lm`、`step_dit`、`step_vae`。 |
| `q` | 搜索文本 |
| `offset` | 跳过的歌曲数量；当 `more` 为 `true` 时，将其增加 20 以获取下一页 |
| `sort` | `newest`（默认）、`oldest`、`liked` |
| `workspace`, `playlist` | 按 ID 筛选，仅返回指定工作区或歌单中的歌曲 |

### `POST /api/sessions/{id}/song`

修改歌曲的曲库条目：可更新 `title`、`rating`（1 表示喜欢，−1 表示不喜欢，0 表示均未选择）和 `workspace` 中的任意字段；对于上传的歌曲，还可更新 `caption` 和 `lyrics`。返回更新后的条目。

```sh
curl -s -X POST $ACE/api/sessions/$ID/song -d '{"title": "Evening piano", "rating": 1}'
```

### `POST /api/library/upload`

将音频文件添加到曲库。请求体为文件本身，大小上限为 300 MB。`X-Filename` 指定文件名，`X-Workspace` 指定工作区，两者均需进行 URL 编码。标题、描述和歌词从文件标签中读取。

```sh
curl -s -X POST $ACE/api/library/upload -H 'X-Filename: original.flac' --data-binary @original.flac
```

<a id="get-apilibrary-and-post-apilibrary"></a>

### `GET /api/library` 和 `POST /api/library`

工作区用于区分项目，歌单用于收集歌曲。

```json
{"workspaces": [{"id": "default", "name": ""}],
 "playlists": [{"id": "534613cd7703", "name": "Favourites", "songs": []}]}
```

`POST` 接受一个 `action`，并返回修改后的同一对象。

| `action` | 其他字段 |
| --- | --- |
| `create_workspace`, `create_playlist` | `name` |
| `rename_workspace`, `rename_playlist` | `id`, `name` |
| `delete_workspace`, `delete_playlist` | `id` |
| `add_song`, `remove_song` | `id`（歌单）、`song` |
| `delete_song` | `id` — 永久删除歌曲、曲库中的相关文件及所有歌单中的对应条目。请等生成完成或暂停后再删除。 |

<a id="prompts"></a>

## 提示词

### `GET /examples.json`

返回 200 个内置示例，字段为 `id`、`language`、`family`、`style`、`caption`、`lyrics`。

<a id="get-apiprompts-and-post-apiprompts"></a>

### `GET /api/prompts` 和 `POST /api/prompts`

`GET` 返回 `{"prompts": [...]}`，包含你保存的提示词，按从新到旧的顺序排列。

```json
{"id": "m66160a", "created": 1796208994.1, "name": "Evening", "caption": "Warm jazz piano",
 "lyrics": "", "language": "", "style": ""}
```

| `action` | 其他字段 | 响应 |
| --- | --- | --- |
| `save` | `caption`, `lyrics`, `name`, `language`, `style` | 已保存的提示词。再次保存相同的描述和歌词时，返回已有的提示词。 |
| `update` | `id` 和要修改的字段 | 提示词 |
| `delete` | `id` | |

<a id="settings"></a>

## 设置

<a id="get-apisettings-and-post-apisettings"></a>

### `GET /api/models/installed`

在本机检查当前模型目录。`flash`、`step10` 和 `yue2` 返回是否可用。`step15` 列出已安装的 `[LM, DiT, VAE]` 组合。

### `GET /api/settings` 和 `POST /api/settings`

`GET` 返回当前使用的文件夹：`{"models": DIR, "audio": DIR}`。

向 `POST` 发送 `{"models": DIR, "audio": DIR}`，会保存文件夹设置，并重启服务以使用这些文件夹；响应状态码为 202，内容为 `{"restarting": true}`。服务会按所选模型检查必需文件。正在生成歌曲时，此请求会被拒绝。

切换时保留当前目录和已保存的参数。`launch.model` 可选 `flash`、`yue2`、`ace-step-1.5` 或 `ace-step-1.0`。1.5 从已安装列表选一组，依次填入 `step_lm`、`step_dit` 和 `step_vae`。

同一请求还可通过可选的 `launch` 对象保存模型运行方式：`{"mode": "auto"}` 使用针对 GPU 自动选择的配置；也可使用 `{"mode": "manual", …}`，并指定 `precision`、`staged`、`low_vram`、`split_vocab`、`decoder_half` 中的任意字段。

两种模式下都可将 `launch.loop_depth` 设为 1、2 或 3，选择核心循环次数。默认值为 2。例如，`{"mode":"auto","loop_depth":1}` 会保留推荐的硬件设置。保存后会重启工作进程，为每遍核心循环分配独立缓存。`GET /api/launch` 返回实际生效的 `loop_depth` 及其来源。通过隧道连接时，`GET /api/info` 会返回正在运行的工作进程的循环次数；启动设置需在上游服务本地管理。取值优先级从高到低依次为：服务启动时的 `--loop-depth`、`ACEMUSIC_LOOP_DEPTH`、已保存的设置、默认值。

<a id="get-apidesktop-and-post-apidesktop"></a>

### `GET /api/desktop` 和 `POST /api/desktop`

`{"close_to_tray": true}`：是否在关闭桌面窗口时将其隐藏到托盘。保存此设置不会重启服务。

### `GET /api/update` 和 `POST /api/update`

是否发布了更新的 ACE Music。`GET` 只报告已知信息，不访问网络：

```json
{"current": "0.1.0", "auto": true, "auto_download": false, "skipped": null, "checked": true,
 "latest": "0.2.0", "available": true, "notes": null,
 "url": "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.2.0", "error": null}
```

服务启动后还没检查过时 `checked` 为 false；`latest`、`available`、`notes`、`url` 和 `error` 随检查结果一起返回。`POST` 保存 `auto`（启动时检查；`settings.json` 中的 `check_updates`）、`auto_download`（桌面客户端发现新版本时自己下载；`auto_download_updates`，默认关闭）和 `skip`（不再提示的版本，或 `null`；`skipped_update`），带 `"check": true` 时立即检查：读取 Release 的 `latest.json`，没有时使用 GitHub 的 latest-release API。请求不携带这台电脑的任何信息。`ACEMUSIC_UPDATE_URL` 可指定其他清单，用于测试或镜像。

<a id="performance-profile"></a>

## 性能评测

服务一次只运行一项测速，且仅在没有正在生成或排队的歌曲时运行。

| 请求 | 结果 |
| --- | --- |
| `GET /api/profile/options` | 返回设备、后端、已安装的精度版本、并发级别和十首可选歌曲；`defaults` 指定其中四首预选歌曲。`unavailable` 列出各个无法启动的后端及其报告的原因，例如缺少权重文件或软件包 |
| `POST /api/profile` `{}` | 开始四首歌曲的测试。`{"full": true}` 测试配置矩阵；`{"selection": {...}}` 在一台设备上测试选定的 `samples`、`bits`、`modes` 和 `concurrency`。响应状态码为 202，并返回报告 ID。 |
| `GET /api/profile` | 最新报告，无报告时为 `null` |
| `GET /api/profile?id=ID` | 返回一份报告，包含每首歌的耗时。`compact=1` 用于轮询；`compare=ID` 添加与另一份报告相比的变化；`id=reference` 返回随程序提供的 M5 Max 实测报告。 |
| `GET /api/profile/history` | 已保存的报告，按从新到旧的顺序排列 |
| `GET /api/profile/report.md?id=ID` | Markdown 格式的报告 |
| `POST /api/profile/stop` `{"id": ID}` | 在安全点停止测试，并保留测量结果 |

各项数值的含义见 [PROFILE.md](PROFILE.md)。

<a id="errors"></a>

## 错误

错误响应为 JSON，包含一个字段；涉及 SheetSage2 时还会包含 `install`：

```json
{"error": "caption is required"}
```

| 状态码 | 情况 |
| --- | --- |
| 400 | 请求有误，或 `POST` 中指定的歌曲不存在 |
| 403 | `Host` 不是回环地址，或 `POST` 来自其他网站的页面（见[基础说明](#基础说明)） |
| 404 | `GET` 中指定的歌曲不存在（`{"error": "unknown session or range"}`），或路径不属于 API（此时返回 HTML 页面） |
| 409 | 需要 SheetSage2，但尚未安装 |
| 502 | 处理请求时模型进程发生故障 |
| 503 | 模型仍在加载，或模型进程已退出 |

歌曲 ID 由 32 个十六进制字符组成。API 只接受完整 ID；命令行接受的短 ID 由命令自行解析。
