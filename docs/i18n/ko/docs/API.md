# HTTP API

[English](../../../API.md) · [简体中文](../../zh/docs/API.md) · [日本語](../../ja/docs/API.md) · 한국어

모델을 메모리에 유지하는 서비스는 이 컴퓨터에서 HTTP 요청에 응답합니다. 웹 페이지, 데스크톱 앱, `acemusic` 명령은 모두 여기에 설명된 API를 사용하므로, 직접 만든 프로그램에서도 같은 작업을 할 수 있습니다.

- [기본 사항](#basics)
- [전체 예제](#a-complete-example)
- [서비스 상태](#service-state)
- [곡 만들기](#make-a-song)
- [곡 생성 상황 확인](#follow-a-song)
- [오디오 가져오기](#get-the-audio)
- [곡 제어](#control-a-song)
- [악보와 커버](#scores-and-covers)
- [라이브러리](#library)
- [프롬프트](#prompts)
- [설정](#settings)
- [성능 프로필](#performance-profile)
- [오류](#errors)

<a id="basics"></a>

## 기본 사항

| | |
| --- | --- |
| 주소 | `http://127.0.0.1:23765`입니다. 다른 프로그램이 이 포트를 사용 중이면 23784까지 차례로 확인하여 다음 빈 포트를 사용합니다. `acemusic ps`로 사용 중인 주소를 확인할 수 있습니다. |
| 접속 범위 | 서비스는 이 컴퓨터에서 오는 연결만 받습니다. 로그인이나 키는 없습니다. 다른 컴퓨터에서 사용하려면 SSH 터널 등의 방법으로 직접 포트를 전달해야 합니다. |
| 메서드 | 조회에는 `GET`, 변경에는 `POST`를 사용합니다. 다른 메서드는 사용하지 않습니다. |
| 본문 | 오디오, 이미지, 업로드를 제외한 요청과 응답은 UTF-8로 인코딩된 JSON입니다. 필드가 없는 `POST` 요청은 `{}` 또는 빈 본문을 받습니다. JSON 요청의 크기는 64 kB로 제한됩니다. |
| 시작 | API는 서비스를 시작하지 않습니다. `acemusic service start`를 실행하거나 데스크톱 앱을 열어 서비스를 시작합니다. |

아래 예제에서는 `curl`과 [`jq`](https://jqlang.github.io/jq/)를 사용하며, 주소를 변수에 저장합니다.

```sh
ACE=http://127.0.0.1:23765
```

<a id="a-complete-example"></a>

## 전체 예제

곡 생성을 시작하고 완료될 때까지 기다린 다음 다운로드합니다.

```sh
ID=$(curl -s -X POST $ACE/api/sessions \
  -d '{"caption": "Warm jazz piano, brushed drums", "duration": 30, "seed": 7}' | jq -r .id)

until [ "$(curl -s $ACE/api/sessions/$ID | jq -r .status)" = complete ]; do sleep 2; done

curl -s $ACE/api/sessions/$ID/flac -o piano.flac
```

다음 Python 예제도 같은 작업을 수행하며, 진행 상황을 받는 대로 출력합니다.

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

## 서비스 상태

### `GET /api/identity`

같은 포트를 사용하는 다른 프로그램과 이 서비스를 구별할 수 있습니다.

```json
{"service": "acemusic", "version": "0.1.0"}
```

### `GET /api/info`

서비스에 로드된 모델과 현재 수행 중인 작업을 반환합니다.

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

| 필드 | 의미 |
| --- | --- |
| `readiness` | 모델을 로드하는 동안은 `warming`, 준비되면 `ready`, 실패하면 `failed`입니다. 성능 측정을 위해 서비스를 시작했으며 아직 모델을 로드하지 않았다면 `cold`입니다. |
| `busy` | 곡을 생성 중인지 여부 |
| `current`, `running` | 생성 중인 첫 번째 곡의 ID와 생성 중인 모든 곡의 ID 목록 |
| `queued` | 대기 중인 곡의 ID 목록 |
| `lm_backend`, `flash_precision` | 언어 모델의 런타임과 정밀도 |
| `audio_backend`, `audio_device` | DiT와 오디오 디코더의 런타임 및 장치 |
| `can_initialize` | 이 서비스에서 [`/api/model/initialize`](#post-apimodelinitialize)를 사용할 수 있는지 여부 |
| `sampling_defaults` | 요청에서 지정하지 않았을 때 사용하는 언어 모델의 단계별 샘플링 설정 |

`readiness`가 `ready`가 아닐 때 모델이 필요한 요청을 보내면 상태 코드 503으로 응답합니다.

### `GET /api/startup`

모델 로드 과정을 반환합니다. 모델마다 `name`, `path`, `backend`, `status`(`loading`, `loaded`, `failed`), 측정된 소요 시간인 `seconds`, 실패 시의 `error`가 포함된 항목이 하나씩 있습니다. 또한 구성 요소별 예열 시간(초)인 `warmup`, `hardware`(장치, GPU, 전체 메모리와 사용 가능한 메모리), `models_root`, `readiness`, 지금까지의 총 소요 시간인 `seconds`를 반환합니다.

### `GET /api/launch`

감지된 하드웨어, 해당 하드웨어의 권장 구성, 이번 실행에 적용된 설정을 반환합니다.

모델 전환 실패 후 이전 선택을 복원하면 응답에 `model_restored: true`가 포함됩니다. 선택 필드 `log`는 서비스 로그 경로입니다. 어댑터 로드 오류는 `lora_error`에 별도로 표시됩니다.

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

서비스를 시작할 때 사용한 옵션을 문자열로 반환합니다(`models`, `out`, `staged`, `bits`, `backend`, `lm-backend`, …). `acemusic service start`는 이 정보를 읽어 실행 중인 서비스의 옵션이 명령에 지정된 옵션과 일치하는지 확인합니다.

### `POST /api/model/wake`

`readiness`가 `cold`일 때 모델 로드를 시작합니다. `{"accepted": true}`로 응답합니다.

### `POST /api/model/initialize`

`{"weight_bits": 4}`와 같이 비트 수를 지정하여 언어 모델을 4, 8 또는 16비트로 다시 로드합니다. MLX 백엔드에서 생성 중이거나 대기 중인 곡이 없을 때 사용할 수 있습니다. 응답의 상태 코드는 202이며 본문은 `/api/info`와 같습니다. `readiness`가 다시 `ready`가 될 때까지 `/api/info`를 조회합니다. 로드된 정밀도는 설정 파일에 `mlx_bits`로 저장되며, 다음 시작 시 `--bits`를 지정하지 않으면 같은 정밀도로 다시 로드됩니다.

### `POST /api/shutdown`

서비스를 중지하고 모델이 사용하던 메모리를 해제합니다. 응답의 상태 코드는 202이며 본문은 `{"shutting_down": true}`입니다. 이후 서비스는 새 곡 요청을 받지 않고, 생성 중인 곡의 상태가 저장되도록 한 다음 모델 프로세스를 종료합니다. 요청이 수락된 시점에는 서비스가 아직 실행 중일 수 있습니다. 포트가 연결을 거부하면 서비스가 종료된 것입니다.

```sh
curl -s -X POST $ACE/api/shutdown
```

<a id="make-a-song"></a>

## 곡 만들기

### `POST /api/sessions`

곡 생성을 시작합니다. 필수 필드는 `caption`뿐입니다.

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

`options`에는 요청에 모든 기본값을 채운 결과가 반환됩니다. 다른 곡을 생성 중이면 `status`는 `queued`입니다. `batch`는 이 요청으로 생성을 시작한 모든 곡의 ID 목록입니다.

| 필드 | 유형 | 의미 |
| --- | --- | --- |
| `caption` | 텍스트 | 곡이 어떤 느낌으로 들려야 하는지 설명합니다. 스타일, 악기, 분위기, 목소리, 템포 등을 지정합니다. |
| `lyrics` | 텍스트 | `[Verse]` 등의 구간 태그가 포함된 가사입니다. 연주곡은 비워 둡니다. |
| `duration` | 초 | 목표 길이이며 최솟값은 0.08입니다. 600을 초과하면 600으로 처리합니다. 생략하면 모델이 결정합니다. |
| `max_duration` | 초 | 길이의 상한입니다. `max_duration`이 더 작으면 `duration`도 이 값으로 제한됩니다. |
| `seed` | 정수 | 샘플링에 사용할 난수 시드입니다. 생략하거나 음수를 지정하면 서비스가 시드를 무작위로 선택하여 `options.seed`로 반환합니다. |
| `abc` | 불리언 | `true`: 음악을 생성하기 전에 악보를 작성합니다. |
| `music` | 불리언 | `false`: 악보만 작성하고 오디오는 생성하지 않습니다. |
| `score` | 텍스트 | 모델이 악보를 직접 작성하는 대신 따라야 할 ABC 악보입니다. 악보의 템포, 조성, 박자를 계획에 반영합니다. |
| `score_octaves` | -2~2 | `score`의 보컬 성부를 옥타브 단위로 옮긴 뒤 그 악보를 따릅니다. 다른 목소리로 커버할 때 씁니다. `1`이면 남성 곡을 여성이, `-1`이면 그 반대로 부릅니다. 곡에는 옮긴 악보가 저장됩니다. |
| `score_semitones` | -12~12 | `score` 전체를 반음 단위로 조옮김한 뒤 그 악보를 따릅니다. 조표, 모든 음표, 코드 이름이 함께 옮겨집니다. 남성 곡을 여성이 부를 때는 4도나 5도(5 또는 7) 올리는 경우가 많습니다. |
| `bpm`, `keyscale`, `timesignature` | 숫자, 텍스트, 숫자 | 계획의 템포, 조성(`"B♭ major"`), 마디당 박 수를 덮어씁니다. |
| `streaming` | 불리언 | Flash의 기본값은 `true`입니다. ACE-Step 1.5는 `true`로 설정하면 스트리밍할 수 있습니다. YuE2와 ACE-Step 1.0은 전체 곡 생성만 지원합니다. |
| `batch` | 정수 | 생성을 시작할 곡 수입니다. 시드는 `seed`, `seed + 1`, …로 지정됩니다. |
| `concurrency` | 1~4 | 대기열에 있는 새 곡을 동시에 몇 곡까지 생성할지 지정합니다. 기본값은 1입니다. |
| `workspace` | 텍스트 | 곡을 저장할 라이브러리 워크스페이스의 ID입니다. |
| `sampling` | 객체 | 언어 모델의 단계별 샘플링 설정입니다(`plan`, `abc`, `music`). 예: `{"music": {"temperature": 0.9, "top_k": 80}}`. 필드는 `temperature`, `top_k`, `top_p`, `penalty`, `window`입니다. |
| `sampler`, `steps`, `cfg_scale`, `redo`, `score_batch` | | 각각 DiT 솔버(`ab3`, `euler16`), 스텝 수, 가이던스, 윈도우 이음매에서 다시 계산할 프레임 수, 악보 갱신당 마디 수입니다. 기본값은 평가에 사용한 레시피입니다. |

곡의 `status`는 다음 중 하나입니다.

| 상태 | 의미 |
| --- | --- |
| `created`, `queued` | 요청이 수락되어 대기 중입니다. |
| `running` | 생성 중입니다. |
| `pausing`, `paused` | 각각 일시 중지가 요청된 상태와 일시 중지된 상태입니다. `resume`으로 생성을 계속합니다. |
| `stopped` | 도중에 중지되었습니다. 생성된 내용은 보관됩니다. |
| `complete` | 완료되었습니다. |
| `failed` | 오류로 종료되었습니다. 마지막 `error` 이벤트에 이유가 있습니다. |

### `GET /api/sessions/{id}`

`batch`를 제외하면 같은 객체를 반환합니다. 포함되는 필드는 `id`, `status`, `options`, `song`(`title`, `rating`, `workspace`, `cover`)입니다.

<a id="follow-a-song"></a>

## 곡 생성 상황 확인

### `GET /api/sessions/{id}/events?since=N`

최신 `progress`를 받으려면 `&progress=1`을 추가하세요. 측정값이 없거나 작업이 끝나면 `null`입니다. `stage`는 `first_window`(첫 구간 음악 토큰), `music`(전체 곡 음악 토큰), `dit`(현재 확산 단계 수) 중 하나입니다. `current`를 `total`로 나누면 현재 단계의 진행률을 얻습니다. YuE2 자동 길이는 곡 길이가 정해질 때까지 `total`이 `null`입니다. 진행률은 이벤트 번호에 영향을 주지 않습니다.

번호 N 이후의 이벤트를 한 번에 최대 256개까지 곡의 상태와 함께 반환합니다.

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

`since`를 마지막으로 받은 이벤트의 `seq`로 설정하여 폴링합니다. 모든 이벤트에는 `seq`, `event`, `id`가 포함되며, 생성된 곡의 이벤트에는 곡 생성 시작 후 경과 시간(초)인 `elapsed`도 포함됩니다.

| `event` | 필드 | 의미 |
| --- | --- | --- |
| `status` | `status` | 곡의 상태가 변경되었습니다. 첫 번째 이벤트에는 `seed`가, 마지막 이벤트에는 `samples`가 포함됩니다. |
| `metadata` | `metadata` | 계획 정보: `bpm`, `keyscale`, `timesignature`, `duration`, `language`, `caption` |
| `abc` | `text` | 지금까지 작성된 악보 |
| `abc_final` | `text` | 완성된 악보 |
| `lm_progress` | `stage`, `tokens`, `seconds` | 현재 단계(`plan`, `abc` 또는 `music`)에서 지금까지 작성한 토큰 수입니다. 새 이벤트의 값이 이전 값을 대체하므로 합산하지 않습니다. |
| `stage_end` | `stage`, `reason`, `seconds`, `tokens` | 한 단계가 완료되었습니다. |
| `dit`, `decoder` | `start`, `end`, `seconds` | 윈도우 하나가 DiT 또는 오디오 디코더 처리를 마쳤습니다. `start`와 `end`의 단위는 프레임이며, 초당 25프레임입니다. |
| `audio` | `start`, `end`, `sample_rate` | `start`부터 `end`까지의 샘플을 가져올 수 있습니다. |
| `first_pcm` | `samples` | 첫 오디오가 준비되었습니다. |
| `fork` | `source`, `seed` | 이 곡은 `source`의 일부를 다시 생성한 곡입니다. |
| `warning`, `error` | `message` | |

다른 이벤트가 나타날 수도 있습니다. 알 수 없는 이벤트는 무시합니다. 지금까지 생성된 오디오의 길이는 마지막 `audio` 이벤트의 `end`를 48000으로 나눈 값입니다.

<a id="get-the-audio"></a>

## 오디오 가져오기

### `GET /api/sessions/{id}/flac`, `/mp3`, `/wav`

곡을 48 kHz 스테레오 파일로 반환하며, 라우드니스를 −16 LUFS로 맞춥니다. 완료된 곡뿐 아니라 일시 중지되거나 중지된 곡도 지금까지 생성된 오디오를 가져올 수 있습니다. 아직 오디오가 없는 곡은 400으로 응답합니다.

```sh
curl -s $ACE/api/sessions/$ID/mp3 -o song.mp3
```

### `GET /api/sessions/{id}/pcm?start=S&end=E`

곡을 생성하는 동안 재생할 수 있도록 S부터 E까지의 원시 샘플을 반환합니다. 본문은 48 kHz의 32비트 부동 소수점, 리틀 엔디언, 스테레오 인터리브 형식이며 샘플 프레임당 8바이트입니다. 요청 하나로 최대 32초(1 536 000프레임)를 가져올 수 있고, 마지막 `audio` 이벤트의 `end`를 넘을 수 없습니다.

```sh
curl -s "$ACE/api/sessions/$ID/pcm?start=0&end=480000" -o first-10s.f32
ffplay -f f32le -ar 48000 -ch_layout stereo first-10s.f32
```

`mix=preview`는 오디오가 생성되는 대로 반환하며, 곡 생성 중의 기본값입니다. `mix=track`은 최종 라우드니스를 적용한 오디오를 반환하며, 곡이 완료되거나 중지된 후의 기본값입니다.

### `GET /api/sessions/{id}/cover`

곡의 아트워크 이미지입니다. 이미지를 교체하려면 PNG, JPEG 또는 WebP 이미지의 바이트 데이터를 해당 형식의 `Content-Type`과 함께 `POST`로 보냅니다.

<a id="control-a-song"></a>

## 곡 제어

다음 요청은 모두 `{}`를 받아 곡 객체로 응답합니다.

| 요청 | 효과 |
| --- | --- |
| `POST /api/sessions/{id}/pause` | 다음 안전한 지점에서 일시 중지합니다. 상태는 `pausing`을 거쳐 `paused`가 됩니다. |
| `POST /api/sessions/{id}/resume` | 일시 중지된 곡의 생성을 계속합니다. |
| `POST /api/sessions/{id}/stop` | 곡 생성을 종료하고 생성된 내용을 보관합니다. |

### `POST /api/sessions/{id}/retake`

이 곡의 앞부분을 유지하고 나머지를 다시 생성하는 새 곡을 시작합니다. 원본 곡은 유지됩니다. 생성 중인 곡은 먼저 일시 중지하거나 중지합니다.

| 본문 | 유지되는 부분 |
| --- | --- |
| `{"seconds": 30, "seed": 43}` | 오디오의 처음 30초입니다. 자를 위치는 음악 토큰 하나의 길이인 80 ms 단위로 내림합니다. |
| `{"abc_prefix": "X:1\n…", "seed": 43}` | 지정한 악보의 시작 부분에 해당하는 마디들 |

새 곡의 객체로 응답합니다. 새 곡의 `fork` 이벤트에는 원본과 실제로 자른 위치가 표시됩니다.

<a id="scores-and-covers"></a>

## 악보와 커버

### `POST /api/sessions/{id}/score`

곡의 악보를 반환합니다.

```json
{"abc": "X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc|", "source": "song", "seconds": 30.0}
```

악보와 함께 생성한 곡이면 `source`는 `song`입니다. 그 외에는 SheetSage2가 오디오를 채보하며, 응답에 `source: "sheetsage2"`가 포함되고 악보는 곡과 함께 보관됩니다. 곡은 생성이 완료된 상태여야 합니다. SheetSage2가 없으면 상태 코드 409와 `{"error": "Install SheetSage2 first", "install": true}`로 응답합니다.

<a id="make-a-cover"></a>

### 커버 만들기

커버는 다른 곡의 악보를 따라 새로 만든 곡입니다.

```sh
ABC=$(curl -s -X POST $ACE/api/sessions/$ID/score | jq -r .abc)
curl -s -X POST $ACE/api/sessions -d "$(jq -n --arg abc "$ABC" \
  '{caption: "Jazz trio, brushed drums, gentle vocal", score: $abc, duration: 30}')"
```

원곡의 길이를 `duration`으로 지정하고, 가사를 유지하려면 원곡의 가사를 `lyrics`로 지정합니다.

<a id="get-apicover-and-post-apicoversetup"></a>

### `GET /api/cover` 및 `POST /api/cover/setup`

`GET /api/cover`는 SheetSage2의 설정 여부를 `ready`, `folder`, `device`, `error`로 알려 줍니다. `POST /api/cover/setup`에 `{"folder": "/path/to/folder"}`를 보내면 `SheetSage2/`, `MERT-v2-FullSong/`, `.venv/`가 들어 있는 폴더를 확인하고, 정상 작동하면 해당 경로를 저장합니다. 설치 방법은 [COVER.md](COVER.md)에 설명되어 있습니다.

<a id="library"></a>

## 라이브러리

### `GET /api/sessions`

라이브러리의 곡 목록을 페이지당 20곡씩 반환합니다.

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

| 매개변수 | 의미 |
| --- | --- |
| `source` | `source=1`을 추가하면 각 행에 `source`가 포함됩니다. 업로드한 오디오는 파일 이름 없이 `{"upload": true}`를 반환합니다. 생성한 곡은 `model`과 저장된 `step_lm`, `step_dit`, `step_vae` 값을 반환합니다. |
| `q` | 검색할 텍스트 |
| `offset` | 건너뛸 곡 수입니다. `more`가 `true`인 동안 20씩 늘립니다. |
| `sort` | `newest`(기본값), `oldest`, `liked` |
| `workspace`, `playlist` | ID로 지정한 워크스페이스 또는 플레이리스트에 속한 곡만 반환합니다. |

### `POST /api/sessions/{id}/song`

곡의 라이브러리 항목에서 `title`, `rating`(1은 좋아요, −1은 싫어요, 0은 둘 다 아님), `workspace` 중 원하는 필드를 변경합니다. 업로드한 곡은 `caption`과 `lyrics`도 변경할 수 있습니다. 변경된 항목으로 응답합니다.

```sh
curl -s -X POST $ACE/api/sessions/$ID/song -d '{"title": "Evening piano", "rating": 1}'
```

### `POST /api/library/upload`

오디오 파일을 라이브러리에 추가합니다. 본문은 파일 자체이며 최대 크기는 300 MB입니다. `X-Filename`으로 파일 이름을, `X-Workspace`로 워크스페이스를 지정하며, 두 값 모두 URL 인코딩합니다. 제목, 설명, 가사는 파일의 태그에서 가져옵니다.

```sh
curl -s -X POST $ACE/api/library/upload -H 'X-Filename: original.flac' --data-binary @original.flac
```

<a id="get-apilibrary-and-post-apilibrary"></a>

### `GET /api/library` 및 `POST /api/library`

워크스페이스로 프로젝트를 구분하고, 플레이리스트로 곡을 모읍니다.

```json
{"workspaces": [{"id": "default", "name": ""}],
 "playlists": [{"id": "534613cd7703", "name": "Favourites", "songs": []}]}
```

`POST`는 `action`을 받아 변경 후의 같은 객체로 응답합니다.

| `action` | 기타 필드 |
| --- | --- |
| `create_workspace`, `create_playlist` | `name` |
| `rename_workspace`, `rename_playlist` | `id`, `name` |
| `delete_workspace`, `delete_playlist` | `id` |
| `add_song`, `remove_song` | `id`(플레이리스트), `song` |
| `delete_song` | `id` — 곡과 라이브러리 내의 관련 파일을 영구 삭제하고 모든 플레이리스트에서 제거합니다. 생성이 끝나거나 일시 중지된 후에 실행하세요. |

<a id="prompts"></a>

## 프롬프트

### `GET /examples.json`

기본 제공 예시 200개를 반환합니다. 필드는 `id`, `language`, `family`, `style`, `caption`, `lyrics`입니다.

<a id="get-apiprompts-and-post-apiprompts"></a>

### `GET /api/prompts` 및 `POST /api/prompts`

`GET`은 저장한 프롬프트를 최신순으로 정렬하여 `{"prompts": [...]}`로 반환합니다.

```json
{"id": "m66160a", "created": 1796208994.1, "name": "Evening", "caption": "Warm jazz piano",
 "lyrics": "", "language": "", "style": ""}
```

| `action` | 기타 필드 | 응답 |
| --- | --- | --- |
| `save` | `caption`, `lyrics`, `name`, `language`, `style` | 저장된 프롬프트입니다. 같은 설명과 가사를 다시 저장하면 기존 프롬프트를 반환합니다. |
| `update` | `id`와 변경할 필드 | 프롬프트 |
| `delete` | `id` | |

<a id="settings"></a>

## 설정

<a id="get-apisettings-and-post-apisettings"></a>

### `GET /api/models/installed`

현재 모델 폴더를 로컬에서 확인합니다. `flash`, `step10`, `yue2`는 사용 가능 여부를 나타냅니다. `step15`는 설치된 `[LM, DiT, VAE]` 조합을 반환합니다.

### `GET /api/settings` 및 `POST /api/settings`

`GET`은 사용 중인 폴더를 `{"models": DIR, "audio": DIR}`로 반환합니다.

`POST`에 `{"models": DIR, "audio": DIR}`를 보내면 폴더 설정을 저장하고 해당 폴더를 사용하도록 서비스를 재시작합니다. 응답의 상태 코드는 202이며 본문은 `{"restarting": true}`입니다. 서비스가 선택한 모델에 필요한 파일을 확인합니다. 곡을 생성 중이면 요청이 거부됩니다.

모델을 바꿀 때는 현재 폴더와 저장된 설정을 유지하고 `launch.model`을 `flash`, `yue2`, `ace-step-1.5`, `ace-step-1.0` 중 하나로 지정합니다. 1.5는 설치된 조합 하나를 순서대로 `step_lm`, `step_dit`, `step_vae`에 지정합니다.

같은 요청에 선택 사항인 `launch` 객체를 넣어 모델 실행 방식을 저장할 수 있습니다. `{"mode": "auto"}`는 GPU에 맞춰 선택된 구성을 사용합니다. 직접 설정하려면 `{"mode": "manual", …}`에 `precision`, `staged`, `low_vram`, `split_vocab`, `decoder_half` 중 원하는 항목을 지정합니다.

두 모드 모두 `launch.loop_depth`를 1, 2 또는 3으로 설정하여 코어 반복 횟수를 선택할 수 있습니다. 기본값은 2입니다. 예를 들어 `{"mode":"auto","loop_depth":1}`은 권장 하드웨어 설정을 유지합니다. 설정을 저장하면 코어를 통과하는 각 회차에 별도의 캐시를 할당하도록 워커를 재시작합니다. `GET /api/launch`는 실제 적용된 `loop_depth`와 그 값의 출처를 반환합니다. 터널에서는 `GET /api/info`를 통해 실행 중인 워커의 반복 횟수를 확인할 수 있습니다. 실행 설정은 터널이 연결된 업스트림 서비스에서 로컬로 관리합니다. 서비스를 시작할 때 `--loop-depth`를 지정하면 그 값이 가장 먼저 적용되며, 그다음으로 `ACEMUSIC_LOOP_DEPTH`, 저장된 설정, 기본값 순으로 적용됩니다.

<a id="get-apidesktop-and-post-apidesktop"></a>

### `GET /api/desktop` 및 `POST /api/desktop`

`{"close_to_tray": true}`는 데스크톱 창을 닫을 때 트레이로 숨길지 지정합니다. 이 설정을 저장해도 서비스는 재시작되지 않습니다.

### `GET /api/update`와 `POST /api/update`

더 새로운 ACE Music이 게시되었는지 알려 줍니다. `GET`은 네트워크에 접속하지 않고 알고 있는 내용을 반환합니다.

```json
{"current": "0.1.0", "auto": true, "auto_download": false, "skipped": null, "checked": true,
 "latest": "0.2.0", "available": true, "notes": null,
 "url": "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.2.0", "error": null}
```

이 서비스가 아직 확인하지 않았으면 `checked`는 false입니다. `latest`, `available`, `notes`, `url`, `error`는 확인 결과와 함께 옵니다. `POST`는 `auto`(시작할 때 확인, `settings.json`의 `check_updates`), `auto_download`(데스크톱 클라이언트가 찾은 릴리스를 스스로 내려받음, `auto_download_updates`, 기본값은 꺼짐)와 `skip`(다시 알리지 않을 버전 또는 `null`, `skipped_update`)을 저장하고, `"check": true`가 있으면 바로 확인합니다. Release의 `latest.json`을 읽고, 없는 Release는 GitHub의 latest-release API를 읽습니다. 요청에는 컴퓨터에 관한 정보가 들어 있지 않습니다. `ACEMUSIC_UPDATE_URL`로 테스트나 미러용 다른 매니페스트를 지정할 수 있습니다.

<a id="performance-profile"></a>

## 성능 프로필

생성 중이거나 대기 중인 곡이 없을 때 서비스는 벤치마크를 한 번에 하나씩 실행합니다.

| 요청 | 결과 |
| --- | --- |
| `GET /api/profile/options` | 장치, 백엔드, 설치된 정밀도, 동시 실행 수, 선택 가능한 열 곡을 반환합니다. `defaults`는 미리 선택된 네 곡을 나타냅니다. `unavailable`에는 시작할 수 없는 각 백엔드와 그 이유가 담깁니다. 가중치 파일이나 패키지 누락 등이 이유가 될 수 있습니다. |
| `POST /api/profile` `{}` | 네 곡으로 성능 측정을 시작합니다. `{"full": true}`는 구성 조합 전체를 실행합니다. `{"selection": {...}}`는 한 장치에서 선택한 `samples`, `bits`, `modes`, `concurrency`로 실행합니다. 보고서 ID와 함께 상태 코드 202로 응답합니다. |
| `GET /api/profile` | 최신 보고서 또는 `null` |
| `GET /api/profile?id=ID` | 곡별 소요 시간이 포함된 보고서 하나를 반환합니다. 폴링할 때는 `compact=1`을 사용합니다. `compare=ID`는 다른 보고서와 비교한 변화량을 추가합니다. `id=reference`는 기본 제공되는 M5 Max 측정 결과입니다. |
| `GET /api/profile/history` | 저장된 보고서를 최신순으로 반환합니다. |
| `GET /api/profile/report.md?id=ID` | Markdown 형식의 보고서 |
| `POST /api/profile/stop` `{"id": ID}` | 안전한 지점에서 실행을 중지하고 측정값을 보관합니다. |

수치에 대한 설명은 [PROFILE.md](PROFILE.md)에 있습니다.

<a id="errors"></a>

## 오류

오류 응답은 필드가 하나인 JSON이며, SheetSage2 관련 오류에는 `install`도 포함됩니다.

```json
{"error": "caption is required"}
```

| 상태 코드 | 발생 조건 |
| --- | --- |
| 400 | 요청이 잘못되었거나 `POST`에서 지정한 곡이 존재하지 않습니다. |
| 404 | `GET`에서 지정한 곡이 존재하지 않거나(`{"error": "unknown session or range"}`), 경로가 API에 속하지 않습니다(HTML 페이지). |
| 409 | SheetSage2가 필요하지만 설치되어 있지 않습니다. |
| 502 | 요청 처리 중 모델 프로세스에 오류가 발생했습니다. |
| 503 | 모델을 아직 로드 중이거나 모델 프로세스가 종료되었습니다. |

곡 ID는 32자리 16진수 문자열입니다. API에는 전체 ID를 사용합니다. 명령에서 허용하는 축약형 ID는 명령 자체에서 해석합니다.
