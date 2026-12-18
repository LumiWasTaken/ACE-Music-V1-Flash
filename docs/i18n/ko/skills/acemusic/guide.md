---
name: acemusic
description: ACE Music V1 Flash와 `acemusic` 명령줄을 사용하여 로컬 컴퓨터에서 텍스트 설명과 선택 사항인 가사로 완성된 곡(48 kHz 스테레오, 최대 10분)을 생성합니다. 기존 곡의 커버 제작(멜로디와 코드는 유지하고 스타일과 보컬 변경), 특정 지점부터 곡 다시 생성, 로컬 곡 라이브러리 관리(업로드, 목록 조회, 상세 조회, 내보내기, 편집)도 지원합니다. 사용자가 노래나 연주곡을 만들거나 작곡, 생성, 커버해 달라고 요청하거나 ACE Music 곡을 관리하려고 할 때 사용합니다. 기존 오디오 파일 편집(믹싱, 자르기, 효과), 음성 또는 텍스트 음성 변환에는 사용하지 않습니다.
metadata:
  version: "0.3.1"
  repository: https://github.com/ACE-Music/ACE-Music-V1-Flash
---

<a id="ace-music-make-songs-with-the-acemusic-command"></a>

# ACE Music: `acemusic` 명령으로 곡 만들기

[English](../../../../../skills/acemusic/SKILL.md) · [简体中文](../../../zh/skills/acemusic/guide.md) · [日本語](../../../ja/skills/acemusic/guide.md) · 한국어

`acemusic`은 `ollama`처럼 음악 모델을 로드한 상태로 유지하는 로컬 서비스의 클라이언트입니다. `service start`는 서비스를 명시적으로 백그라운드에서 시작하고 모델이 준비될 때까지 기다립니다. `run`과 `resume`은 로컬 서비스를 자동으로 시작할 수 있습니다. `ps`, `pause`, `stop`, `service stop`은 서비스를 시작하지 않습니다. 내장 예시는 오프라인에서도 사용할 수 있습니다. 처음 시작할 때 모델을 로드하며, 수십 초에서 수 분이 걸립니다. 결과는 표준 출력으로, 진행 상황은 표준 오류로 전달하며, `--json`을 지정하면 JSON 결과 하나를 출력합니다. 실행 중 오류가 발생하면 종료 코드 1로 종료하고 표준 오류에 `Error: …`를 출력합니다. 인자 오류가 발생하면 종료 코드 2로 종료합니다.

<a id="before-the-first-song"></a>

## 첫 곡을 만들기 전에

Python 3.12 이상이 필요합니다. Apple silicon Mac(MLX), NVIDIA 또는 AMD GPU가 있는 Linux, NVIDIA GPU가 있는 Windows(PyTorch 및 vLLM), AMD GPU가 있는 Windows(ROCm PyTorch 기반의 캡처된 그래프 런타임), C++ 백엔드를 사용할 수 있습니다. Transformers가 지원하는 기기에서는 이식성을 위한 Transformers 기준 구현(`--lm-backend transformers`)도 사용할 수 있습니다. 모델 파일은 약 13 GB입니다. 커버를 만들려면 SheetSage2도 별도로 설치해야 합니다.

1. `acemusic --version`으로 명령을 확인합니다. 명령이 없으면 네이티브 CLI 또는 데스크톱 배포판을 설치합니다. Python 패키지만 설치하면 이 명령은 설치되지 않습니다. 개발자는 `cargo build --release --locked`로 빌드할 수 있습니다. 저장소의 README와 [서비스 설정](references/service.md)을 참조합니다.
2. `acemusic ps --json`으로 서비스와 모델을 확인합니다. `"readiness": "ready"`이면 곡 생성을 시작할 수 있습니다. `"running": false`이면 다음 생성 시 로컬 서비스가 시작됩니다. 모델 로드에 실패하면 `~/.config/acemusic/service.log`를 확인합니다.
3. 모델 및 오디오 디렉터리는 명령줄 옵션(`service start --models DIR --out DIR` 또는 포그라운드 실행 명령인 `serve`), 저장된 설정, 기본값 순으로 결정됩니다. 소스 체크아웃의 기본 디렉터리는 `models/`와 `outputs/`이며, 패키지로 설치하면 `~/.local/share/acemusic/`를 사용합니다. 가중치가 없으면 서비스에서 곡을 생성할 수 없습니다. 아직 모델 다운로드는 설치 과정에 포함되지 않습니다.

모델 선택, 정밀도, 포트, 시작 실패, 메모리 사용에 대해서는 [서비스 가이드](references/service.md)를 참조합니다. `serve`에는 `--target`, `--drafter`, `--dit`, `--decoder`로 개별 경로를 지정할 수 있습니다. `run`은 이미 실행 중인 서비스의 모델을 사용합니다. 서비스를 추가로 시작하기 전에 기존 서비스를 확인합니다. 서비스마다 모델을 별도로 로드합니다. 이 스킬을 설치하면 사용 지침이 제공됩니다. CLI와 가중치는 포함되지 않습니다.

설치되는 `acemusic` 실행 파일과 `serve` 명령은 Rust로 구현되어 있습니다. 모델, 하이퍼파라미터, 오디오 연산은 Python이 담당합니다. 서비스는 기록을 JSON/JSONL 파일에 저장하므로 데이터베이스가 필요하지 않습니다. 모델 선택, 인터프리터 탐색, 복구에 대해서는 [서비스 설정](references/service.md)을 참조합니다. 이 스킬을 설치하면 사용 지침이 제공되며, 프로그램과 모델 의존성은 별도로 설치해야 합니다. 네이티브 프로그램을 빌드하려면 Rust가 필요합니다. 미리 빌드된 클라이언트를 사용하는 경우에는 필요하지 않습니다. `acemusic setup`은 호환되는 기존 uv를 사용하거나 전용 사본을 설치한 다음, 모델을 로드하지 않고 공용 Python 환경을 준비합니다. 데스크톱 앱도 같은 설정 코드를 사용합니다. 최초 설정에는 네트워크 연결이 필요하며, 모델은 별도로 준비해야 합니다. 이 명령은 NVIDIA CUDA 환경을 설치하므로 AMD GPU에서는 작업을 중단하고 `ACEMUSIC_PYTHON`을 사용하도록 안내합니다. AMD GPU가 있는 컴퓨터에서는 ROCm 환경을 직접 구성해야 합니다. Windows는 저장소 README의 *Windows에서 AMD GPU 사용* 절을, Linux는 ROCm vLLM 명령을 참조합니다.

<a id="make-a-song"></a>

## 곡 만들기

```sh
acemusic run "warm indie folk, fingerpicked acoustic guitar, soft female vocal, 96 BPM" \
  --lyrics-file lyrics.txt --duration 180 -o folk.flac --json
```

- 설명에는 스타일, 악기, 분위기, 보컬, 템포를 적습니다. 가사에는 `[Verse]`, `[Chorus]`, `[Bridge]` 같은 구간 태그를 사용합니다. 연주곡을 만들려면 가사를 생략합니다.
- `--duration`은 목표 길이를 초 단위로 설정합니다. 600을 넘는 값은 600으로 적용됩니다. 생략하면 모델이 길이를 정합니다. 곡이 요청한 길이보다 조금 일찍 끝날 수 있습니다.
- `-o`는 출력 파일과 형식(`.flac`, `.mp3`, `.wav`)을 지정합니다. `-o` 없이 표준 출력을 리디렉션하면 오디오 자체가 출력됩니다(`acemusic run "…" > song.flac`). 터미널에서 실행하면 곡 제목으로 파일 이름을 정합니다.
- 아이디어가 필요하거나 사용자가 데모를 원하는 경우에는 `acemusic examples`로 200개의 예시 프롬프트를 확인합니다(`--language ja`, `--style jazz`). `acemusic run --example 042 -o demo.flac`로 예시 하나를 사용할 수 있습니다. 설명이나 가사를 함께 지정하면 예시의 해당 내용이 대체됩니다.
- 사용자가 보관할 프롬프트는 `acemusic prompt save "description" --lyrics-file words.txt --name "…"`로 저장합니다. 저장한 프롬프트는 웹 페이지의 프롬프트 라이브러리에도 표시됩니다. `acemusic examples --mine`으로 목록을 확인하고, `acemusic run --example m1a2b3c`로 사용하고, `acemusic prompt rm m1a2b3c`로 삭제합니다.
- `--seed N`은 샘플링 시드를 설정합니다. 재현성은 모델 가중치, 백엔드, 정밀도, 동시 생성 설정에도 영향을 받습니다. 여러 곡을 함께 생성하면 각 곡을 단독으로 생성했을 때의 토큰 시퀀스가 재현되지 않습니다. `--abc`는 음악을 생성하기 전에 ABC 표기법으로 악보를 작성합니다.
- 곡에 악보가 있으면 오디오를 저장할 때 같은 이름의 `.abc` 파일도 저장합니다. 다른 형식으로 저장하려면 `--score-format midi` 또는 `--score-format musicxml`을 사용하고, 별도의 경로를 지정하려면 `--score-output FILE`을 사용합니다. 이 옵션들은 내보내기 형식을 선택하는 용도입니다. 악보 생성을 요청할 때는 `--abc`도 지정해야 합니다. MIDI/MusicXML에는 선택 사항인 변환기가 필요합니다. [악보 내보내기](references/workflows.md#score-exports)를 참조합니다.
- `--json` 결과에는 `id`, `title`, `seconds`, `file`, `format`, `plan`(모델이 계획한 템포, 조성, 박자, 길이), `seed`가 포함됩니다. 후속 명령에 사용할 수 있도록 `id`를 보관합니다. ID의 앞 8자나 곡의 정확한 제목도 사용할 수 있습니다.
- 악보 파일을 저장하면 결과에 `score_file`과 `score_format`도 포함됩니다. 사용자에게 오디오와 악보 경로를 모두 제공합니다. 곡에 악보가 없으면 악보 관련 필드는 추가되지 않습니다.

생성 시간은 기기, 정밀도, 악보, 렌더링 모드에 따라 달라집니다. 대기 시간을 예상할 때는 저장소의 백엔드 가이드에 있는 실측 구성을 기준으로 삼습니다.

<a id="cover-a-song"></a>

## 커버 만들기

커버는 곡의 멜로디와 코드를 유지하면서 나머지를 새롭게 만듭니다. 오디오를 악보로 변환하는 SheetSage2가 필요합니다. `acemusic sheetsage2`로 설치 상태를 확인합니다. 설치되어 있지 않으면 명령이 설치 절차를 출력합니다. Hugging Face 모델 두 개에 대한 접근 권한을 요청하고 비상업적 라이선스에 동의하는 단계는 사용자가 직접 진행해야 합니다.

```sh
acemusic run "jazz trio, upright bass, brushed drums, smoky male vocal" --cover original.mp3 -o jazz.flac --json
```

`--cover`에는 오디오 파일이나 라이브러리의 곡을 지정합니다. 오디오 파일은 먼저 라이브러리에 업로드됩니다. 커버의 길이는 원곡과 같으며, 가사를 따로 지정하지 않으면 원곡의 가사를 사용합니다. 이미 가지고 있는 악보를 따르게 하려면 `--score song.abc`를 사용합니다.

<a id="change-or-reuse-songs"></a>

## 곡 수정 및 재사용

| 작업 | 명령 |
| --- | --- |
| 라이브러리 목록 조회 | `acemusic list --json` (전체 조회는 `--limit 0`) |
| 상세 정보, 계획, 가사, 악보 조회 | `acemusic show ID --json` 또는 `--lyrics`, `--score`, `--caption` |
| 곡의 악보 가져오기(악보가 없으면 채보) | `acemusic score ID -o song.abc` |
| MIDI 또는 MusicXML로 내보내기 | `acemusic score ID -o song.mid` 또는 `-o song.musicxml` |
| 처음 30초는 유지하고 나머지를 다시 생성 | `acemusic retake ID --at 30 -o new.flac` |
| 오디오를 다른 형식으로 다시 저장 | `acemusic export ID -o song.mp3` |
| 오디오 파일을 라이브러리에 추가 | `acemusic upload song.mp3 --json` (태그에서 제목과 가사를 가져옵니다) |
| 업로드한 곡의 설명 또는 가사 작성 | `acemusic edit ID --description "…" --lyrics-file words.txt` |
| 현재 곡 일시 중지, 재개, 중지 | `acemusic pause`, `acemusic resume ID -o song.flac`, `acemusic stop` |
| 서비스의 현재 작업 확인 | `acemusic ps --json` |
| 선택한 백엔드에서 4곡으로 벤치마크 실행 | `acemusic profile --json -o report.json` |
| 선택한 백엔드에서 정밀도, 스트리밍, AR 동시 생성 비교 | `acemusic profile --full --json` |
| 벤치마크 보고서 조회 또는 비교 | `acemusic profile --list` 또는 `acemusic profile --show latest --compare ID --json` |
| M5 Max 실측 기준 결과 조회 또는 전체 보고서 내보내기 | `acemusic profile --show reference` 또는 `acemusic profile --show latest -o report.md` |
| 서비스를 중지하고 모델 메모리 해제 | `acemusic service stop --json` |

`--concurrency N`(2–4)을 요청하지 않으면 곡은 한 번에 하나씩 생성됩니다. 이 옵션을 지정하면 대기열에 있는 새 곡 중 동시 생성 수와 샘플링 설정이 같은 곡들을 함께 생성할 수 있습니다. Apple silicon 및 Linux GPU의 vLLM 언어 모델에서 지원합니다. 이 옵션은 다른 요청과 함께 생성할 수 있도록 허용하며, N곡을 만드는 옵션은 아닙니다. 그 외에는 `run`이 차례를 기다립니다. 동시에 생성 중인 특정 곡을 일시 중지하거나 중지하려면 곡 ID를 지정합니다. 곡은 라이브러리에 보관되며, 서비스 주소(기본값 http://127.0.0.1:23765)의 웹 페이지에도 표시됩니다.

`stop`은 곡 생성을 중지하고, 서비스는 실행 상태로, 모델은 로드된 상태로 유지합니다. 사용자가 서비스를 종료하거나 모델 메모리를 해제하려면 `service stop`을 사용합니다. 이 명령은 `ACEMUSIC_HOST`로 선택한 서비스를 대상으로 정상 종료를 위한 정리 작업을 요청하고, 서비스가 응답을 멈출 때까지 기다립니다. `run`이 터미널을 사용 중일 때는 다른 터미널이나 에이전트/스크립트에서 `pause ID` / `stop ID`를 사용합니다. 웹 버튼도 동일한 곡별 HTTP 엔드포인트를 사용합니다. `run` 실행 중 Ctrl-C를 누르면 클라이언트가 종료 코드 130으로 종료되고 해당 곡 생성도 중지됩니다. 서비스 종료와 시간 초과에 대해서는 [서비스 가이드](references/service.md)를 참조합니다.

스크립트에서 결과를 처리하려면 `--json`과 함께 오디오 저장 경로를 명시합니다. 표준 출력에 바이너리 오디오와 JSON이 섞이지 않게 합니다. 결과 처리, 부분 내보내기, 재개, 특정 지점부터 다시 생성에 대해서는 [작업 흐름](references/workflows.md)를 참조합니다.

<a id="when-something-fails"></a>

## 문제 해결

- `Error: could not reach the ACE Music service`: `ACEMUSIC_HOST`가 `acemusic serve`를 실행하지 않는 다른 컴퓨터를 가리키고 있습니다.
- `The service could not load its models`: `~/.config/acemusic/service.log`를 확인합니다. 보통 `models/` 폴더가 없거나 메모리가 부족할 때 발생합니다.
- `A cover needs SheetSage2`: 출력된 절차에 따라 사용자가 설치합니다.
- 다른 사람이 곡을 일시 중지하면 `run`은 종료 코드 1로 종료하고 `resume` 안내를 표시합니다. 곡 생성이 중지되면 생성된 부분의 오디오를 내보낼 수 있도록 `export` 안내를 표시하고 종료합니다.

<a id="more"></a>

## 더 알아보기

- 모델 선택, 서비스 수명 주기, 설정, 문제 해결: [references/service.md](references/service.md)
- 생성, 커버, 제어, 스크립트 출력 규약: [references/workflows.md](references/workflows.md)
- 모든 명령과 옵션: [references/cli.md](references/cli.md)
- 서비스와 직접 통신하는 프로그램을 위한 명령줄 클라이언트의 HTTP API: [references/http-api.md](references/http-api.md)
