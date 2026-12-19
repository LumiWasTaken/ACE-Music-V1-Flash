<a id="install-and-models"></a>

# 설치 및 모델

[English](../../../INSTALL.md) · [简体中文](../../zh/docs/INSTALL.md) · [日本語](../../ja/docs/INSTALL.md) · 한국어

[README](../README.md#install)에 한 줄 설치 명령이 있습니다. 이 페이지에서는 컴퓨터별 요구 사항, 소스 코드로 작업하는 방법, `acemusic` 프로그램 패키징, 모델 디렉터리를 설명합니다.

<a id="what-you-need"></a>

## 요구 사항

| 컴퓨터 | 자동으로 선택되는 백엔드 | 메모리 실측값 |
| --- | --- | --- |
| Apple silicon Mac | 세 모델 모두 MLX | 드래프트 모델을 포함한 4비트 언어 모델: 7.9 GB. DiT와 오디오 디코더: MLX의 버퍼 캐시를 포함해 17 GB. M5 Max에서 곡 하나를 생성한 뒤 측정했습니다. |
| NVIDIA GPU, Linux | 언어 모델은 vLLM, DiT와 오디오 디코더는 PyTorch | 두 워커가 모두 GPU에 상주합니다. vLLM의 캐시 크기와 메모리 할당 비율은 그래픽 카드에 맞춰 설정됩니다(`--kv-cache-memory-bytes`, `--gpu-memory-utilization`). |
| AMD GPU, Windows | 언어 모델은 캡처된 그래프를 사용하는 런타임, DiT와 오디오 디코더는 PyTorch | 4비트 언어 모델은 2.5 GiB입니다. RX 9060 XT에서 PyTorch의 ROCm 빌드로 측정했으며, C++ 빌드와 GGUF 변환이 필요하지 않습니다. |
| AMD GPU, Linux | 언어 모델은 vLLM, DiT와 오디오 디코더는 PyTorch | 두 워커가 그래픽 카드 하나를 공유합니다. 서비스가 그래픽 카드에 맞춰 vLLM의 KV 캐시 크기와 메모리 할당 비율을 설정합니다(16 GiB 그래픽 카드에서는 2 GiB와 0.5). `--lm-backend nanovllm`은 ROCm 휠 없이 실행됩니다. |
| Hygon DCU, Linux | 언어 모델은 vLLM의 DTK 빌드, DiT와 오디오 디코더는 PyTorch | 64 GB 카드에서 가중치 9.9 GB. `--lm-backend nanovllm`은 DTK vLLM 휠 없이 실행됩니다. [단계와 정밀도](HYGON_DCU.md). |
| Moore Threads GPU, Linux | 언어 모델은 vLLM의 MUSA 빌드, DiT와 오디오 디코더는 PyTorch | 두 워커가 그래픽 카드 하나를 공유하며 공개된 DSpark 드래프트 모델을 기본으로 사용합니다. MTT S5000에서 언어 모델 가중치는 bfloat16 3.95 GiB, FP8 2.49 GiB이고 2.9 GB의 드래프트 모델이 추가됩니다. C++ 빌드와 GGUF 변환이 필요 없습니다. [단계와 정밀도](MUSA.md). |
| 10 GB NVIDIA GPU, Windows 또는 Linux | 위와 같으며, `ACEMUSIC_LOW_VRAM=1`과 INT8 언어 모델 사용 | RTX 3080에서 4.2 GiB + 4.2 GiB를 동시에 사용합니다. |
| 8 GB GPU | 위와 같으며, `--staged` 사용 | 한 번에 워커 하나가 4.2 GiB를 사용합니다(RTX 3080에서 에뮬레이션). |
| 그 외: Vulkan을 사용하는 다른 GPU 또는 CPU | `--backend cpp`(직접 지정) | M5 Max에서 드래프트 모델을 포함한 언어 모델은 F16에서 6.6 GB, 8비트에서 4.9 GB, 4비트에서 4.3 GB를 사용합니다. DiT와 오디오 디코더 자체는 합쳐서 5.2 GB를 사용하며, 시스템이 필요에 따라 해제할 수 있는 가중치 파일 페이지가 최대 4.5 GB 추가됩니다. 다른 장치에서는 측정하지 않았습니다. |

NVIDIA GPU에서는 서비스가 GPU 메모리 용량에 맞춰 정밀도와 메모리 관련 옵션을 자동으로 선택합니다. Apple silicon에서는 스트리밍으로 생성할지, 곡을 먼저 끝까지 쓴 다음 렌더링할지를 자동으로 선택합니다. `acemusic hardware`로 선택된 구성을 확인할 수 있으며, 변경 방법은 [서비스 가이드](../skills/acemusic/references/service.md#launch-configuration-chosen-for-the-gpu)에 나와 있습니다.

백엔드는 플랫폼에 따라 선택됩니다. Apple silicon에서는 MLX를 사용하고, 그 외 플랫폼에서는 PyTorch를 사용하며 환경에 vLLM이 있으면 함께 사용합니다. `--backend`와 `--lm-backend`로 자동 선택을 변경할 수 있습니다. C++ 패키징 워크플로는 Metal, Vulkan, CPU용 워커 프로그램을 빌드합니다. `--lm-backend transformers`는 vLLM이나 MLX 대신 기본 Transformers로 언어 모델을 실행하며, Transformers가 지원하는 모든 장치에서 사용할 수 있습니다(`--lm-device`로 지정하며, 기본 선택 순서는 `cuda`, `mps`, `cpu`입니다). 속도는 느리지만 이식성이 높은 기준 구현이며, Transformers 자체의 어텐션 백엔드 선택 방식을 유지합니다. `--lm-backend nanovllm`은 직접 구현한 Qwen3.5 백본을 실행합니다. 디코드 단계 전체를 캡처된 HIP 그래프 하나로 실행하며, 프리필에는 AOTriton을, 디코드에는 현재 캐시 길이를 읽는 Triton 커널을 사용합니다. 선형 레이어는 로드하면서 4비트로 패킹합니다(`--bits 8`은 bfloat16에 더 가까운 반올림 결과를 유지하고, `--bits 16`은 bfloat16을 유지합니다). ROCm을 사용하는 AMD GPU에서는 이 옵션이 가장 빠르며, 동일한 가중치 비트 수에서 llama.cpp 대비 1.2× 속도를 내면서 같은 샘플링 방식을 유지합니다. Windows에는 AMD GPU용 vLLM 빌드가 없으므로 서비스가 `--lm-backend nanovllm`을 지정합니다. 이 런타임은 C++ 빌드와 GGUF 변환이 필요하지 않습니다. Linux에서는 아래에서 설치하는 ROCm 휠을 사용하는 `--lm-backend vllm`을 지정합니다. `ACEMUSIC_AUTO_CONFIG=0`으로 설정하면 모든 구성을 직접 선택할 수 있으며, 원하면 `--lm-backend nanovllm`이나 `cpp`도 사용할 수 있습니다. 자동 설정 명령인 `acemusic setup`은 CUDA 환경을 설치하므로 AMD GPU에서는 중단하고, 대신 준비해야 할 환경을 안내합니다([Windows에서 AMD GPU 사용](#amd-gpu-on-windows) 참조). 이 방법은 CPython 3.14 x64에서 `torch 2.14.0+rocm10.1.0`과 `rocm-sdk-*` 10.1.0 휠로 확인했습니다. 측정 결과는 백엔드 README를 참조합니다.

Moore Threads GPU에는 자동 구성이 없고 `acemusic setup` 경로도 없습니다. 서비스는 NVIDIA, Apple, AMD 카드만 인식하므로 중단하고 [Moore Threads GPU(MUSA)](MUSA.md)를 안내합니다. 그 문서에서는 직접 만든 환경에 PyTorch의 MUSA 빌드, vLLM의 MUSA 빌드, MATE 연산 라이브러리를 pip로 설치합니다. 이 문서에는 uv나 requirements 단계가 없습니다. 그 환경에서 `ACEMUSIC_PYTHON`을 설정하세요. 서비스가 vLLM과 PyTorch를 직접 시작하고 `drafter/`의 공개된 드래프트 모델을 기본으로 사용합니다. 이 플랫폼에서 지원이 가장 잘 되는 정밀도는 bfloat16입니다. FP8도 실행되며, MTT S5000에서는 INT4를 지원하지 않습니다.

네이티브 클라이언트는 uv로 Python 환경을 준비합니다. 개발에는 Python 3.12 이상이 필요합니다(Windows vLLM: 3.13, Linux 또는 Windows의 ROCm: 3.14). CLI를 빌드하려면 Rust 1.89 이상이 필요하며, 데스크톱 앱은 1.90 이상이 필요합니다. 디스크 공간은 모델 디렉터리 네 개에 약 13 GB가 필요하며, 추론 환경을 위한 공간도 추가로 필요합니다.

<a id="install"></a>

## 설치

처음에는 한 줄 명령으로 `acemusic` 프로그램, Python 환경, GPU에 맞는 모델을 설치합니다. 설치 경로에 CLI가 이미 있으면 프로그램만 교체하며 실행 중인 서비스, 설정, 모델은 변경하지 않습니다.

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

설치 후 `acemusic run "Warm jazz piano" -o piano.flac`을 실행합니다. 설치 스크립트는 [install.sh](../../../../src/tools/install.sh)와 [install.ps1](../../../../src/tools/install.ps1)입니다. 다운로드한 파일을 공개된 체크섬과 대조하며, PATH와 셸 시작 파일은 변경하지 않습니다.

데스크톱 클라이언트 코드는 `src/desktop/`에 있으며 기존 웹 페이지를 재사용합니다. CLI와 데스크톱은 Rust 서비스 하나와 uv로 관리하는 여러 Python 환경을 공유합니다. 네이티브 설치, 첫 실행, 지원 플랫폼, 개발용 빌드는 [데스크톱 및 환경 설정](desktop.md)을 참조합니다.

아래 단계는 소스 코드로 작업하는 개발자를 위한 안내입니다.

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash.git
cd ACE-Music-V1-Flash
```

그다음 컴퓨터에 맞는 구성 요소를 설치합니다. [uv](https://docs.astral.sh/uv/)를 사용할 경우 다음 명령을 실행합니다.

| 컴퓨터 | 명령 |
| --- | --- |
| Apple silicon Mac | `uv sync --extra mlx` |
| NVIDIA GPU를 사용하는 Linux | `uv sync --extra pytorch --extra vllm` |
| NVIDIA GPU를 사용하는 Windows | `uv sync --extra vllm`(Python 3.13) |
| AMD GPU를 사용하는 Linux | 아래 명령 세 개(Python 3.14) |
| AMD GPU를 사용하는 Windows | 아래 [Windows에서 AMD GPU 사용](#amd-gpu-on-windows) 참조(Python 3.14) |
| Hygon DCU를 사용하는 Linux | uv 추가 항목이 없습니다. 먼저 pip로 DTK 환경을 준비하세요. [Hygon DCU](HYGON_DCU.md) 참고(Python 3.12, DTK 26.04에서는 3.11) |
| Moore Threads GPU를 사용하는 Linux | uv 추가 항목이 없습니다. 먼저 pip로 MUSA 환경을 준비하세요. [Moore Threads GPU(MUSA)](MUSA.md) 참고 |
| C++ 백엔드 | `uv sync`를 실행한 다음, 환경에 맞는 [미리 빌드된 C++ 프로그램](../acemusic/backend/README.md#run-the-c-backend)을 설치하고 GGUF 가중치를 준비합니다. |

pip에서도 같은 선택적 의존성 그룹을 사용할 수 있습니다. 예: `pip install -e ".[mlx]"`.

`uv.lock`은 Python 3.13을 사용하는 Linux(x86-64 및 aarch64), Apple silicon macOS, Windows x64에서 공통으로 사용할 수 있습니다. 모든 의존성 패키지가 이 환경들에 대한 휠을 제공합니다. `torch`와 `bitsandbytes`는 s390x 및 Intel Mac용 배포본을 제공하지 않으므로, `pyproject.toml`의 `[tool.uv] environments`에서 의존성 해석 범위를 위 환경들로 제한합니다. Intel Mac은 잠금 파일의 지원 범위에 포함되지 않습니다. 지원 범위 내에서는 Python 3.12 이상도 사용할 수 있습니다.

AMD GPU를 사용하는 Linux에서는 이번 릴리스에서 검증한 vLLM의 ROCm 빌드를 먼저 설치합니다(ROCm용 PyTorch도 함께 설치됩니다). 그다음 기존 패키지를 제거하지 않고 이 패키지를 설치합니다. 이 컴퓨터에서 서비스는 언어 모델용 런타임으로 이 구성을 선택합니다.

```sh
uv venv --python 3.14
uv pip install "vllm==0.34.0rc1.dev1108+gf8b29fab4.rocm100" \
  --extra-index-url https://wheels.vllm.ai/rocm/f8b29fab414884206460fe63b983ca34fc6e3e9b/rocm100/
uv sync --inexact
```

명령이 그래픽 카드를 자동으로 감지합니다. 커널이 `/sys/class/drm`에 공개하는 정보에서 벤치마크와 동일한 값(`vendor`, `mem_info_vram_total`, `product_name`)을 읽으므로, ROCm 도구를 미리 `PATH`에 등록할 필요가 없습니다. `--backend`나 `--lm-backend`를 직접 지정하지 않으면 서비스가 `--backend pytorch --lm-backend vllm`을 지정하고, 그래픽 카드에 맞춰 KV 캐시 크기와 vLLM의 메모리 할당 비율을 설정합니다. 선택된 구성은 `acemusic hardware`로 확인합니다. 잠금 파일의 환경이 CUDA용이므로 이 컴퓨터에서는 `acemusic setup`이 의도적으로 실행을 거부합니다. `ACEMUSIC_PYTHON`이 위 환경의 인터프리터를 가리키도록 설정하거나, 해당 환경을 `.venv`로 사용하는 소스 체크아웃에서 명령을 실행합니다.

위 명령들은 Python 추론 패키지만 설치하며, Rust를 컴파일하거나 설치하지 않습니다. CLI는 `cargo build --release --locked`로 별도로 빌드합니다. Python 환경을 활성화한 뒤 `./target/release/acemusic`을 실행하거나, `ACEMUSIC_PYTHON`에 해당 인터프리터를 명시적으로 지정합니다. Windows에서 실행 파일은 `target\release\acemusic.exe`이며, Python 인터프리터는 `.venv\Scripts\python.exe`입니다.

<a id="amd-gpu-on-windows"></a>

### Windows에서 AMD GPU 사용

Windows에는 vLLM 빌드가 없으므로 언어 모델은 캡처된 그래프를 사용하는 런타임에서, DiT와 디코더는 PyTorch에서 실행됩니다. 두 실행 경로 모두 PyTorch의 ROCm 빌드를 사용합니다. 이 환경은 직접 준비해야 합니다. `acemusic setup`은 NVIDIA CUDA용 패키지를 설치하며, AMD 그래픽 카드를 감지하면 다운로드하지 않고 중단합니다. 잠금 파일의 Windows용 의존성 해석 결과에 ROCm용 PyTorch와 Python 3.14용 빌드가 포함되어 있지 않기 때문입니다.

이번 릴리스에서 검증한 조합은 `torch 2.14.0+rocm10.1.0`, 동일한 ROCm 버전의 `torchvision`/`torchaudio`, `rocm-sdk-*` 10.1.0 휠, CPython 3.14 x64, `triton-windows` 3.9입니다. 그래픽 카드에 맞는 ROCm 휠로 PyTorch를 먼저 설치한 뒤, 같은 환경에 이 패키지를 설치합니다.

```sh
uv venv --python 3.14
# install the ROCm build of PyTorch (torch, torchvision, torchaudio) into .venv here
uv pip install -e ".[pytorch]"
```

선택적 의존성 그룹은 DiT의 게이트 델타 규칙에 필요한 `flash-linear-attention`을 추가합니다. `causal_conv1d`는 선택 사항이며, DiT의 합성곱과 언어 모델의 짧은 합성곱에 모두 사용됩니다. 설치하지 않으면 두 모델 모두 더 느린 PyTorch 실행 경로를 사용합니다. `src/tools/install_causal_conv1d_rocm_win.py`로 해당 환경의 ROCm SDK를 사용해 빌드할 수 있습니다.

그다음 프로그램이 해당 인터프리터를 사용하도록 지정하고 서비스를 시작합니다.

```powershell
$env:ACEMUSIC_PYTHON = "$PWD\.venv\Scripts\python.exe"
./target/release/acemusic.exe service start --models /path/to/models --out /path/to/songs
```

`--backend`나 `--lm-backend`를 직접 지정하지 않으면 이 컴퓨터에서는 서비스가 `--backend pytorch --lm-backend nanovllm`을 지정하므로, 위 ROCm 환경만 준비하면 됩니다. 선택된 구성은 `acemusic hardware`로 확인합니다. `python -m acemusic.generate`를 직접 실행하면 인터프리터의 환경에 따라 선택됩니다. vLLM을 임포트할 수 있으면 vLLM을, 그렇지 않고 PyTorch를 임포트할 수 있으면 이 런타임을 사용합니다. 실제 환경 검증은 언어 모델을 로드할 때 이루어집니다. `python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"`를 실행하면 HIP 버전과 Radeon의 이름이 출력되어야 합니다.

<a id="the-acemusic-program"></a>

### `acemusic` 프로그램

`acemusic`은 Rust로 작성된 네이티브 프로그램으로, Python 패키지와 별도로 배포됩니다. 명령줄 인터페이스와 서비스를 제공하며 HTTP, 웹 페이지, 대기열, 곡 상태, 라이브러리, 프롬프트, 설정, 모델 프로세스의 시작과 중지를 담당합니다. 모델 실행, 모델 옵션 처리, 오디오 작업은 패키지가 설치된 Python 환경에서 수행됩니다. 곡과 해당 이벤트는 JSON/JSONL 파일로 저장되며, 각 곡의 연산 파일 옆에는 `session.json`도 저장됩니다.

```sh
acemusic service start --models /path/to/models --out /path/to/songs
# Once the models are ready, the command returns:
acemusic run "Warm jazz piano" -o piano.flac --json
```

`acemusic setup`은 모델을 로드하지 않고 uv로 적합한 추론 환경을 설치합니다. 로컬 서비스를 시작할 때도 필요하면 이 환경을 준비합니다. 개발자가 관리하는 인터프리터는 `ACEMUSIC_PYTHON=/path/to/env/bin/python`으로 선택합니다. 기존 서비스에 접속하거나, 상태를 확인하거나, 내장 예시 목록을 조회할 때는 로컬 Python이나 환경 설정이 필요하지 않습니다. AMD GPU에서는 CUDA 환경을 설치하지 않고 실행을 거부합니다. Linux에서는 위의 ROCm용 vLLM 휠을 설치하고, Windows에서는 [Windows에서 AMD GPU 사용](#amd-gpu-on-windows)을 따릅니다. 두 경우 모두 `ACEMUSIC_PYTHON`을 설정합니다.

네이티브 프로그램을 빌드하려면 Rust 1.89 이상이 필요합니다([rustup](https://rustup.rs)). 일반 사용자는 미리 빌드된 프로그램을 설치하면 됩니다. `cargo build --release --locked`를 실행한 뒤 `python src/tools/build_native_archive.py`로 패키징하고, 체크섬 파일을 아카이브와 같은 디렉터리에 둔 상태에서 설치합니다.

```sh
sh src/tools/install.sh --archive /path/to/acemusic-darwin-arm64.tar.gz   # Linux: acemusic-linux-x86_64.tar.gz
sh src/tools/install.sh --rollback      # put back the program the last install replaced
```

Windows용 아카이브는 `acemusic.exe`가 들어 있는 zip 파일이며, `install.ps1`로 설치합니다(Windows PowerShell 5.1 또는 PowerShell 7).

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Archive C:/path/to/acemusic-windows-amd64.zip
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Rollback
```

소스 체크아웃에서 `-Archive` 없이 실행하면 `install.ps1`이 `cargo build --release --locked`로 프로그램을 빌드하고 결과물을 설치합니다. 이때 Rust와 MSVC 빌드 도구가 필요합니다.

두 스크립트 모두 `~/.local/bin`(Windows에서는 `%USERPROFILE%/.local/bin`)에 설치합니다. `--prefix DIR`, `-Prefix DIR`, `ACEMUSIC_INSTALL_DIR`로 다른 디렉터리를 지정할 수 있습니다. 이전 프로그램은 보관하며, `PATH`, 셸 설정, 모델, 곡은 변경하지 않습니다. 스크립트가 프로그램을 설치한 뒤, `acemusic setup`이 Python과 의존성을 준비합니다. 모델 파일은 별도로 준비해야 합니다. 설치 중 실행 중인 서비스는 중지했다가 다시 시작할 때까지 처음 시작할 때의 프로그램을 계속 사용합니다.

`acemusic service start`는 항상 터미널과 분리된 백그라운드 프로세스를 시작합니다. 모델이 준비될 때까지 기다린 다음 터미널 제어권을 돌려줍니다. 기다리는 동안 Ctrl-C를 누르면 클라이언트만 종료되고 서비스는 계속 실행됩니다. 포그라운드에서 로그를 보려면 `acemusic serve`를 사용하며, Ctrl-C로 해당 포그라운드 서비스를 종료합니다. `acemusic service stop`은 어느 방식으로 실행한 서비스든 종료합니다.

[명령 참조](../skills/acemusic/references/cli.md)와 [서비스 가이드](../skills/acemusic/references/service.md)를 참조합니다.

<a id="models"></a>

## 모델

Apple Silicon에서는 Flash, ACE-Step 1.0, 1.5, YuE2가 MLX 환경을 공유합니다. 소스 설치에는 `--extra mlx`를 사용하세요. 아래 모델별 Torch 의존성은 PyTorch용입니다. 원본 가중치를 변환하거나 다시 받을 필요가 없습니다. SheetSage2는 독립 환경에서 실행됩니다.

MLX 자동 설정에서 ACE-Step 1.5의 0.6B LM은 8비트로 실행됩니다. 메모리가 24 GiB 미만이면 1.5는 단계별로 실행됩니다. 4B LM과 YuE2는 16 GiB 이상에서 8비트, 그 미만에서는 4비트를 사용합니다. 메모리 기준은 추정치입니다. 시작할 때 `--bits 4`, `--bits 8`, `--bits 16`으로 지정할 수 있습니다. 오디오 모델과 파일은 변경되지 않습니다. ACE-Step 1.0에는 음악 LM이 없습니다. `--backend pytorch`로 PyTorch를 지정할 수 있습니다. Linux NVIDIA 환경에서 가용 VRAM이 24 GiB 이상이고 기기나 단계별 로딩을 지정하지 않으면 1.5는 설치된 vLLM 환경을 자동 선택할 수 있습니다. 다른 PyTorch 환경에서는 Transformers가 기본입니다. 내장 C++ 백엔드는 Flash 전용입니다. [audio.cpp](AUDIOCPP.md)에서 다른 호환 GGUF 모델도 사용할 수 있습니다. [모델 선택 가이드](MODELS.md)를 참고하세요.

모든 백엔드는 하나의 모델 디렉터리를 읽습니다. 저장된 설정이 있으면 이를 사용하고, 없으면 소스 체크아웃에서는 `models/`, 패키지 설치에서는 `~/.local/share/acemusic/models/`를 사용합니다. `--models`로 이 경로를 변경할 수 있습니다. 웹 페이지의 폴더 설정에서도 지정할 수 있습니다.

모델 구성과 LM 정밀도를 명시적으로 선택하려면 곡을 생성하기 전에 서비스를 시작합니다.

Flash는 기본적으로 midpoint 16단계를 사용합니다. 커버 채보를 위해 설치 화면에서 SheetSage2와 MERT를 선택하거나 다음 명령을 실행하세요.

```sh
acemusic download --sheetsage2
acemusic setup --sheetsage2
```

YuE2는 곡 전체가 생성된 후 재생할 수 있습니다. 멜로디와 코드, 멜로디만 또는 ABC 없이 바로 생성을 선택하세요. 설명에 템포, 조성, 박자를 입력할 수 있습니다.

```sh
acemusic setup --model yue2
acemusic service start --model yue2
```

[YuE2 가중치](https://github.com/multimodal-art-projection/YuE/blob/main/MODEL_LICENSE)에는 CC BY-NC 4.0과 개인 창작자에 대한 추가 허가가 적용됩니다. PyTorch 소스 설치 시 기존 동기화 명령에 `--extra yue2`를 추가하세요. 장치 전용 PyTorch가 이미 있으면 그대로 두고 필요할 때 tiktoken만 추가하세요. SheetSage2는 별도 Python 3.11 환경을 사용합니다.

**ACE-Step 1.5(선택 사항)**

데스크톱 Setup에서 ACE-Step 1.5를 단독으로 설치하거나 Flash와 함께 설치할 수 있습니다. 기본 구성은 4B LM, 4B(XL) SFT DiT, 공용 텍스트 인코더와 공식 VAE이며 약 18.58 GiB입니다.

커뮤니티 버전 [ScragVAE](https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE)는 Setup에서 선택할 수 있습니다. CLI에서는 `setup`과 `service start`에 모두 `--step-vae scragvae`를 추가하세요. 두 버전은 별도 폴더에 저장됩니다. 설정이나 `--step-vae official`로 공식 버전으로 돌아갈 수 있습니다.

Setup은 Hugging Face에서 선택한 가중치를 받고 PyTorch 사용 시 1.5의 모든 조합에 공통으로 쓰는 별도 환경을 준비합니다. 각 환경은 uv 캐시를 공유합니다. 직접 지정한 Python은 확인만 하고 변경하지 않습니다. PyTorch 소스 설치 시 `--extra step15`를 추가하세요. 다음 명령으로 용량 확인, 설치, 실행이 가능합니다.

```sh
acemusic download --model ace-step-1.5 --dry-run --json
acemusic setup --model ace-step-1.5
acemusic service start --model ace-step-1.5
```

작은 LM은 `--step-lm 0.6B`로 선택합니다. 설치할 때 `--step-dit`를 반복해 `turbo`, `sft`, `xl-turbo`, `xl-sft`를 지정할 수 있습니다. 서비스는 한 번에 DiT 하나만 로드합니다. Turbo는 가이던스 없이 8단계, SFT는 강도 7로 50단계를 사용합니다. LM의 CFG는 끕니다. 길이는 10~600초의 정수로 지정합니다. 비워 두면 LM이 결정합니다. ABC 악보 출력과 중간부터 다시 생성하려면 Flash를 사용하세요.

커버를 만들려면 라이브러리의 곡을 참조곡 영역으로 끌어오거나 `acemusic run "jazz" --cover song.wav`를 실행하세요. ACE-Step 1.5는 원곡에서 5 Hz 음악 코드를 추출합니다. LM과 채보가 필요 없습니다. Flash와 YuE2는 원곡의 ABC 악보를 사용합니다. 악보가 없으면 설치 화면에서 SheetSage2를 추가해 채보할 수 있습니다. ACE-Step 1.0은 커버를 지원하지 않습니다.

ACE-Step 1.5는 작곡 화면에서 스트리밍을 켤 수 있습니다. CLI는 기본적으로 스트리밍하며 `--whole-song`으로 전체 곡을 한 번에 생성할 수 있습니다. 짧은 곡은 한 번에 전달될 수 있습니다. 1.5에서 `--staged`를 사용하면 모든 음악 코드를 생성한 뒤 DiT를 불러옵니다.

**ACE-Step 1.0(선택 사항)**

Setup에서 선택하거나 설정에서 Setup을 다시 열어 추가할 수 있습니다. 약 7.71 GiB의 가중치를 사용합니다. PyTorch 전용 환경을 소스에서 설치할 때는 `--extra step15 --extra step10`을 추가합니다. 음악 LM 없이 텍스트 인코더와 DiT로 10~240초 곡을 한 번에 생성합니다. 가사는 간단하게 정규화하며 중국어는 성조가 있는 병음으로 변환합니다.

```sh
acemusic download --model ace-step-1.0 --dry-run --json
acemusic setup --model ace-step-1.0
acemusic service start --model ace-step-1.0
```

```sh
acemusic service start --models /path/to/models --backend mlx --bits 4
```

MLX와 PyTorch/vLLM에서는 `--target`, `--drafter`, `--dit`, `--decoder`로 개별 경로를 지정할 수도 있습니다. `run`은 해당 서비스가 로드한 모델을 사용합니다. 호환되는 가중치, 백엔드별 정밀도, 포트, 설정, 종료 방법은 [서비스 가이드](../skills/acemusic/references/service.md)에 나와 있습니다. `acemusic download`는 이 컴퓨터의 구성에서 로드하는 모델을 Hugging Face 또는 ModelScope에서 다운로드합니다.

| 디렉터리 | 내용 |
| --- | --- |
| `lm/` | 언어 모델, 해당 토크나이저, 루프 가중치 |
| `drafter/` | 언어 모델의 속도를 높이는 DSpark 드래프트 모델 |
| `dit/` | DiT와 해당 텍스트 토크나이저 |
| `decoder/` | 오디오 디코더 |
| `step10/` | ACE-Step 1.0 UMT5, DiT, MusicDCAE, vocoder |
| `step15/` | ACE-Step 1.5 LM, DiT, Qwen3-Embedding, VAE |
| `yue2/`, `yue2/vae/` | YuE2 오디오 모델, 토크나이저 및 검증된 추론 코드 |
| `sheetsage2/` | 선택 사항인 채보 모델과 환경 |
| `gguf/` | C++ 백엔드용으로 변환된 파일 |

Apple silicon에서 MLX는 전체 `drafter/`를 사용합니다. NVIDIA의 기본 vLLM 구성은 언어 모델만으로 곡을 생성합니다. 선택 사항인 드래프트 모델 사용을 활성화하려면 `acemusic setup --with-drafter`를 실행합니다. 설정 과정에서 전체 드래프트 모델을 바탕으로 음악 어휘를 로컬에서 준비하며, 다음에 서비스를 자동으로 시작할 때 해당 언어 모델에서 사용할 수 있도록 활성화합니다. 검증된 릴리스는 이러한 대상 모델 정밀도에 사용할 BF16 드래프트 모델을 `drafter/`에 제공합니다.

## LoRA

실행 중인 모델 옆의 **LoRA ＋** 를 눌러 Hugging Face 커뮤니티로 이동합니다. 호환되는 가중치를 내려받고 서비스가 실행되는 컴퓨터의 `.safetensors` 파일 또는 PEFT 폴더 절대 경로를 붙여 넣습니다. Flash와 YuE2에는 LM용, ACE-Step 1.0과 1.5에는 DiT용을 사용합니다. 1.5는 크기와 버전도 일치해야 합니다.

표준 선형 LoRA를 한 번에 하나씩 사용합니다. 강도는 0 초과 2 이하이며 기본값은 1입니다. 불러오거나 해제하면 서비스가 다시 시작되고 모델을 바꾸면 해제됩니다. 곡에는 LoRA 이름과 강도가 남습니다. 이어서 생성하려면 같은 가중치와 강도를 복원하세요.

명령줄에서는 `acemusic service start --lora /path/to/style.safetensors --lora-scale 0.75` 로 시작합니다. 이 설정을 바꾸려면 명령줄에서 다시 시작하세요. Flash C++ 백엔드에는 Python 패키지 `gguf` 도 필요합니다.

## Flash 예열 실패 시

모델 전환에 실패하면 이전 선택을 복원합니다. 알림 또는 설정에서 서비스 로그 경로를 확인하세요. 서비스를 포그라운드에서 실행했다면 터미널 출력을 확인하세요.

- **Linux, NVIDIA.** FlashInfer 샘플링 모듈을 빌드할 때 `nvcc fatal: Unknown option '--compress-mode=size'`가 표시되면 로그에 나온 컴파일러 경로로 `--version`을 실행하세요. Flash는 `FLASHINFER_NVCC`, `CUDA_HOME`, `CUDA_PATH`, `PATH` 순으로 확인합니다. 자동으로 판단할 수 없으면 새 서비스를 시작하기 전에 `VLLM_USE_FLASHINFER_SAMPLER=0`을 설정해 기본 샘플링을 사용해 보세요. 직접 지정한 설정이 우선합니다.
- **Windows.** 오류에 `libtorchcodec_core5.dll`과 `av_channel_layout`이 표시되면 실행에 사용한 터미널에서 `where.exe ffmpeg`와 `where.exe avutil-57.dll`을 실행하고 경로와 `ffmpeg -version` 결과를 기록하세요. 여러 버전이 보이면 새 터미널의 PATH에 호환되는 FFmpeg 하나만 남기고 다시 시도하세요. 기존 DLL 파일은 그대로 두세요.
