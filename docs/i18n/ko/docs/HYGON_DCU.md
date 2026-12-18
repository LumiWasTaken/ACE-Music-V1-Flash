<a id="hygon-dcu-gfx936"></a>
<a id="hygon-dcu-dtk"></a>

# Hygon DCU (DTK)

[English](../../../HYGON_DCU.md) · [简体中文](../../zh/docs/HYGON_DCU.md) · [日本語](../../ja/docs/HYGON_DCU.md) · 한국어

DTK는 Hygon의 컴퓨트 플랫폼으로 ROCm에서 파생되었고, DAS는 그에 맞는 PyTorch·Triton·커널 휠 모음입니다. 이 문서는 Linux x86-64에서 ACE Music V1 Flash용 DTK 환경을 준비하고, 언어 모델과 DiT와 오디오 디코더를 한 장의 카드에서 모두 돌려 48 kHz 스테레오를 씁니다. 확인한 장비는 **BW 가속기(gfx936, 컴퓨트 유닛 80개, 64 GB)**이며 환경은 두 가지입니다. DTK 26.10에 CPython 3.12, PyTorch 2.13, vLLM 0.33, 그리고 DTK 26.04에 CPython 3.11, PyTorch 2.9.

여기서는 uv를 쓰지 않고 따라야 할 lock 파일도 없습니다. DTK 휠은 Hygon 자체 패키지 인덱스에서 오고 Python 버전과 PyTorch 빌드가 하나로 고정되어 있으므로, 직접 만든 가상 환경에 pip로 설치합니다.

서비스가 이 환경을 대신 준비해 주지는 않습니다. `acemusic setup`은 고정된 NVIDIA CUDA 환경을 설치하므로 여기서는 설치할 것이 없습니다. 아래대로 환경을 만든 뒤 `ACEMUSIC_PYTHON`을 그 인터프리터로 지정하세요.

카드를 어떻게 쓸지는 세 가지가 결정하는데, 이 카드에서는 앞의 둘이 독립적이지 않습니다.

- **백엔드.** vLLM의 DTK 26.10 빌드가 둘 중 더 빠르며 아래 속도 수치는 그것을 기준으로 합니다. 캡처 그래프 런타임(`--lm-backend nanovllm`)은 vLLM이 전혀 필요 없고 DAS의 PyTorch와 Triton만 있으면 되므로, DTK 26.04 이미지에서나 vLLM 휠에 손이 닿지 않는 곳에서 선택할 경로입니다.
- **정밀도.** **최적 정밀도가 백엔드에 따라 뒤집힙니다. 이 문서에서 가장 뜻밖인 결과입니다.** vLLM에서는 bfloat16이 가장 빠르고 INT4가 50% 느리며, 캡처 그래프 런타임에서는 INT4가 bfloat16보다 33% 빠릅니다. 같은 카드, 같은 체크포인트이고 다른 것은 누구의 4비트 커널이 도는가뿐입니다. **정밀도는 백엔드에 맞춰 고르십시오. 그 반대가 아닙니다.** INT8은 여기 vLLM 경로에서 아예 로드되지 않습니다.
- **오디오 모드.** 스트리밍은 28초에 소리가 나기 시작해 77초에 곡이 끝나고, `--whole-song`은 71초까지 무음이다가 거기서 끝납니다. 그 8%가 일찍 소리를 내는 값이며 곡마다 치릅니다. 치를 만한지는 렌더링하는 동안 듣고 있는 사람이 있는지에 달렸습니다.

## 필요한 것

이 문서에서 확인한 버전입니다. 한 경로 안에서는 모든 DTK 휠을 같은 PyTorch 빌드로 맞추십시오. 휠 이름의 로컬 버전 구간이 그것을 가리키며(`...torch2130...`), 어긋나도 설치는 깨끗하게 되고 한참 뒤 실제 장치에서야 실패합니다.

| 구성 요소 | vLLM 경로 | 캡처 그래프 런타임 |
| --- | --- | --- |
| 가속기 | BW(gfx936), 64 GB | 동일 |
| 툴킷 | DTK 26.10 | DTK 26.04(`/opt/dtk`) |
| Python | CPython 3.12 | CPython 3.11 |
| PyTorch | `2.13.0+dtk2610` | `2.9.0+das.opt1.dtk2604`, HIP 6.3.26093 |
| Triton | `3.7.0+dtk2610.torch2130` | `3.3.0+das.opt1.dtk2604.torch290` |
| vLLM | `0.33.0+dtk2610.torch2130` | 쓰지 않음 |
| HCU 어댑터 | `hcu_adapter` 0.5.22, `hcu_vllm_das_plugin` 0.33.0 | 쓰지 않음 |
| 어텐션 | `flash_attn` 2.8.4(DTK 빌드) | `flash_attn` 2.8.3(DAS 빌드) |
| DiT gated delta rule | `flash-linear-attention` >= 0.6 | 동일 |
| 짧은 합성곱 | `causal_conv1d`를 **제거**(아래 참조) | 소스에서 빌드, 11% 가치 |

`lm/`, `dit/`, `decoder/`에 약 10 GB, 원한다면 `lm-int4/`, 그리고 환경 자체의 용량이 더 듭니다.

## 1. DTK와 카드

툴킷을 로드하거나 설치하고 카드가 응답하는지 확인합니다. 공유 머신에서 DTK는 보통 모듈로 제공됩니다.

```sh
module load compiler/dtk/26.10
hy-smi
python -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
```

카드는 자신을 `gfx936:sramecc+:xnack-`로, 컴퓨트 유닛 80개, 65520 MiB로 보고합니다. **전체 target id가 중요합니다.** 기능 비트가 없는 맨 `gfx936`용으로 컴파일된 커널은 폴백하지 않고 로드 시점에 거부되며, 아래 실패 중 하나가 바로 이 때문입니다.

## 2. CPython 환경

각 경로는 하나의 CPython 버전으로만 배포됩니다. DTK 26.10 휠은 3.12, DAS 26.04 휠은 3.11입니다. 해당 버전으로 환경을 만들고 활성화해서, 아래 모든 명령과 이후의 서비스가 같은 인터프리터를 쓰게 하십시오.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

PyTorch가 시스템에 설치된 DTK 26.04 이미지에서는 대신 `--system-site-packages`로 만들어 그 PyTorch를 물려받게 합니다.

## 3. vLLM을 쓰는 경로

휠은 Hygon의 nightly 인덱스에 있습니다. devpi 서버이므로 패키지는 `/<user>/<index>/+simple/<pkg>/` 아래에 있고, 평범한 `/simple/<pkg>/` 경로는 항상 비어 있습니다.

```sh
export DTK_INDEX=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/

python -m pip install --no-deps --index-url "${DTK_INDEX}" \
  torch==2.13.0+dtk2610 triton==3.7.0+dtk2610.torch2130 \
  vllm==0.33.0+dtk2610.torch2130 hcu_adapter hcu_vllm_das_plugin \
  torchvision==0.28.0+dtk2610.torch2130 sgl_kernel==0.1.0+dtk2610.torch2130 \
  flash_attn==2.8.4+dtk2610
```

**이 중 어느 것에서도 `--no-deps`는 선택 사항이 아닙니다.** 빼면 pip는 `+dtk2610` PyTorch가 어떤 `torch>=X`를 만족하지 않는다고 판단해 `nvidia-*` CUDA 런타임 전체와 함께 PyPI 빌드를 끌어오고, 그 로컬 사본이 DTK 것을 가립니다. 예외는 나지 않습니다. `torch.cuda.is_available()`이 조용히 `False`가 될 뿐입니다.

인덱스가 대신 설치해 주지 않는 배포물이 네 개 필요하고, 각각 다른 곳에서 실패합니다.

- **`llguidance` 1.6.0.** vLLM이 고정한 `>=1.7.0,<1.8.0`이 아닙니다. 1.7.0부터 CPython 3.12 휠이 `manylinux_2_31`인데 이 머신들의 glibc는 2.28이라, pip는 cargo가 없는 호스트에서 Rust 소스 빌드로 폴백합니다. 1.6.0은 아직 `manylinux_2_28`입니다. 이 경로에서는 guided decoding을 전혀 쓰지 않으며, 이 패키지는 import 사슬의 한 고리일 뿐입니다.
- **`torchvision`.** 피할 수 있는 것이 아니라 필수입니다. `qwen3_5.py`가 `qwen3_vl.py`를 import하고, 그것이 Transformers의 Qwen2-VL 이미지 프로세서를 import하며, 거기서 `torchvision.transforms.v2`에 의존합니다. PyPI 것이 아니라 DTK 빌드를 설치하십시오. `timm`은 **필요 없으며** 설치하면 안 됩니다.
- **`sgl-kernel`.** 한 번도 import되지 않습니다. HCU 어댑터의 vLLM 브리지가 플러그인 로딩 중에 그 **배포 메타데이터**를 읽고, 없으면 `VllmCompatibilityError: adapter distribution metadata is unavailable: 'sgl-kernel'`을 던집니다.
- **`flash_attn`.** 인덱스에 `torch2130` 빌드가 없어 `torch2141` 것을 씁니다. 이 스택에서 유일한 버전 불일치이고, 동작합니다.

카드 없이 드러나는 것은 `llguidance`뿐입니다. 나머지 셋은 실제 장치가 있어야 합니다. 카드가 없으면 `current_platform`이 `UnspecifiedPlatform`이고 어댑터 런타임이 초기화되지 않아 어텐션 백엔드도 선택되지 않기 때문입니다.

### `aillvm` 심

Triton의 HCU 백엔드는 `$ROCM_PATH/aillvm`을 찾습니다. DTK 26.10 설치본에 그것이 없으면 `path_to_rocm_llvm()`은 **오류를 출력하고 그대로 진행하여** `$ROCM_PATH/llvm`으로 폴백합니다. 이는 다른 컴파일러입니다(드라이버 런타임의 clang 17, AI 툴체인의 clang 18). 폴백된 쪽은 인자를 받아들이고 0을 반환하지만 `.amdgcn`을 만들지 않아, 장애가 임시 파일이 없다는 형태로 드러납니다.

```
HSACOError: File operation failed: [Errno 2] No such file or directory: '/tmp/tmpXXXX.amdgcn'
```

`/tmp` 문제처럼 보이지만 아닙니다. 항목들을 26.10으로 심볼릭 링크하고 `aillvm`만 26.04 설치본을 가리키는 심 디렉터리를 만들어 export하십시오. **디렉터리 이름에 `dtk`가 들어 있어야 합니다.** 그것이 `path_to_rocm_llvm()`이 검사하는 조건입니다.

```sh
export ROCM_PATH=/path/to/dtk-26.10-shim
export HIP_PATH="$ROCM_PATH/hip"
```

### `causal_conv1d` 제거

인덱스에는 DTK 26.10용 `causal_conv1d`가 있지만 이 카드에서는 로드할 수 없습니다. `.so`는 `gfx936`을 이름으로 달고 있으나 맨 타깃으로 빌드되었고 카드는 `gfx936:sramecc+:xnack-`라, 로더가 `hipErrorNoBinaryForGpu`로 거부합니다. DiT는 자체적으로 폴백하지만 Transformers 5.20의 `modeling_qwen3_5.py`는 `use_kernel_func_from_hub_with_fallback` 데코레이터를 통해 이 커널을 집어 오며 코드에서는 끌 수 없습니다. 패키지 제거가 유일하게 깔끔한 스위치이고 안전합니다. vLLM은 자체 Triton 버전을 갖고 있으며 이것을 요구 사항으로 선언한 것은 없습니다.

```sh
python -m pip uninstall -y causal_conv1d
```

## 4. vLLM을 쓰지 않는 경로

DTK 26.04 이미지에서는 이미지 자체의 PyTorch 위에 DAS 휠을 설치하고 캡처 그래프 런타임을 돌립니다. vLLM도, C++ 빌드도, GGUF 변환도 필요 없습니다.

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

이 가운데 네 줄이 핵심이며 각각 [문제 해결](#12-문제-해결)에서 설명합니다. numpy 고정, 모든 `--no-deps`, `pytest`, 그리고 마지막으로 numpy가 2.x로 끌려가지 않았는지 재확인하는 줄입니다.

`causal_conv1d`는 이 DTK 라인용 cp311 휠이 없고, 소스 빌드는 버전 탐지에서 실패합니다. `hipcc --version`에서 `HIP version`이 들어간 줄을 읽으려 하는데 이 툴체인은 그 줄을 찍지 않아, 탐지가 `None`을 반환하고 `None < Version("6.0")`에서 예외가 납니다. `setup.py`에 `torch.version.hip`으로 가는 폴백 여섯 줄이면 해결됩니다.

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

10분이면 되고, 폴백 경고가 0이 되며, 240초 곡에서 music 단계가 11% 빨라집니다. `mamba_ssm`도 똑같은 탐지를 갖고 있어 같은 방식으로 빌드됩니다. 이것이 vLLM 경로와 정반대라는 점에 유의하십시오. 그쪽에서는 같은 패키지를 제거해야 합니다. 소스 빌드는 카드의 실제 arch를 대상으로 하지만 배포된 휠은 그렇지 않기 때문입니다.

## 5. 이 패키지와 가중치

소스 디렉터리에서 의존성 없이 설치한 뒤 순수 Python 의존성을 더합니다. `--no-deps`는 pip가 DTK 스택을 갈아치우지 못하게 합니다.

```sh
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install pyyaml soundfile tinytag loguru "transformers>=5.20,<5.21" \
  "safetensors>=0.8" "py3langid>=0.3,<0.4" "flash-linear-attention>=0.6,<0.7" "compressed-tensors>=0.17"
```

vLLM 경로에서는 손으로 맞춰야 할 고정이 둘 있습니다. `pytorch` 엑스트라는 `torch>=2.14`를 요구하지만 이 vLLM은 2.13에 대해 빌드되었고, `transformers`는 이쪽의 `>=5.20`과 저쪽의 `<5.21`이 남기는 5.20.x 구간에 있어야 합니다. CPython 3.11에서는 이 패키지가 `requires-python` 하한 아래라 pip로 설치하지 않고, 체크아웃에서 `PYTHONPATH`로 실행합니다. `acemusic/` 아래 88개 모듈 전부를 `ast.parse(feature_version=(3, 11))`로 파싱해도 3.12 전용 문법은 없으므로, 가로막는 것은 메타데이터 검사뿐입니다.

가중치는 ModelScope에서 받습니다. 조직 이름은 소문자 `acemusic`입니다. GitHub 식 표기인 `ACE-Music/`는 그쪽에서 `record not found`를 반환합니다.

```sh
modelscope download --model acemusic/ACE-Music-V1-Flash --local_dir /path/to/models \
  --include 'lm/*' 'lm-int4/*' 'dit/*' 'decoder/*' 'config.json'
```

`lm/`은 3.66 GB, `dit/`은 5.52 GB, `decoder/`는 0.67 GB입니다. `drafter/`는 이 카드에서 쓰지 않습니다. 이유는 [측정하고 기각한 것](#측정하고-기각한-것)을 보십시오.

## 6. 스택 점검

```sh
python -c "import torch; print(torch.__file__, torch.version.hip, torch.cuda.is_available())"
python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__, current_platform.is_rocm())"
pip list --format=freeze | grep -E "torch2[0-9]{3}"
```

`torch.version.hip`은 `None`이면 안 되고, 세 번째 명령의 모든 줄은 같은 PyTorch 빌드를 가리켜야 합니다. 카드가 있으면 플랫폼은 `HcuPlatform`으로 출력되고 `is_rocm()`이 참, `is_cuda()`가 거짓입니다. 로그인 노드는 대체물이 되지 못합니다. 카드가 없으면 플랫폼은 `UnspecifiedPlatform`, `is_rocm()`은 거짓이고, 위의 네 가지 실패 중 셋은 아예 나타나지 않습니다.

## 7. 실행

```sh
export ACEMUSIC_PYTHON="$PWD/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ACEMUSIC_ATTENTION_BACKEND=TRITON_ATTN       # vLLM 경로, 10절의 변경이 필요
export ACEMUSIC_PAUSE_LM_FOR_CONDITION=1            # vLLM 경로, 아래 참조
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FA_SO_PATH="$(ls .venv/lib/python3.*/site-packages/flash_attn_2_cuda*.so | head -1)"
```

캡처 그래프 경로에서는 그 속도의 대부분을 담당하는 커널 설정 두 개를 더합니다. 함께 배포되는 기본값은 RX 9060 XT(gfx1200)에서 맞춘 것이라 여기서는 틀립니다.

```sh
export ACEMUSIC_NANOVLLM_WARPS=4
export ACEMUSIC_NANOVLLM_CHUNK=2048
```

한 곡 실행, 그리고 상주 서비스. 일회성이 아니라면 후자를 써야 합니다. 모델을 올리고 내리는 데 `--bits 4`는 78초, `lm-int4`는 190~320초가 걸리고, 짧은 곡에서는 그것이 실행 시간의 대부분이기 때문입니다.

```sh
python -m acemusic.generate --models /path/to/models \
  --backend pytorch --lm-backend vllm --bits 16 \
  --caption "Warm piano trio, slow, the feeling of a morning after rain" \
  --duration 240 --seed 100 --out /path/to/songs

acemusic service start --models /path/to/models --out /path/to/songs \
  --backend pytorch --lm-backend vllm
```

캡처 그래프 경로에서는 `--lm-backend nanovllm --bits 4`를 쓰십시오. Linux에서는 서비스가 `vllm`을 고정하므로 이쪽은 명시적으로 요청해야 합니다. 첫 마디를 기다리는 사람이 없다면 `--whole-song`을 붙이십시오. 스트리밍으로 창을 내보내는 대신 마지막에 한 번만 렌더링해 8% 싸고, 대가는 곡이 끝날 때까지 소리가 전혀 나오지 않는 것입니다([9절](#스트리밍의-비용은-8)).

`ACEMUSIC_PAUSE_LM_FOR_CONDITION=1`은 DiT가 조건을 인코딩하는 몇 초 동안 언어 모델을 멈춥니다. 이것이 없으면 경합 상황에서 프롬프트 인코더가 간헐적으로 NaN을 냅니다. 이 일시 정지는 그 몇 초의 겹침만 닫고 나머지는 스트리밍을 유지합니다. 이것을 켜고 세 번 실행해 재시도는 0회였습니다.

## 8. 정밀도

| | vLLM 경로 | 캡처 그래프 경로 |
| --- | --- | --- |
| bfloat16(`lm/`) | **가장 빠름**, RTF 0.404 | RTF 0.388 |
| INT4(`lm-int4/`) | 50% 느림, RTF 0.606 | **가장 빠름**, RTF 0.290 |
| INT8(`lm-int8/`) | 로드되지 않음 | 측정 안 함 |
| 로드 시 INT4로 패킹(`--bits 4`) | — | RTF 0.304 |

이 역전은 커널의 성질이지 카드의 성질이 아닙니다. vLLM의 4비트 경로는 여기서 `TritonW4A16LinearKernel`로 해결됩니다. `RDNA3W4A16LinearKernel`은 gfx1100을, `RDNAHybridW4A16LinearKernel`은 RDNA 타깃을 요구하므로 CDNA 계열 카드는 범용 Triton 커널로 빠집니다. 그 커널에는 autotune이 없고 블록 크기 분기가 둘 하드코딩되어 있습니다. 하나는 RDNA 3.5용, 다른 하나는 MI300(gfx942, 컴퓨트 유닛 304개)용입니다. 80개에는 어느 쪽도 맞지 않습니다. 캡처 그래프 런타임의 4비트 커널은 이 저장소에서 직접 작성되어 이 카드에 맞춰져 있고, 거기서는 4비트가 +33%의 값어치를 합니다.

`lm-int4`와 `--bits 4`는 속도뿐 아니라 방식도 다릅니다. `lm-int4`는 입력 32열마다 그룹을 묶고, 영점이 있는 비대칭이며, 클리핑 범위를 MSE로 탐색합니다. `--bits 4`는 G64, 대칭, min/max입니다. 이 카드에서 곡 품질로 둘을 비교한 적은 없으므로 방식에서 나오는 논거로, 상주 서비스에는 `lm-int4`를, 78초의 로드가 아까운 일회성 실행에는 `--bits 4`를 권합니다.

`lm-int8`은 vLLM 경로에서 아예 로드되지 않습니다. 이 체크포인트는 `uint8b128`에 그룹 크기 32인데, 이 스택의 두 WNA16 커널 모두 받지 않습니다. `TritonW4A16LinearKernel`은 `uint4b8`과 `uint4`만 받고, `ConchLinearKernel`은 그룹 크기 −1과 128만 받습니다. Marlin과 Machete는 CUDA 전용이라 여기에는 없습니다. 엔진은 `create_weights`에서 `ValueError: Failed to find a kernel that can implement the WNA16 linear layer`로 실패하고, `acemusic profile`은 그 행을 `lm_load` 오류로 적고 같은 그룹의 나머지를 건너뜁니다. 그룹 크기 128로 다시 양자화하면 Conch가 받아들일 가능성이 큽니다. 불평하는 것은 타입이 아니라 그룹 크기이기 때문입니다. 다만 수고할 값어치는 적어 보입니다. 이 카드에서는 4비트가 이미 bfloat16보다 50% 느리니, 양자화 경로는 여기서 이기고 있지 않습니다.

## 9. 속도

[`acemusic profile`](PROFILE.md)로 `suite-v3.json`의 참조 곡 4개를, 스트리밍으로, 한 번에 한 요청씩, 모델은 한 번만 로드하고, 악보를 먼저 쓰게 해서 측정했습니다. [Results](RESULTS.md)의 속도 표와 같은 방법입니다. 실시간 계수는 곡별 생성 초를 오디오 초로 나눈 값의 4곡 중앙값입니다. `acf7d68`(`main`, 2026-12-15)에서 다시 측정해도 표 전체의 변화는 0.5% 미만이며, 그 커밋과 이 수치를 얻은 스냅샷 사이의 변경은 이 경로를 건드리지 않습니다. 패치 셋 열은 2026-12-16에 측정했고, 이 카드에서 카탈로그가 내놓는 선택지 전부—곡 4개, 정밀도 3종, 오디오 모드 2종—를 돌린 것입니다. 앞의 열들이 취한 한 귀퉁이만이 아닙니다.

| | vLLM BF16, 원본 | vLLM BF16, 패치 둘 | vLLM BF16, 패치 셋 | 캡처 그래프, `lm-int4` 튜닝 |
| --- | --- | --- | --- | --- |
| 실시간 계수 중앙값 ↓ | 0.458 | 0.426 | **0.404** | 0.445 |
| 곡 전체 중앙값 | 86.4 s | 81.0 s | **76.9 s** | 81.7 s |
| 첫 오디오 중앙값 | 33.6 s | 29.9 s | **28.1 s** | 32.4 s |
| `plan` | 103.2 tok/s | 112.2 | **118.1** | 약 104 |
| `abc` | 104.6 tok/s | 113.0 | **120.4** | 100.6 |
| `music` | 79.4 tok/s | 84.7 | **88.2** | 81.5 |
| 배치 속도 | 실시간의 2.19배 | 2.33배 | **2.45배** | 2.23배 |

원본 vLLM과 캡처 그래프 런타임은 3% 이내로 가깝고, 서로 다른 단계에서 반대 방향입니다. vLLM은 텍스트 단계에서 앞서고 `music`에서 뒤집니다. 그쪽에는 캡처 그래프 런타임의 직접 작성한 디코드 어텐션이 있고, 여기서는 AITER를 쓸 수 없기 때문입니다. [11절](#11-가지고-다닐-가치가-있는-커널-패치-세-개)의 커널 패치 셋을 적용하면 vLLM 경로가 모든 행에서 앞섭니다. 개별 패치의 기여를 보려면 원본 열이 아니라 패치 적용 두 열을 서로 비교하십시오. 곡 4개는 같은 4개지만 실행마다 생성된 길이가 완전히 같지는 않으므로, 믿을 행은 실시간 계수입니다.

텍스트 단계는 이 카드에서 생성 시간의 28%를 차지하며 M5 Max에서는 9%입니다. `abc`는 그것에 4.9배 뒤집니다. 격차는 커널 효율이지 모델이 아닙니다. 디코드는 문맥이 길어질수록 느려집니다. 30초 곡에서 109.5 tok/s, 240초에서 79.8, 300초에서 78.1로 거의 평평해집니다. **실제로 생성할 길이에서 튜닝하고 비교하십시오.** 30초 곡에서 +23%인 커널 설정이 240초에서는 +11%입니다.

### 스트리밍의 비용은 8%

위 수치는 모두 스트리밍입니다. 같은 곡 4개를 마지막에 한 번만 렌더링하면, 즉 `--whole-song`을 쓰면 네 곡 모두 빨라집니다.

| BF16, 패치 셋 | 스트리밍 | 일괄 렌더링 |
| --- | --- | --- |
| 실시간 계수 중앙값 ↓ | 0.404 | **0.374** |
| 곡 전체 중앙값 | 76.9 s | **71.3 s** |
| 첫 오디오 중앙값 | **28.1 s** | 71.3 s |
| `music` | 88.2 tok/s | **118.6** |
| DiT, 4곡 합계 | 41.0 s | **9.5 s** |
| 디코더, 4곡 합계 | 46.7 s | **31.1 s** |
| 배치 속도 | 실시간의 2.45배 | **2.66배** |

곡별로 −7.7%, −6.9%, −9.0%, −8.1%이고 네 곡 모두 같은 방향이므로 실행 간 편차가 아닙니다. 두 가지 비용이 이를 설명하며 둘 다 리포트에 드러납니다. 스트리밍은 겹치는 창마다 16회 함수 평가로 DiT를 돌리므로 DiT 작업량이 네 배가 되고, 창마다 언어 모델을 끊으므로 `music`이 디코드 속도의 4분의 1을 잃습니다. `lm-int4`도 마찬가지여서 스트리밍 0.606 대 일괄 0.585입니다.

스트리밍이 사는 것은 71초가 아니라 28초에 첫 소리가 난다는 점입니다. 그것이 이 절충의 전부이고, 뒤집어 말할 가치도 있습니다. **첫 마디를 기다리는 사람이 없다면 `--whole-song`이 8% 쌉니다.** 상주 서비스는 스트리밍이며 이 스위치가 없습니다.

## 10. 이 카드에서 코드가 하는 일

- `lm.py`는 `current_platform.is_rocm()`이면 언제나 AMD 아키텍처를 등록하지만, 그 클래스는 `vllm.models.qwen3_5.amd`가 있을 때만 정의됩니다. 이는 vLLM이 0.34에서 처음 내놓는 패키지입니다. 0.33 빌드에서는 아키텍처를 해결할 수 없습니다. `rocm_architecture()`가 네이티브 아키텍처로 폴백하는데, 그쪽은 그 트리에 있는 `vllm.model_executor.models.qwen3_5`만 있으면 되므로 엔진이 뜹니다.
- `_rocm_attention_backend()`는 vLLM이 import할 수 있는 경우에만 AITER의 unified attention을 요청하며, 판단 기준은 `aiter/ops/triton/unified_attention` 파일의 존재 여부입니다. **이 탐지는 여기서 충분하지 않습니다.** 이 스택에는 모듈이 있으므로 탐지는 `ROCM_AITER_UNIFIED_ATTN`을 반환하고, 엔진은 이어서 `TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`로 실패합니다. vLLM의 ROCm AITER 백엔드는 이 인자를 무조건 넘기는데, 이 인덱스의 PyTorch 2.13용 `aiter` 빌드는 어느 것도 그것을 선언하지 않습니다. 선언한 것은 2.14와 2.15용이고 짝 맞추기 규칙을 깹니다. 탐지가 막는 것은 모듈의 이동이고 여기서 바뀐 것은 시그니처이므로, 시그니처도 봐야 합니다. **그렇게 되기 전까지 이 문서의 수치는 백엔드를 `TRITON_ATTN`으로 강제해 측정한 것**이며, 배포된 코드로는 그렇게 요청할 방법이 없습니다. AITER는 vLLM이 다른 곳에서 캡처 그래프 런타임을 이기는 주된 이유이므로 이것은 약 2%의 손실입니다.
- 캡처 그래프 경로에서는 `device.py`가 vLLM 분기처럼 `checkpoint_bits()`를 보게 되기 전까지 `acemusic profile`이 `lm-int4`를 고르지 못했습니다. 그것이 없으면 조용히 런타임 패킹 가중치를 측정합니다.
- 이 플랫폼에서는 벤치마크가 장치 메모리를 샘플링할 수 없어 보고서에 피크가 없습니다. 가중치는 64 GB에 대해 10 GB 미만이고, 어떤 실행에서도 메모리가 제약이 된 적은 없습니다.

## 11. 가지고 다닐 가치가 있는 커널 패치 세 개

셋 다 이 프로젝트가 아니라 vLLM에 대한 변경이고, 셋 다 실제 형상에서 패치 전 커널과 대조해 검증했으며, 합쳐서 위 표의 "패치 셋" 열이 뜻하는 것입니다. 모두 교체가 아니라 라우팅이라, 측정하지 않은 형상과 정밀도와 카드에서는 원본 커널이 그대로 돕니다.

**W4A16 블록 크기.** 범용 Triton W4A16 커널은 K 블록마다 스케일을 한 행만 가져오므로 `BLOCK_K <= group_size`를 요구하는데, 체크포인트의 그룹 크기는 32입니다. 따라서 모든 레이어가 `K/32`번의 직렬 반복을 돌고, 시간은 K를 따라가면서 N을 거의 무시합니다. 16 KB 레이어와 16 MB 레이어가 모두 약 50 us입니다. 그룹 번호를 블록 단위가 아니라 k 요소 단위로 매기면(`g_idx = offs_k // group_size`, 스케일과 영점을 `[BLOCK_K, BLOCK_N]`로 가져옴) 제약이 사라져 `BLOCK_K`를 256으로 둘 수 있고, `BLOCK_N`을 16으로 낮춰 컴퓨트 유닛 80개를 채울 수 있습니다. 144개 구성을 원래 커널과 대조해 불일치 0건. 커널 단위로 1.8배, **INT4 엔드투엔드로 RTF 0.786에서 0.628**이 되었습니다.

**길고 좁은 GEMM.** 여기서 rocBLAS는 길고 좁은 형상에 좋지 않은 커널을 고릅니다. 같은 25.2 MB를 옮기는 데 `[2048, 6144]`는 21.7 us, `[6144, 2048]`은 52.3 us가 걸립니다. 스무 줄짜리 Triton GEMM을, 런타임에 실측한 형상 표로 라우팅하고 나머지는 전부 rocBLAS로 폴백시키면 되찾을 수 있습니다. **BF16 엔드투엔드로 RTF 0.458에서 0.426**이고, 가장 큰 단일 기여는 출력 헤드(280,896행, 매 토큰 읽힘)입니다.

반복할 가치가 있는 함정이 둘 있는데, 각각 처음에 틀린 답을 내놓았습니다. **형상 목록은 체크포인트가 아니라 엔진에서 가져와야 합니다.** vLLM은 gate+up을 `[12288, 2048]`로, q/k/v를 `[8192, 2048]`로 융합하므로 체크포인트 헤더의 `[*, 6144]` 형상은 런타임에 나타나지 않습니다. 그리고 **디코드는 스텝당 한 토큰이 아닙니다.** `mtp_num_hidden_layers: 1`은 멀티 토큰 예측을 뜻하므로 `n == 1` 게이트는 실제 호출의 대부분을 걸러내 버립니다.

**여기서 vLLM의 `wvSplitK` 좁은 GEMM 경로를 켜지 마십시오.** 그 `_ON_GFX9` 검사는 gfx90a, gfx942, gfx950을 나열하고 gfx936을 일부러 제외합니다. 강제로 켜면 `skinny_gemms.hip`에서 장치 측 어서션이 나고 이어서 `HSA_STATUS_ERROR_EXCEPTION`이 납니다.

**top-k / top-p 샘플링.** Triton 샘플링 커널은 한 행당 program 하나로 280,896개 어휘 전체를 훑습니다. 최댓값, 최솟값, 유한값 개수, 이상치 집합을 구하느라 한 번, 마지막에 마스크를 씌우느라 또 한 번입니다. program 하나는 계산 유닛 80개 중 1개일 뿐입니다. 이 두 번의 훑기를 program 32개로 쪼개면—슬라이스별 통계를 쓰면서 그 슬라이스의 이상치를 모으는 병렬 패스, 통계를 합치고 이상치를 하나의 연속 버퍼로 압축하는 작은 단일 program, 그리고 병렬 마스크 패스—커널이 595 us에서 392 us로, **1.52배**가 되고 **BF16 엔드투엔드 RTF가 0.426에서 0.404로** 내려갑니다. 그 사이에 끼인 삼분 탐색과 top-p 부분은 그대로 둡니다. 그쪽은 동점 처리 세부가 육백 줄이라 베껴 쓰는 것은 버그를 넣을 기회를 한 번 더 만드는 일이기 때문입니다. 그래서 패치본 파일은 원본에 알려진 앵커로 텍스트 수술을 해 생성합니다. 라우팅은 gfx936에서 `k`와 `p`가 모두 주어지고 배치가 8 이하일 때만 일어나며, 나머지는 전부 원본 커널로 갑니다.

분할에서 두 가지 세부가 하중을 받으며, 둘 다 먼저 틀린 답을 냈습니다. **슬라이스별 이상치 용량은 슬라이스 자체를 덮어야 합니다.** 280,896을 32 슬라이스로 나누면 8,778인데, 용량을 8,192로 두면 수집에서 넘친 분을 말없이 버리는 반면 압축 쪽은 통계의 실제 개수만큼 계속 전진합니다. 그래서 버퍼 밖으로 쓰고, 적대적 입력에서는 배치 1에서도 장치가 죽습니다. **그리고 압축된 버퍼의 행 스트라이드는 어휘 크기여야 합니다.** 그대로 둔 중간부가 `BUFFER + pid * VOCAB_SIZE`를 읽기 때문이며, 슬라이스 수 × 용량으로 잡으면 0번 행만 맞고 그 위의 모든 행이 틀린 오프셋에서 읽습니다. 원본 커널과 120가지 조합—logits 형상 6종, 배치 4종, `(k, p)` 5쌍—으로 대조한 결과 수정 후에는 120가지 모두 일치했습니다. 수정 전에는 75가지가 달랐고 전부 배치 2 이상이었습니다. 용량을 2의 거듭제곱 16,384로 올림하면 주소 계산의 곱셈 하나가 시프트로 돌아가 0.15%를 더 얻고, 대가는 8 MB입니다.

앞의 두 패치를 적용한 뒤 디코드 스텝을 프로파일하면 GEMM이 GPU 시간의 46.5%, 요소별 커널과 복사가 27.4%, 샘플링이 9.8%, 어텐션과 gated delta rule을 합쳐 4.5%뿐입니다. 그 9.8%가 샘플링 패치가 나온 곳이고, 대략 3분의 1을 되찾습니다. 요소별 부분이 융합되지 않은 것은 ROCm 백본이 `@support_torch_compile`이 붙은 백본을 상속해 덮어쓰는 바람에 TorchInductor가 한 번도 돌지 않기 때문입니다. 이것이 다음 여유분이며, 플래그가 아니라 모델 변경이 필요합니다.

## 12. 문제 해결

- **`--no-deps` 없는 `pip install`은 조용히 카드를 무력화합니다.** pip는 `+dtk`/`+das` PyTorch가 `torch>=X`를 만족하지 않는다고 판단하고 `nvidia-*` 런타임이 딸린 PyPI 빌드를 덮어씁니다. 예외는 나지 않고 `torch.cuda.is_available()`이 `False`가 됩니다. **설치되는 패키지 이름은 신호가 아닙니다.** DAS도 자체 `torchvision`을 냅니다. 신호는 로컬 버전 구간입니다. `torch.__file__`, `torch.version.hip`, `torch.cuda.is_available()`을 확인하고, 복구하려면 모든 `torch*`, `triton`, `nvidia-*`를 제거한 뒤 DTK 휠을 `--no-deps`로 다시 설치하십시오.
- **잘못된 PyTorch에 대해 빌드된 휠은 설치 지점에서 한참 떨어진 곳에서 실패합니다.** `flash_attn-2.8.4+dtk2610.torch2141`은 깨끗이 설치되고 `pip check`를 통과하며 로그인 노드에서 import되지만, 실제 장치에서 `undefined symbol: _ZN3c104cuda19CUDAErrorLogCaptureC1Ev`로 실패합니다. 무언가를 설치할 때마다 `pip list --format=freeze | grep -E "torch2[0-9]{3}"`로 점검하십시오.
- **`HSACOError: ... No such file or directory: '/tmp/tmpXXXX.amdgcn'`.** `/tmp` 문제가 아닙니다. Triton이 `aillvm`에서 `llvm`으로 폴백한 것입니다. [3절](#aillvm-심)의 심을 만드십시오.
- **`TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`.** AITER 어텐션 백엔드와, 그 인자보다 앞선 `aiter` 빌드의 조합입니다. 대신 `TRITON_ATTN`을 쓰십시오.
- **`lm-int8`을 로드할 때 나는 `ValueError: Failed to find a kernel that can implement the WNA16 linear layer`.** 이 스택에는 `uint8b128`에 그룹 크기 32를 받는 WNA16 커널이 없습니다. [8절](#8-정밀도) 참조. `lm/`이나 `lm-int4/`를 쓰십시오.
- **`causal_conv1d`에서 나는 `hipErrorNoBinaryForGpu`.** 배포된 휠은 맨 `gfx936`을 대상으로 하고 카드는 `gfx936:sramecc+:xnack-`입니다. vLLM 경로에서는 패키지를 제거하고, 캡처 그래프 경로에서는 소스에서 빌드하십시오.
- **`lm_plugin.py`의 `TypeError: 'NoneType' object is not callable`.** 이 플랫폼에서 `is_musa`는 존재하지만 `None`입니다. `callable()`로 막으십시오.
- **DTK 26.04에서 numpy는 1.x에 머물러야 합니다.** numpy 2가 설치되어 있으면 그 PyTorch는 모든 `.numpy()` 호출에서 `RuntimeError: Numpy is not available`을 던집니다. 1.26.4로 고정하고 설치할 때마다 다시 확인하십시오.
- **`flash_attn`을 설치했는데도 `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`.** 그 PyTorch의 SDPA는 `dladdr`로 자신의 `.so`를 찾고 그것이 들어 있는 site-packages 디렉터리를 뒤지는데, 그곳은 가상 환경이 아니라 이미지 쪽입니다. `FA_SO_PATH`를 그 파일로 지정하십시오.
- **`ModuleNotFoundError: No module named 'pytest'`.** DAS `flash_attn`의 세 모듈이 최상위에서 pytest를 import합니다.
- **DiT를 로드하는 중 `AttributeError: 'Func' object has no attribute '__name__'`.** Transformers 5.27 이상에서 `causal_conv1d_fn`이 kernels 라이브러리의 `Func` 객체로 해결될 때 납니다. 현재 릴리스에는 클래스 이름으로 가는 폴백이 있고, 오래된 체크아웃에는 필요합니다. 이 카드와는 무관합니다.
- **첫 곡이 느립니다.** 첫 실행은 이 카드용으로 Triton 커널을 컴파일합니다. 맨 처음 prefill은 60토큰에 69초가 걸렸습니다. 이 문서의 모든 수치는 워밍된 캐시에서 나온 것이며, 콜드와 웜을 섞어 측정하면 무의미한 결과가 나옵니다.

## 측정하고 기각한 것

모두 포기한 것이 아니라 측정 결과로 기각한 것입니다.

**DSpark 추측 디코딩, music 단계.** 수용률이 0.18입니다. 타깃의 top-1 확률 평균이 0.167이고 질량의 95%에 75토큰이 필요하여, 블록 8에 대해 라운드당 1.22토큰이 됩니다. 이는 카드가 아니라 분포의 성질입니다. 드래프터 자체 비용만으로도 한 라운드가 돌려줄 수 있는 양을 넘습니다.

**DSpark, 텍스트 단계.** `abc`의 수용률은 전혀 다른 세계입니다. 타깃의 top-1 확률 중앙값이 1.000이고 드래프터가 79.7% 일치하며 한 라운드가 4.65토큰의 값어치를 합니다. 그래도 4.5배 차이로 집니다. Markov 헤드가 블록의 슬롯마다 280,845 × 256 테이블(144 MiB)을 읽기 때문입니다.

**캡처 그래프 경로에서 출력 헤드 양자화.** 헤드는 매 토큰 읽히는 1.07 GiB의 bfloat16이므로 4비트는 약 1.5배의 값어치가 있어야 했습니다. 측정하니 `abc`에서 1.14배, `music`에서 1.03배였고, `music`의 top-1 선택 10.2%가 뒤집혔습니다. 이 미달 자체가 단서가 되어 위의 W4A16 작업으로 이어졌습니다.

**언어 모델과 오디오 쪽의 직렬화(`--staged`).** 경합은 실재합니다. 카드를 독점하면 music 단계가 115.8 tok/s, DiT 및 디코더와 공유하면 88.2입니다. 그러나 직렬화는 돌려받는 것보다 더 많은 비용을 치릅니다. 240초 곡에서 직렬 129.1초 대 스트리밍 69.8초입니다. `--staged`는 본래의 용도, 즉 둘을 동시에 올릴 수 없는 카드에서 돌리기 위한 것으로 남습니다. `--whole-song`은 더 싼 길로 같은 비경합 디코드 속도에 닿습니다. DiT를 사이사이 끼우지 않고 마지막으로 미루기 때문에, 완성된 곡을 한 번 통과하는 데 9.5초면 되고 겹치는 창으로는 41초가 듭니다. `--staged`가 지는 자리에서 이기는 이유가 그것입니다.

**AITER, 막힘이 풀린 뒤.** 한 줄짜리 변경 두 개면 로드되지만, 여기서는 `TRITON_ATTN`보다 2% **느렸습니다**.

**vLLM 경로에서 직접 빌드한 `causal_conv1d`.** 캡처 그래프 경로에서는 11%의 값어치가 있지만 이쪽에서는 측정 가능한 차이가 없습니다. 설치한 대조군과 설치하지 않은 대조군의 차이가 실행 간 편차보다 작습니다.

## 재현에 대하여

카드 한 장, 워밍된 캐시, 그리고 [실행](#7-실행)의 설정입니다. 자신의 카드에서 `acemusic profile -o report.json`을 돌리면 같은 형태의 보고서가 나오고, `acemusic profile --show latest --compare ID`로 둘을 나란히 볼 수 있습니다.

**실시간 계수는 같은 방식으로 계산된 실시간 계수와만 비교하십시오.** 생성 초를 오디오 초로 나눈 것과, 단계별 실행 시간의 합을 오디오 초로 나눈 것은 완전히 같은 실행에서도 3~4% 차이가 나며, 이는 이 문서의 여러 차이보다 큽니다. 여기의 모든 수치는 전자입니다.
