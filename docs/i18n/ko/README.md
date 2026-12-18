<p align="center"><img src="../../images/flash-logo.jpg" alt="ACE Music v1 Flash" width="160"></p>
<h1 align="center">ACE Music V1 Flash</h1>
<h3 align="center">Loop Is All You Need for SOTA Music Generation</h3>
<p align="center">
    <a href="https://acemusic.ai"><img src="https://img.shields.io/badge/ACE%20Music-acemusic.ai-111111" alt="ACE Music"></a>
    <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Space"></a>
    <a href="https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/ModelScope-model-624AFF?logo=modelscope&logoColor=white" alt="ModelScope"></a>
    <a href="https://acemusic.ai/acemusic-v1-flash/"><img src="https://img.shields.io/badge/Project-page-2EA44F" alt="프로젝트 페이지"></a>
    <a href="https://discord.gg/PeWDxrkdj7"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

[English](../../../README.md) · [简体中文](../zh/README.md) · [日本語](../ja/README.md) · 한국어

**ACE Music v1 Flash**는 로컬 추론에 특화해 학습한 ACE Music v1 버전입니다. ACE Music v1은 [AA](https://artificialanalysis.ai/music/leaderboard/vocals)에서 1위를 기록하고 있습니다. Flash는 빠른 추론 속도와 함께, [WSB](https://huggingface.co/datasets/m-a-p/WildSongBench)와 [ASB](docs/RESULTS.md#ace-song-bench-asb)에서 비교한 가중치 공개 모델 중 곡 품질과 프롬프트 일치도 모두 최고 점수를 기록했습니다. [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base)를 [**루프형 트랜스포머**](https://arxiv.org/abs/2610.23036)로 바꾼 구조를 기반으로 하며, 개인 컴퓨터에서 곡 전체를 재생 속도보다 빠르게 스트리밍 생성합니다. 오픈 소스이며 무료로 사용할 수 있고, 로컬 실행을 우선합니다. 설치 없이 사용하려면 [acemusic.ai](https://acemusic.ai/acemusic-v1-flash/)에서 온라인으로 체험할 수 있습니다.

<p align="center">
  <a href="docs/MODELS.md"><b>모델</b></a> ·
  <a href="#install"><b>설치</b></a> ·
  <a href="#evaluation"><b>평가</b></a> ·
  <a href="#architecture"><b>아키텍처</b></a> ·
  <a href="#docs"><b>문서</b></a>
</p>

<p align="center">
  <img src="../../images/overview.png" alt="11개 시스템의 WildSongBench 종합 지수와 첫 오디오까지의 시간: Flash가 가장 빠르며, Mureka 9를 제외한 모든 시스템이 더 느리고 점수도 낮습니다" width="56%">
  <a href="https://artificialanalysis.ai/music/leaderboard/vocals"><img src="../../images/aa-vocal-leaderboard.png" alt="2026년 12월 3일 Artificial Analysis 보컬 순위: 온라인 서비스로 제공되는 ACE Music v1이 Elo 1158로 1위입니다" width="41%"></a>
</p>

<p align="center">
  <img src="../../images/app-page.gif" alt="Flash로 설명과 가사에서 시작해 템포를 바꾸고 악보를 확인한 뒤 MP3로 저장하기" width="100%">
</p>

<p align="center"><a href="docs/APP.md#make-a-song">Flash로 곡 만들기</a> · <a href="docs/APP.md#the-score">악보 편집</a> · <a href="docs/APP.md#cover-a-song">커버 만들기</a></p>

<a id="models"></a>

데스크톱 앱에서는 한 화면에서 [노래, 음성, 효과음 모델](docs/MODELS.md)을 사용할 수 있습니다.

### Flash의 주요 기능

- 🎤 **프롬프트 하나로 곡 전체를 만듭니다.** 설명과 선택 사항인 가사를 바탕으로, 30개 언어의 보컬 곡이나 연주곡을 최대 10분 길이의 48 kHz 스테레오로 생성합니다.
- ⚡ **만들어지는 동안 바로 들을 수 있습니다.** RTX 5090에서는 4.4초, M5 Max에서는 10.7초 후 첫 오디오가 나오며, 3분 40초 길이의 곡은 55초 만에 완성됩니다.
- 💻 **지금 쓰는 하드웨어로도 충분합니다.** Apple silicon, NVIDIA, AMD, Vulkan 또는 CPU를 지원하며, 8 GB 노트북 GPU에서도 실행할 수 있습니다.
- 🎼 **악보를 직접 편집할 수 있습니다.** Flash는 먼저 ABC 표기법으로 멜로디와 코드를 작성하고, 수정한 내용을 반영하며, 제공한 곡의 커버도 만들 수 있습니다. 보컬만 옥타브 단위로 옮기거나 악보 전체를 이조할 수 있습니다.
- 🎛️ **Plan · JSON** 오디오를 만들기 전에 플랜을 미리 보고 설명, 언어, 템포, 조성, 박자와 길이를 편집하세요. 생성 설정을 JSON으로 저장하고 다시 불러올 수 있습니다.
- 🧰 **하나의 프로그램을 다양한 방식으로 사용합니다.** `acemusic`은 데스크톱 앱, 웹 페이지, 명령줄, HTTP API를 제공하는 백그라운드 서비스, 에이전트 스킬로 사용할 수 있습니다.

<a id="install"></a>

## 설치

**앱을 다운로드합니다.** [최신 릴리스](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest)에서 macOS용 `.dmg`, Windows용 설치 `.exe` 또는 `.msi`, Linux용 `.deb`, `.rpm` 또는 `.AppImage`를 받을 수 있습니다. 처음 실행하면 GPU에 맞는 구성을 선택하고 모델을 다운로드합니다. 최신 버전 바로 다운로드: [macOS(Apple 실리콘)](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-macOS-arm64.dmg) · [Windows](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Windows-x64-setup.exe) · [Linux AppImage](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Linux-x86_64.AppImage). 이후에는 앱이 스스로 업데이트합니다.

**macOS에서 처음 열기**

1. `.dmg`를 열고 **ACE Music**을 ‘응용 프로그램’ 폴더로 드래그한 다음 해당 폴더에서 앱을 엽니다.
2. macOS에서 앱을 확인할 수 없다고 표시되면 다운로드 출처를 신뢰할 수 있는지 확인합니다. ‘시스템 설정’ → ‘개인정보 보호 및 보안’에서 아래로 스크롤한 다음 ‘그래도 열기’를 클릭합니다. macOS 14에서는 Finder에서 **ACE Music**을 마우스 오른쪽 버튼으로 클릭하고 ‘열기’를 선택해도 됩니다.

앱이 손상되었다고 표시되면 해당 앱을 삭제하고 위의 공식 릴리스 페이지에서 다시 다운로드하세요. [Apple 안내](https://support.apple.com/ko-kr/102445)

**또는 터미널에서 설치합니다.** 명령 한 줄로 프로그램과 Python 환경, GPU에 맞는 모델을 설치합니다.

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

설치 후에는 내장된 200개 예시 중 하나를 사용하거나 직접 설명을 입력해 곡을 만듭니다. 예시 목록은 `acemusic examples`로 확인할 수 있습니다.

```sh
acemusic run --example 009 -o duet.flac
acemusic run "your description of the song" --lyrics-file lyrics.txt -o song.flac
```

처음 실행하면 백그라운드 서비스가 시작됩니다. http://127.0.0.1:23765 에 접속하면 웹 페이지가 열립니다. 이 페이지에서는 생성되는 곡을 바로 재생하고, 악보를 확인하며, 모든 버전을 보관할 수 있습니다.

📖 **[설치 가이드](docs/INSTALL.md)**: 기기별 요구 사항(디스크 공간 약 13 GB, GPU 메모리 최소 8 GB), 모든 백엔드와 정밀도 옵션, 소스에서 설치하는 방법을 안내합니다.

<a id="evaluation"></a>

## 평가

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/quality-dark.svg">
    <img src="../../images/quality-light.svg" alt="가중치 공개 모델 10개의 WildSongBench 평가에서 얻은 SongBench 평균: Flash가 6.582로 가장 높고, YuE2가 6.494로 뒤를 잇습니다" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/control-dark.svg">
    <img src="../../images/control-light.svg" alt="가중치 공개 모델 10개의 WildSongBench Q3O 프롬프트 일치도: Flash가 4.791로 가장 높고, YuE2가 4.682로 뒤를 잇습니다" width="49%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/speed-dark.svg">
  <img src="../../images/speed-light.svg" alt="기기 11대의 첫 오디오 출력까지 걸린 시간과 실시간 계수: 모든 기기에서 재생 속도보다 빠르게 생성합니다" width="100%">
</picture>

- **품질.** YuE2 논문의 벤치마크인 WildSongBench에서 Flash는 가중치 공개 모델 중 가장 높은 SongBench 점수인 6.582를 기록해, 6.494를 기록한 YuE2를 앞섰습니다.
- **제어.** Flash는 프롬프트 일치도도 가장 높습니다. Qwen3-Omni가 각 곡이 설명에 얼마나 잘 맞는지 평가하는 Q3O에서 4.791을 기록했습니다. YuE2 논문의 표에 수록된 온라인 서비스와 가중치 공개 시스템 중 이보다 높은 점수를 기록한 시스템은 없습니다.
- **속도.** 측정한 모든 기기에서 재생 속도보다 빠르게 곡을 생성합니다. RTX 5090에서는 재생 속도의 8배, 16 GB Radeon에서는 1.2배입니다.

[결과](docs/RESULTS.md)에는 YuE2 논문의 모든 행을 포함한 전체 표가 있습니다. [결과 재현](docs/REPRODUCE.md)에는 프롬프트, 시드, 평가 도구가 나와 있습니다.

<a id="architecture"></a>

## 아키텍처

**루프형 트랜스포머.** 언어 모델은 Qwen3.5 2B를 기반으로 하며, 24개 레이어를 32개 레이어처럼 사용합니다. 가운데 8개 레이어인 코어는 기본적으로 토큰마다 두 번 실행됩니다. 같은 가중치로 코어를 한 번, 두 번 또는 세 번 통과할 수 있습니다. 코어에 들어갈 때마다 작은 순환 연산으로 이번에 읽을 입력과 이전 통과 때 저장한 상태를 섞으므로, 두 번째 통과에서 첫 번째 결과를 다듬습니다. Flash는 작은 모델의 가중치와 메모리 사용량으로 더 큰 모델의 연산 깊이를 구현하며, 덕분에 노트북에서도 실행할 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/loop-dark.svg">
  <img src="../../images/loop-light.svg" alt="토큰 하나가 진입 레이어 8개, 코어 레이어 8개를 두 번, 출구 레이어 8개를 차례로 통과합니다" width="100%">
</picture>

<p align="center"><sub>토큰 하나(점)가 진입 레이어 8개, 코어 레이어 8개(주황색)를 두 번, 출구 레이어 8개를 차례로 통과합니다.</sub></p>

**코어 반복 횟수.** 기본값은 두 번 통과하는 것입니다. 가중치는 세 가지 깊이 모두에서 학습했습니다. 코어를 한 번, 두 번, 세 번 통과할 때 WildSongBench 평균은 각각 6.463, 6.484, 6.509입니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/second-pass-dark.svg">
  <img src="../../images/second-pass-light.svg" alt="코어를 한 번, 두 번, 세 번 통과할 때의 WildSongBench 결과: SongBench 평균은 6.463, 6.484, 6.509, Q3O는 4.787, 4.741, 4.756, SongBench 음악성은 5.629, 5.658, 5.677입니다" width="100%">
</picture>

<p align="center"><sub>동일한 가중치와 디코더를 사용해 악보가 있는 프롬프트 192개로 평가했으며, 프롬프트마다 후보 곡 두 개를 생성했습니다. <a href="docs/RESULTS.md#passes-through-the-core">모든 지표</a>.</sub></p>

**프롬프트에서 오디오까지.** 세 모델이 차례로 실행되며, 곡을 만드는 동안 오디오가 스트리밍됩니다.

- **루프형 언어 모델**은 계획을 세우고, 선택 사항으로 ABC 표기법의 악보를 작성한 다음, 초당 음악 토큰 25개를 생성합니다.
- 드래프트 모델인 **DSpark**는 여러 토큰을 한꺼번에 제안합니다. 언어 모델은 그중 자신이 직접 샘플링했을 토큰을 채택합니다.
- **2B DiT와 합성곱 디코더**는 토큰을 30.72초 길이의 윈도우 단위로 오디오로 변환합니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/pipeline-dark.svg">
  <img src="../../images/pipeline-light.svg" alt="설명과 가사가 언어 모델, DiT, 오디오 디코더를 거칩니다. 스트리밍 윈도우는 서로 겹칩니다" width="100%">
</picture>

<p align="center"><sub>주황색은 언어 모델과 그 출력이며, 파란색은 DiT와 오디오 디코더입니다. 하단은 스트리밍 윈도우입니다. 연한 파란색 부분을 다시 렌더링해 각 윈도우가 이전 윈도우에서 자연스럽게 이어지도록 합니다.</sub></p>

자세한 내용은 [작동 방식](docs/HOW_IT_WORKS.md)을 참조합니다.

<a id="usage"></a>

## 사용법

| 명령 | 기능 |
| --- | --- |
| `acemusic run DESCRIPTION` | 곡 생성: `--lyrics-file`, `--duration`, `--seed`, `--abc`(먼저 악보 작성), `--cover SONG_OR_FILE`, `-o FILE` |
| `acemusic examples` | 30개 언어로 된 예시 프롬프트 200개 표시. `run --example ID`로 예시 사용 |
| `acemusic list` / `show SONG` | 라이브러리와 개별 곡의 계획, 가사, 악보 확인 |
| `acemusic retake SONG --at 30` | 처음 30초를 유지하고 나머지를 다시 생성 |
| `acemusic export SONG -o song.mp3` | 곡을 FLAC, MP3 또는 WAV로 저장 |
| `acemusic service start` / `stop` | 백그라운드에서 모델을 로드하거나 메모리에서 해제 |
| `acemusic profile` | 이 컴퓨터의 성능 측정 |

코딩 에이전트는 함께 제공되는 [skills/acemusic](skills/acemusic/guide.md) 스킬로 `acemusic`을 설치하고 사용할 수 있습니다.

```sh
npx skills add ACE-Music/ACE-Music-V1-Flash
```

Claude Code에서는 `/plugin marketplace add ACE-Music/ACE-Music-V1-Flash`를 실행한 다음 `/plugin install acemusic@acemusic`을 실행합니다. Gemini에서는 `gemini skills install https://github.com/ACE-Music/ACE-Music-V1-Flash.git --path skills/acemusic`을 사용합니다.

<a id="docs"></a>

## 문서

| 문서 | 다루는 내용 |
| --- | --- |
| [설치와 모델](docs/INSTALL.md) | 기기별 지원 사항과 정밀도, 8 GB 모드, 소스에서 설치하는 방법, 모델 저장 위치 |
| [선택형 audio.cpp 백엔드](docs/AUDIOCPP.md) | 음악, 음성 합성, 효과음용 로컬 GGUF 모델과 버전 전환 |
| [Moore Threads GPU](docs/MUSA.md) | MUSA 환경을 직접 준비하는 방법: PyTorch, vLLM, MATE와 이 카드가 지원하는 정밀도 |
| [명령줄](docs/CLI.md)과 [명령 참조](skills/acemusic/references/cli.md) | 작업별 전체 명령과 모든 옵션 |
| [앱 가이드](docs/APP.md)와 [데스크톱 클라이언트](docs/desktop.md) | 웹 페이지와 데스크톱 앱: 곡 생성, 편집, 커버 만들기, 라이브러리, 설정 |
| [HTTP API](docs/API.md) | 서비스가 받는 모든 요청과 예시 |
| [커버](docs/COVER.md) | 원곡 오디오 또는 ABC 악보를 사용한 커버 |
| [프롬프트 작성법(영어)](../../PROMPTING.md) | 설명과 가사를 쓰는 방법, 그리고 텍스트보다 우선하는 설정 |
| [작동 방식](docs/HOW_IT_WORKS.md) | 세 모델, 루프형 트랜스포머, 스트리밍 |
| [결과](docs/RESULTS.md)와 [결과 재현](docs/REPRODUCE.md) | 모든 품질·속도 표, YuE2 논문의 행, 프롬프트, 시드, 평가 도구 |
| [컴퓨터 성능 측정](docs/PROFILE.md) | `acemusic profile` 사용법과 결과를 읽는 방법 |
| [Hygon DCU](docs/HYGON_DCU.md) | DTK 환경을 직접 준비하는 방법: PyTorch, Triton, vLLM과 이 카드가 지원하는 정밀도 |
| [개발](docs/DEVELOPMENT.md) | 소스에서 빌드하는 방법, 폴더 구조, 테스트, 내부 인터페이스 |
| [감사의 글과 서드파티 코드](docs/ACKNOWLEDGEMENTS.md) | 이 모델의 기반이 된 연구와 프로젝트, 포함된 코드의 라이선스 |

<a id="license"></a>

## 라이선스

이 저장소의 소스 코드는 [Apache License 2.0](../../../LICENSE)에 따라 라이선스됩니다. Flash 가중치는 [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)에 따라 공개됩니다. 서드파티 구성 요소에는 각각의 라이선스가 적용되며, 목록은 [감사의 글과 서드파티 코드](docs/ACKNOWLEDGEMENTS.md)에서 확인할 수 있습니다. [모델 패키지와 라이선스](../../catalog/models.md)

<a id="citation"></a>

## 인용

연구나 작업에 Flash가 도움이 되었다면 아래와 같이 인용해 주십시오.

```BibTeX
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```

Flash는 루프형 트랜스포머, Qwen3.5, DSpark, YuE2, εar-VAE2, SheetSage2, ACE-Step 1.5 등을 기반으로 합니다. [감사의 글과 서드파티 코드](docs/ACKNOWLEDGEMENTS.md)를 참고하세요.

## 스타 수 추이

<a href="https://www.star-history.com/?repos=ace-music%2Face-music-v1-flash&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
   <img alt="스타 수 추이" src="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
 </picture>
</a>
