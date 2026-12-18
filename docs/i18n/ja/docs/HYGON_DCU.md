<a id="hygon-dcu-gfx936"></a>
<a id="hygon-dcu-dtk"></a>

# Hygon DCU（DTK）

[English](../../../HYGON_DCU.md) · [简体中文](../../zh/docs/HYGON_DCU.md) · 日本語 · [한국어](../../ko/docs/HYGON_DCU.md)

DTK は Hygon のコンピュートプラットフォームで、ROCm の派生です。DAS はそれに対応する PyTorch、Triton、カーネルのホイール群です。このページでは Linux x86-64 上に ACE Music V1 Flash 用の DTK 環境を用意し、言語モデル・DiT・音声デコーダーのすべてを 1 枚のカードで動かして 48 kHz ステレオを書き出します。確認したのは **BW アクセラレーター（gfx936、80 コンピュートユニット、64 GB）** で、環境は 2 通りです。DTK 26.10 + CPython 3.12 + PyTorch 2.13 + vLLM 0.33、および DTK 26.04 + CPython 3.11 + PyTorch 2.9。

ここでは uv を使わず、従うべきロックファイルもありません。DTK のホイールは Hygon 自身のパッケージインデックスから来ており、Python のバージョンと PyTorch のビルドが 1 つに固定されているため、自分で用意した仮想環境に pip で入れます。

サービスはこの環境を用意してくれません。`acemusic setup` が入れるのはロックされた NVIDIA CUDA 環境で、ここには入れるものがありません。以下の手順で環境を作り、`ACEMUSIC_PYTHON` をそのインタープリターに向けてください。

カードの使い方を決めるものは 3 つあり、このカードでは前の 2 つが独立していません。

- **バックエンド。** vLLM の DTK 26.10 ビルドのほうが速く、以下の速度はそれを基準に書いています。キャプチャグラフランタイム（`--lm-backend nanovllm`）は vLLM をまったく必要とせず、DAS の PyTorch と Triton だけで動くので、DTK 26.04 イメージ上や vLLM のホイールに手が届かない場所ではこちらを選びます。
- **精度。** **最適な精度はバックエンドによって逆転します。これがこのページでもっとも意外な結果です。** vLLM では bfloat16 が最速で INT4 は 50% 遅く、キャプチャグラフランタイムでは INT4 が bfloat16 より 33% 速い。同じカード、同じチェックポイントで、違うのはどちらの 4 ビットカーネルが走るかだけです。**精度はバックエンドに合わせて選んでください。逆ではありません。** INT8 はここでは vLLM 経路でそもそもロードできません。
- **音声モード。** ストリーミングは 28 秒で音が出て 77 秒で曲が仕上がり、`--whole-song` は 71 秒まで無音でそこで仕上がります。その 8% が早く音を出すための代金で、毎曲払います。払う価値があるかどうかは、レンダリング中に聴いている人がいるかどうか次第です。

## 必要なもの

このページで確認したバージョンです。1 つの経路の中では、すべての DTK ホイールを同じ PyTorch ビルドにそろえてください。ホイール名のローカルバージョン部分がそれを示しており（`...torch2130...`）、食い違っていてもインストールは通り、ずっと後になって実機で初めて失敗します。

| コンポーネント | vLLM 経路 | キャプチャグラフランタイム |
| --- | --- | --- |
| アクセラレーター | BW（gfx936）、64 GB | 同じ |
| ツールキット | DTK 26.10 | DTK 26.04（`/opt/dtk`） |
| Python | CPython 3.12 | CPython 3.11 |
| PyTorch | `2.13.0+dtk2610` | `2.9.0+das.opt1.dtk2604`、HIP 6.3.26093 |
| Triton | `3.7.0+dtk2610.torch2130` | `3.3.0+das.opt1.dtk2604.torch290` |
| vLLM | `0.33.0+dtk2610.torch2130` | 使わない |
| HCU アダプター | `hcu_adapter` 0.5.22、`hcu_vllm_das_plugin` 0.33.0 | 使わない |
| アテンション | `flash_attn` 2.8.4（DTK ビルド） | `flash_attn` 2.8.3（DAS ビルド） |
| DiT の gated delta rule | `flash-linear-attention` >= 0.6 | 同じ |
| 短い畳み込み | `causal_conv1d` は**アンインストールする**（後述） | ソースからビルド、11% の価値 |

`lm/`、`dit/`、`decoder/` でおよそ 10 GB、必要なら `lm-int4/`、それに環境そのものの分。

## 1. DTK とカード

ツールキットを読み込むかインストールし、カードが応答することを確認します。共有マシンでは DTK はたいていモジュールとして提供されます。

```sh
module load compiler/dtk/26.10
hy-smi
python -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
```

カードは自身を `gfx936:sramecc+:xnack-` と報告し、80 コンピュートユニット、65520 MiB です。**完全なターゲット ID が重要です。** 機能ビットのない素の `gfx936` 向けにコンパイルされたカーネルは、フォールバックせずロード時に拒否されます。後述の失敗の 1 つはこれが原因です。

## 2. CPython 環境

各経路は 1 つの CPython バージョン向けにのみ公開されています。DTK 26.10 のホイールは 3.12、DAS 26.04 のものは 3.11 です。そのバージョンで環境を作って有効化し、以下のコマンドも後のサービスも同じインタープリターを使うようにします。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

PyTorch がシステム側に入っている DTK 26.04 イメージでは、代わりに `--system-site-packages` で作り、その PyTorch を継承させます。

## 3. vLLM を使う経路

ホイールは Hygon の nightly インデックスにあります。devpi サーバーなので、パッケージは `/<user>/<index>/+simple/<pkg>/` の下にあり、素の `/simple/<pkg>/` は常に空です。

```sh
export DTK_INDEX=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/

python -m pip install --no-deps --index-url "${DTK_INDEX}" \
  torch==2.13.0+dtk2610 triton==3.7.0+dtk2610.torch2130 \
  vllm==0.33.0+dtk2610.torch2130 hcu_adapter hcu_vllm_das_plugin \
  torchvision==0.28.0+dtk2610.torch2130 sgl_kernel==0.1.0+dtk2610.torch2130 \
  flash_attn==2.8.4+dtk2610
```

**これらのどれについても `--no-deps` は省略できません。** 付けないと pip は `+dtk2610` の PyTorch がどこかの `torch>=X` を満たさないと判断し、`nvidia-*` の CUDA ランタイム一式ごと PyPI のビルドを引いてきて、そのローカルコピーが DTK のものを隠します。例外は出ません。`torch.cuda.is_available()` が静かに `False` になるだけです。

インデックスが入れてくれない配布物が 4 つ必要で、それぞれ別の場所で失敗します。

- **`llguidance` 1.6.0**。vLLM が固定している `>=1.7.0,<1.8.0` ではありません。1.7.0 以降の CPython 3.12 ホイールは `manylinux_2_31` ですが、これらのマシンの glibc は 2.28 なので、pip は cargo のないホストで Rust のソースビルドにフォールバックします。1.6.0 はまだ `manylinux_2_28` です。この経路では guided decoding を一切使わず、このパッケージは import チェーンの一環にすぎません。
- **`torchvision`**。避けられるものではなく必須です。`qwen3_5.py` が `qwen3_vl.py` を import し、それが Transformers の Qwen2-VL 画像プロセッサを import し、そこが `torchvision.transforms.v2` に依存します。PyPI 版ではなく DTK ビルドを入れてください。`timm` は**不要**で、入れてはいけません。
- **`sgl-kernel`**。import されることは一度もありません。HCU アダプターの vLLM ブリッジがプラグインのロード中にその**配布メタデータ**を読み、無いと `VllmCompatibilityError: adapter distribution metadata is unavailable: 'sgl-kernel'` を投げます。
- **`flash_attn`**。インデックスに `torch2130` ビルドが無く、`torch2141` のものを使います。このスタックで唯一のバージョン不一致ですが、動作します。

カードが無い状態で現れるのは `llguidance` だけです。残る 3 つには実機が要ります。カードが無いと `current_platform` は `UnspecifiedPlatform` で、アダプターのランタイムは初期化されず、アテンションバックエンドも選ばれないからです。

### `aillvm` シム

Triton の HCU バックエンドは `$ROCM_PATH/aillvm` を求めます。DTK 26.10 のインストールにそれが無い場合、`path_to_rocm_llvm()` は**エラーを表示して続行し**、`$ROCM_PATH/llvm` にフォールバックします。これは別のコンパイラです（ドライバーランタイム由来の clang 17 と、AI ツールチェーン由来の clang 18）。フォールバック先は引数を受け取り 0 を返しますが `.amdgcn` を生成しないため、障害は一時ファイルが無いという形で表面化します。

```
HSACOError: File operation failed: [Errno 2] No such file or directory: '/tmp/tmpXXXX.amdgcn'
```

`/tmp` の問題に見えますが違います。エントリーを 26.10 にシンボリックリンクし、`aillvm` だけ 26.04 のインストールに向けたシムディレクトリを作ってエクスポートしてください。**ディレクトリ名に `dtk` が含まれている必要があります。** それが `path_to_rocm_llvm()` の判定条件です。

```sh
export ROCM_PATH=/path/to/dtk-26.10-shim
export HIP_PATH="$ROCM_PATH/hip"
```

### `causal_conv1d` を外す

インデックスには DTK 26.10 用の `causal_conv1d` がありますが、このカードではロードできません。`.so` は `gfx936` と名乗りながら素のターゲット向けにビルドされており、カードは `gfx936:sramecc+:xnack-` なので、ローダーは `hipErrorNoBinaryForGpu` で拒否します。DiT 自身はフォールバックしますが、Transformers 5.20 の `modeling_qwen3_5.py` は `use_kernel_func_from_hub_with_fallback` デコレーター経由でこのカーネルを拾い、コードからは無効化できません。パッケージのアンインストールが唯一きれいなスイッチで、安全です。vLLM は自前の Triton 版を持っており、これを要件として宣言しているものはありません。

```sh
python -m pip uninstall -y causal_conv1d
```

## 4. vLLM を使わない経路

DTK 26.04 イメージでは、イメージ自身の PyTorch の上に DAS ホイールを入れてキャプチャグラフランタイムを動かします。vLLM も C++ ビルドも GGUF 変換も不要です。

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

このうち 4 行が要で、それぞれ[トラブルシューティング](#12-トラブルシューティング)で説明しています。numpy の固定、すべての `--no-deps`、`pytest`、そして最後に numpy が 2.x に引きずられていないか確認する行です。

`causal_conv1d` にはこの DTK ラインの cp311 ホイールが無く、ソースビルドはバージョン検出で失敗します。`hipcc --version` から `HIP version` を含む行を読もうとしますが、このツールチェーンはその行を出力しないため、検出は `None` を返し `None < Version("6.0")` が例外になります。`setup.py` に `torch.version.hip` へのフォールバックを 6 行足せば解決します。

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

10 分で、フォールバック警告はゼロになり、240 秒の曲で music ステージが 11% 速くなります。`mamba_ssm` もまったく同じ検出を持ち、同じ方法でビルドできます。これは vLLM 経路とは逆であることに注意してください。あちらでは同じパッケージを外す必要があります。ソースビルドはカードの実際の arch を対象にしますが、公開ホイールはそうではないからです。

## 5. このパッケージと重み

ソースディレクトリから依存なしでインストールし、その後に純 Python の依存を足します。`--no-deps` は pip に DTK スタックを置き換えさせないためです。

```sh
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install pyyaml soundfile tinytag loguru "transformers>=5.20,<5.21" \
  "safetensors>=0.8" "py3langid>=0.3,<0.4" "flash-linear-attention>=0.6,<0.7" "compressed-tensors>=0.17"
```

vLLM 経路では手で設定すべき固定が 2 つあります。`pytorch` エクストラは `torch>=2.14` を求めますが、この vLLM は 2.13 に対してビルドされています。また `transformers` は、こちらの `>=5.20` とあちらの `<5.21` が残す 5.20.x の窓に収める必要があります。CPython 3.11 ではこのパッケージは `requires-python` の下限を下回るため pip では入れず、チェックアウトから `PYTHONPATH` 経由で動かします。`acemusic/` 配下の 88 モジュールすべてを `ast.parse(feature_version=(3, 11))` で解析しても 3.12 専用の構文は無く、立ちはだかるのはメタデータの検査だけです。

重みは ModelScope から取得します。組織名は小文字の `acemusic` です。GitHub 風の `ACE-Music/` は向こうでは `record not found` を返します。

```sh
modelscope download --model acemusic/ACE-Music-V1-Flash --local_dir /path/to/models \
  --include 'lm/*' 'lm-int4/*' 'dit/*' 'decoder/*' 'config.json'
```

`lm/` が 3.66 GB、`dit/` が 5.52 GB、`decoder/` が 0.67 GB です。`drafter/` はこのカードでは使いません。理由は[測定して却下したもの](#測定して却下したもの)を参照してください。

## 6. スタックの確認

```sh
python -c "import torch; print(torch.__file__, torch.version.hip, torch.cuda.is_available())"
python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__, current_platform.is_rocm())"
pip list --format=freeze | grep -E "torch2[0-9]{3}"
```

`torch.version.hip` が `None` であってはならず、3 つめのコマンドの各行は同じ PyTorch ビルドを指している必要があります。カードがあればプラットフォームは `HcuPlatform` と表示され、`is_rocm()` が真、`is_cuda()` が偽になります。ログインノードは代わりになりません。カードが無いとプラットフォームは `UnspecifiedPlatform`、`is_rocm()` は偽で、上記 4 つの失敗のうち 3 つは決して現れません。

## 7. 実行

```sh
export ACEMUSIC_PYTHON="$PWD/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ACEMUSIC_ATTENTION_BACKEND=TRITON_ATTN       # vLLM 経路、第 10 節の変更が必要
export ACEMUSIC_PAUSE_LM_FOR_CONDITION=1            # vLLM 経路、後述
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FA_SO_PATH="$(ls .venv/lib/python3.*/site-packages/flash_attn_2_cuda*.so | head -1)"
```

キャプチャグラフ経路では、その速度の大半を担う 2 つのカーネル設定を足します。同梱のデフォルトは RX 9060 XT（gfx1200）で調整されたもので、ここでは適しません。

```sh
export ACEMUSIC_NANOVLLM_WARPS=4
export ACEMUSIC_NANOVLLM_CHUNK=2048
```

1 曲だけの実行と、常駐サービス。一度きりの実行でなければ後者を使うべきです。モデルのロードと解放に `--bits 4` で 78 秒、`lm-int4` で 190〜320 秒かかり、短い曲ではそれが実時間の大半を占めます。

```sh
python -m acemusic.generate --models /path/to/models \
  --backend pytorch --lm-backend vllm --bits 16 \
  --caption "Warm piano trio, slow, the feeling of a morning after rain" \
  --duration 240 --seed 100 --out /path/to/songs

acemusic service start --models /path/to/models --out /path/to/songs \
  --backend pytorch --lm-backend vllm
```

キャプチャグラフ経路では `--lm-backend nanovllm --bits 4` にします。Linux ではサービスが `vllm` を固定するため、こちらは明示的に指定する必要があります。最初の一音を待っている人がいないときは `--whole-song` を付けてください。ストリーミングで窓を出す代わりに最後に一度だけレンダリングし、8% 安く済みます。代償は曲が仕上がるまで音が一切出ないことです（[第 9 節](#ストリーミングのコストは-8)）。

`ACEMUSIC_PAUSE_LM_FOR_CONDITION=1` は、DiT が条件をエンコードしている数秒だけ言語モデルを停止します。これが無いと競合下でプロンプトエンコーダーが断続的に NaN を出します。この停止はその数秒だけ重なりを閉じ、残りはストリーミングのままです。これを付けて 3 回実行し、リトライはゼロでした。

## 8. 精度

| | vLLM 経路 | キャプチャグラフ経路 |
| --- | --- | --- |
| bfloat16（`lm/`） | **最速**、RTF 0.404 | RTF 0.388 |
| INT4（`lm-int4/`） | 50% 遅い、RTF 0.606 | **最速**、RTF 0.290 |
| INT8（`lm-int8/`） | ロードできない | 未計測 |
| ロード時に INT4 へパック（`--bits 4`） | — | RTF 0.304 |

この逆転はカーネルの性質であって、カードの性質ではありません。vLLM の 4 ビット経路はここでは `TritonW4A16LinearKernel` に解決されます。`RDNA3W4A16LinearKernel` は gfx1100 を要求し、`RDNAHybridW4A16LinearKernel` は RDNA ターゲットを要求するため、CDNA 系のカードは汎用 Triton カーネルに抜けます。そのカーネルは autotune を持たず、ブロックサイズの分岐が 2 つ書き込まれているだけです。1 つは RDNA 3.5 向け、もう 1 つは MI300（gfx942、304 コンピュートユニット）向け。80 にはどちらも合いません。キャプチャグラフランタイムの 4 ビットカーネルはこのリポジトリで手書きされ、このカード向けに調整されているため、そちらでは 4 ビットが +33% の価値を持ちます。

`lm-int4` と `--bits 4` は速度だけでなく方式も異なります。`lm-int4` は入力 32 列ごとのグループ、ゼロ点つきの非対称、クリッピング範囲を MSE で探索。`--bits 4` は G64、対称、min/max です。このカードでは曲の品質比較を行っていないため、方式からの推論として、常駐サービスでは `lm-int4`、78 秒のロードが効いてくる一度きりの実行では `--bits 4` を選んでください。

`lm-int8` は vLLM 経路ではそもそもロードできません。このチェックポイントは `uint8b128`、グループサイズ 32 で、このスタックのどちらの WNA16 カーネルも受け付けません。`TritonW4A16LinearKernel` は `uint4b8` と `uint4` しか扱えず、`ConchLinearKernel` はグループサイズ −1 と 128 しか扱えません。Marlin と Machete は CUDA 専用でここには存在しません。エンジンは `create_weights` で `ValueError: Failed to find a kernel that can implement the WNA16 linear layer` を出して落ち、`acemusic profile` はその行を `lm_load` エラーとして記録し、同じグループの残りをスキップします。グループサイズ 128 で量子化し直せば Conch は受け取るかもしれません。文句を言っているのは型ではなくグループサイズだからです。ただし割に合う見込みは薄いでしょう。このカードでは 4 bit の時点で bfloat16 より 50% 遅く、量子化経路はここでは勝っていないからです。

## 9. 速度

[`acemusic profile`](PROFILE.md) で `suite-v3.json` の参考曲 4 曲、ストリーミング、一度に 1 リクエスト、モデルは一度だけロード、譜面を先に書き出し。[Results](RESULTS.md) の速度表と同じ方法です。実時間係数は曲ごとの生成秒数を音声秒数で割り、4 曲の中央値をとったものです。`acf7d68`（`main`、2026-12-15）で測り直しても表全体の変化は 0.5% 未満で、そのコミットとこれらの数値を取ったスナップショットの間の変更はこの経路に触れていません。3 パッチの列は 2026-12-16 のもので、このカードでカタログが提示する選択肢すべて——4 曲、3 つの精度、2 つの音声モード——を回したものです。それ以前の列が取られた一隅だけではありません。

| | vLLM BF16、素のまま | vLLM BF16、2 パッチ | vLLM BF16、3 パッチ | キャプチャグラフ、`lm-int4` 調整済み |
| --- | --- | --- | --- | --- |
| 実時間係数の中央値 ↓ | 0.458 | 0.426 | **0.404** | 0.445 |
| 1 曲の中央値 | 86.4 s | 81.0 s | **76.9 s** | 81.7 s |
| 最初の音声の中央値 | 33.6 s | 29.9 s | **28.1 s** | 32.4 s |
| `plan` | 103.2 tok/s | 112.2 | **118.1** | 約 104 |
| `abc` | 104.6 tok/s | 113.0 | **120.4** | 100.6 |
| `music` | 79.4 tok/s | 84.7 | **88.2** | 81.5 |
| バッチ速度 | 実時間の 2.19 倍 | 2.33 倍 | **2.45 倍** | 2.23 倍 |

素の vLLM とキャプチャグラフランタイムは 3% 以内の差で、しかも別のステージで逆方向です。vLLM はテキストステージで先行し、`music` で後れます。そちらではキャプチャグラフランタイムが手書きのデコードアテンションを持ち、ここでは AITER が使えないからです。[第 11 節](#11-持ち歩く価値のある-3-つのカーネルパッチ)の 3 つのカーネルパッチを当てると、vLLM 経路がすべての行で先行します。個々のパッチ自身の寄与を見たいときは、素のままの列とではなくパッチ適用の 2 列を突き合わせてください。4 曲は同じ 4 曲ですが、生成される長さは実行ごとに完全には一致しないため、信用すべき行は実時間係数です。

テキストステージは生成時間の 28% を占め、M5 Max では 9% です。`abc` はそれに 4.9 倍の差をつけられています。差はカーネル効率であって、モデルではありません。デコードは文脈が伸びるほど遅くなります。30 秒の曲で 109.5 tok/s、240 秒で 79.8、300 秒で 78.1 とほぼ平らになります。**実際に生成する長さで調整し比較してください。** 30 秒の曲で +23% の価値があるカーネル設定は、240 秒では +11% です。

### ストリーミングのコストは 8%

上の数値はすべてストリーミングです。同じ 4 曲を最後に一度だけレンダリングする、つまり `--whole-song` を付けると、4 曲とも速くなります。

| BF16、3 パッチ | ストリーミング | 一括レンダリング |
| --- | --- | --- |
| 実時間係数の中央値 ↓ | 0.404 | **0.374** |
| 1 曲の中央値 | 76.9 s | **71.3 s** |
| 最初の音声の中央値 | **28.1 s** | 71.3 s |
| `music` | 88.2 tok/s | **118.6** |
| DiT、4 曲合計 | 41.0 s | **9.5 s** |
| デコーダー、4 曲合計 | 46.7 s | **31.1 s** |
| バッチ速度 | 実時間の 2.45 倍 | **2.66 倍** |

曲ごとに −7.7%、−6.9%、−9.0%、−8.1% で、4 曲とも同じ方向ですから、実行間のばらつきではありません。内訳は 2 つあり、どちらもレポートに出ています。ストリーミングは重なり合う窓ごとに 16 回の関数評価で DiT を回すため、DiT の仕事量が 4 倍になります。そして窓ごとに言語モデルを中断するため、`music` がデコード速度の4 分の 1 を失います。`lm-int4` も同じで、ストリーミング 0.606 に対して一括 0.585 です。

ストリーミングが買っているのは、71 秒ではなく 28 秒で最初の音が出ることです。それがこのトレードオフのすべてで、逆向きにも言っておく価値があります。**最初の一小節を待っている人がいないなら、`--whole-song` が 8% 安い。** 常駐サービスはストリーミングで、このスイッチはありません。

## 10. このカードでコードが何をしているか

- `lm.py` は `current_platform.is_rocm()` が真ならつねに AMD アーキテクチャを登録しますが、そのクラスは `vllm.models.qwen3_5.amd` が存在するときにしか定義されません。これは vLLM が 0.34 で初めて出すパッケージです。0.33 ビルドではアーキテクチャを解決できません。`rocm_architecture()` はネイティブアーキテクチャにフォールバックし、そちらは `vllm.model_executor.models.qwen3_5`（そのツリーには存在します）だけを必要とするので、エンジンが起動します。
- `_rocm_attention_backend()` は、vLLM が import できる場合にかぎって AITER の unified attention を要求します。判定は `aiter/ops/triton/unified_attention` というファイルの有無です。**この判定はここでは足りません。** このスタックではモジュールが存在するため判定は `ROCM_AITER_UNIFIED_ATTN` を返し、エンジンはその後 `TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'` で失敗します。vLLM の ROCm AITER バックエンドはこの引数を無条件に渡しますが、このインデックスの PyTorch 2.13 向け `aiter` ビルドはどれもそれを宣言していません。宣言しているのは 2.14 と 2.15 向けで、ペアリング規則に反します。判定が守っているのはモジュールの移動で、ここで変わったのはシグネチャなので、シグネチャも見る必要があります。**そうなるまで、このページの数値はバックエンドを `TRITON_ATTN` に強制して測ったもの**であり、配布されているコードにそれを要求する手段はありません。AITER は vLLM が他所でキャプチャグラフランタイムに勝つ主な理由なので、これは約 2% の損失です。
- キャプチャグラフ経路では、`device.py` が vLLM 分岐と同じように `checkpoint_bits()` を見るようになるまで、`acemusic profile` は `lm-int4` を選べませんでした。それが無いと、黙って実行時パックの重みを測ります。
- このプラットフォームではベンチマークがデバイスメモリをサンプリングできないため、レポートにピークが出ません。重みは 64 GB に対して 10 GB 未満で、どの実行でもメモリが制約になったことはありません。

## 11. 持ち歩く価値のある 3 つのカーネルパッチ

3 つともこのプロジェクトではなく vLLM への変更で、3 つとも実際の形状で未適用のカーネルと突き合わせて検証しており、合わせて上の表の「3 パッチ」列を意味します。どれも置き換えではなくルーティングで、計測していない形状、精度、カードでは素のカーネルがそのまま走ります。

**W4A16 のブロックサイズ。** 汎用 Triton W4A16 カーネルは K ブロックごとにスケールを 1 行しか取らないため `BLOCK_K <= group_size` を要求し、チェックポイントのグループサイズは 32 です。したがってどの層も `K/32` 回の直列ループになり、時間は K に従って N をほぼ無視します。16 KB の層も 16 MB の層も約 50 us かかります。グループ番号をブロック単位ではなく k 要素単位にする（`g_idx = offs_k // group_size`、スケールとゼロ点を `[BLOCK_K, BLOCK_N]` で取得）と制約が消え、`BLOCK_K` を 256 にでき、`BLOCK_N` を 16 に下げて 80 コンピュートユニットを埋められます。144 構成を元のカーネルと突き合わせて不一致ゼロ。カーネル単体で 1.8 倍、**INT4 のエンドツーエンドで RTF 0.786 から 0.628** になりました。

**縦長の GEMM。** ここでは rocBLAS が縦長の形状に対して良くないカーネルを選びます。同じ 25.2 MB を動かすのに `[2048, 6144]` は 21.7 us、`[6144, 2048]` は 52.3 us かかります。20 行ほどの Triton GEMM を、実行時に実測した形状の表でルーティングし、それ以外はすべて rocBLAS に戻すことで取り返せます。**BF16 のエンドツーエンドで RTF 0.458 から 0.426**、最大の寄与は出力ヘッド（280,896 行、毎トークン読まれる）です。

繰り返す価値のある罠が 2 つあります。どちらも最初に誤った答えを出しました。**形状の一覧はチェックポイントではなくエンジンから取らなければなりません。** vLLM は gate+up を `[12288, 2048]` に、q/k/v を `[8192, 2048]` に融合するので、チェックポイントのヘッダーにある `[*, 6144]` の形状は実行時には現れません。そして**デコードは 1 ステップ 1 トークンではありません。** `mtp_num_hidden_layers: 1` はマルチトークン予測を意味するため、`n == 1` のゲートは実際の呼び出しの大半を除外してしまいます。

**ここで vLLM の `wvSplitK` 縦長 GEMM 経路を有効にしないでください。** その `_ON_GFX9` 判定は gfx90a、gfx942、gfx950 を挙げ、gfx936 を意図的に除外しています。強制的に有効にすると `skinny_gemms.hip` でデバイス側アサーションが出て、続いて `HSA_STATUS_ERROR_EXCEPTION` になります。

**top-k / top-p サンプリング。** Triton のサンプリングカーネルは 1 行につき 1 つの program で 280,896 語彙を丸ごと走査します。最大値、最小値、有限値の数、外れ値集合を求めるのに一度、最後にマスクを当てるのにもう一度です。1 つの program は 80 個の計算ユニットのうち 1 つにすぎません。この 2 つの走査を 32 個の program に分割し——スライスごとの統計量を書き出しつつそのスライスの外れ値を集める並列パス、統計量をまとめて外れ値を 1 本の連続バッファに詰める小さな単一 program、そして並列のマスクパス——カーネルは 595 us から 392 us、**1.52 倍**になり、**BF16 のエンドツーエンド RTF は 0.426 から 0.404** になります。その間に挟まる三分探索と top-p の部分はそのまま残してあります。そこは同点処理の細部が六百行あり、書き写すのはバグを入れる機会をもう一度作ることだからです。パッチ版のファイルは素のファイルに既知のアンカーでテキスト手術を施して生成しています。ルーティングされるのは gfx936 で `k` と `p` の両方が指定され、バッチが 8 以下のときだけで、それ以外はすべて素のカーネルに流れます。

分割のうち 2 つの細部が構造的に効いており、どちらも先に誤った答えを出しました。**スライスごとの外れ値容量はスライス自体を覆わなければなりません。** 280,896 を 32 スライスで割ると 8,778 で、容量を 8,192 にすると収集時に溢れた分を黙って捨てる一方、圧縮側は統計量の実際の件数で進み続けます。つまりバッファの外へ書き込み、敵対的な入力ではバッチ 1 でデバイスが落ちます。**そして圧縮後バッファの行ストライドは語彙サイズでなければなりません。** そのまま残した中間部が `BUFFER + pid * VOCAB_SIZE` を読むからで、スライス数 × 容量で刻むと 0 行目しか一致せず、それより上の行はすべて誤ったオフセットから読みます。素のカーネルと 120 通り——6 種類の logits 形状、4 種類のバッチ、5 組の `(k, p)`——で突き合わせたところ、修正後は 120 通りすべて一致しました。修正前は 75 通りで食い違い、そのすべてがバッチ 2 以上でした。容量をさらに 2 の冪の 16,384 まで切り上げると、アドレス計算の乗算が 1 つシフトに戻るぶんさらに 0.15% 得られ、代償は 8 MB です。

最初の 2 つのパッチを当てた状態でデコードステップをプロファイルすると、GEMM が GPU 時間の 46.5%、要素ごとのカーネルとコピーが 27.4%、サンプリングが 9.8%、アテンションと gated delta rule を合わせてわずか 4.5% です。その 9.8% こそサンプリングパッチの出どころで、おおよそ 3 分の 1 を取り戻しています。要素ごとの部分が融合されていないのは、ROCm のバックボーンが `@support_torch_compile` の付いたバックボーンを継承して上書きしており、TorchInductor が一度も走らないためです。これが次の余地で、フラグではなくモデルの変更が必要です。

## 12. トラブルシューティング

- **`--no-deps` を付けない `pip install` は静かにカードを無効化します。** pip は `+dtk` / `+das` の PyTorch が `torch>=X` を満たさないと判断し、`nvidia-*` ランタイムつきの PyPI ビルドを上書きします。例外は出ず、`torch.cuda.is_available()` が `False` になります。**入っているパッケージ名は手がかりになりません。** DAS は自前の `torchvision` も出しています。手がかりはローカルバージョン部分です。`torch.__file__`、`torch.version.hip`、`torch.cuda.is_available()` を確認し、復旧するには `torch*`、`triton`、`nvidia-*` をすべて外して DTK ホイールを `--no-deps` で入れ直してください。
- **誤った PyTorch 向けにビルドされたホイールは、インストールとは遠く離れた場所で失敗します。** `flash_attn-2.8.4+dtk2610.torch2141` はきれいに入り、`pip check` を通り、ログインノードで import でき、実機で初めて `undefined symbol: _ZN3c104cuda19CUDAErrorLogCaptureC1Ev` で落ちます。何かを入れたら毎回 `pip list --format=freeze | grep -E "torch2[0-9]{3}"` で点検してください。
- **`HSACOError: ... No such file or directory: '/tmp/tmpXXXX.amdgcn'`。** `/tmp` の問題ではありません。Triton が `aillvm` から `llvm` にフォールバックしています。[第 3 節](#aillvm-シム)のシムを作ってください。
- **`TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`。** AITER アテンションバックエンドと、その引数より前の `aiter` ビルドの組み合わせです。`TRITON_ATTN` を使ってください。
- **`lm-int8` のロード中に `ValueError: Failed to find a kernel that can implement the WNA16 linear layer`。** このスタックには `uint8b128` かつグループサイズ 32 を扱える WNA16 カーネルがありません。[第 8 節](#8-精度)を参照。`lm/` か `lm-int4/` を使ってください。
- **`causal_conv1d` からの `hipErrorNoBinaryForGpu`。** 公開ホイールは素の `gfx936` 向けで、カードは `gfx936:sramecc+:xnack-` です。vLLM 経路ではパッケージを外し、キャプチャグラフ経路ではソースからビルドしてください。
- **`lm_plugin.py` での `TypeError: 'NoneType' object is not callable`。** このプラットフォームでは `is_musa` が存在して `None` です。`callable()` で守ってください。
- **DTK 26.04 では numpy を 1.x に留めること。** numpy 2 が入っていると、その PyTorch はあらゆる `.numpy()` 呼び出しで `RuntimeError: Numpy is not available` を投げます。1.26.4 に固定し、インストールのたびに再確認してください。
- **`flash_attn` を入れているのに `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`。** その PyTorch の SDPA は `dladdr` で自分の `.so` を見つけ、それを含む site-packages ディレクトリを探します。それはイメージ側であって仮想環境ではありません。`FA_SO_PATH` をそのファイルに設定してください。
- **`ModuleNotFoundError: No module named 'pytest'`。** DAS の `flash_attn` は 3 つのモジュールがトップレベルで pytest を import します。
- **DiT のロード中に `AttributeError: 'Func' object has no attribute '__name__'`。** Transformers 5.27 以降で、`causal_conv1d_fn` が kernels ライブラリの `Func` オブジェクトに解決される場合に起きます。現行リリースはクラス名へのフォールバックを持っており、古いチェックアウトには必要です。このカードとは無関係です。
- **最初の曲が遅い。** 最初の実行ではこのカード向けに Triton カーネルをコンパイルします。いちばん最初の prefill は 60 トークンに 69 秒かかりました。このページの数値はすべてウォームキャッシュのもので、コールドとウォームを混ぜて測ると意味のない結果になります。

## 測定して却下したもの

いずれも諦めたのではなく、測定の結果として却下したものです。

**DSpark 投機的デコード、music ステージ。** 受理率は 0.18 で、ターゲットの top-1 確率は平均 0.167、質量の 95% には 75 トークンが必要です。ブロック長 8 に対して 1 ラウンドあたり 1.22 トークンにしかなりません。これはカードではなく分布の性質です。ドラフターのコストだけで 1 ラウンドが返せる分を超えます。

**DSpark、テキストステージ。** `abc` の受理率はまったく別世界です。ターゲットの top-1 確率の中央値は 1.000、ドラフターは 79.7% の確率で一致し、1 ラウンドは 4.65 トークンの価値があります。それでも 4.5 倍の差で負けます。Markov ヘッドがブロック内の各スロットごとに 280,845 × 256 のテーブル（144 MiB）を読むからです。

**キャプチャグラフ経路での出力ヘッドの量子化。** ヘッドは 1.07 GiB の bfloat16 で毎トークン読まれるため、4 ビットは約 1.5 倍の価値があるはずでした。実測では `abc` で 1.14 倍、`music` で 1.03 倍、そして `music` の top-1 選択の 10.2% が変わりました。この不足そのものが手がかりとなり、上記の W4A16 の作業につながりました。

**言語モデルと音声側の直列化（`--staged`）。** 競合は実在します。カードを独占すると music ステージは 115.8 tok/s、DiT とデコーダーと共有すると 88.2 です。しかし直列化は返ってくる以上のコストを払います。240 秒の曲で直列 129.1 秒に対しストリーミング 69.8 秒。`--staged` は本来の用途、すなわち両方を同時に載せられないカードで動かすためのものです。`--whole-song` は、より安い道で同じ競合のないデコード速度に届きます。DiT を交互に挟むのではなく最後に回すため、仕上がった曲に一度通すだけで 9.5 秒、重なり合う窓では 41 秒です。`--staged` が負ける場所で勝つのはそのためです。

**AITER、障害が解けたあと。** 1 行の変更 2 つでロードできるようになりますが、ここでは `TRITON_ATTN` より 2% **遅い**という結果でした。

**vLLM 経路での自前ビルドの `causal_conv1d`。** キャプチャグラフ経路では 11% の価値がありますが、こちらでは測定できる差が出ません。入れた対照と入れない対照の差は、実行ごとのばらつきより小さいです。

## 再現について

カード 1 枚、ウォームキャッシュ、そして[実行](#7-実行)の設定です。自分のカードで `acemusic profile -o report.json` を動かせば同じ形のレポートが得られ、`acemusic profile --show latest --compare ID` で 2 つを並べられます。

**実時間係数は、同じ方法で計算された実時間係数とだけ比べてください。** 生成秒数を音声秒数で割ったものと、各ステージの実時間の合計を音声秒数で割ったものは、まったく同じ実行でも 3〜4% 違い、このページのいくつかの差よりも大きいのです。ここの数値はすべて前者です。
