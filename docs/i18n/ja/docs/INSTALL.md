<a id="install-and-models"></a>

# インストールとモデル

[English](../../../INSTALL.md) · [简体中文](../../zh/docs/INSTALL.md) · 日本語 · [한국어](../../ko/docs/INSTALL.md)

[README](../README.md#install) には、1 行でインストールする方法を載せています。このページでは、マシンごとに必要な環境、ソースからの開発、`acemusic` プログラムのパッケージ化、モデルディレクトリについて説明します。

<a id="what-you-need"></a>

## 必要なもの

| マシン | 自動で選択されるバックエンド | メモリ使用量の実測値 |
| --- | --- | --- |
| Apple silicon搭載 Mac | 3 つのモデルすべてに MLX | ドラフトモデルを併用した 4 ビット言語モデル：7.9 GB。DiT とオーディオデコーダー：17 GB。MLX のバッファキャッシュを含みます。M5 Max で曲を生成した後に測定した値です。 |
| NVIDIA GPU、Linux | 言語モデルに vLLM、DiT とオーディオデコーダーに PyTorch | 両方のワーカーを GPU 上に常駐させます。vLLM のキャッシュ容量とメモリ割り当て率は GPU に合わせて設定されます（`--kv-cache-memory-bytes`、`--gpu-memory-utilization`）。 |
| AMD GPU、Windows | 言語モデルにキャプチャしたグラフを使うランタイム、DiT とオーディオデコーダーに PyTorch | 4 ビット言語モデルは 2.5 GiB。RX 9060 XT と ROCm 版 PyTorch で測定した値です。C++ のビルドも GGUF への変換も不要です。 |
| AMD GPU、Linux | 言語モデルに vLLM、DiT とオーディオデコーダーに PyTorch | 両方のワーカーが同じ GPU を共有します。サービスが GPU に合わせて vLLM の KV キャッシュ容量とメモリ割り当て率を設定します（16 GiB の GPU では 2 GiB と 0.5）。`--lm-backend nanovllm` は ROCm 版の wheel なしで動作します。 |
| Hygon DCU、Linux | 言語モデルに vLLM の DTK ビルド、DiT とオーディオデコーダーに PyTorch | 64 GB のカードで重みは 9.9 GB。`--lm-backend nanovllm` は DTK 版の vLLM wheel なしで動作します。[手順と精度](HYGON_DCU.md)。 |
| Moore Threads GPU、Linux | 言語モデルに MUSA 版の vLLM、DiT とオーディオデコーダーに PyTorch | 両方のワーカーが同じ GPU を共有し、公開されている DSpark ドラフトモデルを既定で使用します。MTT S5000 で言語モデルの重みは bfloat16 で 3.95 GiB、FP8 で 2.49 GiB、さらに 2.9 GB のドラフトモデル。C++ のビルドも GGUF への変換も不要です。[手順と精度](MUSA.md)。 |
| メモリ 10 GB の NVIDIA GPU、Windows または Linux | 上と同じ構成で、`ACEMUSIC_LOW_VRAM=1` と INT8 言語モデルを使用 | RTX 3080 で 4.2 GiB + 4.2 GiB を同時に使用 |
| メモリ 8 GB の GPU | 上と同じ構成で、`--staged` を使用 | ワーカーを 1 つずつ実行し、4.2 GiB を使用（RTX 3080 上でエミュレーション） |
| その他：Vulkan 経由で使う他の GPU、または CPU | `--backend cpp`（明示的な指定が必要） | M5 Max でドラフトモデルを併用した場合、言語モデルは F16 で 6.6 GB、8 ビットで 4.9 GB、4 ビットで 4.3 GB。DiT とオーディオデコーダー自体が使うメモリは合わせて 5.2 GB。さらに、システムが解放可能な重みファイルのページを最大 4.5 GB 使用します。他のデバイスでは未測定です。 |

NVIDIA GPU では、サービスが GPU メモリの容量に応じて精度とメモリ関連の設定を自動で選びます。Apple siliconでは、ストリーミングで生成するか、曲を最後まで書いてからレンダリングするかを自動で選びます。`acemusic hardware` で選択結果を確認できます。変更方法は [サービスガイド](../skills/acemusic/references/service.md#launch-configuration-chosen-for-the-gpu) を参照してください。

バックエンドはプラットフォームに応じて選ばれます。Apple siliconでは MLX、それ以外では PyTorch を使用し、環境に vLLM があれば vLLM も使用します。`--backend` と `--lm-backend` でこの選択を上書きできます。C++ のパッケージ作成ワークフローでは、Metal、Vulkan、CPU 向けのワーカープログラムをビルドします。`--lm-backend transformers` は、標準の Transformers で言語モデルを実行します。vLLM や MLX を使わず、Transformers が対応する任意のデバイスで動作します（`--lm-device`。デフォルトでは `cuda`、次に `mps`、最後に `cpu` を選択）。速度は遅めですが移植性の高いベースラインで、アテンションのバックエンド選択も Transformers 自体に任せます。`--lm-backend nanovllm` は、独自に実装した Qwen3.5 のバックボーンを実行します。デコード処理は、キャプチャした単一の HIP グラフとして動作します（プリフィルには AOTriton、デコードには実行時のキャッシュ長を読み取る Triton カーネルを使用）。線形層は読み込み時に 4 ビットにパックされます（`--bits 8` では bfloat16 により近い丸め結果を保ち、`--bits 16` では bfloat16 をそのまま使います）。ROCm 環境の AMD GPU ではこれが最速の選択肢で、重みのビット幅が同じ llama.cpp に対して 1.2× の速度を実現し、サンプリング設定も同じものを維持します。AMD GPU 向けの vLLM には Windows 版がないため、Windows ではサービスが `--lm-backend nanovllm` を選択します。この場合、C++ のビルドも GGUF への変換も不要です。Linux では `--lm-backend vllm` を選択し、後述の ROCm 版 wheel を使います。`ACEMUSIC_AUTO_CONFIG=0` を設定すると、すべての項目を手動で選べます。`--lm-backend nanovllm` や `cpp` も、希望する環境で引き続き実行できます。自動セットアップの `acemusic setup` は CUDA 環境をインストールするため、AMD GPU を検出すると処理を停止し、代わりに準備する環境を案内します（[Windows での AMD GPU](#amd-gpu-on-windows) を参照）。この手順は、CPython 3.14 x64 上で `torch 2.14.0+rocm10.1.0` と `rocm-sdk-*` 10.1.0 の wheel を使って確認されています。測定結果はバックエンドの README を参照してください。

Moore Threads の GPU には自動構成も `acemusic setup` の経路もありません。サービスは NVIDIA、Apple、AMD のカードだけを認識するため、処理を停止して [Moore Threads GPU（MUSA）](MUSA.md) を案内します。そのページでは、自分で用意した環境に PyTorch の MUSA ビルド、vLLM の MUSA ビルド、MATE の演算ライブラリを pip で導入します。本ページには uv や requirements の手順はありません。その環境で `ACEMUSIC_PYTHON` を設定してください。サービスは vLLM と PyTorch を自ら起動し、`drafter/` にある公開済みのドラフトモデルを既定で使用します。このプラットフォームで最も対応が進んでいるのは bfloat16 です。FP8 も動作し、MTT S5000 では INT4 には対応していません。

ネイティブクライアントは uv で Python 環境を準備します。開発には Python 3.12 以降が必要です（Windows の vLLM は 3.13、Linux または Windows の ROCm は 3.14）。CLI のビルドには Rust 1.89 以降、デスクトップアプリのビルドには 1.90 以降が必要です。ディスク容量は、4 つのモデルディレクトリに約 13 GB、加えて推論環境の分が必要です。

<a id="install"></a>

## インストール

初回は次の 1 行で、`acemusic` プログラム、Python 環境、GPU に合ったモデルをインストールできます。インストール先に CLI がすでにある場合はプログラムだけを置き換え、実行中のサービス、設定、モデルには手を加えません。

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

続いて `acemusic run "Warm jazz piano" -o piano.flac` を実行します。スクリプトの実体は [install.sh](../../../../src/tools/install.sh) と [install.ps1](../../../../src/tools/install.ps1) です。ダウンロードしたファイルを公開済みのチェックサムと照合し、PATH やシェルの起動ファイルは変更しません。

デスクトップクライアントは `src/desktop/` にあり、既存のWeb ページを再利用します。CLI とデスクトップは、1 つの Rust サービスと、uv で管理する複数の Python 環境を共有します。ネイティブ版のインストール、初回起動、対応プラットフォーム、開発用ビルドについては、[デスクトップと環境のセットアップ](desktop.md) を参照してください。

以下は、ソースから開発する場合の手順です。

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash.git
cd ACE-Music-V1-Flash
```

次に、マシンに合った構成をインストールします。[uv](https://docs.astral.sh/uv/) を使う場合は、次のコマンドを実行してください。

| マシン | コマンド |
| --- | --- |
| Apple silicon搭載 Mac | `uv sync --extra mlx` |
| NVIDIA GPU 搭載 Linux | `uv sync --extra pytorch --extra vllm` |
| NVIDIA GPU 搭載 Windows | `uv sync --extra vllm`（Python 3.13） |
| AMD GPU 搭載 Linux | 以下の 3 つのコマンド（Python 3.14） |
| AMD GPU 搭載 Windows | 後述の [Windows での AMD GPU](#amd-gpu-on-windows) を参照（Python 3.14） |
| Hygon DCU 搭載 Linux | uv の extra はありません。pip で DTK 環境を先に準備します。[Hygon DCU](HYGON_DCU.md) を参照してください（Python 3.12、DTK 26.04 では 3.11） |
| Moore Threads GPU 搭載 Linux | uv の extra はありません。pip で MUSA 環境を先に準備します。[Moore Threads GPU（MUSA）](MUSA.md) を参照してください |
| C++ バックエンド | `uv sync` を実行し、対応する [ビルド済み C++ プログラム](../acemusic/backend/README.md#run-the-c-backend) をインストールして、GGUF の重みを準備します。 |

pip でも同じ extras を指定できます。例：`pip install -e ".[mlx]"`。

`uv.lock` は、Python 3.13 上の Linux（x86-64 と aarch64）、Apple siliconの macOS、Windows x64 で共通です。これらは、すべての依存パッケージが wheel を公開している環境です。`torch` と `bitsandbytes` には s390x や Intel Mac 向けの wheel がないため、`pyproject.toml` の `[tool.uv] environments` で依存関係の解決対象をこれらの環境に絞っています。Intel Mac はロックの対象外です。対象の環境では、Python 3.12 以降も引き続き動作します。

AMD GPU 搭載 Linux では、このリリースで動作確認した ROCm 版 vLLM をインストールします（ROCm 版 PyTorch も同時にインストールされます）。その後、それらを削除せずにパッケージをインストールしてください。このマシンでは、サービスが言語モデル用にこのランタイムを選択します。

```sh
uv venv --python 3.14
uv pip install "vllm==0.34.0rc1.dev1108+gf8b29fab4.rocm100" \
  --extra-index-url https://wheels.vllm.ai/rocm/f8b29fab414884206460fe63b983ca34fc6e3e9b/rocm100/
uv sync --inexact
```

コマンドは GPU を自動で検出します。カーネルが `/sys/class/drm` に公開する情報から、ベンチマークと同じ値（`vendor`、`mem_info_vram_total`、`product_name`）を読み取るため、あらかじめ ROCm ツールを `PATH` に追加する必要はありません。`--backend` や `--lm-backend` を指定しない場合、サービスは `--backend pytorch --lm-backend vllm` を選択し、GPU に合わせて KV キャッシュ容量と vLLM のメモリ割り当て率を設定します。選択された構成は `acemusic hardware` で確認できます。ロックされた環境は CUDA 用なので、このマシンでは `acemusic setup` が意図的に処理を拒否します。`ACEMUSIC_PYTHON` に上記環境の Python を指定するか、その環境を `.venv` として持つソースのチェックアウトからコマンドを実行してください。

これらのコマンドでインストールするのは Python の推論パッケージのみです。Rust のコンパイルやインストールは行いません。コマンド本体は `cargo build --release --locked` で別途ビルドしてください。Python 環境を有効にして `./target/release/acemusic` を使うか、`ACEMUSIC_PYTHON` にそのインタープリターを明示的に指定します。Windows では、実行ファイルは `target\release\acemusic.exe`、Python は `.venv\Scripts\python.exe` です。

<a id="amd-gpu-on-windows"></a>

### Windows での AMD GPU

Windows には vLLM のビルドがないため、言語モデルにはキャプチャしたグラフを使うランタイム、DiT とデコーダーには PyTorch を使います。どちらも ROCm 版 PyTorch 上で動作します。この環境は手動で準備してください。`acemusic setup` のインストール対象は NVIDIA CUDA 用の構成です。ロックされた Windows 向けの依存関係には ROCm 版 PyTorch も Python 3.14 向けのビルドも含まれていないため、AMD GPU を検出するとダウンロードせずに停止します。

このリリースで動作確認した組み合わせは、`torch 2.14.0+rocm10.1.0`、同じ ROCm バージョンの `torchvision`/`torchaudio`、`rocm-sdk-*` 10.1.0 の wheel、CPython 3.14 x64、`triton-windows` 3.9 です。GPU に合った ROCm 版 wheel から PyTorch をインストールし、続いて同じ環境にパッケージをインストールします。

```sh
uv venv --python 3.14
# install the ROCm build of PyTorch (torch, torchvision, torchaudio) into .venv here
uv pip install -e ".[pytorch]"
```

この extra は、DiT のゲート付きデルタルールに使う `flash-linear-attention` を追加します。`causal_conv1d` は任意で、DiT の畳み込みと言語モデルの短い畳み込みの両方に使われます。インストールしない場合は、どちらも速度の遅い PyTorch の処理経路を使います。`src/tools/install_causal_conv1d_rocm_win.py` を実行すると、環境内の ROCm SDK を使ってビルドできます。

続いて、そのインタープリターをプログラムに指定し、サービスを起動します。

```powershell
$env:ACEMUSIC_PYTHON = "$PWD\.venv\Scripts\python.exe"
./target/release/acemusic.exe service start --models /path/to/models --out /path/to/songs
```

`--backend` や `--lm-backend` を指定しない場合、このマシンではサービスが `--backend pytorch --lm-backend nanovllm` を選択するので、上記の ROCm 環境だけで実行できます。選択された構成は `acemusic hardware` で確認できます。`python -m acemusic.generate` を直接実行すると、選択はインタープリター側に委ねられます。vLLM をインポートできれば vLLM を使い、それ以外では PyTorch をインポートできればこのランタイムを使います。環境の確認は言語モデルの読み込み時に行われます。`python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"` を実行すると、HIP のバージョンと Radeon の名前が表示されるはずです。

<a id="the-acemusic-program"></a>

### `acemusic` プログラム

`acemusic` は、Rust で書かれたネイティブプログラムとして、Python パッケージとは別に配布されます。コマンドラインとサービスの両方を担い、HTTP、Web ページ、キュー、曲の状態、ライブラリ、プロンプト、設定、モデルプロセスの起動と停止を扱います。モデル、そのオプション、オーディオ処理は、パッケージをインストールした環境の Python で実行されます。曲とそのイベントは JSON/JSONL ファイルに保存されます。各曲には、計算用ファイルと同じ場所に `session.json` も保存されます。

```sh
acemusic service start --models /path/to/models --out /path/to/songs
# Once the models are ready, the command returns:
acemusic run "Warm jazz piano" -o piano.flac --json
```

`acemusic setup` は、uv で対応する推論環境をインストールします。このときモデルは読み込みません。ローカルでサービスを起動する際も、必要に応じて環境を準備します。`ACEMUSIC_PYTHON=/path/to/env/bin/python` で、開発者が管理するインタープリターを選べます。既存のサービスとの通信、状態確認、組み込みのサンプル一覧の表示には、ローカルの Python もセットアップも不要です。AMD GPU では、CUDA 環境をインストールせずに処理を拒否します。Linux では上記の ROCm 版 vLLM の wheel をインストールし、Windows では [Windows での AMD GPU](#amd-gpu-on-windows) の手順に従ってください。どちらの場合も `ACEMUSIC_PYTHON` を設定します。

ネイティブプログラムのビルドには Rust 1.89 以降が必要です（[rustup](https://rustup.rs)）。一般の利用者はビルド済みのプログラムをインストールします。`cargo build --release --locked` の実行後、`python src/tools/build_native_archive.py` でパッケージ化し、チェックサムファイルをアーカイブと同じ場所に置いてインストールしてください。

```sh
sh src/tools/install.sh --archive /path/to/acemusic-darwin-arm64.tar.gz   # Linux: acemusic-linux-x86_64.tar.gz
sh src/tools/install.sh --rollback      # put back the program the last install replaced
```

Windows のアーカイブは `acemusic.exe` を含む zip 形式で、`install.ps1` を使ってインストールします（Windows PowerShell 5.1 または PowerShell 7）。

```powershell
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Archive C:/path/to/acemusic-windows-amd64.zip
powershell -ExecutionPolicy Bypass -File src/tools/install.ps1 -Rollback
```

ソースのチェックアウトから `-Archive` を指定せずに `install.ps1` を実行すると、`cargo build --release --locked` でプログラムをビルドし、その結果をインストールします（Rust と MSVC ビルドツールが必要です）。

どちらのスクリプトも `~/.local/bin`（Windows では `%USERPROFILE%/.local/bin`）に書き込みます。`--prefix DIR`、`-Prefix DIR`、`ACEMUSIC_INSTALL_DIR` で別のディレクトリを指定できます。以前のプログラムは保持し、`PATH`、シェル設定、モデル、曲は変更しません。スクリプトはプログラム本体をインストールし、`acemusic setup` が Python と依存関係を準備します。モデルファイルは別途用意してください。インストール中に稼働しているサービスは、停止して再起動するまで、起動時のプログラムを使い続けます。

`acemusic service start` は、常にターミナルから切り離したバックグラウンドプロセスを起動します。モデルの準備が整うまで待った後、ターミナルに制御を戻します。この待機中に Ctrl-C を押すと、クライアントだけが終了し、サービスは動き続けます。フォアグラウンドでログを表示するには `acemusic serve` を使います。そのサービスは Ctrl-C で終了できます。`acemusic service stop` は、どちらのモードのサービスも終了します。

[コマンドリファレンス](../skills/acemusic/references/cli.md) と [サービスガイド](../skills/acemusic/references/service.md) を参照してください。

<a id="models"></a>

## モデル

Apple シリコンでは Flash、ACE-Step 1.0、1.5、YuE2 が同じ MLX 環境を使います。ソースからは `--extra mlx` で導入できます。以下のモデル別 Torch 依存関係は PyTorch 用です。元の重みをそのまま使えるので変換や再取得は不要です。SheetSage2 は専用環境で動作します。

MLX の自動設定では ACE-Step 1.5 の 0.6B LM は 8 ビット、24 GiB 未満では 1.5 を段階的に実行します。4B LM と YuE2 はメモリが 16 GiB 以上なら 8 ビット、それ未満では 4 ビットを使います。メモリの基準は目安です。起動時に `--bits 4`、`--bits 8`、`--bits 16` で指定できます。音声モデルとファイルは変更しません。ACE-Step 1.0 は音楽 LM を使いません。`--backend pytorch` で PyTorch を指定できます。Linux の NVIDIA 環境では空き VRAM が 24 GiB 以上でデバイスや段階読み込みを指定しない場合、1.5 は導入済みの vLLM 環境を自動選択できます。それ以外の PyTorch 環境では Transformers が既定です。内蔵 C++ バックエンドは Flash 専用です。[audio.cpp](AUDIOCPP.md) では他の互換 GGUF モデルも使えます。[モデルの選び方](MODELS.md)をご覧ください。

すべてのバックエンドは、共通のモデルディレクトリを読み込みます。保存済みの設定があればその場所を使い、なければソースのチェックアウトでは `models/`、パッケージ版では `~/.local/share/acemusic/models/` を使います。`--models` で上書きできます。Web ページのフォルダー設定からも変更できます。

モデルの組み合わせと LM の精度を明示的に選ぶには、曲の生成を実行する前にサービスを起動します。

Flash の既定は midpoint 16 ステップです。カバーの採譜にはセットアップで SheetSage2 と MERT を選ぶか、次のコマンドを実行します。

```sh
acemusic download --sheetsage2
acemusic setup --sheetsage2
```

YuE2 は曲全体の生成後に再生できます。メロディーとコード、メロディーのみ、ABC なしの直接生成を選べます。テンポ、調、拍子は説明欄に入力してください。

```sh
acemusic setup --model yue2
acemusic service start --model yue2
```

[YuE2 の重み](https://github.com/multimodal-art-projection/YuE/blob/main/MODEL_LICENSE)には CC BY-NC 4.0 と個人クリエイター向けの追加許諾が適用されます。PyTorch をソースから使う場合は同期コマンドに `--extra yue2` を追加します。専用の PyTorch を導入済みならそのまま使い、必要に応じて tiktoken だけ追加します。SheetSage2 は専用の Python 3.11 環境を使います。

**ACE-Step 1.5（オプション）**

デスクトップの Setup で ACE-Step 1.5 を単独または Flash と一緒にインストールできます。既定は 4B LM、4B（XL）SFT DiT、共有テキストエンコーダー、公式 VAE で、約 18.58 GiB です。

コミュニティ版 [ScragVAE](https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE) は Setup で選べます。CLI では `setup` と `service start` の両方に `--step-vae scragvae` を追加します。両方を別フォルダーに保存でき、設定または `--step-vae official` で公式版に戻せます。

Setup は Hugging Face から選択した重みを取得し、PyTorch では 1.5 の全構成で共用する専用環境を用意します。各環境は uv キャッシュを共有します。手動指定の Python は確認のみで変更しません。PyTorch をソースから使う場合は `--extra step15` を追加します。次のコマンドで容量の確認、インストール、起動ができます。

```sh
acemusic download --model ace-step-1.5 --dry-run --json
acemusic setup --model ace-step-1.5
acemusic service start --model ace-step-1.5
```

小型 LM は `--step-lm 0.6B` です。インストール時には `--step-dit` を繰り返して `turbo`、`sft`、`xl-turbo`、`xl-sft` を選べます。一度に使える DiT は 1 つです。Turbo はガイダンスなしの 8 ステップ、SFT は強度 7 の 50 ステップです。LM の CFG はオフです。長さは 10～600 秒の整数で、空欄の場合は LM が決めます。ABC 楽譜の出力と途中からの再生成には Flash を使います。

カバーを作るにはライブラリの曲を参照曲の欄へドラッグするか、`acemusic run "jazz" --cover song.wav` を実行します。ACE-Step 1.5 は原曲を 5 Hz の音楽コードに変換するため、LM と採譜は不要です。Flash と YuE2 は原曲の ABC 楽譜を使います。楽譜がない場合はセットアップで SheetSage2 を追加して採譜できます。ACE-Step 1.0 はカバーに対応していません。

ACE-Step 1.5 は作成画面でストリーミングを有効にできます。CLI の既定はストリーミングです。一括生成には `--whole-song` を使います。短い曲は一度に届くことがあります。1.5 の `--staged` ではすべての音楽コードを生成してから DiT を読み込みます。

**ACE-Step 1.0（オプション）**

Setup で選択します。設定から追加もできます。約 7.71 GiB の重みを使います。PyTorch の専用環境をソースから導入するには `--extra step15 --extra step10` を追加します。音楽 LM は使わず、テキストエンコーダーと DiT で 10～240 秒の曲を一括生成します。歌詞処理は簡略化され、中国語は声調付きピンインに変換します。

```sh
acemusic download --model ace-step-1.0 --dry-run --json
acemusic setup --model ace-step-1.0
acemusic service start --model ace-step-1.0
```

```sh
acemusic service start --models /path/to/models --backend mlx --bits 4
```

MLX と PyTorch/vLLM では、`--target`、`--drafter`、`--dit`、`--decoder` に個別のパスを指定することもできます。`run` は、そのサービスが読み込んだモデルを使います。互換性のある重み、バックエンドごとの精度、ポート、設定、終了方法については [サービスガイド](../skills/acemusic/references/service.md) を参照してください。`acemusic download` は、このコンピューターの設定で読み込まれるモデルを Hugging Face または ModelScope から取得します。

| ディレクトリ | 内容 |
| --- | --- |
| `lm/` | 言語モデル、そのトークナイザー、ループの重み |
| `drafter/` | 言語モデルを高速化する DSpark ドラフトモデル |
| `dit/` | DiT とそのテキストトークナイザー |
| `decoder/` | オーディオデコーダー |
| `step10/` | ACE-Step 1.0 UMT5, DiT, MusicDCAE, vocoder |
| `step15/` | ACE-Step 1.5 LM, DiT, Qwen3-Embedding, VAE |
| `yue2/`, `yue2/vae/` | YuE2 オーディオモデル、トークナイザー、検証済みの推論コード |
| `sheetsage2/` | オプションの採譜モデルと環境 |
| `gguf/` | C++ バックエンド用に変換したファイル |

Apple siliconでは、MLX が `drafter/` の完全なモデルを使います。NVIDIA では、デフォルトの vLLM 構成は言語モデルだけで曲を生成します。オプションの推測デコードを有効にするには、`acemusic setup --with-drafter` を実行してください。セットアップは、完全なドラフトモデルから音楽用の語彙をローカルで準備し、次回サービスが自動起動するときに、対応する言語モデルで使えるようにします。検証済みのリリースでは、対象の言語モデルの精度に対応する BF16 ドラフトモデルを `drafter/` に用意しています。

## LoRA

実行中のモデルの横にある **LoRA ＋** から Hugging Face のコミュニティを開きます。対応する重みをダウンロードし、サービスを実行するマシン上の `.safetensors` ファイルまたは PEFT フォルダーの絶対パスを貼り付けます。Flash と YuE2 には LM 用、ACE-Step 1.0 と 1.5 には DiT 用を選びます。1.5 はサイズとバージョンも合わせてください。

標準の線形 LoRA を一度に 1 つ使えます。強度は 0 より大きく 2 以下で、初期値は 1 です。読み込みと解除でサービスが再起動し、モデルを切り替えると解除されます。曲には LoRA 名と強度が残ります。再開時は同じ重みと強度に戻してください。

コマンドラインでは `acemusic service start --lora /path/to/style.safetensors --lora-scale 0.75` で起動できます。変更するときもコマンドラインから再起動してください。Flash の C++ バックエンドには Python パッケージ `gguf` も必要です。

## Flash のウォームアップに失敗した場合

モデルの切り替えに失敗すると、前の選択に戻ります。通知または設定でサービスログの場所を確認してください。フォアグラウンドで実行中の場合は端末の出力を確認します。

- **Linux、NVIDIA。** FlashInfer のサンプリング処理をビルドするときに `nvcc fatal: Unknown option '--compress-mode=size'` が出たら、ログのコンパイラのパスを使って `--version` を実行してください。Flash は `FLASHINFER_NVCC`、`CUDA_HOME`、`CUDA_PATH`、`PATH` の順で調べます。判定できない場合は、新しいサービスを起動する前に `VLLM_USE_FLASHINFER_SAMPLER=0` を設定して標準のサンプリングを試せます。明示した設定が優先されます。
- **Windows。** エラーに `libtorchcodec_core5.dll` と `av_channel_layout` が含まれる場合、起動に使った端末で `where.exe ffmpeg` と `where.exe avutil-57.dll` を実行し、パスと `ffmpeg -version` の結果を記録します。複数ある場合は、新しい端末の PATH に互換性のある FFmpeg を一つだけ残して再試行します。元の DLL はそのままにしてください。
