<p align="center"><img src="../../images/flash-logo.jpg" alt="ACE Music v1 Flash" width="160"></p>
<h1 align="center">ACE Music V1 Flash</h1>
<h3 align="center">Loop Is All You Need for SOTA Music Generation</h3>
<p align="center">
    <a href="https://acemusic.ai"><img src="https://img.shields.io/badge/ACE%20Music-acemusic.ai-111111" alt="ACE Music"></a>
    <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
    <a href="https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Space"></a>
    <a href="https://modelscope.cn/models/acemusic/ACE-Music-V1-Flash"><img src="https://img.shields.io/badge/ModelScope-model-624AFF?logo=modelscope&logoColor=white" alt="ModelScope"></a>
    <a href="https://acemusic.ai/acemusic-v1-flash/"><img src="https://img.shields.io/badge/Project-page-2EA44F" alt="プロジェクトページ"></a>
    <a href="https://discord.gg/PeWDxrkdj7"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

[English](../../../README.md) · [简体中文](../zh/README.md) · 日本語 · [한국어](../ko/README.md)

**ACE Music v1 Flash** は、ACE Music v1 をローカル推論専用に学習したモデルです。ACE Music v1 は [AA](https://artificialanalysis.ai/music/leaderboard/vocals) で 1 位にランクされています。Flash は高速な推論に加え、[WSB](https://huggingface.co/datasets/m-a-p/WildSongBench) と [ASB](docs/RESULTS.md#ace-song-bench-asb) で比較した重み公開モデルの中で、曲の品質とプロンプトへの忠実度の両方で最高点を記録しています。[Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) を [**ループ型 Transformer**](https://arxiv.org/abs/2610.23036) に改変したモデルを基盤とし、手元のコンピューターで、再生にかかる時間より短い時間で曲全体をストリーミング生成します。オープンソースで無料、ローカル実行を第一に考えています。インストールせずに試すには、オンラインの [acemusic.ai](https://acemusic.ai/acemusic-v1-flash/) をご利用ください。

<p align="center">
  <a href="docs/MODELS.md"><b>モデル</b></a> ·
  <a href="#install"><b>インストール</b></a> ·
  <a href="#evaluation"><b>評価</b></a> ·
  <a href="#architecture"><b>アーキテクチャ</b></a> ·
  <a href="#docs"><b>ドキュメント</b></a>
</p>

<p align="center">
  <img src="../../images/overview.png" alt="11 システムの WildSongBench 総合指数と最初のオーディオまでの時間。Flash が最も速く、Mureka 9 以外のシステムはすべてより遅く、スコアも低くなっています" width="56%">
  <a href="https://artificialanalysis.ai/music/leaderboard/vocals"><img src="../../images/aa-vocal-leaderboard.png" alt="2026 年 12 月 3 日の Artificial Analysis ボーカル部門ランキング。ホスト版 ACE Music v1 が Elo 1158 で 1 位です" width="41%"></a>
</p>

<p align="center">
  <img src="../../images/app-page.gif" alt="Flash で説明と歌詞から曲を作り、テンポを変えて楽譜を確認し、MP3 で保存する" width="100%">
</p>

<p align="center"><a href="docs/APP.md#make-a-song">Flash で曲を作る</a> · <a href="docs/APP.md#the-score">楽譜を編集する</a> · <a href="docs/APP.md#cover-a-song">曲をカバーする</a></p>

<a id="models"></a>

デスクトップアプリでは、同じ画面で[楽曲・音声・効果音のモデル](docs/MODELS.md)を使えます。

### Flash の主な機能

- 🎤 **1 つのプロンプトから曲全体を生成できます。** 曲の説明と任意の歌詞から、最大 10 分の 48 kHz ステレオで、30 言語の歌唱曲やインストゥルメンタルを生成します。
- ⚡ **生成しながら聴けます。** RTX 5090 では 4.4 秒、M5 Max では 10.7 秒で最初のオーディオが出力されます。3 分 40 秒の曲が 55 秒で完成します。
- 💻 **手元のハードウェアで動かせます。** Apple silicon、NVIDIA、AMD、Vulkan、CPU に対応し、メモリ 8 GB のノート PC 用 GPU でも動作します。
- 🎼 **楽譜を自由に編集できます。** Flash は最初にメロディーとコードを ABC 記譜法で書き出し、編集した内容に沿って曲を生成できます。用意した曲のカバーも作れます。歌声だけをオクターブ単位で移動したり、楽譜全体を移調したりできます。
- 🎛️ **Plan · JSON** 音声を生成する前にプランを確認し、説明、言語、テンポ、調、拍子、長さを編集できます。生成設定は JSON で保存し、再利用できます。
- 🧰 **1 つのプログラムであらゆる用途に対応します。** `acemusic` は、デスクトップアプリ、Web ページ、コマンドライン、HTTP API 付きのバックグラウンドサービス、エージェントスキルを兼ねています。

<a id="install"></a>

## インストール

**アプリをダウンロードします。** [最新リリース](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest) にインストーラーがあります。macOS 用は `.dmg`、Windows 用はセットアップ用の `.exe` または `.msi`、Linux 用は `.deb`、`.rpm`、`.AppImage` です。初回起動時に、GPU に合った構成を自動で選択し、モデルをダウンロードします。最新版を直接ダウンロード：[macOS（Apple シリコン）](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-macOS-arm64.dmg) · [Windows](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Windows-x64-setup.exe) · [Linux AppImage](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/ACE-Music-Linux-x86_64.AppImage)。以降はアプリが自動でアップデートします。

**macOS で初めて開くとき**

1. `.dmg` を開き、**ACE Music** を「アプリケーション」フォルダにドラッグして、そこから開きます。
2. macOS がアプリを検証できないと表示されたら、入手元が信頼できることを確認してください。「システム設定」→「プライバシーとセキュリティ」で下にスクロールし、「このまま開く」をクリックします。macOS 14 では、Finder で **ACE Music** を右クリックして「開く」を選ぶこともできます。

アプリが「壊れている」と表示された場合は、そのアプリを削除し、上記の公式リリースページから再度ダウンロードしてください。[Apple の説明](https://support.apple.com/ja-jp/102445)

**ターミナルからもインストールできます。** 1 行のコマンドで、プログラム、Python 環境、GPU に合ったモデルをインストールします。

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh    # macOS (Apple silicon), Linux (x86-64)
```

```powershell
irm https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.ps1 | iex         # Windows
```

続いて、200 件の組み込みサンプルのいずれか、または自分で書いた説明から曲を作ります。サンプルの一覧は `acemusic examples` で確認できます。

```sh
acemusic run --example 009 -o duet.flac
acemusic run "your description of the song" --lyrics-file lyrics.txt -o song.flac
```

初回の実行でバックグラウンドサービスが起動します。http://127.0.0.1:23765 を開くと Web ページを利用できます。生成された部分から順に曲を再生し、楽譜を表示して、すべてのバージョンを保存します。

📖 **[インストールガイド](docs/INSTALL.md)**：マシンごとの要件（ディスク容量は約 13 GB、GPU メモリは 8 GB 以上）、すべてのバックエンドと精度、ソースからのインストールを説明しています。

<a id="evaluation"></a>

## 評価

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/quality-dark.svg">
    <img src="../../images/quality-light.svg" alt="重み公開モデル 10 種の WildSongBench における SongBench 平均。Flash が 6.582 で最高、次いで YuE2 が 6.494 です" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../images/control-dark.svg">
    <img src="../../images/control-light.svg" alt="重み公開モデル 10 種の WildSongBench における Q3O プロンプト忠実度。Flash が 4.791 で最高、次いで YuE2 が 4.682 です" width="49%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/speed-dark.svg">
  <img src="../../images/speed-light.svg" alt="11 台のマシンでの最初のオーディオが出るまでの時間と RTF（実時間係数）。すべてのマシンで再生時間より短い時間で生成できます" width="100%">
</picture>

- **品質。** YuE2 論文で使われているベンチマーク WildSongBench で、Flash は重み公開モデルの中で最高の SongBench スコア 6.582 を記録し、YuE2 の 6.494 を上回っています。
- **制御。** Flash はプロンプトへの忠実度も最も高く、Q3O で 4.791 を記録しています。Q3O は、曲が説明にどれほど合っているかを Qwen3-Omni で評価する指標です。YuE2 論文の表に掲載されたシステムでは、ホスト型も公開型も、このスコアを上回っていません。
- **速度。** 測定したすべてのマシンで、再生時間より短い時間で曲を生成できます。生成速度は、RTX 5090 では再生速度の 8 倍、16 GB の Radeon では 1.2 倍です。

[評価結果](docs/RESULTS.md) には、YuE2 論文の全行を含むすべての表を掲載しています。[結果の再現方法](docs/REPRODUCE.md) には、プロンプト、シード、評価器を記載しています。

<a id="architecture"></a>

## アーキテクチャ

**ループ型 Transformer。** 言語モデルは Qwen3.5 2B をベースに、24 層を 32 層として使います。中央の 8 層をコアとし、デフォルトではトークンごとに 2 回通過します。同じ重みで、通過回数を 1 回、2 回、3 回から選べます。各通過の前に、小さな再帰処理によって、コアがこれから読み込む情報に前回の通過から保持している状態を混ぜ合わせます。これにより、2 回目のパスで 1 回目の結果を洗練させます。Flash は小さなモデルの重みとメモリ使用量で、大きなモデルに相当する深さの処理を行えるため、ノート PC でも動作します。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/loop-dark.svg">
  <img src="../../images/loop-light.svg" alt="1 つのトークンが入口の 8 層、コアの 8 層を 2 回、出口の 8 層を通過します" width="100%">
</picture>

<p align="center"><sub>1 つのトークン（点）が、入口の 8 層、コアの 8 層を 2 回（オレンジ色）、出口の 8 層を通過します。</sub></p>

**コアの通過回数。** デフォルトは 2 回です。重みは 3 つの深さすべてで学習しています。WildSongBench の平均は、1 回、2 回、3 回でそれぞれ 6.463、6.484、6.509 です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/second-pass-dark.svg">
  <img src="../../images/second-pass-light.svg" alt="1 回、2 回、3 回通過した場合の WildSongBench の結果。SongBench 平均は 6.463、6.484、6.509、Q3O は 4.787、4.741、4.756、SongBench の音楽性は 5.629、5.658、5.677 です" width="100%">
</picture>

<p align="center"><sub>同じ重みとデコーダーを使用し、楽譜付きの 192 件のプロンプトから、プロンプトごとに 2 つの候補を生成しています。<a href="docs/RESULTS.md#passes-through-the-core">すべての指標</a>。</sub></p>

**プロンプトからオーディオへ。** 3 つのモデルが順に動作し、曲の生成中からオーディオをストリーミングで出力します。

- **ループ型言語モデル**が計画を書き、必要に応じて ABC 記譜法で楽譜を書いた後、毎秒 25 個の音楽トークンを生成します。
- **DSpark** はドラフトモデルで、一度に複数のトークンを提案します。言語モデルは、自身がサンプリングした場合と一致するトークンを採用します。
- **2B DiT と畳み込みデコーダー**が、30.72 秒のウィンドウ単位でトークンをオーディオに変換します。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/pipeline-dark.svg">
  <img src="../../images/pipeline-light.svg" alt="説明と歌詞が言語モデル、DiT、オーディオデコーダーを順に通ります。ストリーミングのウィンドウは互いに重なっています" width="100%">
</picture>

<p align="center"><sub>オレンジ色は言語モデルとその出力、青色は DiT とオーディオデコーダーです。下段はストリーミングのウィンドウです。水色の部分を再レンダリングして、各ウィンドウを直前のウィンドウにつなげます。</sub></p>

詳しくは [仕組み](docs/HOW_IT_WORKS.md) をご覧ください。

<a id="usage"></a>

## 使い方

| コマンド | 機能 |
| --- | --- |
| `acemusic run DESCRIPTION` | 曲を生成します。`--lyrics-file`、`--duration`、`--seed`、`--abc`（先に楽譜を生成）、`--cover SONG_OR_FILE`、`-o FILE` |
| `acemusic examples` | 30 言語、200 件のプロンプト例を表示します。`run --example ID` で使用できます |
| `acemusic list` / `show SONG` | ライブラリの一覧と、1 曲の計画、歌詞、楽譜を表示します |
| `acemusic retake SONG --at 30` | 最初の 30 秒を残して、残りを生成し直します |
| `acemusic export SONG -o song.mp3` | 曲を FLAC、MP3、WAV 形式で保存します |
| `acemusic service start` / `stop` | バックグラウンドでモデルを読み込むか、解放します |
| `acemusic profile` | このコンピューターのベンチマークを実行します |

コーディングエージェントは、同梱のスキル [skills/acemusic](skills/acemusic/guide.md) を通じて `acemusic` をインストールして操作できます。

```sh
npx skills add ACE-Music/ACE-Music-V1-Flash
```

Claude Code では、`/plugin marketplace add ACE-Music/ACE-Music-V1-Flash`、続いて `/plugin install acemusic@acemusic` を実行します。Gemini では、`gemini skills install https://github.com/ACE-Music/ACE-Music-V1-Flash.git --path skills/acemusic` を実行します。

<a id="docs"></a>

## ドキュメント

| ドキュメント | 内容 |
| --- | --- |
| [インストールとモデル](docs/INSTALL.md) | 各種マシンと精度、8 GB モード、ソースからのインストール、モデルの保存先 |
| [オプションの audio.cpp バックエンド](docs/AUDIOCPP.md) | 音楽、読み上げ、効果音用の GGUF モデルとバージョンの切り替え |
| [Moore Threads GPU](docs/MUSA.md) | MUSA 環境を手動で準備する方法：PyTorch、vLLM、MATE、およびこのカードで使える精度 |
| [コマンドライン](docs/CLI.md) と [コマンドリファレンス](skills/acemusic/references/cli.md) | タスク別の全コマンドと、すべてのオプション |
| [アプリガイド](docs/APP.md) と [デスクトップクライアント](docs/desktop.md) | Web ページとデスクトップアプリでの曲の作成、編集、カバー、ライブラリ、設定 |
| [HTTP API](docs/API.md) | サービスが受け付けるすべてのリクエストと使用例 |
| [カバー](docs/COVER.md) | 原曲の音声または ABC 楽譜を使ったカバー |
| [プロンプトの書き方（英語）](../../PROMPTING.md) | 説明文と歌詞の書き方、およびそれより優先される設定 |
| [仕組み](docs/HOW_IT_WORKS.md) | 3 つのモデル、ループ型 Transformer、ストリーミング |
| [評価結果](docs/RESULTS.md) と [再現方法](docs/REPRODUCE.md) | 品質と速度に関するすべての表、YuE2 論文の各行、プロンプト、シード、評価器 |
| [マシンのベンチマーク](docs/PROFILE.md) | `acemusic profile` と結果の読み方 |
| [Hygon DCU](docs/HYGON_DCU.md) | DTK 環境を手動で準備する方法：PyTorch、Triton、vLLM、およびこのカードで使える精度 |
| [開発](docs/DEVELOPMENT.md) | ソースからのビルド、フォルダー構成、テスト、内部インターフェース |
| [謝辞とサードパーティコード](docs/ACKNOWLEDGEMENTS.md) | このモデルの基盤となった研究や技術と、同梱コードのライセンス |

<a id="license"></a>

## ライセンス

このリポジトリのソースコードは [Apache License 2.0](../../../LICENSE) でライセンスされています。Flash の重みは [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) に基づいて公開されています。サードパーティのコンポーネントにはそれぞれのライセンスが適用され、[謝辞とサードパーティコード](docs/ACKNOWLEDGEMENTS.md) に一覧を掲載しています。 [モデルパッケージとライセンス](../../catalog/models.md)

<a id="citation"></a>

## 引用

研究や開発などで Flash が役立った場合は、以下を引用してください。

```BibTeX
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```

Flash は、ループ型 Transformer、Qwen3.5、DSpark、YuE2、εar-VAE2、SheetSage2、ACE-Step 1.5 などを基盤としています。[謝辞とサードパーティコード](docs/ACKNOWLEDGEMENTS.md) をご覧ください。

## スター数の推移

<a href="https://www.star-history.com/?repos=ace-music%2Face-music-v1-flash&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
   <img alt="スター数の推移" src="https://api.star-history.com/chart?repos=ace-music/ace-music-v1-flash&type=date&legend=top-left" />
 </picture>
</a>
