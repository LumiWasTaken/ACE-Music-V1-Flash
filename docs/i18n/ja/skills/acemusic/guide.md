---
name: acemusic
description: ACE Music V1 Flash と `acemusic` コマンドラインを使い、テキストによる説明と任意の歌詞から、ローカルマシン上で曲全体（48 kHz ステレオ、最大 10 分）を生成します。既存の曲のカバー（メロディーとコードを保ち、スタイルと歌声を変更）、指定位置からの再生成、ローカルの曲ライブラリの管理（アップロード、一覧表示、詳細表示、エクスポート、編集）にも対応します。ユーザーが曲やインストゥルメンタルの作成、作曲、生成、カバー、または ACE Music の曲の管理を依頼したときに使います。既存のオーディオファイルの編集（ミキシング、トリミング、エフェクト）、音声やテキスト読み上げは対象外です。
metadata:
  version: "0.3.1"
  repository: https://github.com/ACE-Music/ACE-Music-V1-Flash
---

<a id="ace-music-make-songs-with-the-acemusic-command"></a>

# ACE Music：`acemusic` コマンドで曲を作る

[English](../../../../../skills/acemusic/SKILL.md) · [简体中文](../../../zh/skills/acemusic/guide.md) · 日本語 · [한국어](../../../ko/skills/acemusic/guide.md)

`acemusic` は、`ollama` と同様に音楽モデルを読み込んだまま保持するローカルサービスのクライアントです。`service start` はサービスを明示的にバックグラウンドで起動し、モデルの準備が整うまで待ちます。`run` と `resume` はローカルサービスを自動起動できます。`ps`、`pause`、`stop`、`service stop` がサービスを起動することはありません。組み込みのサンプルはオフラインで使えます。初回起動時にはモデルを読み込みます（数十秒から数分）。結果は標準出力に、進行状況は標準エラー出力に書き出します。`--json` を指定すると、結果を 1 つの JSON として出力します。実行中のエラーでは終了コード 1 で終了し、標準エラー出力に `Error: …` を表示します。引数のエラーでは終了コード 2 で終了します。

<a id="before-the-first-song"></a>

## 最初の曲を作る前に

Python 3.12+ が必要です。対応環境は、Apple silicon Mac（MLX）、NVIDIA または AMD GPU を搭載した Linux、NVIDIA GPU を搭載した Windows（PyTorch と vLLM）、AMD GPU を搭載した Windows（ROCm 版 PyTorch 上で、キャプチャしたグラフを使うランタイム）です。C++ バックエンドや、Transformers が対応する任意のデバイスで使える移植性の高い Transformers ベースライン（`--lm-backend transformers`）も利用できます。モデルファイルは約 13 GB です。カバーの作成には、別途インストールする SheetSage2 も必要です。

1. `acemusic --version` でコマンドを確認します。見つからない場合は、ネイティブ CLI またはデスクトップ版をインストールしてください。Python パッケージだけではコマンドはインストールされません。開発者は `cargo build --release --locked` でビルドできます。リポジトリの README と[サービスのセットアップ](references/service.md)を参照してください。
2. `acemusic ps --json` でサービスとモデルを確認します。`"readiness": "ready"` は曲の生成を開始できる状態、`"running": false` は次の生成時にローカルサービスが起動する状態を示します。読み込みに失敗した場合は、`~/.config/acemusic/service.log` を確認してください。
3. モデルとオーディオのディレクトリは、コマンドラインオプション（`service start --models DIR --out DIR`、またはフォアグラウンドで実行する `serve`）、保存済みの設定、デフォルト値の順に優先されます。ソースをチェックアウトした環境では、デフォルトで `models/` と `outputs/` を使います。パッケージとしてインストールした場合は `~/.local/share/acemusic/` を使います。重みがなければサービスは生成できません。モデルのダウンロードは、現時点ではインストールに含まれていません。

モデルの選択、精度、ポート、起動時の問題、メモリ使用量については、[サービスガイド](references/service.md)を参照してください。`serve` では `--target`、`--drafter`、`--dit`、`--decoder` に個別のパスを指定できます。`run` は、すでに起動しているサービスのモデルを使います。別のサービスを起動する前に、既存のサービスを確認してください。サービスごとにモデルを別々に読み込むためです。このスキルのインストールで提供されるのは手順のみで、CLI や重みは含まれません。

インストールされる `acemusic` 実行ファイルと、その `serve` コマンドは Rust で実装されています。モデル、ハイパーパラメーター、オーディオの計算は引き続き Python が担当します。サービスは記録を JSON/JSONL ファイルに保存し、データベースを必要としません。モデルの選択、Python インタープリターの検出、復旧については、[サービスのセットアップ](references/service.md)を参照してください。このスキルで提供されるのは手順です。プログラムとモデルの依存関係は別途インストールしてください。ネイティブプログラムのビルドには Rust が必要ですが、ビルド済みのクライアントを使う場合は不要です。`acemusic setup` は既存の互換性のある uv を使うか、専用のコピーをインストールし、モデルを読み込まずに共通の Python 環境を準備します。デスクトップ版も同じセットアップコードを使います。初回セットアップにはネットワーク接続が必要です。モデルは別途用意します。セットアップでインストールする環境は NVIDIA CUDA 用なので、AMD GPU では処理を中止し、`ACEMUSIC_PYTHON` を使うよう案内します。そのマシンには、手動で構築した ROCm 環境が必要です（Windows ではリポジトリの README の *Windows での AMD GPU* の節、Linux では ROCm vLLM のコマンドを参照してください）。

<a id="make-a-song"></a>

## 曲を作る

```sh
acemusic run "warm indie folk, fingerpicked acoustic guitar, soft female vocal, 96 BPM" \
  --lyrics-file lyrics.txt --duration 180 -o folk.flac --json
```

- 説明には、スタイル、楽器、ムード、歌声、テンポを指定します。歌詞には `[Verse]`、`[Chorus]`、`[Bridge]` などのセクションタグを使います。インストゥルメンタルの場合は歌詞を省略します。
- `--duration` は目標の長さを秒単位で指定します。600 を超える値は 600 として扱われます。省略するとモデルが長さを決めます。指定した長さより少し早く曲が終わることもあります。
- `-o` は出力ファイルと形式（`.flac`、`.mp3`、`.wav`）を指定します。`-o` を省略して標準出力をリダイレクトすると、オーディオそのものを出力します（`acemusic run "…" > song.flac`）。標準出力がターミナルの場合は、曲名をファイル名にして保存します。
- アイデアが浮かばない場合や、ユーザーがデモを希望する場合は、`acemusic examples` で 200 件のサンプルプロンプトを一覧表示できます（`--language ja`、`--style jazz`）。`acemusic run --example 042 -o demo.flac` でそのうちの 1 つを使えます。説明や歌詞も指定すると、サンプルの説明や歌詞を置き換えます。
- ユーザーが残しておきたいプロンプトは、`acemusic prompt save "description" --lyrics-file words.txt --name "…"` で保存します（Web ページのプロンプトライブラリにも表示されます）。`acemusic examples --mine` で一覧表示し、`acemusic run --example m1a2b3c` で使い、`acemusic prompt rm m1a2b3c` で削除します。
- `--seed N` はサンプリングのシードを指定します。再現性はモデルの重み、バックエンド、精度、同時実行数にも依存します。同時生成したグループでは、各曲を単独で生成したときと同じトークン列は再現されません。`--abc` は音楽の生成前に楽譜（ABC 記譜法）を生成します。
- 曲に楽譜がある場合、オーディオを保存すると、同じ名前の `.abc` ファイルも保存します。別の形式には `--score-format midi` または `--score-format musicxml` を使い、別の保存先には `--score-output FILE` を使います。これらはエクスポート形式を選ぶオプションです。楽譜の生成を依頼する場合は `--abc` も指定してください。MIDI/MusicXML には追加の変換ツールが必要です。[楽譜のエクスポート](references/workflows.md#score-exports)を参照してください。
- `--json` の結果には、`id`、`title`、`seconds`、`file`、`format`、`plan`（モデルが計画したテンポ、調、拍子、長さ）、`seed` が含まれます。後続のコマンドで使うため、`id` を控えておいてください。ID の先頭 8 文字や、曲の正確なタイトルも使えます。
- 楽譜ファイルを保存すると、結果には `score_file` と `score_format` も含まれます。ユーザーにはオーディオと楽譜の両方のパスを伝えてください。曲に楽譜がなければ、楽譜関連のフィールドは追加されません。

生成時間はデバイス、精度、楽譜の有無、レンダリングモードによって変わります。待ち時間を見積もる際は、リポジトリのバックエンドガイドにある実測済みの構成を参考にしてください。

<a id="cover-a-song"></a>

## 曲をカバーする

カバーでは、曲のメロディーとコードを保ち、それ以外を新しく作ります。オーディオを楽譜に変換する SheetSage2 が必要です。`acemusic sheetsage2` で確認してください。未インストールの場合は、コマンドがインストール手順を表示します。ユーザー自身が Hugging Face の 2 つのモデルへのアクセスを申請し、非商用ライセンスに同意する必要があるため、その手順はユーザーに任せてください。

```sh
acemusic run "jazz trio, upright bass, brushed drums, smoky male vocal" --cover original.mp3 -o jazz.flac --json
```

`--cover` には、オーディオファイル（最初にライブラリへアップロードされます）またはライブラリ内の曲を指定します。カバーの長さは元の曲と同じです。歌詞を指定しなければ、元の曲の歌詞を使います。手元にある楽譜に沿って生成するには、代わりに `--score song.abc` を使ってください。

<a id="change-or-reuse-songs"></a>

## 曲を変更・再利用する

| 操作 | コマンド |
| --- | --- |
| ライブラリを一覧表示する | `acemusic list --json`（`--limit 0` ですべて表示） |
| 詳細、計画、歌詞、楽譜を表示する | `acemusic show ID --json`、または `--lyrics`、`--score`、`--caption` |
| 曲の楽譜を取得する（楽譜がなければ採譜する） | `acemusic score ID -o song.abc` |
| MIDI または MusicXML をエクスポートする | `acemusic score ID -o song.mid`、または `-o song.musicxml` |
| 最初の 30 秒を残し、残りを再生成する | `acemusic retake ID --at 30 -o new.flac` |
| オーディオを別の形式で保存し直す | `acemusic export ID -o song.mp3` |
| オーディオファイルをライブラリに追加する | `acemusic upload song.mp3 --json`（タイトルと歌詞はタグから取得します） |
| アップロードした曲の説明や歌詞を書き込む | `acemusic edit ID --description "…" --lyrics-file words.txt` |
| 現在の曲を一時停止・再開・停止する | `acemusic pause`、`acemusic resume ID -o song.flac`、`acemusic stop` |
| サービスの動作状況を確認する | `acemusic ps --json` |
| 選択したバックエンドで 4 曲のベンチマークを実行する | `acemusic profile --json -o report.json` |
| 選択したバックエンドで精度、ストリーミング、AR 同時実行数を比較する | `acemusic profile --full --json` |
| ベンチマークレポートを取得・比較する | `acemusic profile --list` または `acemusic profile --show latest --compare ID --json` |
| M5 Max の実測リファレンスを読む、または完全なレポートをエクスポートする | `acemusic profile --show reference` または `acemusic profile --show latest -o report.md` |
| サービスを終了し、モデルをメモリから解放する | `acemusic service stop --json` |

`--concurrency N`（2–4）を指定しなければ、曲は 1 曲ずつ生成されます。指定すると、キュー内で同時実行数とサンプリング設定が同じ新規の曲をまとめて生成できます（Apple silicon、および Linux GPU 上の vLLM 言語モデルで対応しています）。このオプションは他のリクエストとのグループ化を許可するもので、N 曲を作成するものではありません。それ以外の場合、`run` は順番を待ちます。同時生成中の特定の曲を一時停止または停止するには、曲の ID を指定してください。曲はライブラリに保存され、サービスのアドレス（デフォルトは http://127.0.0.1:23765）にある Web ページにも表示されます。

`stop` は曲の生成を停止し、サービスと読み込み済みのモデルはそのまま保持します。ユーザーがサービスを終了したい場合やモデルのメモリを解放したい場合は、`service stop` を使ってください。対象は `ACEMUSIC_HOST` で選択したサービスです。正常な終了処理を要求し、サービスが応答しなくなるまで待ちます。`run` がターミナルを使用している間は、別のターミナルやエージェント、スクリプトから `pause ID` / `stop ID` を使ってください。Web ページのボタンも同じ曲ごとの HTTP エンドポイントを使います。`run` の実行中に Ctrl-C を押すと、クライアントは終了コード 130 で終了し、その曲の生成を停止します。サービスの終了とタイムアウトについては、[サービスガイド](references/service.md)を参照してください。

スクリプトで結果を扱う場合は、`--json` とともにオーディオの保存先を明示してください。標準出力でバイナリのオーディオと JSON を混在させないでください。結果の扱い、生成済み部分のエクスポート、再開、指定位置からの再生成については、[ワークフロー](references/workflows.md)を参照してください。

<a id="when-something-fails"></a>

## 問題が起きたとき

- `Error: could not reach the ACE Music service`：`ACEMUSIC_HOST` が、`acemusic serve` を実行していない別のマシンを指しています。
- `The service could not load its models`：`~/.config/acemusic/service.log` を確認してください。通常は `models/` フォルダーが見つからないか、メモリが不足しています。
- `A cover needs SheetSage2`：表示された手順に従ってください。インストールはユーザーが行います。
- 他の人が曲を一時停止すると、`run` は終了コード 1 で終了し、`resume` の案内を表示します。曲が停止された場合は、生成済みのオーディオを取り出すための `export` の案内を表示して終了します。

<a id="more"></a>

## 詳細情報

- モデルの選択、サービスのライフサイクル、設定、トラブルシューティング：[references/service.md](references/service.md)
- 生成、カバー、操作、スクリプト出力の仕様：[references/workflows.md](references/workflows.md)
- すべてのコマンドとオプション：[references/cli.md](references/cli.md)
- サービスと直接通信するプログラム向けの、コマンドが使用する HTTP API：[references/http-api.md](references/http-api.md)
