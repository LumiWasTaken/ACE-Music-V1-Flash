# HTTP API

[English](../../../API.md) · [简体中文](../../zh/docs/API.md) · 日本語 · [한국어](../../ko/docs/API.md)

モデルを保持するサービスは、このコンピューター上で HTTP リクエストに応答します。Web ページ、デスクトップアプリ、`acemusic` コマンドは、すべてここで説明する API を使います。そのため、これらの操作は自作のプログラムからも実行できます。

- [基本](#basics)
- [一連の操作例](#a-complete-example)
- [サービスの状態](#service-state)
- [曲を生成する](#make-a-song)
- [曲の進行を追う](#follow-a-song)
- [オーディオを取得する](#get-the-audio)
- [曲を制御する](#control-a-song)
- [楽譜とカバー](#scores-and-covers)
- [ライブラリ](#library)
- [プロンプト](#prompts)
- [設定](#settings)
- [パフォーマンスプロファイル](#performance-profile)
- [エラー](#errors)

<a id="basics"></a>

## 基本

| | |
| --- | --- |
| アドレス | `http://127.0.0.1:23765`。別のプログラムがこのポートを使用している場合は、23784 までの範囲で次の空きポートを使います。使用中のアドレスは `acemusic ps` で確認できます。 |
| 接続範囲 | サービスはこのコンピューターからの接続のみを受け付けます。ログインやキーはありません。別のマシンから使う場合は、SSH トンネルなどでポートを転送してください。 |
| メソッド | `GET` は読み取り、`POST` は変更に使います。それ以外のメソッドは使いません。 |
| ボディ | オーディオ、画像、アップロードを除き、リクエストとレスポンスは UTF-8 の JSON です。フィールドのない `POST` には、`{}` または空のボディを送れます。JSON リクエストの上限は 64 kB です。 |
| 起動 | API からサービスを起動することはできません。`acemusic service start` を実行するか、デスクトップアプリを開いて起動してください。 |

以下の例では `curl` と [`jq`](https://jqlang.github.io/jq/) を使い、アドレスを変数に設定します。

```sh
ACE=http://127.0.0.1:23765
```

<a id="a-complete-example"></a>

## 一連の操作例

曲の生成を開始し、完了を待ってダウンロードします。

```sh
ID=$(curl -s -X POST $ACE/api/sessions \
  -d '{"caption": "Warm jazz piano, brushed drums", "duration": 30, "seed": 7}' | jq -r .id)

until [ "$(curl -s $ACE/api/sessions/$ID | jq -r .status)" = complete ]; do sleep 2; done

curl -s $ACE/api/sessions/$ID/flac -o piano.flac
```

Python で同じ操作を行い、進捗を受け取るたびに表示する例です。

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

## サービスの状態

### `GET /api/identity`

同じポートを使う別のプログラムと、このサービスを識別するための情報を返します。

```json
{"service": "acemusic", "version": "0.1.0"}
```

### `GET /api/info`

サービスが読み込んだモデルや、現在の処理状況を返します。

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

| フィールド | 意味 |
| --- | --- |
| `readiness` | モデルの読み込み中は `warming`、準備完了は `ready`、失敗は `failed` です。プロファイル測定用にサービスを起動し、モデルをまだ読み込んでいない場合は `cold` です。 |
| `busy` | 曲を生成中かどうかを示します。 |
| `current`, `running` | 生成中の最初の曲の ID と、生成中のすべての曲の ID です。 |
| `queued` | 待機中の曲の ID です。 |
| `lm_backend`, `flash_precision` | 言語モデルのランタイムと精度です。 |
| `audio_backend`, `audio_device` | DiT とオーディオデコーダーのランタイムとデバイスです。 |
| `can_initialize` | このサービスで [`/api/model/initialize`](#post-apimodelinitialize) を使用できるかどうかを示します。 |
| `sampling_defaults` | 言語モデルのステージ別サンプリング設定です。リクエストで指定がない場合に使います。 |

`readiness` が `ready` でないときにモデルを必要とするリクエストを送ると、ステータス 503 が返ります。

### `GET /api/startup`

読み込みの経過を返します。モデルごとのエントリには、`name`、`path`、`backend`、`status`（`loading`、`loaded`、`failed`）、実測時間の `seconds`、失敗時の `error` が含まれます。このほか、コンポーネントごとのウォームアップ時間（秒）を示す `warmup`、`hardware`（デバイス、GPU、メモリの総量と空き容量）、`models_root`、`readiness`、これまでの合計時間を示す `seconds` が含まれます。

### `GET /api/launch`

検出したハードウェア、そのハードウェアの推奨設定、今回の起動で適用した設定を返します。

モデルの切り替えに失敗して元の選択に戻った場合、応答に `model_restored: true` が含まれます。任意の `log` フィールドはサービスログのパスです。アダプターの読み込みエラーは `lora_error` に表示されます。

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

サービス起動時のオプション（`models`、`out`、`staged`、`bits`、`backend`、`lm-backend`、…）を文字列で返します。`acemusic service start` はこの情報を読み取り、実行中のサービスが指定したオプションと一致するかを確認します。

### `POST /api/model/wake`

`readiness` が `cold` のときにモデルの読み込みを開始します。`{"accepted": true}` を返します。

<a id="post-apimodelinitialize"></a>

### `POST /api/model/initialize`

`{"weight_bits": 4}` のように指定して、言語モデルを 4、8、16 ビットのいずれかで再読み込みします。MLX バックエンドで、生成中やキュー待ちの曲がない場合に使えます。レスポンスはステータス 202 で、ボディは `/api/info` と同じです。`readiness` が再び `ready` になるまで `/api/info` を取得してください。読み込まれた精度は設定ファイルに `mlx_bits` として保存され、次回の起動でも `--bits` を指定しない限り同じ精度で読み込まれます。

### `POST /api/shutdown`

サービスを停止し、モデルが使うメモリを解放します。レスポンスはステータス 202 で、`{"shutting_down": true}` を返します。その後、サービスは新しい曲の受け付けを停止し、生成中の曲の状態を保存してからモデルのプロセスを終了します。リクエストが受け付けられた時点では、サービスはまだ終了していません。ポートが接続を拒否するようになれば終了しています。

```sh
curl -s -X POST $ACE/api/shutdown
```

<a id="make-a-song"></a>

## 曲を生成する

### `POST /api/sessions`

曲の生成を開始します。必須フィールドは `caption` だけです。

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

`options` には、すべてのデフォルト値を補ったリクエストが返ります。別の曲を生成中の場合、`status` は `queued` になります。`batch` には、このリクエストで生成を開始したすべての曲の ID が入ります。

| フィールド | 型 | 意味 |
| --- | --- | --- |
| `caption` | テキスト | 曲のイメージを指定します。スタイル、楽器、ムード、歌声、テンポなどです。 |
| `lyrics` | テキスト | `[Verse]` などのセクションタグを含む歌詞です。インストゥルメンタルの場合は空にします。 |
| `duration` | 秒 | 目標の長さです。最小値は 0.08 です。600 を超える値は 600 として扱います。省略するとモデルが決定します。 |
| `max_duration` | 秒 | 長さの上限です。より短い `max_duration` を指定すると、`duration` もその値に制限されます。 |
| `seed` | 整数 | サンプリングのシードです。省略した場合や負の値を指定した場合は、サービスがランダムに選び、`options.seed` で返します。 |
| `abc` | ブール値 | `true` にすると、音楽の生成前に楽譜を生成します。 |
| `music` | ブール値 | `false` にすると、楽譜のみを生成し、オーディオは生成しません。 |
| `score` | テキスト | 新たに楽譜を生成する代わりに、生成の基にする ABC 楽譜を指定します。そのテンポ、調、拍子が計画に反映されます。 |
| `score_octaves` | -2〜2 | `score` のボーカル声部をオクターブ単位で移動してから生成します。別の声でカバーするときに使います。`1` で男性の曲を女性が、`-1` でその逆を歌います。曲には移動後の楽譜が保存されます。 |
| `score_semitones` | -12〜12 | `score` 全体を半音単位で移調してから生成します。調号、すべての音符、コード名が一緒に移動します。男性の曲を女性が歌うときは、4 度か 5 度上げる（5 か 7）ことがよくあります。 |
| `bpm`, `keyscale`, `timesignature` | 数値、テキスト、数値 | 計画のテンポ、調（`"B♭ major"`）、1 小節あたりの拍数を上書きします。 |
| `streaming` | ブール値 | Flash の既定は `true` です。ACE-Step 1.5 では `true` でストリーミングを有効にできます。YuE2 と ACE-Step 1.0 は一括生成のみです。 |
| `batch` | 整数 | 生成を開始する曲数です。シードは `seed`、`seed + 1`、…となります。 |
| `concurrency` | 1〜4 | キュー待ちの新しい曲を同時に生成できる数です。デフォルトは 1 です。 |
| `workspace` | テキスト | 曲の保存先となる、ライブラリのワークスペースの ID です。 |
| `sampling` | オブジェクト | 言語モデルのステージ別（`plan`、`abc`、`music`）サンプリング設定です。例は `{"music": {"temperature": 0.9, "top_k": 80}}` です。フィールドは `temperature`、`top_k`、`top_p`、`penalty`、`window` です。 |
| `sampler`, `steps`, `cfg_scale`, `redo`, `score_batch` | | 順に、DiT ソルバー（`ab3`、`euler16`）、ステップ数、ガイダンス、ウィンドウのつなぎ目で再計算するフレーム数、楽譜を更新する間隔（小節数）です。デフォルトは評価に使った設定です。 |

曲の `status` は、次のいずれかです。

| ステータス | 意味 |
| --- | --- |
| `created`, `queued` | 受け付け済みで待機中です。 |
| `running` | 生成中です。 |
| `pausing`, `paused` | 一時停止を要求した状態と、一時停止中の状態です。`resume` で再開できます。 |
| `stopped` | 途中で終了した状態です。生成済みの内容は保持されます。 |
| `complete` | 完了しています。 |
| `failed` | エラーで終了しています。最後の `error` イベントに原因が記録されています。 |

### `GET /api/sessions/{id}`

`batch` を除いた同じオブジェクトを返します。内容は `id`、`status`、`options`、`song`（`title`、`rating`、`workspace`、`cover`）です。

<a id="follow-a-song"></a>

## 曲の進行を追う

### `GET /api/sessions/{id}/events?since=N`

最新の `progress` を取得するには `&progress=1` を追加します。計測値がない場合と完了後は `null` です。`stage` は `first_window`（最初の区間の音楽トークン）、`music`（曲全体の音楽トークン）、`dit`（今回の拡散ステップ）のいずれかです。`current` を `total` で割ると現在の段階の進捗になります。YuE2 の自動長では曲全体の長さが決まるまで `total` は `null` です。進捗はイベント番号に影響しません。

番号 N より後のイベントを一度に最大 256 件と、曲のステータスを返します。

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

最後に取得したイベントの `seq` を `since` に設定してポーリングします。すべてのイベントに `seq`、`event`、`id` が含まれます。生成した曲のイベントには、曲の生成開始からの経過秒数を表す `elapsed` も含まれます。

| `event` | フィールド | 意味 |
| --- | --- | --- |
| `status` | `status` | 曲の状態が変わりました。最初のイベントには `seed`、最後のイベントには `samples` が含まれます。 |
| `metadata` | `metadata` | 計画です。`bpm`、`keyscale`、`timesignature`、`duration`、`language`、`caption` が含まれます。 |
| `abc` | `text` | ここまでに生成した楽譜です。 |
| `abc_final` | `text` | 完成した楽譜です。 |
| `lm_progress` | `stage`, `tokens`, `seconds` | 現在のステージ（`plan`、`abc`、`music`）で、ここまでに生成したトークン数です。毎回、前の値を置き換えます。合計しないでください。 |
| `stage_end` | `stage`, `reason`, `seconds`, `tokens` | ステージが完了しました。 |
| `dit`, `decoder` | `start`, `end`, `seconds` | 1 ウィンドウ分の DiT またはオーディオデコーダーの処理が完了しました。`start` と `end` の単位はフレームで、1 秒あたり 25 フレームです。 |
| `audio` | `start`, `end`, `sample_rate` | `start` から `end` までのサンプルを取得できるようになりました。 |
| `first_pcm` | `samples` | 最初のオーディオが準備できました。 |
| `fork` | `source`, `seed` | この曲は `source` から再生成したものです。 |
| `warning`, `error` | `message` | |

ほかのイベントが返ることもあります。未知のイベントは無視してください。ここまでに生成されたオーディオの長さは、最後の `audio` イベントの `end` を 48000 で割った値です。

<a id="get-the-audio"></a>

## オーディオを取得する

### `GET /api/sessions/{id}/flac`, `/mp3`, `/wav`

曲を 48 kHz ステレオのファイルとして取得します。ラウドネスは −16 LUFS に調整されます。完了した曲のほか、一時停止または停止した曲でも使え、その時点までに生成した内容を取得できます。オーディオがまだない曲にはステータス 400 が返ります。

```sh
curl -s $ACE/api/sessions/$ID/mp3 -o song.mp3
```

### `GET /api/sessions/{id}/pcm?start=S&end=E`

生成中の曲を再生するために、S から E までの生のサンプルデータを取得します。ボディは 32 ビット浮動小数点、リトルエンディアン、ステレオインターリーブ、48 kHz です。1 サンプルフレームあたり 8 バイトです。1 回のリクエストで取得できるのは最大 32 秒（1 536 000 フレーム）で、最後の `audio` イベントの `end` を超える範囲は取得できません。

```sh
curl -s "$ACE/api/sessions/$ID/pcm?start=0&end=480000" -o first-10s.f32
ffplay -f f32le -ar 48000 -ch_layout stereo first-10s.f32
```

`mix=preview`（生成中のデフォルト）は、生成されたオーディオをそのまま返します。`mix=track`（完了後または停止後のデフォルト）は、最終的なラウドネスに調整して返します。

### `GET /api/sessions/{id}/cover`

曲のジャケット画像を取得します。画像を置き換えるには、PNG、JPEG、WebP のいずれかの画像のバイトデータを、対応する `Content-Type` とともに `POST` で送信します。

<a id="control-a-song"></a>

## 曲を制御する

いずれも `{}` を受け取り、曲のオブジェクトを返します。

| リクエスト | 動作 |
| --- | --- |
| `POST /api/sessions/{id}/pause` | 次に安全に中断できる時点で一時停止します。ステータスは `pausing` から `paused` に変わります。 |
| `POST /api/sessions/{id}/resume` | 一時停止中の曲の生成を再開します。 |
| `POST /api/sessions/{id}/stop` | 曲の生成を終了し、生成済みの内容を保持します。 |

### `POST /api/sessions/{id}/retake`

この曲の冒頭を保持し、残りを再生成する新しい曲の生成を開始します。元の曲は残ります。生成中の曲は、先に一時停止または停止してください。

| ボディ | 保持する内容 |
| --- | --- |
| `{"seconds": 30, "seed": 43}` | 冒頭 30 秒のオーディオです。カット位置は、音楽トークン 1 個分の 80 ms 単位で切り捨てます。 |
| `{"abc_prefix": "X:1\n…", "seed": 43}` | 指定した楽譜の冒頭の小節です。 |

新しい曲のオブジェクトを返します。その曲の `fork` イベントには、元の曲と実際のカット位置が示されます。

<a id="scores-and-covers"></a>

## 楽譜とカバー

### `POST /api/sessions/{id}/score`

曲の楽譜を返します。

```json
{"abc": "X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc|", "source": "song", "seconds": 30.0}
```

楽譜付きで生成した曲では、`source` は `song` です。それ以外の場合は SheetSage2 がオーディオを採譜し、レスポンスは `source: "sheetsage2"` になります。楽譜は曲とともに保存されます。曲の生成が完了している必要があります。SheetSage2 がない場合は、ステータス 409 と `{"error": "Install SheetSage2 first", "install": true}` を返します。

<a id="make-a-cover"></a>

### カバーを作成

カバーは、別の曲の楽譜に沿って生成する新しい曲です。

```sh
ABC=$(curl -s -X POST $ACE/api/sessions/$ID/score | jq -r .abc)
curl -s -X POST $ACE/api/sessions -d "$(jq -n --arg abc "$ABC" \
  '{caption: "Jazz trio, brushed drums, gentle vocal", score: $abc, duration: 30}')"
```

元の曲の長さを保つには `duration` にその長さを、歌詞を保つには `lyrics` にその歌詞を指定します。

<a id="get-apicover-and-post-apicoversetup"></a>

### `GET /api/cover` と `POST /api/cover/setup`

`GET /api/cover` は、SheetSage2 のセットアップ状況を `ready`、`folder`、`device`、`error` で返します。`POST /api/cover/setup` に `{"folder": "/path/to/folder"}` を送ると、そのフォルダーに `SheetSage2/`、`MERT-v2-FullSong/`、`.venv/` があるかを確認し、正常に動作すれば設定を保存します。インストール方法は [COVER.md](COVER.md) を参照してください。

<a id="library"></a>

## ライブラリ

### `GET /api/sessions`

ライブラリの曲を 1 ページあたり 20 曲ずつ返します。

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

| パラメーター | 意味 |
| --- | --- |
| `source` | `source=1` を付けると各行に `source` が追加されます。アップロードした音声ではファイル名を含まない `{"upload": true}`、生成曲では `model` と記録済みの `step_lm`、`step_dit`、`step_vae` が返ります。 |
| `q` | 検索するテキストです。 |
| `offset` | スキップする曲数です。`more` が `true` の間は、20 ずつ増やします。 |
| `sort` | `newest`（デフォルト）、`oldest`、`liked` です。 |
| `workspace`, `playlist` | ID で指定したワークスペースまたはプレイリストの曲だけを取得します。 |

### `POST /api/sessions/{id}/song`

ライブラリに登録された曲の情報を変更します。`title`、`rating`（1 は「いいね」、−1 は「低評価」、0 はどちらでもない状態）、`workspace` を変更できます。アップロードした曲では、`caption` と `lyrics` も変更できます。変更後の登録情報を返します。

```sh
curl -s -X POST $ACE/api/sessions/$ID/song -d '{"title": "Evening piano", "rating": 1}'
```

### `POST /api/library/upload`

オーディオファイルをライブラリに追加します。ボディにはファイル自体を送信し、上限は 300 MB です。`X-Filename` でファイル名、`X-Workspace` でワークスペースを指定します。どちらも URL エンコードします。曲名、説明、歌詞はファイルのタグから取得します。

```sh
curl -s -X POST $ACE/api/library/upload -H 'X-Filename: original.flac' --data-binary @original.flac
```

<a id="get-apilibrary-and-post-apilibrary"></a>

### `GET /api/library` と `POST /api/library`

ワークスペースでプロジェクトを分け、プレイリストで曲をまとめます。

```json
{"workspaces": [{"id": "default", "name": ""}],
 "playlists": [{"id": "534613cd7703", "name": "Favourites", "songs": []}]}
```

`POST` は `action` を受け取り、変更後の同じオブジェクトを返します。

| `action` | その他のフィールド |
| --- | --- |
| `create_workspace`, `create_playlist` | `name` |
| `rename_workspace`, `rename_playlist` | `id`, `name` |
| `delete_workspace`, `delete_playlist` | `id` |
| `add_song`, `remove_song` | `id`（プレイリスト）、`song` |
| `delete_song` | `id` — 曲とライブラリ内のファイルを完全に削除し、すべてのプレイリストからも削除します。生成の終了または一時停止を待ってから実行してください。 |

<a id="prompts"></a>

## プロンプト

### `GET /examples.json`

組み込みの 200 件のサンプルを返します。フィールドは `id`、`language`、`family`、`style`、`caption`、`lyrics` です。

<a id="get-apiprompts-and-post-apiprompts"></a>

### `GET /api/prompts` と `POST /api/prompts`

`GET` は、保存したプロンプトを新しい順に並べた `{"prompts": [...]}` を返します。

```json
{"id": "m66160a", "created": 1796208994.1, "name": "Evening", "caption": "Warm jazz piano",
 "lyrics": "", "language": "", "style": ""}
```

| `action` | その他のフィールド | レスポンス |
| --- | --- | --- |
| `save` | `caption`, `lyrics`, `name`, `language`, `style` | 保存したプロンプトを返します。同じ説明と歌詞を再び保存すると、既存のプロンプトを返します。 |
| `update` | `id` と変更するフィールド | プロンプトを返します。 |
| `delete` | `id` | |

<a id="settings"></a>

## 設定

<a id="get-apisettings-and-post-apisettings"></a>

### `GET /api/models/installed`

使用中のモデルフォルダーをローカルで確認します。`flash`、`step10`、`yue2` は利用の可否を示し、`step15` はインストール済みの `[LM, DiT, VAE]` の組み合わせを返します。

### `GET /api/settings` と `POST /api/settings`

`GET` は、使用中のフォルダーを `{"models": DIR, "audio": DIR}` で返します。

`POST` に `{"models": DIR, "audio": DIR}` を送ると、フォルダーの設定を保存し、そのフォルダーを使ってサービスを再起動します。レスポンスはステータス 202 で、`{"restarting": true}` を返します。サービスは選択したモデルに必要なファイルを確認します。曲を生成中の場合、このリクエストは拒否されます。

切り替えるときは現在のフォルダーと保存済みの設定を維持し、`launch.model` に `flash`、`yue2`、`ace-step-1.5`、`ace-step-1.0` のいずれかを指定します。1.5 ではインストール済みの組み合わせを順に `step_lm`、`step_dit`、`step_vae` に指定します。

同じリクエストにオプションの `launch` オブジェクトを含めると、モデルの実行方法も保存できます。GPU に合わせて選ばれる設定を使う場合は `{"mode": "auto"}` を指定します。手動で設定する場合は `{"mode": "manual", …}` に `precision`、`staged`、`low_vram`、`split_vocab`、`decoder_half` の任意の項目を指定します。

どちらのモードでも、`launch.loop_depth` を 1、2、3 のいずれかに設定してコアの通過回数を選べます。デフォルトは 2 です。たとえば `{"mode":"auto","loop_depth":1}` なら、ハードウェアの推奨設定を維持します。保存するとワーカーが再起動し、コアを通過する各回に専用のキャッシュを割り当てます。`GET /api/launch` は、実際に使われる `loop_depth` と、その値の決定元を返します。トンネル経由の場合は、`GET /api/info` が実行中のワーカーの通過回数を返します。起動設定は、接続先の上流サービス上でローカルに管理します。サービスを `--loop-depth` 付きで起動した場合は、その値が最優先となり、次に `ACEMUSIC_LOOP_DEPTH`、保存した設定、デフォルトの順で適用されます。

<a id="get-apidesktop-and-post-apidesktop"></a>

### `GET /api/desktop` と `POST /api/desktop`

`{"close_to_tray": true}` は、デスクトップウィンドウを閉じたときにトレイに格納するかどうかを指定します。この設定を保存してもサービスは再起動しません。

### `GET /api/update` と `POST /api/update`

新しい ACE Music が公開されているかどうか。`GET` はネットワークにアクセスせず、わかっていることを返します。

```json
{"current": "0.1.0", "auto": true, "auto_download": false, "skipped": null, "checked": true,
 "latest": "0.2.0", "available": true, "notes": null,
 "url": "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.2.0", "error": null}
```

このサービスがまだ問い合わせていないとき `checked` は false です。`latest`、`available`、`notes`、`url`、`error` は問い合わせの結果とともに返ります。`POST` は `auto`（起動時の確認。`settings.json` の `check_updates`）、`auto_download`（デスクトップクライアントが見つけたリリースを自分でダウンロードする。`auto_download_updates`、既定はオフ）と `skip`（再表示しないバージョン、または `null`。`skipped_update`）を保存し、`"check": true` を付けるとすぐに問い合わせます。Release の `latest.json`、それがない Release では GitHub の latest-release API を読みます。リクエストにはコンピューターの情報は含まれません。`ACEMUSIC_UPDATE_URL` でテストやミラー用の別のマニフェストを指定できます。

<a id="performance-profile"></a>

## パフォーマンスプロファイル

サービスは、生成中やキュー待ちの曲がないときに、ベンチマークを一度に 1 件ずつ実行します。

| リクエスト | 結果 |
| --- | --- |
| `GET /api/profile/options` | デバイス、バックエンド、インストール済みの精度、同時実行数、選択可能な 10 曲を返します。`defaults` は事前選択された 4 曲を示します。`unavailable` は、起動できない各バックエンドと、そのバックエンドが返した理由の対応を示します。理由には、重みファイルやパッケージの不足などがあります。 |
| `POST /api/profile` `{}` | 4 曲の測定を開始します。`{"full": true}` は設定の組み合わせを一通り測定します。`{"selection": {...}}` は、選択した `samples`、`bits`、`modes`、`concurrency` を 1 つのデバイスで測定します。ステータス 202 とレポート ID を返します。 |
| `GET /api/profile` | 最新のレポート、または `null` を返します。 |
| `GET /api/profile?id=ID` | 曲ごとの処理時間を含むレポートを 1 件返します。ポーリングには `compact=1` を使います。`compare=ID` を付けると、別のレポートとの差分も返します。`id=reference` は、同梱された M5 Max の実測結果です。 |
| `GET /api/profile/history` | 保存したレポートを新しい順に返します。 |
| `GET /api/profile/report.md?id=ID` | レポートを Markdown 形式で返します。 |
| `POST /api/profile/stop` `{"id": ID}` | 安全に中断できる時点で測定を停止し、それまでの測定値を保持します。 |

数値の意味は [PROFILE.md](PROFILE.md) を参照してください。

<a id="errors"></a>

## エラー

エラーレスポンスは、フィールドが 1 つの JSON です。SheetSage2 に関するエラーでは `install` も含まれます。

```json
{"error": "caption is required"}
```

| ステータス | 発生する状況 |
| --- | --- |
| 400 | リクエストが不正な場合、または `POST` で指定した曲が存在しない場合です。 |
| 404 | `GET` で指定した曲が存在しない場合（`{"error": "unknown session or range"}`）、またはパスが API に含まれない場合（HTML ページ）です。 |
| 409 | SheetSage2 が必要で、インストールされていない場合です。 |
| 502 | リクエストの処理中にモデルのプロセスが失敗した場合です。 |
| 503 | モデルの読み込みが続いている場合、またはモデルのプロセスがなくなった場合です。 |

曲の ID は 32 桁の 16 進数です。API には完全な ID を指定します。コマンドで使える短縮形は、コマンド側で完全な ID に解決されます。
