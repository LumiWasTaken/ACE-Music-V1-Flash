// Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
//! The library: song records, workspaces, playlists, uploads and saved prompts.
//! Images and audio are computed by Python; Rust owns records and collection mutations.
use super::{
    App, new_id,
    store::{Job, now},
};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{collections::HashMap, fs};
use unicode_casefold::UnicodeCaseFold;

fn is_combining_or_format(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{0610}'..='\u{061A}'
            | '\u{061C}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06ED}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

fn is_trim_mark(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '\u{061C}'
                | '\u{200B}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

fn short(text: &str, length: usize) -> String {
    let mut out = String::new();
    let mut base_count = 0usize;
    for c in text.chars() {
        if is_combining_or_format(c) {
            if base_count > 0 {
                out.push(c);
            }
        } else {
            if base_count >= length {
                break;
            }
            base_count += 1;
            out.push(c);
        }
    }
    out
}

pub(crate) fn search_fold(text: &str) -> String {
    let mut out = String::new();
    for c in text.case_fold() {
        match c {
            '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06ED}'
            | '\u{0640}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}' => {}
            'أ' | 'إ' | 'آ' | 'ٱ' => out.push('ا'),
            '٠'..='٩' => {
                out.push(char::from_u32('0' as u32 + (c as u32 - '٠' as u32)).unwrap_or(c))
            }
            '۰'..='۹' => {
                out.push(char::from_u32('0' as u32 + (c as u32 - '۰' as u32)).unwrap_or(c))
            }
            _ => out.push(c),
        }
    }
    out
}

fn string(value: &Value) -> &str {
    value.as_str().unwrap_or("")
}

/// Only expose the saved model choices. An upload stores a filename in its
/// options, but the library needs only the fact that it was uploaded.
fn song_source(options: &Value) -> Value {
    if options.get("upload").is_some() {
        return json!({"upload": true});
    }
    let mut source = json!({});
    for key in [
        "model",
        "step_lm",
        "step_dit",
        "step_vae",
        "audiocpp",
        "audio_kind",
    ] {
        if let Some(value) = options[key].as_str() {
            source[key] = json!(value);
        }
    }
    for slot in ["lora", "dit_lora"] {
        if let Some(name) = options[slot]["name"].as_str() {
            source[slot] = json!({"name":name,"scale":options[slot]["scale"]});
        }
    }
    if source["model"].is_null() {
        source["model"] = json!("flash");
    }
    source
}

/// What the library's model filter goes by: the model, or audio.cpp's model by its own name.
/// Uploads have none.
fn model_key(source: &Value) -> Option<String> {
    let own = source["audiocpp"].as_str();
    own.or(source["model"].as_str()).map(String::from)
}

/// Empty values ("", 0, false, null, [], {}) count as absent and fall back to the default.
pub(super) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64() != Some(0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

/// Prompt and song text fields accept any JSON value and store its text form (True, None, 1.5).
/// Keep that conversion here instead of silently turning numbers, booleans or null into "".
pub(super) fn text(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(value) => value.clone(),
        Value::Number(value) => {
            let number = value.to_string();
            if let Some((mantissa, exponent)) = number.split_once('e')
                && let Ok(exponent) = exponent.parse::<i32>()
            {
                format!("{mantissa}e{exponent:+03}")
            } else {
                number
            }
        }
        Value::Array(values) => format!(
            "[{}]",
            values.iter().map(repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!("{}: {}", repr(&json!(key)), repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn repr(value: &Value) -> String {
    let Value::String(value) = value else {
        return text(value);
    };
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut result = String::from(quote);
    for character in value.chars() {
        match character {
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            '\\' => result.push_str("\\\\"),
            value if value == quote => {
                result.push('\\');
                result.push(value);
            }
            value if value.is_control() || (value.is_whitespace() && value != ' ') => {
                let code = value as u32;
                result.push_str(&if code <= 255 {
                    format!("\\x{code:02x}")
                } else if code <= 65535 {
                    format!("\\u{code:04x}")
                } else {
                    format!("\\U{code:08x}")
                });
            }
            value => result.push(value),
        }
    }
    result.push(quote);
    result
}

fn prompt_text(value: &Value) -> String {
    if truthy(value) {
        text(value).trim().to_owned()
    } else {
        String::new()
    }
}

pub fn song(options: &Value, input: &Value) -> Value {
    let mut title = String::new();
    for line in string(&options["lyrics"]).lines() {
        // library.default_title removes only complete [tags], leaving unmatched brackets.
        let mut clean = String::new();
        let mut rest = line;
        while let Some(start) = rest.find('[') {
            let Some(end) = rest[start..].find(']') else {
                break;
            };
            clean.push_str(&rest[..start]);
            rest = &rest[start + end + 1..];
        }
        clean.push_str(rest);
        let trimmed = clean.trim_matches(is_trim_mark);
        if !trimmed.is_empty() {
            title = short(trimmed, 40);
            break;
        }
    }
    if title.is_empty() {
        title = short(
            &string(&options["caption"])
                .trim_matches(is_trim_mark)
                .split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" "),
            40,
        );
    }
    let workspace = if truthy(&input["workspace"]) {
        input["workspace"].clone()
    } else {
        json!("default")
    };
    json!({"title": title, "rating": 0, "workspace": workspace})
}

// Restart restores the saved status but never rebuilds the in-memory queue.
// History and deletion must agree even when there is no checkpoint to open.
fn orphaned(job: &Job) -> bool {
    job.status == "queued" && !job.enqueued
}

impl App {
    /// History: the saved duration, the live status, newest first, paged.
    pub(super) fn history(&self, query: &HashMap<String, String>) -> Result<Value> {
        let get = |name| query.get(name).map(String::as_str).unwrap_or("");
        let offset: usize = if get("offset").is_empty() {
            0
        } else {
            get("offset").parse()?
        };
        let needle = search_fold(get("q").trim());
        // The page also lists drawn pictures and exported films, each by its own time.
        let (media, kind, model) = (get("media") == "1", get("kind"), get("model"));
        let mut models: Vec<Value> = vec![];
        let store = self.store.lock().unwrap();
        let library = store.document(
            "library",
            json!({"workspaces":[{"id":"default","name":""}],"playlists":[]}),
        )?;
        let members = if get("playlist").is_empty() {
            None
        } else {
            Some(
                library["playlists"]
                    .as_array()
                    .context("Invalid playlists")?
                    .iter()
                    .find(|p| p["id"] == get("playlist"))
                    .context("Unknown playlist")?["songs"]
                    .clone(),
            )
        };
        let mut rows = Vec::new();
        for job in store.jobs()? {
            if let Some(checkpoint) = &job.checkpoint
                && !self.root.join(&job.id).join(checkpoint).is_file()
            {
                continue;
            }
            let public_song = job.public()["song"].clone();
            if !get("workspace").is_empty() && public_song["workspace"] != get("workspace") {
                continue;
            }
            if let Some(members) = &members
                && !members
                    .as_array()
                    .context("Invalid playlist")?
                    .contains(&json!(job.id))
            {
                continue;
            }
            if !needle.is_empty()
                && ![
                    &public_song["title"],
                    &job.options["caption"],
                    &job.options["lyrics"],
                    &job.options["seed"],
                    &json!(job.id),
                ]
                .into_iter()
                .chain(job.song.get("comment"))
                .any(|v| {
                    let raw = v
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| v.to_string());
                    search_fold(&raw).contains(&needle)
                })
            {
                continue;
            }
            let mut keep = |row: Value, of: &str, key: Option<String>, name: Value| {
                if !kind.is_empty() && kind != of {
                    return;
                }
                if let Some(key) = &key
                    && !models.iter().any(|known| known["key"] == json!(key))
                {
                    let mut known = if name.is_string() {
                        json!({"name": name})
                    } else {
                        row["source"].clone()
                    };
                    known["key"] = json!(key);
                    models.push(known);
                }
                if model.is_empty() || key.as_deref() == Some(model) {
                    rows.push(row);
                }
            };
            if media {
                let directory = self.root.join(&job.id);
                let song = json!({"id": job.id, "title": public_song["title"], "cover": public_song["cover"]});
                for mut row in super::pictures::drawn(&directory, &job.id) {
                    row["title"] = song["title"].clone();
                    row["song"] = song.clone();
                    let (key, name) = (
                        row["model"].as_str().map(String::from),
                        row["model_name"].clone(),
                    );
                    let kind = if row["media"] == "video" {
                        "video"
                    } else {
                        "image"
                    };
                    keep(row, kind, key, name);
                }
                if let Some((bytes, updated)) = super::visuals::made(&directory) {
                    keep(
                        json!({"media": "video", "title": song["title"], "song": song, "bytes": bytes, "updated": updated}),
                        "video",
                        None,
                        Value::Null,
                    );
                }
            }
            let mut row = public_song;
            row["id"] = json!(job.id);
            row["caption"] = json!(short(
                &string(&job.options["caption"])
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                120
            ));
            row["status"] = json!(job.public_status());
            if orphaned(&job) {
                row["orphaned"] = json!(true);
            }
            row["updated"] = json!(job.updated);
            row["seconds"] = json!(job.saved_samples as f64 / 48000.0);
            row["seed"] = job.options["seed"].clone();
            let source = song_source(&job.options);
            let of = match source["audio_kind"].as_str() {
                Some(of @ ("tts" | "sfx")) => of.to_owned(),
                _ => "music".to_owned(),
            };
            let key = model_key(&source);
            if get("source") == "1" {
                row["source"] = source;
            }
            keep(row, &of, key, Value::Null);
        }
        let sort = get("sort");
        if !matches!(sort, "" | "newest" | "oldest" | "liked") {
            bail!("Invalid history sort");
        }
        rows.sort_by(|a, b| {
            let rating = |v: &Value| v["rating"].as_i64().unwrap_or(0);
            (rating(a) < 0)
                .cmp(&(rating(b) < 0))
                .then_with(|| {
                    if sort == "liked" {
                        rating(b).cmp(&rating(a))
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| {
                    let ordering = a["updated"]
                        .as_f64()
                        .unwrap_or(0.0)
                        .total_cmp(&b["updated"].as_f64().unwrap_or(0.0));
                    if sort == "oldest" {
                        ordering
                    } else {
                        ordering.reverse()
                    }
                })
        });
        let more = rows.len() > offset.saturating_add(20);
        let mut page = json!({"sessions":rows.into_iter().skip(offset).take(20).collect::<Vec<_>>(),"more":more});
        if media {
            page["models"] = json!(models);
        }
        Ok(page)
    }

    pub(super) fn collections(&self, changes: Option<Value>) -> Result<Value> {
        let _admission = self.admission.lock().unwrap();
        let mut store = self.store.lock().unwrap();
        let mut value = store.document(
            "library",
            json!({"workspaces":[{"id":"default","name":""}],"playlists":[]}),
        )?;
        if let Some(data) = changes {
            let action = string(&data["action"]);
            if let Some((verb, noun @ ("workspace" | "playlist"))) = action.split_once('_') {
                let items = value[format!("{noun}s")]
                    .as_array_mut()
                    .context("Invalid collections")?;
                match verb {
                    "create" => {
                        let name = data.get("name").context("'name'")?;
                        let mut item = json!({"id":&new_id()[..12],"name":name});
                        if noun == "playlist" {
                            item["songs"] = json!([]);
                        }
                        items.push(item);
                    }
                    "rename" => {
                        items
                            .iter_mut()
                            .find(|v| v["id"] == data["id"])
                            .context("Unknown collection")?["name"] = data["name"].clone()
                    }
                    "delete" => {
                        items.retain(|v| v["id"] != data["id"] || v["id"] == "default");
                        if noun == "workspace" && data["id"] != "default" {
                            for mut job in store.jobs()? {
                                if job.song["workspace"] == data["id"] {
                                    job.song["workspace"] = json!("default");
                                    store.save(&job, vec![])?;
                                }
                            }
                        }
                    }
                    _ => bail!("Unknown collection action"),
                }
            } else if action == "delete_song" {
                let id = string(&data["id"]);
                let job = store.get(id)?;
                // A finished member can still belong to a group that is draining.
                if !(orphaned(&job)
                    || matches!(
                        job.status.as_str(),
                        "complete" | "stopped" | "failed" | "paused"
                    ))
                    || self.assigned_jobs.lock().unwrap().contains(&job.id)
                {
                    bail!("Wait until the song has finished");
                }
                for playlist in value["playlists"]
                    .as_array_mut()
                    .context("Invalid playlists")?
                {
                    playlist["songs"]
                        .as_array_mut()
                        .context("Invalid playlist")?
                        .retain(|song| song != id);
                }
                self.pictures.forget(id);
                store.delete_song(&job.id, &value)?;
                return Ok(value);
            } else if matches!(action, "add_song" | "remove_song") {
                let playlist = value["playlists"]
                    .as_array_mut()
                    .context("Invalid playlists")?
                    .iter_mut()
                    .find(|p| p["id"] == data["id"])
                    .context("Unknown playlist")?;
                let songs = playlist["songs"]
                    .as_array_mut()
                    .context("Invalid playlist")?;
                songs.retain(|id| id != &data["song"]);
                if action == "add_song" {
                    songs.push(data["song"].clone());
                }
            } else {
                bail!("Unknown library action");
            }
            store.put_document("library", &value)?;
        }
        Ok(value)
    }

    pub(super) fn prompts(&self, changes: Option<Value>) -> Result<Value> {
        let _admission = self.admission.lock().unwrap();
        let store = self.store.lock().unwrap();
        let mut value = store.document("prompts", json!({"prompts":[]}))?;
        // Prompts.mine keeps the newest occurrence of each description/lyrics pair.
        let mut seen = std::collections::HashSet::new();
        value["prompts"]
            .as_array_mut()
            .context("Invalid prompts")?
            .retain(|prompt| {
                seen.insert((
                    string(&prompt["caption"]).to_owned(),
                    string(&prompt["lyrics"]).to_owned(),
                ))
            });
        let Some(data) = changes else {
            return Ok(value);
        };
        let prompts = value["prompts"].as_array_mut().context("Invalid prompts")?;
        let action = string(&data["action"]);
        let fields = ["name", "caption", "lyrics", "language", "style"];
        let result;
        if action == "save" {
            let caption = prompt_text(&data["caption"]);
            if caption.is_empty() {
                bail!("A prompt needs a description");
            }
            if let Some(found) = prompts
                .iter()
                .find(|p| p["caption"] == caption && p["lyrics"] == prompt_text(&data["lyrics"]))
            {
                return Ok(found.clone());
            }
            let mut prompt = json!({"id":format!("m{}",&new_id()[..6]),"created":now()});
            for field in fields {
                prompt[field] = json!(prompt_text(&data[field]));
            }
            if prompt["name"] == "" {
                prompt["name"] = json!(short(
                    &caption
                        .split_whitespace()
                        .take(8)
                        .collect::<Vec<_>>()
                        .join(" "),
                    60
                ));
            }
            result = prompt.clone();
            prompts.insert(0, prompt);
        } else {
            let index = prompts
                .iter()
                .position(|p| p["id"] == data["id"])
                .with_context(|| format!("No saved prompt {}", text(&data["id"])))?;
            if action == "delete" {
                result = prompts.remove(index);
            } else if action == "update" {
                for field in fields {
                    if data.get(field).is_some() {
                        prompts[index][field] = json!(text(&data[field]).trim());
                    }
                }
                result = prompts[index].clone();
            } else {
                bail!("Unknown prompt action {action}");
            }
        }
        store.put_document("prompts", &value)?;
        Ok(result)
    }

    /// Give a song a picture of the user's as its cover, or with `None` the drawn one back.
    /// Give a song its own cover, or its drawn one back. `drawn` names the picture it is.
    pub(super) fn set_cover(
        &self,
        id: &str,
        picture: Option<(&str, &[u8])>,
        drawn: Option<&str>,
    ) -> Result<()> {
        let _admission = self.admission.lock().unwrap();
        let mut store = self.store.lock().unwrap();
        let mut job = store.get(id)?;
        job.song["cover_upload"] = match picture {
            Some((extension, bytes)) => {
                let filename = format!("cover-upload.{extension}");
                fs::write(self.root.join(id).join(&filename), bytes)?;
                json!(filename)
            }
            None => Value::Null,
        };
        job.song["cover_picture"] = json!(drawn);
        job.song["cover_version"] = json!(job.song["cover_version"].as_u64().unwrap_or(0) + 1);
        store.save(&job, vec![])
    }

    pub(super) fn update_song(&self, id: &str, data: Value) -> Result<Value> {
        let _admission = self.admission.lock().unwrap();
        let describe = data.get("caption").is_some() || data.get("lyrics").is_some();
        if describe {
            self.get_session(id)?;
        }
        let mut store = self.store.lock().unwrap();
        let mut job = store.get(id)?;
        if describe {
            if job.options.get("upload").is_none() {
                bail!("Only an uploaded song's description and lyrics can be changed");
            }
            for key in ["caption", "lyrics"] {
                if data.get(key).is_some() {
                    job.options[key] = json!(text(&data[key]).trim());
                }
            }
            if string(&job.options["caption"]).is_empty() {
                bail!("caption is required");
            }
            // Describing a song saves it, so it also moves up in the history.
            job.updated = now();
        }
        for key in ["title", "rating", "workspace"] {
            if data.get(key).is_some() {
                job.song[key] = data[key].clone();
            }
        }
        // The listener's own note on a song; an empty one removes it.
        if let Some(comment) = data.get("comment") {
            let comment = match comment {
                Value::Null => String::new(),
                value => text(value).trim().to_string(),
            };
            if comment.chars().count() > 4000 {
                bail!("A comment must fit 4000 characters");
            }
            if let Some(song) = job.song.as_object_mut() {
                if comment.is_empty() {
                    song.remove("comment");
                } else {
                    song.insert("comment".into(), json!(comment));
                }
            }
        }
        store.save(&job, vec![])?;
        let finished = self.root.join(id).join("cover-3.png").is_file();
        Ok(job.public_with_cover(finished)["song"].clone())
    }

    /// A new library song from a Studio mix of `source`'s tracks. It keeps the source's
    /// description and lyrics, and `song.studio.from` names the song it was made from.
    pub(super) fn save_version(&self, source: &str, title: &str, mix: Value) -> Result<Value> {
        let original = self.store.lock().unwrap().get(source)?;
        let id = new_id();
        let directory = self.root.join(&id);
        fs::create_dir_all(&directory)?;
        let names: Vec<Value> = mix["tracks"]
            .as_array()
            .map(|tracks| {
                tracks
                    .iter()
                    .map(|t| json!({"name": t["name"], "volume": t["volume"]}))
                    .collect()
            })
            .unwrap_or_default();
        let made = self.engine().call(
            "mixdown",
            json!({"id": source, "target": id, "tracks": mix["tracks"], "samples": mix["samples"]}),
        );
        let made = match made {
            Ok(made) => made,
            Err(error) => {
                let _ = fs::remove_dir_all(&directory);
                return Err(error);
            }
        };
        let samples = made["samples"].as_u64().context("Missing audio length")?;
        let mut options = original.options.clone();
        if let Some(map) = options.as_object_mut() {
            map.remove("upload");
        }
        let mut song = original.song.clone();
        song["title"] = json!(title);
        song["studio"] = json!({"from": source, "tracks": names});
        song["rating"] = Value::Null;
        // The chosen cover comes along as a file of the version's own.
        song["cover_picture"] = Value::Null;
        if let Some(cover) = original.song["cover_upload"].as_str()
            && fs::copy(self.root.join(source).join(cover), directory.join(cover)).is_err()
        {
            song["cover_upload"] = Value::Null;
        }
        let job = Job {
            id,
            status: "complete".into(),
            saved_status: "complete".into(),
            enqueued: false,
            loaded: true,
            options: options.clone(),
            input: options,
            parameter_contract: json!({"schema":"studio"}),
            song,
            attempt: String::new(),
            checkpoint: None,
            samples,
            saved_samples: samples,
            group_key: String::new(),
            capacity: 1,
            updated: now(),
            elapsed: 0.0,
            intent: None,
            engine_seq: 0,
            reserved: false,
        };
        self.store.lock().unwrap().save(
            &job,
            vec![json!({"event":"audio","start":0,"end":samples,"sample_rate":48000,"retained":true}),
                 json!({"event":"status","status":"complete","samples":samples})],
        )?;
        Ok(job.public())
    }

    /// Save an uploaded song's latents and music tokens as its checkpoint.
    pub(super) fn encode(&self, job: &Job) -> Result<Value> {
        self.require_ready()?;
        if job.options.get("upload").is_none() {
            bail!("Only an uploaded song needs to be encoded");
        }
        if self.info.lock().unwrap()["model"]
            .as_str()
            .is_some_and(|model| model != "flash")
        {
            bail!("The audio encoder requires Flash");
        }
        let result = self.engine().call(
            "encode",
            json!({
                "id": job.id, "attempt": new_id(), "options": job.options,
                "samples": job.saved_samples,
            }),
        )?;
        let file = result["checkpoint"]
            .as_str()
            .context("Missing encoder checkpoint")?;
        let mut store = self.store.lock().unwrap();
        // The song can have been renamed or described while the encoder ran.
        let mut latest = store.get(&job.id)?;
        let previous = latest.checkpoint.replace(file.into());
        store.save(&latest, vec![])?;
        if let Some(previous) = previous.filter(|name| name != file) {
            let _ = fs::remove_file(self.root.join(&job.id).join(previous));
        }
        Ok(result)
    }

    pub(super) fn upload(&self, name: &str, workspace: &str, bytes: &[u8]) -> Result<Value> {
        let id = new_id();
        let directory = self.root.join(&id);
        fs::create_dir_all(&directory)?;
        fs::write(directory.join("upload"), bytes)?;
        let decoded = self.engine().call("upload", json!({"id":id,"name":name}))?;
        fs::remove_file(directory.join("upload"))?;
        let options = decoded["options"].clone();
        let mut song = song(&options, &json!({"workspace":workspace}));
        song["title"] = decoded["title"].clone();
        let job = Job {
            id,
            status: "complete".into(),
            saved_status: "complete".into(),
            enqueued: false,
            loaded: true,
            options: options.clone(),
            input: options,
            parameter_contract: json!({"schema":"upload"}),
            song,
            attempt: String::new(),
            checkpoint: None,
            samples: decoded["samples"]
                .as_u64()
                .context("Missing audio length")?,
            saved_samples: decoded["samples"]
                .as_u64()
                .context("Missing audio length")?,
            group_key: String::new(),
            capacity: 1,
            updated: now(),
            elapsed: 0.0,
            intent: None,
            engine_seq: 0,
            reserved: false,
        };
        self.store.lock().unwrap().save(
            &job,
            vec![json!({"event":"audio","start":0,"end":job.samples,"sample_rate":48000,"retained":true}),
                 json!({"event":"status","status":"complete","samples":job.samples})],
        )?;
        Ok(job.public())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_source_keeps_only_saved_model_choices() {
        let upload = json!({"upload": "private.wav", "seed": 42, "model": "flash"});
        assert_eq!(song_source(&upload), json!({"upload": true}));
        assert_eq!(song_source(&json!({"seed": 42})), json!({"model": "flash"}));
        for model in ["yue2", "ace-step-1.0"] {
            assert_eq!(
                song_source(&json!({"model": model, "lyrics": "private"})),
                json!({"model": model})
            );
        }
        let recipe = json!({
            "model": "ace-step-1.5", "step_lm": "4B", "step_dit": "xl-sft", "step_vae": "official"
        });
        let mut cover = recipe.clone();
        cover["reference_id"] = json!("uploaded-song");
        assert_eq!(song_source(&cover), recipe);
    }
}

#[cfg(test)]
mod unicode_tests {
    use super::*;

    #[test]
    fn bom_and_bidi_wrapped_section_tags_do_not_become_invisible_titles() {
        let s = song(
            &json!({
                "caption": "عود عربي وإيقاع شرقي",
                "lyrics": "\u{feff}[Verse 1]\n\u{200f}[مقطع ١]\u{200f}\nأَشْرَقَ النُّورُ فِي المَدِينَة"
            }),
            &json!({}),
        );
        assert_eq!(s["title"], "أَشْرَقَ النُّورُ فِي المَدِينَة");
    }

    #[test]
    fn arabic_harakat_do_not_reduce_base_letter_title_budget() {
        let vowelled = "أَشْرَقَ النُّورُ فِي المَدِينَةِ القَدِيمَةِ عِنْدَ الفَجْرِ البَاكِرِ";
        let truncated = short(vowelled, 15);
        let base_count = truncated
            .chars()
            .filter(|c| !is_combining_or_format(*c))
            .count();
        assert_eq!(base_count, 15);
        assert!(truncated.starts_with("أَشْرَقَ النُّورُ"));
    }

    #[test]
    fn search_fold_matches_unvowelled_arabic_and_eastern_numerals() {
        assert_eq!(
            search_fold("أَشْرَقَ النُّورُ — مَقْطَع ١٢"),
            search_fold("اشرق النور — مقطع 12")
        );
        assert_eq!(search_fold("Straße"), search_fold("STRASSE"));
    }
}
