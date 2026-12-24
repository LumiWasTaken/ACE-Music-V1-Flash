// Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
//! HTTP compatibility adapter. Blocking storage/model work never blocks Tokio's IO threads.
use super::{
    App, new_id, saved_settings, valid_id,
    web_files::{page_version, static_file},
    write_settings,
};
use anyhow::{Context, Result, bail};
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};
use tokio_util::io::ReaderStream;

pub(super) struct Reply {
    pub(super) status: u16,
    pub(super) media: String,
    pub(super) body: Vec<u8>,
    pub(super) file: Option<PathBuf>,
    pub(super) remove: bool,
    pub(super) download: Option<String>,
}
impl Reply {
    /// Preserve BaseHTTPRequestHandler.send_error for routes outside the JSON API.
    pub(super) fn http_error(status: u16) -> Self {
        let (message, explanation) = match status {
            413 => ("Request Entity Too Large", "Entity is too large"),
            _ => ("Not Found", "Nothing matches the given URI"),
        };
        let body = format!(
            "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: {status}</p>\n        <p>Message: {message}.</p>\n        <p>Error code explanation: {status} - {explanation}.</p>\n    </body>\n</html>\n"
        );
        Self {
            status,
            media: "text/html;charset=utf-8".into(),
            body: body.into_bytes(),
            file: None,
            remove: false,
            download: None,
        }
    }

    pub(super) fn json(value: Value) -> Result<Self> {
        Ok(Self {
            status: 200,
            media: "application/json; charset=utf-8".into(),
            body: serde_json::to_vec(&value)?,
            file: None,
            remove: false,
            download: None,
        })
    }
    pub(super) fn file(path: PathBuf, media: &str, remove: bool) -> Self {
        Self {
            status: 200,
            media: media.into(),
            body: vec![],
            file: Some(path),
            remove,
            download: None,
        }
    }
    pub(super) async fn response(self) -> Response {
        let mut length = self.body.len() as u64;
        let body = if let Some(path) = self.file {
            match tokio::fs::File::open(&path).await {
                Ok(file) => {
                    if let Ok(metadata) = file.metadata().await {
                        length = metadata.len();
                    }
                    // Unix keeps an open export readable after unlink, including disconnected clients.
                    if self.remove {
                        let _ = tokio::fs::remove_file(path).await;
                    }
                    Body::from_stream(ReaderStream::new(file))
                }
                Err(error) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response();
                }
            }
        } else {
            Body::from(self.body)
        };
        let mut response = Response::builder()
            .status(self.status)
            .header("Content-Type", self.media)
            .header("Content-Length", length)
            .header("Cache-Control", "no-store")
            .header("X-Page-Version", page_version());
        if let Some(download) = self.download {
            response = response.header("Content-Disposition", download);
        }
        response.body(body).unwrap()
    }
}

pub fn serve(listener: std::net::TcpListener, app: Arc<App>) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    runtime.block_on(async {
        let router = Router::new().fallback(handler).with_state(app.clone());
        let listener = tokio::net::TcpListener::from_std(listener)?;
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown(app))
            .await
            .map_err(Into::into)
    })
}

/// Stop accepting model work before waiting for the executor and its workers to exit.
async fn shutdown(app: Arc<App>) {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("signal listener");

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = terminate.recv() => {},
            _ = wait_for_shutdown(&app) => {},
        }
    }
    #[cfg(not(unix))]
    {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = wait_for_shutdown(&app) => {},
        }
    }

    app.closing.store(true, Ordering::Release);
    // Process termination can wait for active inference; keep it off Tokio's IO threads.
    let _ = tokio::task::spawn_blocking(move || {
        app.pictures.stop();
        app.engine().shutdown();
    })
    .await;
}

async fn wait_for_shutdown(app: &App) {
    while !app.closing.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn handler(State(app): State<Arc<App>>, request: Request) -> Response {
    // Bound request bodies and the number buffered at once; audio exports stream from disk.
    static REQUESTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(16);
    static UPLOADS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    let _permit = REQUESTS
        .acquire()
        .await
        .expect("request semaphore stays open");
    let (parts, body) = request.into_parts();
    if let Some(refused) = super::guard::check(&parts) {
        return refused;
    }
    let path = parts.uri.path().to_string();
    let _upload = if path == "/api/library/upload" {
        Some(
            UPLOADS
                .acquire()
                .await
                .expect("upload semaphore stays open"),
        )
    } else {
        None
    };
    let limit = if path == "/api/library/upload" {
        300_000_000
    } else if path.ends_with("/stems/references") {
        50_000_000
    } else if path.ends_with("/video/edit") {
        super::visuals::EDIT_LIMIT
    } else if path.ends_with("/video") || path.ends_with("/video/media") {
        super::visuals::PIECE_LIMIT
    } else if path.ends_with("/pictures") {
        // Pictures to begin and end clips with can come with the request.
        20_000_000
    } else if path.ends_with("/cover") {
        // The cover route takes images of any size.
        usize::MAX
    } else {
        64_000
    };
    let bytes = match to_bytes(body, limit).await {
        Ok(body) => body,
        Err(_) => {
            let message = if path == "/api/library/upload" {
                "The audio file must be smaller than 300 MB"
            } else if path.ends_with("/stems/references") {
                "The voice reference must be smaller than 50 MB"
            } else {
                "request too large"
            };
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error":message})),
            )
                .into_response();
        }
    };
    let query: HashMap<String, String> =
        url::form_urlencoded::parse(parts.uri.query().unwrap_or("").as_bytes())
            .into_owned()
            .collect();
    let is_post = parts.method == "POST";
    let result = tokio::task::spawn_blocking(move || {
        dispatch(
            &app,
            parts.method.as_str(),
            &path,
            query,
            parts.headers,
            &bytes,
        )
    })
    .await;
    match result {
        Ok(Ok(reply)) => reply.response().await,
        Ok(Err(error)) => {
            let message = error.to_string();
            if message == "Not found" {
                return Reply::http_error(404).response().await;
            }
            let missing_song = message.strip_prefix("No song ").map(String::from);
            let status = if (message.starts_with("No song") && !is_post) || message == "Not found" {
                404
            } else if message.starts_with("Models are not ready")
                || message == "The models are warming up"
                || message == "Model warmup failed; check the service log and restart"
                || message.contains("executor is unavailable")
            {
                503
            } else if message == "Install SheetSage2 first" {
                409
            } else if error
                .downcast_ref::<super::engine::ExecutionError>()
                .is_some_and(|error| !error.invalid)
            {
                502
            } else {
                400
            };
            let message = if let Some(id) = missing_song {
                if is_post {
                    format!("'{id}'")
                } else {
                    "unknown session or range".into()
                }
            } else {
                message
            };
            let mut value = json!({"error":message});
            if status == 409 {
                value["install"] = json!(true);
            }
            let mut reply = Reply::json(value).unwrap();
            reply.status = status;
            reply.response().await
        }
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

fn dispatch(
    app: &Arc<App>,
    method: &str,
    path: &str,
    query: HashMap<String, String>,
    headers: HeaderMap,
    body: &[u8],
) -> Result<Reply> {
    if method == "GET"
        && let Some((media, bytes)) = static_file(path)
    {
        return Ok(Reply {
            status: 200,
            media: media.into(),
            body: bytes.to_vec(),
            file: None,
            remove: false,
            download: None,
        });
    }
    if !matches!(method, "GET" | "POST") {
        bail!("Not found");
    }
    let data = if method == "POST"
        && !path.ends_with("/cover")
        && !path.ends_with("/video")
        && !path.ends_with("/video/media")
        && !path.ends_with("/stems/references")
        && path != "/api/library/upload"
    {
        if body.is_empty() {
            json!({})
        } else {
            serde_json::from_slice(body)?
        }
    } else {
        json!({})
    };
    let header = |name| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    };
    let json = match (method, path) {
        ("GET", "/api/info") => app.info()?,
        ("GET", "/api/startup") => {
            let info = app.info()?;
            json!({"models": app.startup_models.lock().unwrap().clone(),
                   "warmup": app.startup_warmup.lock().unwrap().clone(),
                   "hardware": app.hardware.lock().unwrap().clone(),
                   "models_root": app.launch_options["models"],
                   "readiness": info["readiness"], "seconds": info["warmup_seconds"]})
        }
        ("POST", "/api/model/wake") => {
            let _admission = app.admission.lock().unwrap();
            if app.profiles.lock().unwrap().active() || app.closing.load(Ordering::Acquire) {
                bail!("Model device is busy");
            }
            if app.info.lock().unwrap()["readiness"] == "cold" {
                app.info.lock().unwrap()["readiness"] = json!("warming");
                app.pictures.make_way();
                if let Err(error) = app.engine().call("wake", json!({})) {
                    app.info.lock().unwrap()["readiness"] = json!("failed");
                    return Err(error);
                }
            }
            json!({"accepted":true})
        }
        ("GET", "/api/logs") => {
            super::logs::recent(app, query.get("errors").is_some_and(|v| v == "1"))?
        }
        ("GET", "/api/logs/export") => {
            return Ok(Reply {
                status: 200,
                media: "text/plain; charset=utf-8".into(),
                body: super::logs::export(app)?.into_bytes(),
                file: None,
                remove: false,
                download: Some("attachment; filename=\"acemusic-log.txt\"".into()),
            });
        }
        ("GET", "/api/profile/options") => {
            if app.profiles.lock().unwrap().active() {
                bail!("A performance profile is running");
            }
            app.engine().call("profile_options", json!({}))?
        }
        ("POST", "/api/profile") => {
            let full = match data.get("full") {
                None => false,
                Some(value) => value.as_bool().context("full must be a boolean")?,
            };
            let mut reply = Reply::json(app.start_profile(full, data.get("selection"))?)?;
            reply.status = 202;
            return Ok(reply);
        }
        ("GET", "/api/profile") => app.profiles.lock().unwrap().snapshot(
            query.get("id").map(String::as_str),
            query.get("compact").is_some_and(|v| v == "1"),
            query.get("compare").map(String::as_str),
        )?,
        ("GET", "/api/profile/history") => json!(app.profiles.lock().unwrap().history()?),
        ("GET", "/api/profile/report.md") => {
            let report = app.profiles.lock().unwrap().snapshot(
                query.get("id").map(String::as_str),
                false,
                None,
            )?;
            if report.is_null() {
                bail!("No saved performance report");
            }
            return Ok(Reply {
                status: 200,
                media: "text/markdown; charset=utf-8".into(),
                body: crate::profile_report::markdown(&report).into_bytes(),
                file: None,
                remove: false,
                download: Some(format!(
                    "attachment; filename=\"acemusic-profile-{}.md\"",
                    report["id"].as_str().unwrap_or("latest")
                )),
            });
        }
        ("POST", "/api/profile/stop") => app
            .profiles
            .lock()
            .unwrap()
            .stop(data["id"].as_str().context("Missing profile ID")?)?,
        ("GET", "/api/launch") => app.launch.clone(),
        ("GET", "/api/export/formats") => export_formats(),
        ("POST", "/api/archives") => super::archive::make(app, &data)?,
        ("GET", path) if path.starts_with("/api/archives/") => {
            return super::archive::get(app, &path["/api/archives/".len()..]);
        }
        ("GET", "/api/assistants") => super::assistants::state()?,
        ("POST", "/api/assistants") => super::assistants::change(&data)?,
        ("GET", "/api/pictures") => super::pictures::overview(app)?,
        ("GET", "/api/pictures/versions") => super::pictures::published()?,
        ("POST", "/api/pictures") => super::pictures::configure(app, &data)?,
        ("GET", "/api/models/installed") => {
            // Recheck the service's directory on demand. A user can add weights
            // while this process is running. Never accept a path from the page.
            let root = PathBuf::from(
                app.settings.lock().unwrap()["models"]
                    .as_str()
                    .context("Missing models directory")?,
            );
            let found = acemusic::models::inspect(&root, None);
            let flash = if app.launch["recommended"]["runtime"] == "mlx" {
                found.mlx_ready(app.launch_options["bits"].as_str())
            } else {
                !found.precisions.is_empty()
            };
            // Setup may prepare a shared environment on first launch. A quick
            // switch must already pass the service's runtime checks.
            let yue2 = found.weights.yue2 && acemusic::addons::check_yue2(&root).is_ok();
            let step10 = found.weights.step10 && acemusic::addons::check_step10(&root).is_ok();
            let step15 = if !found.step15.is_empty()
                && acemusic::runtime::Profile::Step15.preferred().available()
            {
                found.step15
            } else {
                Vec::new()
            };
            let mut inventory = json!({
                "flash": flash && found.dit && found.decoder,
                "yue2": yue2,
                "step10": step10,
                "step15": step15,
            });
            super::audiocpp::inventory(&mut inventory, &root);
            inventory
        }
        // Lets a client tell this service from another program on the same port.
        ("GET", "/api/identity") => {
            json!({"service": "acemusic", "version": env!("CARGO_PKG_VERSION"),
                   "build": acemusic::address::BUILD})
        }
        ("GET", "/api/service/config") => {
            // Keep /api/info's existing contract intact. This read-only endpoint
            // exposes launch options and current precision for CLI reuse checks.
            let mut config = app.launch_options.clone();
            let info = app.info()?;
            for (option, field) in [
                ("backend", "audio_backend"),
                ("lm-backend", "lm_backend"),
                ("audio-device", "audio_device"),
            ] {
                if let Some(value) = info[field].as_str() {
                    config[option] = json!(value);
                }
            }
            if let Some(bits) = info["flash_precision"].as_str().and_then(|value| {
                if matches!(value, "BF16" | "F16") {
                    Some("16")
                } else {
                    value.strip_suffix("-bit")
                }
            }) {
                config["bits"] = json!(bits);
            }
            config
        }
        ("POST", "/api/shutdown") => {
            let _admission = app.admission.lock().unwrap();
            // Reuse signal-driven cleanup: stop new work, ask the executor to
            // checkpoint, then reap its workers. Explicit shutdown never restarts.
            app.restart.store(false, Ordering::Release);
            app.closing.store(true, Ordering::Release);
            let mut reply = Reply::json(json!({"shutting_down":true}))?;
            reply.status = 202;
            return Ok(reply);
        }
        ("GET", "/api/settings") => app.settings.lock().unwrap().clone(),
        // Choices of the desktop client, which reads them from the settings file itself.
        // Saving them does not restart the service.
        ("GET", "/api/desktop") => {
            json!({"close_to_tray": acemusic::settings::read()["close_to_tray"] == true})
        }
        ("POST", "/api/desktop") => {
            let close_to_tray = data
                .get("close_to_tray")
                .and_then(Value::as_bool)
                .context("close_to_tray must be true or false")?;
            acemusic::settings::merge(&json!({ "close_to_tray": close_to_tray }))?;
            json!({ "close_to_tray": close_to_tray })
        }
        // Whether a newer release is published (acemusic::update). GET does not ask the
        // network; POST saves `auto` and `skip`, and with `check: true` asks now.
        ("GET", "/api/update") => acemusic::update::status(),
        ("POST", "/api/update") => {
            acemusic::update::save_choices(&data)?;
            if data["check"] == true {
                acemusic::update::check()
            } else {
                acemusic::update::status()
            }
        }
        ("POST", "/api/settings") => {
            let _admission = app.admission.lock().unwrap();
            if app.profiles.lock().unwrap().active() {
                bail!("A performance profile is running");
            }
            // A settings request arriving after shutdown must not turn that exit
            // into a restart or change the saved directories during cleanup.
            if app.closing.load(Ordering::Acquire) {
                bail!("Service is shutting down");
            }
            let expand = |name: &str| -> Result<PathBuf> {
                let path = data
                    .get(name)
                    .with_context(|| format!("'{name}'"))?
                    .as_str()
                    .context("expected str, bytes or os.PathLike object")?;
                Ok(if path == "~" {
                    crate::service::home()
                } else if let Some(relative) = path.strip_prefix("~/") {
                    crate::service::home().join(relative)
                } else {
                    PathBuf::from(path)
                })
            };
            let models = expand("models")?;
            let audio = expand("audio")?;
            let mut launch = data
                .get("launch")
                .filter(|value| !value.is_null())
                .map(acemusic::settings::checked_launch)
                .transpose()?;
            // Older clients may only edit the directories or Flash tuning.
            if let Some(next) = &mut launch {
                for key in [
                    "model",
                    "step_lm",
                    "step_dit",
                    "step_vae",
                    "audiocpp",
                    "audiocpp_version",
                ] {
                    if next.get(key).is_none()
                        && let Some(saved) = app.launch["saved"].get(key)
                    {
                        next[key] = saved.clone();
                    }
                }
            }
            let requested = if app.launch["model_source"] == "cli" {
                &app.launch
            } else {
                launch.as_ref().unwrap_or(&app.launch)
            };
            let selection = requested.clone();
            let requested = &selection;
            let step = acemusic::addons::Step15::from_launch(requested)?;
            let native = requested["model"] == "yue2";
            let step10 = requested["model"] == acemusic::addons::STEP10_MODEL;
            let audio_cpp = requested["model"] == "audiocpp";
            let changed_backend = audio_cpp != (app.launch["model"] == "audiocpp")
                || (audio_cpp
                    && (requested["audiocpp"] != app.launch["audiocpp"]
                        || requested["audiocpp_version"]
                            .as_str()
                            .unwrap_or(super::audiocpp::PIN)
                            != app.launch["audiocpp_version"].as_str().unwrap_or_default()));
            let changing_model = changed_backend
                || step10 != (app.launch["model"] == acemusic::addons::STEP10_MODEL)
                || native != (app.launch["model"] == "yue2")
                || step != acemusic::addons::Step15::from_launch(&app.launch)?;
            // An omitted adapter keeps the current one during unrelated settings edits.
            // Changing model drops it. Explicit null always unloads, even after file deletion.
            let edits = |slot: &str| data["launch"].get(slot).is_some();
            let edit_lora = edits("lora") || edits("dit_lora");
            if edit_lora && app.launch["model_source"] == "cli" {
                bail!("This service uses command-line model settings. Restart it with --lora");
            }
            if let Some(next) = &mut launch {
                for (slot, strength) in acemusic::settings::LORA_SLOTS {
                    if !changing_model && !edits(slot) {
                        for key in [slot, strength] {
                            if let Some(saved) = app.launch["saved"].get(key) {
                                next[key] = saved.clone();
                            }
                        }
                    } else if let Some(path) = next[slot].as_str() {
                        let path = path
                            .strip_prefix("~/")
                            .map(|p| crate::service::home().join(p))
                            .unwrap_or_else(|| PathBuf::from(path));
                        if !path.is_absolute()
                            || !(path.is_dir()
                                || (path.is_file()
                                    && path.extension().is_some_and(|e| e == "safetensors")))
                        {
                            bail!(
                                "Choose an existing local LoRA .safetensors file or adapter folder"
                            );
                        }
                        next[slot] = json!(crate::service::canonical(path)?);
                    }
                }
            }
            if audio_cpp {
                super::audiocpp::resolve(
                    &models,
                    requested["audiocpp"]
                        .as_str()
                        .context("Choose an audio.cpp model")?,
                    requested["audiocpp_version"]
                        .as_str()
                        .unwrap_or(super::audiocpp::PIN),
                )?;
            } else if let Some(recipe) = step {
                recipe.check(&models)?;
            } else if step10 {
                acemusic::addons::check_step10(&models)?;
            } else if native {
                acemusic::addons::check_yue2(&models)?;
            } else if changing_model && app.launch["recommended"]["runtime"] == "mlx" {
                let found = acemusic::models::inspect(&models, None);
                if !found.mlx_ready(app.launch_options["bits"].as_str()) {
                    bail!(
                        "The models directory must contain an MLX language model, drafter, dit and decoder"
                    );
                }
            } else if !acemusic::plan::Precision::ALL
                .into_iter()
                .map(|precision| precision.directory())
                .chain(acemusic::fetch::MLX_FOLDERS)
                .any(|name| models.join(name).is_dir())
                || !models.join("dit").is_dir()
                || !models.join("decoder").is_dir()
            {
                bail!("The models directory must contain the lm, dit and decoder folders");
            }
            let changing_model = changing_model || edit_lora;
            if !app.current_group()?.is_empty() {
                bail!("A song is being generated; change the directories when it has finished");
            }
            fs::create_dir_all(&audio)?;
            let mut values = json!({"models":crate::service::canonical(models)?,"audio":crate::service::canonical(audio)?});
            // The launch choices are optional: a request without them leaves them as saved.
            if let Some(checked) = launch {
                let next_depth = checked["loop_depth"].as_u64().unwrap_or(2);
                // The existing store restores songs on restart, but never replays its queue.
                if (changing_model || app.launch["loop_depth"] != next_depth)
                    && app
                        .store
                        .lock()
                        .unwrap()
                        .jobs()?
                        .iter()
                        .any(|job| job.enqueued)
                {
                    if changing_model {
                        bail!("Wait for queued songs to finish before changing models");
                    }
                    bail!("Wait for queued songs to finish before changing loop depth");
                }
                values["launch"] = checked;
            }
            if changing_model && app.info.lock().unwrap()["readiness"] == "ready" {
                // The old directories may have been provided on the command line.
                let previous = json!({"models":app.launch_options["models"],
                    "audio":app.launch_options["out"], "launch":app.launch["saved"]});
                acemusic::settings::ModelSwitch::save(&values, &previous)?;
            } else {
                write_settings(&values)?;
            }
            app.restart.store(true, Ordering::Release);
            app.closing.store(true, Ordering::Release);
            let mut reply = Reply::json(json!({"restarting":true}))?;
            reply.status = 202;
            return Ok(reply);
        }
        ("GET", "/api/sessions") => app.history(&query)?,
        ("POST", "/api/sessions") => app.create(data)?,
        ("GET", "/api/library") => app.collections(None)?,
        ("POST", "/api/library") => app.collections(Some(data))?,
        ("GET", "/api/prompts") => app.prompts(None)?,
        ("POST", "/api/prompts") => app.prompts(Some(data))?,
        ("POST", "/api/library/upload") => {
            if body.is_empty() {
                bail!("The audio file must be smaller than 300 MB");
            }
            let decoded =
                percent_encoding::percent_decode_str(if header("X-Filename").is_empty() {
                    "song"
                } else {
                    header("X-Filename")
                })
                .decode_utf8()?;
            let name = std::path::Path::new(decoded.as_ref())
                .file_name()
                .context("Missing filename")?
                .to_string_lossy();
            app.upload(
                &name,
                &percent_encoding::percent_decode_str(header("X-Workspace")).decode_utf8()?,
                body,
            )?
        }
        ("GET", "/api/cover") | ("POST", "/api/cover/setup") => {
            let saved = saved_settings();
            let folder = if method == "POST" {
                data["folder"].as_str()
            } else {
                saved["sheetsage2"].as_str()
            };
            if let Some(folder) = folder {
                let result = app.engine().call("cover_check", json!({"folder":folder}))?;
                if result["ready"] == true {
                    write_settings(&json!({"sheetsage2":result["folder"]}))?;
                }
                result
            } else {
                json!({"ready":false,"folder":null,"python":null})
            }
        }
        ("POST", "/api/model/initialize") => {
            let _admission = app.admission.lock().unwrap();
            app.require_ready()?;
            if app.assigned.load(Ordering::Acquire)
                || app
                    .store
                    .lock()
                    .unwrap()
                    .jobs()?
                    .iter()
                    .any(|job| job.enqueued && job.status == "queued")
            {
                bail!("Pause or stop the current generation first");
            }
            if !matches!(data["weight_bits"].as_u64(), Some(4 | 8 | 16)) {
                bail!("Choose BF16, 8-bit or 4-bit");
            }
            if app.info.lock().unwrap()["can_initialize"] != true {
                bail!("This service cannot change the model precision");
            }
            app.info.lock().unwrap()["readiness"] = json!("warming");
            app.pictures.make_way();
            // 202: the reload is accepted at once; /api/info reports readiness as it changes.
            let reloading = app.clone();
            std::thread::spawn(move || {
                match reloading.engine().call("initialize", data) {
                    // The width that loaded is kept for the next start. A failed reload
                    // restores the previous width, and that one is what is saved.
                    Ok(info) => {
                        if let Some(bits) = mlx_bits(&info["flash_precision"])
                            && let Err(error) =
                                acemusic::settings::merge(&json!({"mlx_bits": bits}))
                        {
                            eprintln!("Could not save the model precision: {error}");
                        }
                    }
                    Err(error) => {
                        eprintln!("Model initialization: {error:#}");
                        reloading.info.lock().unwrap()["readiness"] = json!("failed");
                    }
                }
            });
            let mut reply = Reply::json(app.info()?)?;
            reply.status = 202;
            return Ok(reply);
        }
        _ => return session_route(app, method, path, &query, &headers, body, data),
    };
    Reply::json(json)
}

/// The MLX width (`--bits`) of a precision the language model reports.
fn mlx_bits(precision: &Value) -> Option<u8> {
    match precision.as_str()? {
        "BF16" => Some(16),
        "8-bit" => Some(8),
        "4-bit" => Some(4),
        _ => None,
    }
}

/// Session routes follow server.handler; model-only operations delegate to the executor.
fn session_route(
    app: &Arc<App>,
    method: &str,
    path: &str,
    query: &HashMap<String, String>,
    headers: &HeaderMap,
    body: &[u8],
    data: Value,
) -> Result<Reply> {
    let header = |name| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
    };
    let (id, action) = session_path(path).context("Not found")?;
    if method == "POST" && action == "stems/references" {
        return Reply::json(super::stems::upload_reference(app, id, body)?);
    }
    if super::stems::valid_action(action) {
        return super::stems::route(app, method, id, action, &data);
    }
    if super::pictures::valid_action(action) {
        let turn = query.get("turn").and_then(|v| v.parse().ok()).unwrap_or(0);
        return super::pictures::route(app, method, id, action, turn, &data);
    }
    if method == "POST" && matches!(action, "pause" | "stop" | "resume" | "retake") {
        return Reply::json(app.control(id, action, data)?);
    }
    if method == "POST" && action == "song" {
        return Reply::json(app.update_song(id, data)?);
    }
    let job = if action == "cover" {
        app.store.lock().unwrap().get(id)?
    } else {
        app.get_session(id)?
    };
    let directory = app.root.join(id);
    let json = match (method, action) {
        ("GET", "") => job.public(),
        ("GET", "events") => {
            let since = query
                .get("since")
                .map(|v| v.parse::<i64>())
                .transpose()?
                .unwrap_or(0)
                .max(0) as u64;
            let store = app.store.lock().unwrap();
            let mut page = json!({"events":store.events(id,since)?,"status":job.public_status()});
            if query.get("progress").is_some_and(|v| v == "1") {
                page["progress"] = json!(store.progress(id));
            }
            page
        }
        ("POST", "metrics") => {
            let kind = data["kind"].as_str().unwrap_or("");
            let seconds = match &data["seconds"] {
                Value::String(value) => value.trim().parse::<f64>().ok(),
                Value::Bool(value) => Some(u8::from(*value) as f64),
                value => value.as_f64(),
            }
            .context("invalid browser timing")?;
            if !matches!(
                kind,
                "abc_playable"
                    | "abc_first_render"
                    | "abc_play_requested"
                    | "abc_buffer"
                    | "audio_playable"
                    | "audio_first_render"
                    | "audio_play_requested"
                    | "audio_buffer"
            ) || !seconds.is_finite()
                || seconds < 0.0
            {
                bail!("invalid browser timing");
            }
            use std::io::Write;
            writeln!(
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(directory.join("client_metrics.jsonl"))?,
                "{}",
                json!({"kind": kind, "seconds": seconds})
            )?;
            json!({"recorded":true})
        }
        ("POST", "cover") => {
            let extension = match header("Content-Type") {
                "image/png" => "png",
                "image/jpeg" => "jpg",
                "image/webp" => "webp",
                media => bail!("'{media}'"),
            };
            app.set_cover(id, Some((extension, body)), None)?;
            app.store.lock().unwrap().get(id)?.public()["song"].clone()
        }
        ("GET", "cover") => {
            // Studio versions saved before 0.4.0 name a file that was not copied for them.
            if let Some(upload) = job.song["cover_upload"].as_str()
                && directory.join(upload).is_file()
            {
                let path = directory.join(upload);
                if std::path::Path::new(upload)
                    .file_name()
                    .and_then(|s| s.to_str())
                    != Some(upload)
                {
                    bail!("Invalid cover path");
                }
                let media = match path.extension().and_then(|s| s.to_str()) {
                    Some("jpg") => "image/jpeg",
                    Some("webp") => "image/webp",
                    _ => "image/png",
                };
                return Ok(Reply::file(path, media, false));
            }
            let finished = matches!(job.status.as_str(), "complete" | "stopped");
            let filename = if finished {
                "cover-3.png"
            } else {
                "cover-draft.png"
            };
            if !directory.join(filename).is_file() {
                app.engine().call(
                    "cover",
                    json!({
                        "id": id,
                        "samples": if finished { job.samples } else { 0 },
                        "seed": job.options["seed"],
                        "file": filename,
                    }),
                )?;
            }
            return Ok(Reply::file(directory.join(filename), "image/png", false));
        }
        ("GET", format @ ("flac" | "mp3" | "wav" | "opus" | "m4a" | "ogg")) => {
            if job.samples == 0 {
                bail!("This version has no audio yet");
            }
            let filename = format!("export-{}.{}", new_id(), format);
            let raw = matches!(query.get("raw").map(String::as_str), Some("1" | "true"));
            app.engine().call(
                "export",
                json!({"id":id,"samples":job.samples,"format":format,"file":filename,"raw":raw}),
            )?;
            let mut reply = Reply::file(directory.join(filename), export_media(format), true);
            let title = job.song["title"].as_str().unwrap_or(&id[..8]);
            let encoded =
                percent_encoding::utf8_percent_encode(title, percent_encoding::NON_ALPHANUMERIC);
            reply.download = Some(format!(
                "attachment; filename=\"acemusic-{}.{}\"; filename*=UTF-8''{}.{}",
                &id[..8],
                format,
                encoded,
                format
            ));
            return Ok(reply);
        }
        ("GET", "visuals") => {
            return super::visuals::model_data(app, id, job.checkpoint.as_deref(), job.elapsed);
        }
        ("POST", "video") if query.contains_key("run") => super::visuals::tell(query),
        ("POST", "video") => super::visuals::receive(&directory, query, body)?,
        ("POST", "video/media") => super::visuals::receive_media(&directory, query, body)?,
        ("GET", "video/media") => return super::visuals::media(&directory, query),
        ("GET", "video/edit") => json!({"edit": super::visuals::edit(&directory)}),
        ("POST", "video/edit") => super::visuals::save_edit(&directory, &data)?,
        ("GET", "video") if query.contains_key("info") => {
            let mut info = json!({"video": super::visuals::exported(&directory)});
            if let Some(run) = query.get("run") {
                info["making"] = super::visuals::making(run);
            }
            info
        }
        ("GET", "video") => {
            let mut reply = super::visuals::film(&directory)?;
            let title = job.song["title"].as_str().unwrap_or(&id[..8]);
            let encoded =
                percent_encoding::utf8_percent_encode(title, percent_encoding::NON_ALPHANUMERIC);
            reply.download = Some(format!(
                "attachment; filename=\"acemusic-{}.mp4\"; filename*=UTF-8''{encoded}.mp4",
                &id[..8]
            ));
            return Ok(reply);
        }
        ("GET", "pcm") => {
            if !query.contains_key("start") || !query.contains_key("end") {
                let mut reply = Reply::json(json!({"error":"unknown session or range"}))?;
                reply.status = 404;
                return Ok(reply);
            }
            let number = |key: &str| -> Result<i64> {
                let value = query.get(key).with_context(|| format!("'{key}'"))?;
                value
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid literal for int() with base 10: '{value}'"))
            };
            let start = number("start")?;
            let end = number("end")?;
            if start < 0 || start > end || end as u64 > job.samples || end - start > 32 * 48000 {
                bail!("PCM range is outside committed samples");
            }
            let finished = matches!(job.status.as_str(), "complete" | "stopped");
            let mode = query.get("mix").map(String::as_str).unwrap_or(if finished {
                "track"
            } else {
                "preview"
            });
            if !matches!(mode, "track" | "preview") || (mode == "track" && !finished) {
                bail!("Track playback requires a completed or stopped session");
            }
            let filename = format!("range-{}.f32", new_id());
            app.engine().call(
                "pcm",
                json!({
                    "id": id,
                    "samples": job.samples,
                    "start": start,
                    "end": end,
                    "track": mode == "track",
                    "file": filename,
                }),
            )?;
            return Ok(Reply::file(
                directory.join(filename),
                "application/octet-stream",
                true,
            ));
        }
        ("POST", "encode") => app.encode(&job)?,
        ("POST", "score") => {
            let saved = saved_settings();
            let folder = saved["sheetsage2"].as_str().unwrap_or("");
            // A generated score can be read without installing transcription dependencies.
            let mut score = None;
            let mut since = 0;
            loop {
                let events = app.store.lock().unwrap().events(id, since)?;
                if events.is_empty() {
                    break;
                }
                for event in events {
                    since = event["seq"].as_u64().unwrap_or(since + 1);
                    if matches!(event["event"].as_str(), Some("abc" | "abc_final")) {
                        score = event["text"].as_str().map(String::from);
                    }
                }
            }
            if let Some(abc) = score {
                json!({
                    "abc": abc.trim(),
                    "source": "song",
                    "seconds": job.samples as f64 / 48000.0,
                })
            } else {
                if !matches!(job.status.as_str(), "complete" | "stopped") || job.samples == 0 {
                    bail!("Wait until the song has finished");
                }
                if folder.is_empty()
                    || app
                        .engine()
                        .call("cover_check", json!({"folder": folder}))?["ready"]
                        != true
                {
                    bail!("Install SheetSage2 first");
                }
                let _held = app.pictures.hold();
                let result = app.engine().call(
                    "score",
                    json!({
                        "id": id,
                        "samples": job.samples,
                        "checkpoint": job.checkpoint,
                        "folder": folder,
                    }),
                )?;
                let mut store = app.store.lock().unwrap();
                let latest = store.get(id)?;
                store.save(
                    &latest,
                    vec![
                        json!({"event": "abc", "text": result["abc"]}),
                        json!({"event": "stage_end", "stage": "abc", "reason": "transcribed",
                           "seconds": result["transcribe_seconds"]}),
                    ],
                )?;
                result
            }
        }
        ("GET", _) => job.public(),
        _ => bail!("Not found"),
    };
    Reply::json(json)
}

/// Download formats in menu order. Every one keeps 48 kHz stereo.
pub(super) const EXPORT_FORMATS: [&str; 6] = ["flac", "mp3", "wav", "m4a", "opus", "ogg"];

pub(super) fn export_media(format: &str) -> &'static str {
    match format {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "opus" | "ogg" => "audio/ogg",
        "m4a" => "audio/mp4",
        _ => "audio/flac",
    }
}

/// libsndfile writes every format except AAC, which needs FFmpeg or macOS's afconvert.
fn aac_encoder() -> Option<PathBuf> {
    let mut folders: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).collect())
        .unwrap_or_default();
    if cfg!(target_os = "macos") {
        // An app opened from Finder does not get the shell's PATH; see acemusic/host/tools.py.
        folders
            .extend(["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"].map(PathBuf::from));
    }
    let ffmpeg = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    folders
        .iter()
        .map(|folder| folder.join(ffmpeg))
        .find(|path| path.is_file())
        .or_else(|| {
            let system = PathBuf::from("/usr/bin/afconvert");
            (cfg!(target_os = "macos") && system.is_file()).then_some(system)
        })
}

fn export_formats() -> Value {
    let aac = aac_encoder().is_some();
    json!({"formats": EXPORT_FORMATS.iter().map(|format| {
        let available = *format != "m4a" || aac;
        json!({
            "id": format,
            "media": export_media(format),
            "available": available,
            "reason": (!available).then_some("AAC needs FFmpeg. Install FFmpeg to export M4A."),
        })
    }).collect::<Vec<_>>()})
}

/// The same routes accepted by server.SESSION_PATH, shared with the loopback proxy.
pub(super) fn session_path(path: &str) -> Option<(&str, &str)> {
    let remainder = path.strip_prefix("/api/sessions/")?;
    let (id, action) = match remainder.split_once('/') {
        Some((id, action))
            if matches!(
                action,
                "events"
                    | "pcm"
                    | "wav"
                    | "flac"
                    | "mp3"
                    | "opus"
                    | "ogg"
                    | "m4a"
                    | "pause"
                    | "stop"
                    | "resume"
                    | "retake"
                    | "metrics"
                    | "song"
                    | "cover"
                    | "score"
                    | "visuals"
                    | "video"
                    | "encode"
                    | "video/media"
                    | "video/edit"
            ) =>
        {
            (id, action)
        }
        Some((id, action))
            if super::stems::valid_action(action) || super::pictures::valid_action(action) =>
        {
            (id, action)
        }
        Some(_) => return None,
        None => (remainder, ""),
    };
    valid_id(id).then_some((id, action))
}
