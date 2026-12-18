//! Native CLI. Model execution stays in the existing resident service.
mod args;
mod client;
mod daemon;
mod profile_report;
mod score;
mod service;
mod terminal;

use std::sync::atomic::{AtomicBool, Ordering};
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
pub struct Interrupted;
impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Interrupted")
    }
}
impl std::error::Error for Interrupted {}

/// Some commands print their actionable failure to stdout before exiting.
#[derive(Debug)]
pub struct ReportedFailure;
impl std::fmt::Display for ReportedFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Failure already reported")
    }
}
impl std::error::Error for ReportedFailure {}
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

fn model_directory(
    options: &clap::ArgMatches,
    saved: &serde_json::Value,
) -> anyhow::Result<std::path::PathBuf> {
    let root = options
        .get_one::<String>("models")
        .map(std::path::PathBuf::from)
        .or_else(|| saved["models"].as_str().map(std::path::PathBuf::from))
        .unwrap_or_else(acemusic::fetch::default_directory);
    let root = if root.is_absolute() {
        root
    } else {
        std::env::current_dir()?.join(root)
    };
    Ok(root)
}

/// The ACE-Step inventory is pinned. Planning and a fully cached installation
/// need no connection to either hub and never request Flash's model list.
fn download_optional(
    options: &clap::ArgMatches,
    mut extra: acemusic::addons::Addons,
) -> anyhow::Result<i32> {
    let root = model_directory(options, &acemusic::settings::read())?;
    extra.sheetsage2 = options.get_flag("sheetsage2");
    let dry = options.get_flag("dry-run");
    let mut folders = Vec::new();
    let (bytes, remaining) = if dry {
        extra.offer(&root, &mut folders)
    } else {
        // The downloader verifies every file itself. Avoid a second hash pass.
        folders = extra.directories();
        (extra.bytes(), 0)
    };
    let json = options.get_flag("json");
    let quiet = options.get_flag("quiet") || json;
    if !quiet {
        eprintln!(
            "{} · {:.2} GiB",
            folders.join(", "),
            bytes as f64 / 1073741824.
        );
        if dry {
            eprintln!("{:.2} GiB remaining", remaining as f64 / 1073741824.);
        }
    }
    if !dry {
        let mut last = String::new();
        extra.download(&root, None, &INTERRUPTED, &mut |state| {
            if !quiet && last != state.file {
                eprintln!("{}", state.file);
                last.clone_from(&state.file);
            }
        })?;
    }
    if json {
        let mut report = serde_json::json!({
            "models": root, "source":"huggingface", "model": "yue2",
            "folders":folders, "bytes":bytes, "remaining_bytes":if dry {remaining} else {0}, "downloaded": !dry,
        });
        if extra.step10 {
            report["model"] = acemusic::addons::STEP10_MODEL.into();
        }
        if let Some(step) = extra.step {
            report["model"] = acemusic::addons::STEP_MODEL.into();
            report["step_lm"] = step.lm.into();
            report["step_dit"] = serde_json::json!(step.dits());
            report["step_vae"] = step.vae.into();
        }
        println!("{report}");
    }
    Ok(0)
}

/// `acemusic download`: the folders this computer's configuration loads, from Hugging
/// Face or ModelScope, into the models folder, which is then saved as the one to use.
fn download(options: &clap::ArgMatches, python: Option<&std::path::Path>) -> anyhow::Result<i32> {
    use acemusic::fetch::{self, Hub, Source};
    use acemusic::models::{flash_mlx_width, mlx_precision, saved_mlx_width};
    use acemusic::plan::{Precision, Runtime};
    let saved = acemusic::settings::read();
    let selection = args::provision_selection(options, &saved["launch"])?;
    if selection.any() {
        return download_optional(options, selection);
    }
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let json = options.get_flag("json");
    let quiet = options.get_flag("quiet") || json;
    let plan = acemusic::plan::recommend(&acemusic::hardware::detect());
    let runtime = plan.as_ref().map_or(Runtime::Vllm, |plan| plan.runtime);
    let root = model_directory(options, &saved)?;
    let explicit = options
        .get_one::<String>("precision")
        .and_then(|value| Precision::parse(value));
    let automatic = saved["launch"]["mode"] != "off"
        && std::env::var("ACEMUSIC_AUTO_CONFIG").as_deref() != Ok("0");
    let precision = explicit
        .or_else(|| {
            if runtime == Runtime::Mlx {
                flash_mlx_width(&root, saved_mlx_width(&saved), false).and_then(mlx_precision)
            } else if automatic && saved["launch"]["mode"] == "manual" {
                saved["launch"]["precision"]
                    .as_str()
                    .and_then(Precision::parse)
            } else {
                None
            }
        })
        .or(plan.as_ref().map(|plan| plan.precision))
        .unwrap_or(Precision::Bf16);
    let preparing = python.is_some();
    // Concurrent setup processes must not share a partial download or conversion.
    let _setup_lock = if preparing {
        std::fs::create_dir_all(&root)?;
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(root.join(".acemusic-setup.lock"))?;
        fs2::FileExt::lock_exclusive(&lock)?;
        Some(lock)
    } else {
        None
    };
    let local_target = if runtime == Runtime::Mlx {
        Some(fetch::mlx_target(&root, precision))
    } else {
        acemusic::plan::resolve_target(&root, precision).0
    };
    let complete = |dir: &std::path::Path| {
        dir.join("model.safetensors").is_file() && dir.join("config.json").is_file()
    };
    // The drafter quantized like this language model, else the BF16 one.
    let drafter_for = |target: &std::path::Path, available: &dyn Fn(&str) -> bool| {
        let name = target
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("lm");
        fetch::drafter_folder(runtime, name, available)
    };
    // An existing installation can prepare its drafter with both hubs offline.
    let installed = local_target.filter(|dir| complete(dir));
    if let (Some(python), Some(target)) = (python, installed.as_ref()) {
        let drafter = drafter_for(target, &|_| true);
        if complete(&root.join(drafter)) {
            return finish_setup(
                python,
                runtime,
                &root,
                target,
                &root.join(drafter),
                quiet,
                json,
            );
        }
    }
    let hub = match options.get_one::<String>("source").map(String::as_str) {
        Some("huggingface") => Hub::new(Source::HuggingFace, None),
        Some("modelscope") => Hub::new(Source::ModelScope, None),
        _ => {
            let first = Hub::new(Source::HuggingFace, None);
            if first.reachable() {
                first
            } else {
                Hub::new(Source::ModelScope, None)
            }
        }
    };
    let remote = match hub.list() {
        Ok(remote) => remote,
        Err(error) => {
            // The matching drafter is not installed and the hub cannot say whether it is
            // published: a BF16 drafter already installed serves this language model too.
            if let (Some(python), Some(target)) = (python, installed.as_ref())
                && complete(&root.join("drafter"))
            {
                if !quiet {
                    eprintln!(
                        "{error}\nPreparing the drafter from the BF16 one already installed."
                    );
                }
                return finish_setup(
                    python,
                    runtime,
                    &root,
                    target,
                    &root.join("drafter"),
                    quiet,
                    json,
                );
            }
            if error.is::<fetch::Refused>() {
                anyhow::bail!(
                    "{error}\nSet {} to a token that can read the repository, or choose the other hub with --source.",
                    hub.source.token_variable()
                );
            }
            return Err(error);
        }
    };
    let mut folders = fetch::folders(
        fetch::folder_runtime(runtime, std::env::consts::OS),
        precision,
        &remote,
    );
    // An explicit width still asks for that published checkpoint. Otherwise,
    // keep a compatible local MLX target, including BF16 that quantizes on load.
    let reuse_mlx = runtime == Runtime::Mlx && explicit.is_none();
    let kept = installed.filter(|_| preparing || reuse_mlx);
    if reuse_mlx
        && let Some(folder) = kept
            .as_deref()
            .and_then(|path| fetch::published_mlx_target(path, &remote))
    {
        folders[0] = folder;
    }
    let target = kept.clone().unwrap_or_else(|| root.join(folders[0]));
    let drafter = drafter_for(&target, &|folder| fetch::published(&remote, folder));
    if preparing {
        folders = if kept.is_some() {
            vec![drafter]
        } else {
            vec![folders[0], drafter]
        };
    } else if !reuse_mlx {
        fetch::include_installed(&mut folders, &remote, &root);
    }
    let extra = acemusic::addons::Addons {
        sheetsage2: !preparing && options.get_flag("sheetsage2"),
        ..Default::default()
    };
    let files = fetch::select(&remote, &folders);
    let (extra_total, extra_remaining) = extra.offer(&root, &mut folders);
    let total: u64 = files.iter().map(|file| file.size).sum::<u64>() + extra_total;
    let missing = fetch::missing_files(&root, &files);
    let needed = missing.iter().map(|file| file.bytes).sum::<u64>() + extra_remaining;
    if !quiet {
        eprintln!("Source   {} ({})", hub.endpoint, hub.repository);
        eprintln!("Folder   {}", root.display());
        eprintln!(
            "Models   {} · {:.1} GiB, {:.1} GiB still to download",
            folders.join(", "),
            gib(total),
            gib(needed)
        );
        for file in missing.iter().take(6) {
            eprintln!("  {}: {} ({} bytes)", file.path, file.reason, file.bytes);
        }
        if missing.len() > 6 {
            eprintln!("  … and {} other files", missing.len() - 6);
        }
        if extra_remaining != 0 {
            eprintln!("  SheetSage2: {extra_remaining} bytes still to download");
        }
    }
    let report = |downloaded: bool| {
        serde_json::json!({
            "models": root, "source": hub.source, "repository": hub.repository, "folders": folders,
            "bytes": total, "remaining_bytes": if downloaded { 0 } else { needed }, "downloaded": downloaded,
            "precision": precision.name(),
            "missing": if downloaded { serde_json::json!([]) } else { serde_json::json!(missing) },
            "optional_remaining_bytes": if downloaded { 0 } else { extra_remaining },
        })
    };
    if !preparing && options.get_flag("dry-run") {
        if json {
            println!("{}", report(false));
        }
        return Ok(0);
    }
    let mut shown = std::time::Instant::now() - std::time::Duration::from_secs(1);
    // The rate over the last few seconds, from (time, bytes) a few lines back.
    let mut marks = std::collections::VecDeque::from([(std::time::Instant::now(), needed)]);
    let mut progress = |state: &fetch::Progress| {
        if quiet || shown.elapsed() < std::time::Duration::from_millis(500) {
            return;
        }
        shown = std::time::Instant::now();
        let left = state.bytes.saturating_sub(state.bytes_done);
        marks.push_back((shown, left));
        if marks.len() > 10 {
            marks.pop_front();
        }
        let (then, before) = marks[0];
        let rate =
            before.saturating_sub(left) as f64 / shown.duration_since(then).as_secs_f64().max(0.5);
        eprint!(
            "\r\x1b[K{:5.1}%  {:.2} / {:.2} GiB  {:.1} MiB/s  {}{}",
            100.0 * state.bytes_done as f64 / state.bytes.max(1) as f64,
            gib(state.bytes_done),
            gib(state.bytes),
            rate / (1u64 << 20) as f64,
            if state.retries > 0 {
                format!("no data, trying again ({}) ", state.retries)
            } else if state.checking {
                "checking ".into()
            } else {
                String::new()
            },
            state.file
        );
    };
    let result = fetch::download(&hub, &files, &root, &INTERRUPTED, &mut progress)
        .and_then(|()| extra.download(&root, None, &INTERRUPTED, &mut progress));
    if !quiet {
        eprintln!();
    }
    if let Err(error) = result {
        if error.is::<fetch::Cancelled>() {
            return Err(Interrupted.into());
        }
        return Err(error);
    }
    if let Some(python) = python {
        return finish_setup(
            python,
            runtime,
            &root,
            &target,
            &root.join(drafter),
            quiet,
            json,
        );
    }
    acemusic::settings::merge(&serde_json::json!({ "models": root }))?;
    if json {
        println!("{}", report(true));
    } else {
        println!("Models are in {}", root.display());
    }
    Ok(0)
}

/// Only activate a derived drafter after the conversion succeeds.
fn finish_setup(
    python: &std::path::Path,
    runtime: acemusic::plan::Runtime,
    root: &std::path::Path,
    target: &std::path::Path,
    drafter: &std::path::Path,
    quiet: bool,
    json: bool,
) -> anyhow::Result<i32> {
    for directory in [drafter.to_owned(), target.to_owned()] {
        for file in ["config.json", "model.safetensors"] {
            anyhow::ensure!(
                directory.join(file).is_file(),
                "Missing {}",
                directory.join(file).display()
            );
        }
    }
    let music = runtime == acemusic::plan::Runtime::Vllm;
    if music {
        let mut cmd = std::process::Command::new(python);
        acemusic::runtime::isolate(&mut cmd);
        cmd.args([
            "-I",
            "-u",
            "-m",
            "acemusic.backend.pytorch.lm_reduce_drafter",
        ])
        .arg(drafter)
        .arg(target);
        acemusic::runtime::run(&mut cmd, &mut |line| {
            if !quiet {
                eprintln!("{line}");
            }
        })?;
    }
    acemusic::settings::merge(&serde_json::json!({
        "models": root, "music_drafter_target": music.then_some(target),
    }))?;
    if json {
        println!(
            "{}",
            serde_json::json!({"python":python, "models":root,"ready":true})
        );
    } else {
        println!("Drafter ready for {}", target.display());
    }
    Ok(0)
}

/// `acemusic update`: whether a newer release is published, and how to install it. The
/// command line does not replace itself: the install script installs the new release.
fn update(json: bool) -> anyhow::Result<i32> {
    use acemusic::update;
    if json {
        let status = update::check();
        println!("{status}");
        return Ok(if status["error"].is_null() { 0 } else { 1 });
    }
    let found = update::latest()?;
    if !update::newer(&found.version, update::CURRENT) {
        println!("acemusic {} is the latest release.", update::CURRENT);
        return Ok(0);
    }
    println!(
        "acemusic {} is available (this is {}).\n{}",
        found.version,
        update::CURRENT,
        update::release_page(&found.version)
    );
    let script = format!(
        "https://github.com/{}/releases/latest/download",
        update::REPOSITORY
    );
    if cfg!(windows) {
        println!("Install it with: irm {script}/install.ps1 | iex");
    } else {
        println!("Install it with: curl -fsSL {script}/install.sh | sh");
    }
    println!("The desktop client updates itself from its menu: Check for Updates.");
    Ok(0)
}

fn run() -> anyhow::Result<i32> {
    let matches = args::parser().get_matches();
    if matches.get_flag("version") {
        println!(
            "acemusic {} (ACE Music V1 Flash)",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(0);
    }
    let Some((name, options)) = matches.subcommand() else {
        args::parser().print_help()?;
        println!();
        return Ok(0);
    };
    if name == "setup" {
        let saved = acemusic::settings::read();
        let selection = args::provision_selection(options, &saved["launch"])?;
        let install_model = ["model", "step-lm", "step-dit", "step-vae"]
            .iter()
            .any(|name| options.value_source(name) == Some(clap::parser::ValueSource::CommandLine));
        // An inherited recipe selects the environment but does not request new weights.
        let explicit = if install_model {
            selection
        } else {
            Default::default()
        };
        let extra = acemusic::addons::Addons {
            sheetsage2: options.get_flag("sheetsage2"),
            ..explicit
        };
        if selection.any() && options.get_flag("with-drafter") {
            anyhow::bail!("A drafter requires Flash");
        }
        if extra.any() || options.get_flag("with-drafter") {
            ctrlc::set_handler(|| INTERRUPTED.store(true, Ordering::Relaxed))?;
        }
        let quiet = options.get_flag("quiet");
        let progress = |line: &str| {
            if !quiet {
                eprintln!("{line}");
            }
        };
        let mut report = serde_json::json!({"ready":true});
        if extra.any() {
            let root = model_directory(options, &saved)?;
            let mut last = String::new();
            extra.setup(
                &root,
                None,
                &INTERRUPTED,
                &mut |state| {
                    if !quiet && last != state.file {
                        eprintln!("{}", state.file);
                        last.clone_from(&state.file);
                    }
                },
                progress,
            )?;
            let mut values = serde_json::json!({});
            if extra.sheetsage2 {
                values["sheetsage2"] = serde_json::json!(root.join("sheetsage2"));
            }
            if install_model && selection.any() {
                let mut recipe = serde_json::json!({"model":"yue2"});
                if selection.step10 {
                    recipe["model"] = acemusic::addons::STEP10_MODEL.into();
                }
                if let Some(step) = selection.step {
                    recipe["model"] = acemusic::addons::STEP_MODEL.into();
                    recipe["step_lm"] = step.lm.into();
                    recipe["step_dit"] = step.dits()[0].into();
                    recipe["step_vae"] = step.vae.into();
                    report["step_lm"] = step.lm.into();
                    report["step_dit"] = serde_json::json!(step.dits());
                    report["step_vae"] = step.vae.into();
                }
                report["model"] = recipe["model"].clone();
                // Default a fresh, standalone installation to its only family.
                if saved["models"].is_null() {
                    values["models"] = serde_json::json!(&root);
                    let installed = acemusic::models::inspect(&root, None);
                    if installed.precisions.is_empty() && installed.mlx.is_empty() {
                        let mut launch = saved
                            .get("launch")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({}));
                        launch
                            .as_object_mut()
                            .ok_or_else(|| anyhow::anyhow!("Invalid saved launch settings"))?
                            .extend(recipe.as_object().unwrap().clone());
                        values["launch"] = acemusic::settings::checked_launch(&launch)?;
                    }
                }
            }
            if values != serde_json::json!({}) {
                acemusic::settings::merge(&values)?;
            }
            report["models"] = serde_json::json!(root);
            report["yue2"] = extra.yue2.into();
            report["sheetsage2"] = extra.sheetsage2.into();
        }
        let python = if selection.any() && !install_model {
            let runtime =
                acemusic::runtime::Launch::resolve(&serde_json::Value::Null, &saved["launch"]);
            Some(runtime.executor.prepare(progress)?)
        } else if selection.step10 {
            acemusic::runtime::Profile::Step10.preferred().python()
        } else if selection.step.is_some() {
            acemusic::runtime::Profile::Step15.preferred().python()
        } else if selection.yue2 {
            acemusic::runtime::Profile::Yue2.preferred().python()
        } else if extra.sheetsage2 && !options.get_flag("with-drafter") {
            Some(acemusic::runtime::Profile::Flash.prepare(progress)?)
        } else {
            Some(acemusic::runtime::ensure(progress)?)
        };
        if let Some(python) = python {
            if options.get_flag("with-drafter") {
                return download(options, Some(&python));
            }
            report["python"] = serde_json::json!(python);
        }
        if options.get_flag("json") {
            println!("{report}");
        } else if extra.any() {
            progress("Selected components are ready.");
        } else if let Some(path) = report["python"].as_str() {
            println!("Python: {path}");
        }
        return Ok(0);
    }
    if name == "update" {
        return update(options.get_flag("json"));
    }
    if name == "hardware" {
        let hardware = acemusic::hardware::detect();
        let plan = acemusic::plan::recommend(&hardware);
        if options.get_flag("json") {
            println!(
                "{}",
                serde_json::json!({"hardware": hardware, "recommended": plan})
            );
            return Ok(0);
        }
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        println!("System    {} {}", hardware.os, hardware.arch);
        if let Some(ram) = hardware.ram_bytes {
            println!("Memory    {:.0} GiB", gib(ram));
        }
        if hardware.gpus.is_empty() {
            // Say where the search looked; a Radeon is not in nvidia-smi.
            println!(
                "GPU       none found ({})",
                match hardware.os {
                    "windows" => "nvidia-smi did not answer, no AMD adapter is listed",
                    "linux" => "nvidia-smi did not answer, no AMD card is in /sys/class/drm",
                    _ => "nvidia-smi did not answer",
                }
            );
        }
        for (position, gpu) in hardware.gpus.iter().enumerate() {
            let free = gpu
                .free_bytes
                .map(|bytes| format!(", {:.1} GiB free", gib(bytes)))
                .unwrap_or_default();
            let kind = if hardware.unified_memory {
                "unified memory"
            } else {
                "VRAM"
            };
            println!(
                "GPU {}     {} · {:.1} GiB {kind}{free}{}",
                gpu.index,
                gpu.name,
                gib(gpu.total_bytes),
                if hardware.simulated && hardware.primary() == Some(position) {
                    " (simulated)"
                } else {
                    ""
                }
            );
        }
        match plan {
            None => match hardware.musa() {
                // The MUSA stack is prepared by hand with pip, so there is no plan to apply.
                // Name the card and the document rather than the generic sentence.
                Some(gpu) => println!(
                    "No plan is measured for {name}: its MUSA PyTorch and vLLM builds are \
                     prepared by hand. The service still starts vLLM and PyTorch and uses \
                     the released drafter when drafter/ is installed. Steps and supported \
                     precisions: docs/MUSA.md.",
                    name = gpu.name
                ),
                None => println!(
                    "
No configuration is chosen automatically for this computer; the service uses its defaults."
                ),
            },
            Some(plan) => {
                use acemusic::plan::Runtime;
                let on = |value: bool| if value { "on" } else { "off" };
                println!(
                    "
Recommended ({} class{})",
                    plan.tier,
                    if plan.supported {
                        ""
                    } else {
                        ", below the supported sizes"
                    }
                );
                match plan.runtime {
                    Runtime::Mlx => {
                        println!(
                            "  Language model   4-bit unless --bits or the page asks for another"
                        )
                    }
                    Runtime::Rocm => {
                        let runtime = acemusic::plan::rocm_language_model(std::env::consts::OS);
                        println!(
                            "  Language model   {} on {runtime} (--lm-backend {runtime})",
                            plan.precision.name()
                        );
                        println!(
                            "  Audio models     PyTorch DiT and audio decoder (--backend pytorch)"
                        );
                    }
                    Runtime::Vllm => println!("  Language model   {}", plan.precision.name()),
                }
                println!(
                    "  Generation       {}",
                    if plan.staged {
                        "staged: the language model finishes before audio starts"
                    } else {
                        "streamed"
                    }
                );
                if plan.runtime != Runtime::Mlx {
                    println!("  Low-VRAM mode    {}", on(plan.low_vram));
                }
                if plan.runtime == Runtime::Vllm {
                    println!("  Vocabulary split {}", on(plan.split_vocab));
                    println!("  float16 decoder  {}", on(plan.decoder_half));
                    println!(
                        "  Draft model      {}",
                        match plan.drafter {
                            acemusic::plan::Drafter::Yes => "recommended",
                            acemusic::plan::Drafter::Untested => "not measured for this size",
                            acemusic::plan::Drafter::Unprofitable => "off: slower here",
                        }
                    );
                }
                for note in &plan.notes {
                    println!("  Note: {note}");
                }
                println!("
The service applies this by itself. Flags of `acemusic service start` (--staged, and --precision with an NVIDIA GPU, ...) override it for one launch.");
            }
        }
        return Ok(0);
    }
    if name == "download" {
        ctrlc::set_handler(|| INTERRUPTED.store(true, Ordering::Relaxed))?;
        return download(options, None);
    }
    if name == "serve" {
        // Pass the validated original arguments through without losing paths or flag spellings.
        return daemon::serve(options);
    }
    let (name, options) = if name == "service" {
        options
            .subcommand()
            .expect("clap requires a service action")
    } else {
        (name, options)
    };
    ctrlc::set_handler(|| INTERRUPTED.store(true, Ordering::Relaxed))?;
    // Service actions have their own dispatch names; top-level stop remains a song control.
    let action = if matches.subcommand_name() == Some("service") {
        match name {
            "start" => "service-start",
            "stop" => "service-stop",
            _ => unreachable!(),
        }
    } else {
        name
    };
    client::Client::new(options)?.execute(action)?;
    Ok(0)
}

fn main() {
    let code = match run() {
        Ok(code) => code,
        Err(error) if error.is::<Interrupted>() => 130,
        Err(error) if error.is::<ReportedFailure>() => 1,
        Err(error) => {
            eprintln!("Error: {error:#}");
            1
        }
    };
    std::process::exit(code);
}
