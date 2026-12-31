use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::Args;
use client::client::{Client, Launch, Process, ProcessEvent, ReceivedFile};
use client::message::Props;
use daemon::ui;

#[derive(Args, Debug)]
pub struct RunArgs {
    /// Installed inferlet name (`text-completion`, `name@hash`) or local `.wasm`/`.py`/`.js` path.
    pub inferlet: Option<String>,

    /// Explicit local `.wasm`, `.py`, or `.js` file path to upload and run.
    #[arg(long, short = 'p', value_name = "PATH")]
    pub path: Option<PathBuf>,

    /// Target model name when connected to a multi-model gateway.
    #[arg(long, short = 'm', value_name = "MODEL")]
    pub model: Option<String>,

    /// Directory to write output files emitted by the inferlet.
    #[arg(long = "out", short = 'o', value_name = "DIR")]
    pub out: Option<PathBuf>,

    /// Attach an input file the inferlet reads via `session.file(NAME)`.
    #[arg(long = "file", value_name = "NAME=PATH", value_parser = parse_file)]
    pub files: Vec<(String, PathBuf)>,

    /// Launch detached without streaming output; prints the process ID and exits.
    #[arg(long, short = 'd')]
    pub detach: bool,

    /// Sticky session identifier for gateway routing affinity.
    #[arg(long, value_name = "SESSION")]
    pub session: Option<String>,

    /// Arguments passed to the inferlet as JSON (`-- --prompt "Hello"`).
    #[arg(last = true, allow_hyphen_values = true)]
    pub arguments: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    Installed(String),
    Local { path: PathBuf },
}

fn looks_like_a_file(word: &str) -> bool {
    word.contains(['/', '\\'])
        || Path::new(word)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "wasm" | "py" | "js" | "mjs"))
}

pub fn resolve_target(inferlet: Option<&str>, path: Option<&Path>) -> Result<Target> {
    match (inferlet, path) {
        (None, None) => {
            bail!("name an inferlet to run, or pass a `.wasm`, `.py`, or `.js` file path")
        }
        (Some(inferlet), Some(path)) => bail!(
            "both an inferlet name ({inferlet:?}) and `--path {}` were given; pass one or the other (inferlet arguments go after `--`)",
            path.display()
        ),
        (Some(inferlet), None) if looks_like_a_file(inferlet) => {
            let p = Path::new(inferlet);
            if !p.exists() {
                bail!("no file at {}", p.display());
            }
            Ok(Target::Local {
                path: p.to_path_buf(),
            })
        }
        (Some(inferlet), None) => Ok(Target::Installed(inferlet.to_string())),
        (None, Some(p)) => {
            if !p.exists() {
                bail!("no file at {}", p.display());
            }
            Ok(Target::Local {
                path: p.to_path_buf(),
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Curated {
    pub root: PathBuf,
    pub dir: PathBuf,
    pub wasm: Option<PathBuf>,
    pub script: Option<PathBuf>,
    pub name: String,
}

impl Curated {
    pub fn build_hint(&self) -> String {
        format!(
            "cd {} && cargo build -p {} --release --target wasm32-wasip3",
            ui::short_path(&self.root),
            self.name
        )
    }

    pub fn artifact(&self) -> Option<&PathBuf> {
        self.script.as_ref().or(self.wasm.as_ref())
    }
}

pub fn curated_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("examples");
            if candidate.join("Cargo.toml").is_file() {
                roots.push(candidate);
                break;
            }
        }
    }
    roots
}

pub fn curated_in(roots: &[PathBuf], name: &str) -> Option<Curated> {
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return None;
    }
    let artifact = format!("{}.wasm", name.replace('-', "_"));
    roots.iter().find_map(|root| {
        let dir = root.join(name);
        let script = ["main.py", "index.js"]
            .iter()
            .map(|file| dir.join(file))
            .find(|path| path.is_file());
        if script.is_none() && !dir.join("Cargo.toml").is_file() {
            return None;
        }
        let built = std::env::var_os("CARGO_TARGET_DIR")
            .map_or_else(|| root.join("target"), PathBuf::from)
            .join("wasm32-wasip3");
        let wasm = ["release", "debug"]
            .iter()
            .map(|profile| built.join(profile).join(&artifact))
            .find(|path| path.is_file());
        Some(Curated {
            root: root.clone(),
            dir,
            wasm,
            script,
            name: name.to_string(),
        })
    })
}

fn parse_file(spec: &str) -> std::result::Result<(String, PathBuf), String> {
    match spec.split_once('=') {
        Some((name, path)) if !name.is_empty() && !path.is_empty() => {
            Ok((name.to_string(), PathBuf::from(path)))
        }
        _ => Err(format!("{spec:?} is not NAME=PATH")),
    }
}

fn read_files(files: &[(String, PathBuf)]) -> Result<client::message::Files> {
    files
        .iter()
        .map(|(name, path)| {
            let bytes =
                std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            Ok((name.clone(), serde_bytes::ByteBuf::from(bytes)))
        })
        .collect()
}

pub fn arguments_to_input(arguments: &[String]) -> String {
    if arguments.len() == 1 {
        let only = arguments[0].trim();
        if only.starts_with('{')
            && only.ends_with('}')
            && serde_json::from_str::<serde_json::Value>(only).is_ok()
        {
            return only.to_string();
        }
    }
    let mut object = serde_json::Map::new();
    let mut positional: Vec<serde_json::Value> = Vec::new();
    let mut index = 0;
    while index < arguments.len() {
        let argument = &arguments[index];
        if let Some((key, inline_val)) = flag_key_with_value(argument) {
            object.insert(key, typed(inline_val));
            index += 1;
            continue;
        }
        let Some(key) = flag_key(argument) else {
            positional.push(typed(argument));
            index += 1;
            continue;
        };
        match arguments.get(index + 1) {
            Some(next) if !is_flag(next) => {
                object.insert(key, typed(next));
                index += 2;
            }
            _ => {
                object.insert(key, serde_json::Value::Bool(true));
                index += 1;
            }
        }
    }
    if !positional.is_empty() {
        object.insert(
            "_positional".to_string(),
            serde_json::Value::Array(positional),
        );
    }
    serde_json::Value::Object(object).to_string()
}

fn is_flag(token: &str) -> bool {
    token.starts_with('-') && token.len() > 1 && token.parse::<f64>().is_err()
}

fn flag_key_with_value(token: &str) -> Option<(String, &str)> {
    let rest = token.strip_prefix("--")?;
    let (raw_key, val) = rest.split_once('=')?;
    if raw_key.is_empty() {
        return None;
    }
    Some((raw_key.replace('-', "_"), val))
}

fn flag_key(token: &str) -> Option<String> {
    if !is_flag(token) {
        return None;
    }
    match token.strip_prefix("--") {
        Some(key) if !key.is_empty() => Some(key.replace('-', "_")),
        _ => match token.strip_prefix('-') {
            Some(key) if key.len() == 1 => Some(key.to_string()),
            _ => None,
        },
    }
}

fn typed(value: &str) -> serde_json::Value {
    if let Ok(number) = value.parse::<i64>() {
        return serde_json::Value::from(number);
    }
    if let Ok(number) = value.parse::<f64>()
        && number.is_finite()
    {
        return serde_json::Value::from(number);
    }
    match value {
        "true" => serde_json::Value::Bool(true),
        "false" => serde_json::Value::Bool(false),
        other => serde_json::Value::String(other.to_string()),
    }
}

pub async fn execute(client: &Client, args: RunArgs, json_mode: bool) -> Result<ExitCode> {
    let target = resolve_target(args.inferlet.as_deref(), args.path.as_deref())?;
    let files = read_files(&args.files)?;

    let program = match target {
        Target::Local { path } => client
            .add_program(&path)
            .await
            .with_context(|| format!("uploading {}", path.display()))?,
        Target::Installed(spec) => {
            if let Some(found) = curated_in(&curated_roots(), &spec) {
                if let Some(artifact) = found.artifact() {
                    client
                        .add_program(artifact)
                        .await
                        .with_context(|| format!("uploading {}", artifact.display()))?
                } else if client
                    .check_program(&spec)
                    .await
                    .with_context(|| format!("checking whether {spec:?} is installed on server"))?
                {
                    spec
                } else {
                    bail!(
                        "{spec:?} is in this workspace at {} but has not been built; `{}` builds it",
                        ui::short_path(&found.dir),
                        found.build_hint()
                    );
                }
            } else {
                spec
            }
        }
    };

    let mut props = Props::new();
    if let Some(model) = args.model {
        props.insert("model".to_string(), serde_json::Value::String(model));
    }

    let process = client
        .launch(
            program.clone(),
            arguments_to_input(&args.arguments),
            Launch {
                capture_outputs: !args.detach,
                session: args.session,
                props,
                files,
                ..Default::default()
            },
        )
        .await
        .with_context(|| format!("launching {program}"))?;

    if args.detach {
        if json_mode {
            println!(
                "{}",
                serde_json::json!({
                    "process_id": process.id(),
                    "program": program,
                    "detached": true,
                })
            );
        } else {
            println!("{}", process.id());
        }
        return Ok(ExitCode::SUCCESS);
    }

    stream_process(client, process, args.out.as_deref()).await
}

pub async fn stream_process(
    client: &Client,
    mut process: Process,
    out_dir: Option<&Path>,
) -> Result<ExitCode> {
    let pid = process.id().to_string();
    let mut printed_any = false;
    let mut last_chunk = String::new();
    // What a program printed last left its line open: a reply it streams as
    // text, which whatever is no more of it starts a line after.
    let mut open_line = false;
    let mut files_written = 0usize;
    let mut file_write_failed = false;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\naborting process {pid}...");
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    client.terminate_process(&pid),
                )
                .await;
                return Ok(ExitCode::from(130));
            }
            ev = process.recv() => {
                let ev = ev.context("reading process output")?;
                if open_line && !matches!(ev, ProcessEvent::Stdout(_) | ProcessEvent::Stderr(_)) {
                    println!();
                    open_line = false;
                }
                match ev {
                    ProcessEvent::Stdout(text) => {
                        if !text.is_empty() {
                            printed_any = true;
                            last_chunk = text.clone();
                            open_line = !text.ends_with('\n');
                        }
                        print!("{text}");
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                    }
                    ProcessEvent::Stderr(text) => {
                        eprint!("{text}");
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                    ProcessEvent::Message(text) => {
                        if !text.is_empty() {
                            printed_any = true;
                            last_chunk = text.clone();
                        }
                        println!("{text}");
                    }
                    ProcessEvent::File(file) => match out_dir {
                        Some(dir) => match write_received(dir, &file, files_written) {
                            Ok(path) => {
                                files_written += 1;
                                eprintln!("[wrote {} ({} bytes)]", path.display(), file.data.len());
                            }
                            Err(error) => {
                                file_write_failed = true;
                                eprintln!("[could not write received file: {error:#}]");
                            }
                        },
                        None => {
                            eprintln!(
                                "[received {} ({} bytes) and dropped it; `-o .` writes it here]",
                                file.file_name(&format!("file-{files_written:04}.bin")),
                                file.data.len(),
                            );
                            files_written += 1;
                        }
                    },
                    ProcessEvent::Return(value) => {
                        let trimmed = value.trim();
                        if !trimmed.is_empty() && (!printed_any || last_chunk.trim() != trimmed) {
                            println!("{value}");
                        }
                        return Ok(if file_write_failed {
                            ExitCode::FAILURE
                        } else {
                            ExitCode::SUCCESS
                        });
                    }
                    ProcessEvent::Error(message) => {
                        eprintln!("{message}");
                        return Ok(ExitCode::FAILURE);
                    }
                }
            }
        }
    }
}

fn write_received(dir: &Path, file: &ReceivedFile, index: usize) -> Result<PathBuf> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let name = file.file_name(&format!("file-{index:04}.bin"));
    let mut components = Path::new(&name).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => {}
        _ => bail!(
            "the inferlet asked for {name:?}, which is not a plain file name in {}",
            dir.display()
        ),
    }
    let path = dir.join(&name);
    std::fs::write(&path, &file.data).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(arguments: &[&str]) -> serde_json::Value {
        let owned: Vec<String> = arguments.iter().map(|s| s.to_string()).collect();
        serde_json::from_str(&arguments_to_input(&owned)).unwrap()
    }

    fn tree(dir: &Path, name: &str, profile: Option<&str>) {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(
            dir.join(name).join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
        )
        .unwrap();
        if let Some(profile) = profile {
            let built = dir.join("target").join("wasm32-wasip3").join(profile);
            std::fs::create_dir_all(&built).unwrap();
            std::fs::write(
                built.join(format!("{}.wasm", name.replace('-', "_"))),
                b"\0asm",
            )
            .unwrap();
        }
    }

    #[test]
    fn target_and_curated_resolution_every_case() {
        assert!(looks_like_a_file("main.py"));
        assert!(looks_like_a_file("build/x.wasm"));
        assert!(!looks_like_a_file("text-completion"));
        assert!(!looks_like_a_file("text-completion@3f9a1c2b"));

        assert_eq!(
            input(&["--prompt", "The capital of France is", "--max-tokens=16"]),
            serde_json::json!({"prompt": "The capital of France is", "max_tokens": 16})
        );
        assert_eq!(
            input(&["{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}] }"]),
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}]})
        );

        if std::env::var_os("CARGO_TARGET_DIR").is_none() {
            let dir = tempfile::tempdir().unwrap();
            tree(dir.path(), "text-completion", Some("debug"));
            tree(dir.path(), "text-completion", Some("release"));
            let found = curated_in(&[dir.path().to_path_buf()], "text-completion").unwrap();
            assert!(found.wasm.unwrap().to_string_lossy().contains("/release/"));
        }
    }
}
