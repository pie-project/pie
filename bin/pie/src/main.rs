//! Thin Pie CLI client (`pie`).
//!
//! Pure network client connecting to a running `pie-server` or `pie-gateway`
//! over the Pie WebSocket protocol (`/_pie/ws`). Carries zero GPU, engine,
//! runtime, or compiler dependencies.

mod chat;
mod run;

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use client::client::Client;
use client::crypto::ParsedPrivateKey;
use daemon::ui;

#[derive(Parser, Debug)]
#[command(
    name = "pie",
    version,
    about = "Pie — Thin CLI client for a running `pie-server` or `pie-gateway`",
    disable_help_subcommand = true
)]
struct Cli {
    /// Target `pie-server` or `pie-gateway` (`host:port`, `ws://...`, or `http://...`;
    /// defaults to `[server].listen` in `--config`, else `127.0.0.1:8080`).
    #[arg(long, short = 's', global = true, value_name = "ADDR_OR_URL")]
    server: Option<String>,

    /// Explicit config file (`config.toml`) from which `[server].listen` is read when `--server` is omitted.
    #[arg(long, short = 'c', global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Tenant namespace (`<tenant>/<username>`).
    #[arg(long, global = true, default_value = "default")]
    tenant: String,

    /// Client username (`<tenant>/<username>`).
    #[arg(long, global = true, default_value = "pie-cli")]
    username: String,

    /// Explicit `x-pie-identity` header override.
    #[arg(long, global = true, value_name = "IDENTITY")]
    identity: Option<String>,

    /// Optional PEM or OpenSSH private key file for public-key authentication.
    #[arg(long, global = true, value_name = "PATH")]
    key: Option<PathBuf>,

    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run a local `.wasm`/`.py`/`.js` inferlet or a server-installed program.
    Run(run::RunArgs),

    /// Interactive terminal chat or single-turn prompt via the model's driver.
    Chat(chat::ChatArgs),

    /// Upload and install a `.wasm`, `.py`, or `.js` inferlet onto the server.
    Install {
        /// Local inferlet file (`.wasm`, `.py`, `.js`).
        path: PathBuf,
    },

    /// Show served model(s), weights version, and KV cache utilization.
    Models,

    /// Show server model status and active process count.
    Status,

    /// Measure round-trip WebSocket ping latency to the server.
    Ping,

    /// List running inferlet processes on the server.
    #[command(visible_alias = "list")]
    Ps,

    /// Attach to a running inferlet process and stream its output.
    Attach {
        /// Process UUID (or unambiguous UUID prefix).
        process_id: String,

        /// Directory to write output files emitted by the process.
        #[arg(long = "out", short = 'o', value_name = "DIR")]
        out: Option<PathBuf>,
    },

    /// Terminate a running inferlet process.
    #[command(visible_alias = "kill")]
    Abort {
        /// Process UUID (or unambiguous UUID prefix).
        process_id: String,
    },

    /// Hot-reload weights on the running server from a checkpoint or `.zt` path.
    Reload {
        /// Path (on the server host) to the replacement `.zt` artifact or checkpoint directory.
        path: PathBuf,

        /// Explicit weights version number (defaults to current + 1).
        #[arg(long)]
        version: Option<u64>,
    },

    /// List or delete persistent KV handle snapshots on the server.
    Snapshot {
        #[command(subcommand)]
        cmd: SnapshotCmd,
    },
}

#[derive(Subcommand, Debug)]
enum SnapshotCmd {
    /// List persistent KV snapshots matching an optional prefix.
    List {
        #[arg(default_value = "")]
        prefix: String,
    },
    /// Delete a saved persistent KV snapshot by name.
    #[command(visible_alias = "rm")]
    Delete {
        /// Snapshot name to delete.
        name: String,
    },
}

fn main() -> ExitCode {
    ui::die_quietly_on_closed_pipe();
    run_main()
}

#[tokio::main]
async fn run_main() -> ExitCode {
    let cli = Cli::parse();
    let json_mode = cli.json;
    match dispatch(cli).await {
        Ok(code) => code,
        Err(error) => {
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": false,
                        "error": format!("{error:#}"),
                    })
                );
            } else {
                ui::report_error(&error);
            }
            ExitCode::FAILURE
        }
    }
}

fn normalize_host_port(authority: &str) -> String {
    if let Ok(sock) = authority.parse::<SocketAddr>() {
        return sock.to_string();
    }
    if let Ok(ip) = authority.parse::<IpAddr>() {
        return SocketAddr::new(ip, 8080).to_string();
    }
    if authority.starts_with('[') {
        if authority.contains("]:") {
            return authority.to_string();
        }
        return format!("{authority}:8080");
    }
    if !authority.contains(':') {
        return format!("{authority}:8080");
    }
    authority.to_string()
}

fn build_ws_endpoint(scheme: &str, rest: &str) -> (String, String) {
    let trimmed = rest.trim_end_matches('/');
    if let Some((authority, path)) = trimmed.split_once('/') {
        let host = normalize_host_port(authority);
        (host.clone(), format!("{scheme}://{host}/{path}"))
    } else {
        let host = normalize_host_port(trimmed);
        (host.clone(), format!("{scheme}://{host}/_pie/ws"))
    }
}

fn resolve_ws_url(
    server_flag: Option<&str>,
    config_flag: Option<&Path>,
) -> Result<(String, String)> {
    let raw = match server_flag {
        Some(explicit) => explicit.trim().to_string(),
        None => listen_from_config(config_flag)?,
    };
    if raw.is_empty() {
        bail!("server address cannot be empty");
    }
    if let Some(rest) = raw.strip_prefix("ws://") {
        return Ok(build_ws_endpoint("ws", rest));
    }
    if let Some(rest) = raw.strip_prefix("wss://") {
        return Ok(build_ws_endpoint("wss", rest));
    }
    if let Some(rest) = raw.strip_prefix("http://") {
        return Ok(build_ws_endpoint("ws", rest));
    }
    if let Some(rest) = raw.strip_prefix("https://") {
        return Ok(build_ws_endpoint("wss", rest));
    }
    Ok(build_ws_endpoint("ws", &raw))
}

fn listen_from_config(config_path: Option<&Path>) -> Result<String> {
    let Some(path) = config_path else {
        return Ok("127.0.0.1:8080".to_string());
    };
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading config file {}", path.display()))?;
    let table: toml::Table =
        toml::from_str(&text).with_context(|| format!("parsing TOML in {}", path.display()))?;
    let listen = table
        .get("server")
        .and_then(|s| s.get("listen"))
        .or_else(|| table.get("listen"))
        .and_then(toml::Value::as_str)
        .unwrap_or("127.0.0.1:8080");
    let parsed: SocketAddr = listen
        .parse()
        .with_context(|| format!("invalid `listen = {listen:?}` in {}", path.display()))?;
    if parsed.port() == 0 {
        bail!(
            "{} configures ephemeral port 0 (`listen = {listen:?}`); pass `--server <host:port>` explicitly",
            path.display()
        );
    }
    let host = match parsed.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v6) if v6.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    };
    Ok(SocketAddr::new(host, parsed.port()).to_string())
}

async fn connect_authenticated(cli: &Cli) -> Result<(String, Client)> {
    let (display_addr, ws_url) = resolve_ws_url(cli.server.as_deref(), cli.config.as_deref())?;
    let identity = cli
        .identity
        .clone()
        .unwrap_or_else(|| format!("{}/{}", cli.tenant, cli.username));
    let key = match &cli.key {
        Some(path) => {
            let pem = std::fs::read_to_string(path)
                .with_context(|| format!("reading private key {}", path.display()))?;
            Some(
                ParsedPrivateKey::parse(&pem)
                    .with_context(|| format!("parsing private key {}", path.display()))?,
            )
        }
        None => None,
    };
    let client = Client::connect_with_identity(&ws_url, &identity)
        .await
        .with_context(|| {
            format!(
                "cannot connect to Pie server at {display_addr} ({ws_url}); start `pie-server` (single-node) or `pie-gateway` (cluster) first"
            )
        })?;
    client
        .authenticate(&cli.username, key.as_ref())
        .await
        .with_context(|| format!("authenticating as `{}` at {display_addr}", cli.username))?;
    Ok((display_addr, client))
}

fn is_full_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    bytes.iter().enumerate().all(|(idx, &b)| match idx {
        8 | 13 | 18 | 23 => b == b'-',
        _ => b.is_ascii_hexdigit(),
    })
}

async fn resolve_process_id(client: &Client, prefix: &str) -> Result<String> {
    let prefix = prefix.trim();
    if prefix.is_empty() {
        bail!("process ID or prefix cannot be empty");
    }
    if is_full_uuid(prefix) {
        return Ok(prefix.to_string());
    }
    let all = client.list_processes().await?;
    let mut matches: Vec<String> = all
        .into_iter()
        .filter(|id| id.starts_with(prefix))
        .collect();
    match matches.len() {
        1 => Ok(matches.swap_remove(0)),
        0 => bail!("no running process matches `{prefix}`"),
        n => bail!("process prefix `{prefix}` is ambiguous ({n} matches); give more characters"),
    }
}

async fn dispatch(cli: Cli) -> Result<ExitCode> {
    let (addr, client) = connect_authenticated(&cli).await?;
    let json_mode = cli.json;
    let res = match cli.command {
        Command::Run(args) => run::execute(&client, args, json_mode).await,
        Command::Chat(args) => chat::execute(&client, args).await,
        Command::Install { path } => {
            let pinned = client
                .add_program(&path)
                .await
                .with_context(|| format!("installing {}", path.display()))?;
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "program": pinned,
                        "path": path.display().to_string(),
                    })
                );
            } else {
                println!("{pinned}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Models => {
            let raw = client
                .query(client::message::QUERY_MODEL_STATUS, String::new())
                .await?;
            let status: serde_json::Value = serde_json::from_str(&raw)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                print_model_status(&addr, &status);
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Status => {
            let raw = client
                .query(client::message::QUERY_MODEL_STATUS, String::new())
                .await?;
            let model_status: serde_json::Value = serde_json::from_str(&raw)?;
            let processes = client.list_process_infos().await?;
            if json_mode {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "server": addr,
                        "models": model_status,
                        "running_processes": processes.len(),
                    }))?
                );
            } else {
                print_model_status(&addr, &model_status);
                println!("active processes: {}", processes.len());
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Ping => {
            let t0 = Instant::now();
            client.ping().await?;
            let rtt = t0.elapsed();
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "server": addr,
                        "ok": true,
                        "rtt_ms": rtt.as_secs_f64() * 1000.0,
                    })
                );
            } else {
                println!("pong from {addr} ({:.2} ms)", rtt.as_secs_f64() * 1000.0);
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Ps => {
            let infos = client.list_process_infos().await?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&infos)?);
            } else if infos.is_empty() {
                println!("no running processes on {addr}");
            } else {
                let mut table = ui::Table::new(
                    [
                        ui::Align::Left,
                        ui::Align::Left,
                        ui::Align::Left,
                        ui::Align::Right,
                    ],
                    2,
                );
                table.push(ui::Row::new(
                    ui::Mark::Plain,
                    [
                        "PROCESS ID".to_string(),
                        "PROGRAM".to_string(),
                        "OWNER".to_string(),
                        "ELAPSED".to_string(),
                    ],
                ));
                for info in infos {
                    let owner = if info.tenant.is_empty() && info.username.is_empty() {
                        "-".to_string()
                    } else {
                        format!("{}/{}", info.tenant, info.username)
                    };
                    table.push(ui::Row::new(
                        ui::Mark::Chosen,
                        [
                            info.id,
                            if info.program.is_empty() {
                                "-".to_string()
                            } else {
                                info.program
                            },
                            owner,
                            ui::duration(Duration::from_secs(info.elapsed_secs)),
                        ],
                    ));
                }
                let palette = ui::Palette::for_stream(ui::Stream::Stdout);
                table.print(&palette);
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Attach { process_id, out } => {
            let full_id = resolve_process_id(&client, &process_id).await?;
            let process = client.attach_process(&full_id).await?;
            run::stream_process(&client, process, out.as_deref()).await
        }
        Command::Abort { process_id } => {
            let full_id = resolve_process_id(&client, &process_id).await?;
            client.terminate_process(&full_id).await?;
            if json_mode {
                println!("{}", serde_json::json!({"terminated": full_id, "ok": true}));
            } else {
                println!("terminated {full_id}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Reload { path, version } => {
            let is_loopback = addr
                .parse::<SocketAddr>()
                .is_ok_and(|sa| sa.ip().is_loopback())
                || addr.starts_with("localhost:");
            let target_path = if is_loopback && path.exists() {
                std::fs::canonicalize(&path).unwrap_or(path)
            } else {
                path
            };
            let answer = client
                .reload_weights(&target_path.to_string_lossy(), version)
                .await
                .with_context(|| format!("reloading weights from {}", target_path.display()))?;
            let reloaded: serde_json::Value = serde_json::from_str(&answer)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&reloaded)?);
            } else {
                let whole = |key: &str| reloaded.get(key).and_then(serde_json::Value::as_u64);
                let seconds = reloaded
                    .get("seconds")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(0.0);
                println!(
                    "{addr} serves {} as weights version {} — {} written in {}",
                    ui::short_path(&target_path),
                    whole("version").unwrap_or(0),
                    ui::bytes(whole("bytes").unwrap_or(0)),
                    ui::duration(Duration::from_secs_f64(seconds)),
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Snapshot { cmd } => match cmd {
            SnapshotCmd::List { prefix } => {
                let raw = client.list_snapshots(&prefix).await?;
                let parsed: serde_json::Value = serde_json::from_str(&raw)?;
                if json_mode {
                    println!("{}", serde_json::to_string_pretty(&parsed)?);
                } else if let Some(list) = parsed
                    .get("snapshots")
                    .and_then(serde_json::Value::as_array)
                {
                    if list.is_empty() {
                        println!("no snapshots matching `{prefix}`");
                    } else {
                        let mut table = ui::Table::new(
                            [ui::Align::Left, ui::Align::Right, ui::Align::Right],
                            1,
                        );
                        table.push(ui::Row::new(
                            ui::Mark::Plain,
                            [
                                "NAME".to_string(),
                                "TOKENS".to_string(),
                                "BYTES".to_string(),
                            ],
                        ));
                        for item in list {
                            let name = item
                                .get("name")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("-")
                                .to_string();
                            let tokens = item
                                .get("tokens")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(0)
                                .to_string();
                            let bytes = ui::bytes(
                                item.get("bytes")
                                    .and_then(serde_json::Value::as_u64)
                                    .unwrap_or(0),
                            );
                            table.push(ui::Row::new(ui::Mark::Chosen, [name, tokens, bytes]));
                        }
                        let palette = ui::Palette::for_stream(ui::Stream::Stdout);
                        table.print(&palette);
                    }
                } else {
                    println!("{raw}");
                }
                Ok(ExitCode::SUCCESS)
            }
            SnapshotCmd::Delete { name } => {
                client.delete_snapshot(&name).await?;
                if json_mode {
                    println!("{}", serde_json::json!({"deleted": name, "ok": true}));
                } else {
                    println!("deleted snapshot {name}");
                }
                Ok(ExitCode::SUCCESS)
            }
        },
    };
    let _ = tokio::time::timeout(Duration::from_secs(2), client.close()).await;
    res
}

fn print_model_status(addr: &str, status: &serde_json::Value) {
    println!("server: {addr}");
    let Some(map) = status.as_object() else {
        println!("{status}");
        return;
    };
    let mut models: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for key in map.keys() {
        if let Some(model) = key.strip_suffix(".weights_version") {
            models.insert(model.to_string());
        }
    }
    for model in models {
        let ver = map
            .get(&format!("{model}.weights_version"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let used = map
            .get(&format!("{model}.kv_pages_used"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let total = map
            .get(&format!("{model}.kv_pages_total"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        println!("model:  {model} (weights v{ver}, kv pages {used}/{total})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use client::message::{ClientMessage, ProcessInfo, ServerMessage};
    use futures::{SinkExt, StreamExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};

    #[test]
    fn url_and_config_resolution_every_case() {
        let (_, ws) = resolve_ws_url(Some("127.0.0.1:9090"), None).unwrap();
        assert_eq!(ws, "ws://127.0.0.1:9090/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("http://10.0.0.2:8080/"), None).unwrap();
        assert_eq!(ws, "ws://10.0.0.2:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("https://pie.example.com"), None).unwrap();
        assert_eq!(ws, "wss://pie.example.com:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("ws://127.0.0.1:8080/"), None).unwrap();
        assert_eq!(ws, "ws://127.0.0.1:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("http://127.0.0.1:8080/_pie/ws"), None).unwrap();
        assert_eq!(ws, "ws://127.0.0.1:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("::1"), None).unwrap();
        assert_eq!(ws, "ws://[::1]:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(Some("gpu-box"), None).unwrap();
        assert_eq!(ws, "ws://gpu-box:8080/_pie/ws");

        let (_, ws) = resolve_ws_url(None, None).unwrap();
        assert_eq!(ws, "ws://127.0.0.1:8080/_pie/ws");

        let tmp = tempfile::tempdir().unwrap();
        let cfg = tmp.path().join("config.toml");
        std::fs::write(&cfg, "[server]\nlisten = \"0.0.0.0:18080\"\n").unwrap();
        let (disp, ws) = resolve_ws_url(None, Some(&cfg)).unwrap();
        assert_eq!(disp, "127.0.0.1:18080");
        assert_eq!(ws, "ws://127.0.0.1:18080/_pie/ws");

        let cfg_v6 = tmp.path().join("v6.toml");
        std::fs::write(&cfg_v6, "[server]\nlisten = \"[::]:18080\"\n").unwrap();
        let (disp, ws) = resolve_ws_url(None, Some(&cfg_v6)).unwrap();
        assert_eq!(disp, "[::1]:18080");
        assert_eq!(ws, "ws://[::1]:18080/_pie/ws");

        let cfg_zero = tmp.path().join("zero.toml");
        std::fs::write(&cfg_zero, "[server]\nlisten = \"127.0.0.1:0\"\n").unwrap();
        assert!(resolve_ws_url(None, Some(&cfg_zero)).is_err());
    }

    #[tokio::test]
    async fn thin_client_speaks_wire_protocol_to_mock_gateway() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(tcp).await.unwrap();
            while let Some(Ok(Message::Binary(frame))) = ws.next().await {
                let msg: ClientMessage = rmp_serde::from_slice(&frame).unwrap();
                let resp = match msg {
                    ClientMessage::AuthIdentify { corr_id, .. } => ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: "Authenticated (Engine disabled authentication)".into(),
                    },
                    ClientMessage::Ping { corr_id } => ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: "pong".into(),
                    },
                    ClientMessage::ListProcesses { corr_id } => ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: serde_json::to_string(&vec![ProcessInfo {
                            id: "11111111-2222-3333-4444-555555555555".into(),
                            tenant: "default".into(),
                            username: "pie-cli".into(),
                            program: "driver".into(),
                            input: "{}".into(),
                            elapsed_secs: 7,
                        }])
                        .unwrap(),
                    },
                    _ => break,
                };
                let bytes = rmp_serde::to_vec_named(&resp).unwrap();
                ws.send(Message::Binary(bytes.into())).await.unwrap();
            }
        });

        let cli = Cli::parse_from(["pie", "--server", &addr.to_string(), "ping"]);
        let (_, client) = connect_authenticated(&cli).await.unwrap();
        client.ping().await.unwrap();
        let resolved = resolve_process_id(&client, "11111111").await.unwrap();
        assert_eq!(resolved, "11111111-2222-3333-4444-555555555555");
        let _ = client.close().await;
        server_task.abort();
    }
}
