use std::io::Write;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use client::client::{Client, Launch, ProcessEvent};
use client::message::Props;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// One-shot user message; omit to enter an interactive multi-turn chat REPL.
    pub prompt: Option<String>,

    /// Target model name when connected to a multi-model gateway.
    #[arg(long, short = 'm', value_name = "MODEL")]
    pub model: Option<String>,

    /// Optional system prompt prepended to the conversation.
    #[arg(long, value_name = "TEXT")]
    pub system: Option<String>,

    /// Maximum completion tokens per turn.
    #[arg(long, value_name = "TOKENS", default_value_t = 1024)]
    pub max_tokens: u32,

    /// Sampling temperature.
    #[arg(long, value_name = "TEMP")]
    pub temperature: Option<f32>,
}

pub async fn execute(client: &Client, args: ChatArgs) -> Result<ExitCode> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if let Some(sys) = &args.system {
        messages.push(serde_json::json!({"role": "system", "content": sys}));
    }

    if let Some(prompt) = args.prompt {
        messages.push(serde_json::json!({"role": "user", "content": prompt}));
        let (_, code) = run_chat_turn(
            client,
            &messages,
            args.model.as_deref(),
            args.max_tokens,
            args.temperature,
        )
        .await?;
        return Ok(code);
    }

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let line = tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!();
                return Ok(ExitCode::from(130));
            }
            next = lines.next_line() => match next? {
                Some(line) => line,
                None => {
                    println!();
                    break;
                }
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit") {
            break;
        }
        if trimmed == "/clear" {
            messages.clear();
            if let Some(sys) = &args.system {
                messages.push(serde_json::json!({"role": "system", "content": sys}));
            }
            continue;
        }
        messages.push(serde_json::json!({"role": "user", "content": trimmed}));
        let (reply, code) = run_chat_turn(
            client,
            &messages,
            args.model.as_deref(),
            args.max_tokens,
            args.temperature,
        )
        .await?;
        if code != ExitCode::SUCCESS {
            messages.pop();
        } else {
            messages.push(serde_json::json!({"role": "assistant", "content": reply}));
        }
    }
    Ok(ExitCode::SUCCESS)
}

async fn run_chat_turn(
    client: &Client,
    messages: &[serde_json::Value],
    model: Option<&str>,
    max_tokens: u32,
    temperature: Option<f32>,
) -> Result<(String, ExitCode)> {
    let mut body = serde_json::json!({
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": true,
    });
    if let Some(m) = model {
        body["model"] = serde_json::Value::String(m.to_string());
    }
    if let Some(temp) = temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    let mut props = Props::new();
    if let Some(m) = model {
        props.insert(
            "model".to_string(),
            serde_json::Value::String(m.to_string()),
        );
    }

    let mut process = client
        .launch(
            "compat-openai".to_string(),
            body.to_string(),
            Launch {
                capture_outputs: true,
                props,
                ..Default::default()
            },
        )
        .await
        .context("launching built-in `compat-openai` chat handler")?;

    let pid = process.id().to_string();
    let mut reply = String::new();
    let mut printed_any = false;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!();
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    client.terminate_process(&pid),
                )
                .await;
                return Ok((reply, ExitCode::from(130)));
            }
            ev = process.recv() => {
                match ev.context("reading chat stream")? {
                    ProcessEvent::Message(frame) => {
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&frame)
                            && let Some(choices) = parsed
                                .get("data")
                                .and_then(|d| d.get("choices"))
                                .and_then(serde_json::Value::as_array)
                        {
                            for choice in choices {
                                if let Some(delta) = choice.get("delta") {
                                    if let Some(text) = delta
                                        .get("reasoning_content")
                                        .and_then(serde_json::Value::as_str)
                                        && !text.is_empty()
                                    {
                                        print!("{text}");
                                        let _ = std::io::stdout().flush();
                                        printed_any = true;
                                    }
                                    if let Some(text) =
                                        delta.get("content").and_then(serde_json::Value::as_str)
                                        && !text.is_empty()
                                    {
                                        reply.push_str(text);
                                        print!("{text}");
                                        let _ = std::io::stdout().flush();
                                        printed_any = true;
                                    }
                                }
                            }
                        }
                    }
                    ProcessEvent::Stdout(text) => {
                        reply.push_str(&text);
                        print!("{text}");
                        let _ = std::io::stdout().flush();
                        printed_any = true;
                    }
                    ProcessEvent::Stderr(text) => {
                        eprint!("{text}");
                        let _ = std::io::stderr().flush();
                    }
                    ProcessEvent::File(_) => {}
                    ProcessEvent::Return(ret) => {
                        if !printed_any && !ret.trim().is_empty() {
                            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&ret)
                                && let Some(err) = parsed
                                    .get("body")
                                    .or(Some(&parsed))
                                    .and_then(|b| b.get("error"))
                                    .and_then(|e| e.get("message"))
                                    .and_then(serde_json::Value::as_str)
                            {
                                eprintln!("chat error: {err}");
                                return Ok((reply, ExitCode::FAILURE));
                            }
                            println!("{ret}");
                        } else if printed_any {
                            println!();
                        }
                        return Ok((reply, ExitCode::SUCCESS));
                    }
                    ProcessEvent::Error(err) => {
                        if printed_any {
                            println!();
                        }
                        eprintln!("{err}");
                        return Ok((reply, ExitCode::FAILURE));
                    }
                }
            }
        }
    }
}
