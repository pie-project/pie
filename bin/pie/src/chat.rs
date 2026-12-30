use std::io::Write;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::Args;
use client::client::{Client, Served};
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

    let mut answer = client
        .serve(
            "POST",
            "/v1/chat/completions",
            vec![("content-type".into(), "application/json".into())],
            serde_json::to_vec(&body)?,
            props,
        )
        .await
        .context("sending the chat request")?;

    let mut status = 0u16;
    // The SSE stream's unread tail, or a failed answer's body, as bytes: a
    // chunk may end inside a character.
    let mut held: Vec<u8> = Vec::new();
    let mut reply = String::new();
    let mut printed_any = false;
    let mut thinking = false;
    let mut stopped = false;
    let mut say = |text: &str, reply: Option<&mut String>| {
        if let Some(reply) = reply {
            reply.push_str(text);
        }
        print!("{text}");
        let _ = std::io::stdout().flush();
        printed_any = true;
    };

    loop {
        let part = tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!();
                // Dropping the answer leaves it: its driver runs to its end.
                return Ok((reply, ExitCode::from(130)));
            }
            part = answer.recv() => part,
        };
        match part {
            Some(Served::Head { status: head, .. }) => status = head,
            Some(Served::Chunk(bytes)) => {
                held.extend_from_slice(&bytes);
                if status >= 400 {
                    continue;
                }
                // Each complete SSE event: `data: <json>` lines, ended by a
                // blank line.
                while let Some(end) = held.windows(2).position(|pair| pair == b"\n\n") {
                    let event: Vec<u8> = held.drain(..end + 2).collect();
                    let event = String::from_utf8_lossy(&event);
                    for data in event.lines().filter_map(|line| line.strip_prefix("data:")) {
                        let data = data.trim();
                        if data == "[DONE]" {
                            continue;
                        }
                        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) else {
                            continue;
                        };
                        let choices = parsed.get("choices").and_then(serde_json::Value::as_array);
                        for choice in choices.into_iter().flatten() {
                            stopped |= choice["finish_reason"] == "length";
                            let Some(delta) = choice.get("delta") else {
                                continue;
                            };
                            if let Some(text) = delta
                                .get("reasoning_content")
                                .and_then(serde_json::Value::as_str)
                                .filter(|text| !text.is_empty())
                            {
                                thinking = true;
                                say(text, None);
                            }
                            if let Some(text) = delta
                                .get("content")
                                .and_then(serde_json::Value::as_str)
                                .filter(|text| !text.is_empty())
                            {
                                if std::mem::take(&mut thinking) {
                                    say("\n\n", None);
                                }
                                say(text, Some(&mut reply));
                            }
                        }
                    }
                }
            }
            Some(Served::End) if status < 400 => {
                if printed_any {
                    println!();
                }
                if stopped {
                    eprintln!(
                        "the answer was cut short: it has {max_tokens} tokens at most \
                         (--max-tokens), fewer where the model's context is full"
                    );
                }
                return Ok((reply, ExitCode::SUCCESS));
            }
            Some(Served::End) => {
                let held = String::from_utf8_lossy(&held).into_owned();
                let said = serde_json::from_str::<serde_json::Value>(&held)
                    .ok()
                    .and_then(|body| {
                        let error = body.get("error")?;
                        error
                            .get("message")
                            .or(Some(error))
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string)
                    })
                    .unwrap_or(held);
                eprintln!("chat error ({status}): {said}");
                return Ok((reply, ExitCode::FAILURE));
            }
            Some(Served::Abort(why)) => {
                if printed_any {
                    println!();
                }
                eprintln!("the answer was cut short: {why}");
                return Ok((reply, ExitCode::FAILURE));
            }
            Some(Served::Refused(why)) => {
                eprintln!("chat error: {why}");
                return Ok((reply, ExitCode::FAILURE));
            }
            None => anyhow::bail!("the connection closed before the answer ended"),
        }
    }
}
