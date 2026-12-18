//! Decodes from a prompt of token ids and exits.
//!
//! A boot runs this before ready to time the host cover: a decode frame's
//! device time against the guest's turnaround between frames. It decodes as
//! a request does, through the guest's own step loop (`inferlet::step`), so
//! what it times is what serving pays, and through no driver and no HTTP:
//! no wire format, no tokenizer, no template.
//!
//! Input: `{"tokens": [u32, ...], "max_tokens": n, "temperature": t,
//! "top_p": p}`. It decodes `max_tokens` tokens whatever they are (an end of
//! sequence among them stops nothing). Output: `{"tokens": n}`, how many it
//! decoded.

use inferlet::eta::prelude::*;
use inferlet::step;
use serde::Deserialize;

#[derive(Deserialize)]
struct Input {
    tokens: Vec<u32>,
    max_tokens: usize,
    #[serde(default = "one")]
    temperature: f32,
    #[serde(default = "one")]
    top_p: f32,
}

fn one() -> f32 {
    1.0
}

#[inferlet::main]
async fn main(input: String) -> std::result::Result<String, String> {
    let input: Input = serde_json::from_str(&input).map_err(|e| format!("warm input: {e}"))?;
    if input.tokens.is_empty() || input.max_tokens == 0 {
        return Err("a warm run decodes at least one token from a prompt of one or more".into());
    }
    let sampling = step::Sampling {
        temperature: input.temperature,
        top_p: input.top_p,
        ..step::Sampling::default()
    };
    let prompt = step::Prompt {
        tokens: &input.tokens,
        images: &[],
        at: &[],
        ends: &[],
    };
    let mut run = step::prefill(Pipeline::new(), prompt, sampling, input.max_tokens, None).await?;
    let mut decoded = 0usize;
    loop {
        while step::wants_fire(&run) {
            step::fire(&mut run, None)?;
        }
        match step::take(&mut run).await? {
            Some(_) => decoded += 1,
            None => break,
        }
    }
    Ok(serde_json::json!({"tokens": decoded}).to_string())
}
