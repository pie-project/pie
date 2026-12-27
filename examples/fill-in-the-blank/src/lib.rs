//! Fill in the blank: a text with blanks in, the tokens a masked language
//! model reads into each of them out, each with its probability.
//!
//! A blank is the token the model's tokenizer gives the role `mask`. The
//! whole text is one pass of a lane, its `logits` read out at the blanks'
//! rows: every blank is read with the others blank.

use inferlet::eta::prelude::*;
use inferlet::{model, tokenizer};
use serde::{Deserialize, Serialize};

/// How a text writes a blank.
const BLANK: &str = "[MASK]";

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The text, its blanks `[MASK]`.
    text: String,
    /// How many tokens to answer a blank, likeliest first.
    top: usize,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            text: String::new(),
            top: 5,
        }
    }
}

#[derive(Serialize)]
struct Word {
    token: String,
    id: u32,
    probability: f32,
}

#[derive(Serialize)]
struct Output {
    /// Each blank's tokens, the blanks in the text's order.
    blanks: Vec<Vec<Word>>,
}

/// `text`'s tokens, wrapped as the model's tokenizer wraps one, and the rows
/// its blanks lie at. The spaces before a blank are the blank's: the tokens
/// that fill it open with them.
fn tokens(text: &str) -> Result<(Vec<u32>, Vec<u32>)> {
    let mask = tokenizer::role("mask")?;
    let mut ids: Vec<u32> = model::role("bos").into_iter().collect();
    let mut blanks = Vec::new();
    let mut parts = text.split(BLANK).peekable();
    while let Some(part) = parts.next() {
        let blank = parts.peek().is_some();
        let part = if blank { part.trim_end() } else { part };
        if !part.is_empty() {
            ids.extend(model::encode(part));
        }
        if blank {
            blanks.push(ids.len() as u32);
            ids.push(mask);
        }
    }
    ids.extend(model::role("eos"));
    Ok((ids, blanks))
}

/// The `top` likeliest of `logits`, by their softmax.
fn likeliest(logits: &[f32], top: usize) -> Vec<(u32, f32)> {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = logits.iter().map(|l| (l - most).exp()).sum();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    order
        .into_iter()
        .take(top)
        .map(|id| (id, (logits[id as usize] - most).exp() / total))
        .collect()
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let lane = model::lane_of(&[])?;
    let width = (lane.outputs.iter())
        .find(|output| output.name == "logits")
        .map(|output| output.width)
        .ok_or("this model fills no blank: it writes no `logits` (is its part `mlm` served?)")?;
    let (ids, blanks) = tokens(&input.text)?;
    if blanks.is_empty() {
        return Err(format!("the text holds no blank: write one `{BLANK}`"));
    }
    let most = model::max_pass_rows() as usize;
    if ids.len() > most {
        return Err(format!(
            "the text is {} tokens, and one pass holds {most}",
            ids.len()
        ));
    }

    let (rows, count) = (ids.len() as u32, blanks.len() as u32);
    let pipe = Pipeline::new();
    let pass = ForwardPass::new();
    pass.release_on_drop();
    let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    pass.embed(&Channel::from(ids), &Channel::from([0u32, rows]))?;
    pass.readout(&Channel::from(blanks))?;
    if lane.state {
        pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
    }
    let out = Channel::new([count, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, "logits", count)));
    pass.submit(&pipe)?;
    let logits: Vec<f32> = out.take_host().await?;
    pipe.close();

    let blanks = (logits.chunks(width as usize))
        .map(|row| {
            (likeliest(row, input.top).into_iter())
                .map(|(id, probability)| {
                    let token = model::decode(&[id]).map_err(|e| format!("{e:?}"))?;
                    Ok(Word {
                        token,
                        id,
                        probability,
                    })
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    Ok(Output { blanks })
}
