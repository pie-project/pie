//! Decodes from a prompt of token ids and exits.
//!
//! A boot runs this before ready to time the host cover: a decode frame's
//! device time against the guest's turnaround between frames. It decodes as
//! a request does, through the guest's own step loop (`inferlet::step`), so
//! what it times is what serving pays, and through no driver and no HTTP:
//! no wire format, no tokenizer, no template. The inputs its lane reads
//! besides tokens (positions its program is given, say) are bound zeros:
//! nothing here reads a token it decodes.
//!
//! Input: `{"tokens": [u32, ...], "max_tokens": n, "temperature": t,
//! "top_p": p, "ends": [n, ...]}`. It decodes `max_tokens` tokens whatever
//! they are (an end of sequence among them stops nothing). Output:
//! `{"tokens": [u32, ...]}`, the ids it decoded.

use inferlet::eta::prelude::*;
use inferlet::model::{InputAxis, MultipleUpTo, RowCount};
use inferlet::pie::inferlet::types::Dtype as Wit;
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
    /// Where in the prompt a recurrent state is kept, as a chat's is where
    /// its messages end.
    #[serde(default)]
    ends: Vec<u32>,
}

fn one() -> f32 {
    1.0
}

/// Binds zeros to each input `lane` reads, over its `rows` rows: one row
/// a lane input's, the rows a row input's count states. A voxel input has
/// no zeros that stand for a picture and is refused by name.
fn zeros(pass: &ForwardPass, lane: u32, _start: u32, rows: u32) -> inferlet::Result<()> {
    for decl in model::lane_of(&[])?.inputs {
        let ch = match decl.axis {
            InputAxis::Lane => filled([decl.width], decl.dtype),
            InputAxis::Row => {
                let rows = match decl.rows {
                    Some(RowCount::Exact(n)) => n,
                    Some(
                        RowCount::Multiple(n)
                        | RowCount::MultipleUpTo(MultipleUpTo { multiple: n, .. }),
                    ) if n > 0 => rows.div_ceil(n) * n,
                    _ => rows,
                };
                filled([rows, decl.width], decl.dtype)
            }
            InputAxis::Voxel => {
                return Err(format!(
                    "the warm run binds zeros, and no zeros stand for the voxel input `{}`",
                    decl.name
                ));
            }
        };
        pass.input(lane, &decl.name, &ch)?;
    }
    Ok(())
}

/// A channel of `shape`, zeros of `dtype`.
fn filled<const N: usize>(shape: [u32; N], dtype: Wit) -> Channel {
    let n = shape.iter().product::<u32>() as usize;
    match dtype {
        Wit::Bool => Channel::from_shaped(shape, vec![false; n]),
        Wit::I32 => Channel::from_shaped(shape, vec![0i32; n]),
        Wit::U32 => Channel::from_shaped(shape, vec![0u32; n]),
        Wit::F32 => Channel::from_shaped(shape, vec![0.0f32; n]),
    }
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
        ends: &input.ends,
        heard: &[],
        kept: None,
        inputs: Some(std::rc::Rc::new(zeros)),
    };
    let mut run = step::prefill(Pipeline::new(), prompt, sampling, input.max_tokens, None).await?;
    let mut decoded: Vec<u32> = Vec::new();
    loop {
        while step::wants_fire(&run) {
            step::fire(&mut run, None)?;
        }
        match step::take(&mut run).await? {
            Some((token, _)) => decoded.push(token),
            None => break,
        }
    }
    Ok(serde_json::json!({"tokens": decoded}).to_string())
}
