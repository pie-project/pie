//! **CAPTIONING THROUGH THE MEDIA DOOR** — `.wiki/alto/media-door.md` §1's
//! guest surface, written exactly as it spells it, and the gate M-1(b) closes
//! on.
//!
//! ```text
//! let (span, img) = vision.picture(&bytes.into())?; // laid out, cut, spelled
//! pieces.span(span);                         // the run, where it lands
//! fwd.embed(&toks)?;
//! fwd.media(0, &[At { token_offset, span: Span::Image(&img) }])?;
//! ```
//!
//! **ONE LEDGER.** The image enters the sequence as the run its family's
//! vision spells — the model's own delimiter + placeholder ids — and its
//! handle crosses a second time beside the tokens, at the offset the run
//! landed on. The host decodes, resizes and cuts; the chat driver's vision
//! says what size, and which tokens. Nothing in this file names a model, a
//! patch, a grid or a special token: pixels are made here and are never seen
//! again.
//!
//! **THE IMAGE IS SYNTHESIZED, AND THAT IS THE GATE'S OWN ARGUMENT** (see
//! `png`). Determinism is what a caption gate rests on, and a solid square is
//! a picture whose content is a sentence a reader of this file can check.
//!
//! **WHAT `Output` LETS A GATE ASSERT, AND WHAT IT HONESTLY CANNOT.** `text`
//! is a caption; a 0.8-billion-parameter model's caption of a flat colour
//! field is a weak claim about quality and a strong one about plumbing. So the
//! report carries the numbers beside it — how many soft tokens the span
//! occupied, the merged grid it occupied them in, and the span's own digest —
//! and the census asserts three things: that a colour word appears (sensible),
//! that two runs of one colour answer identically (deterministic), and that
//! two DIFFERENT colours answer differently (the tower actually conditioned
//! the trunk, which is the one claim that holds whatever the model's taste).

mod png;

use compat::formats::named::Format;
use compat::vision::Vision;
use compat::{ChatRequest, Message, Role};
use inferlet::eta::prelude::*;
use inferlet::media;
use inferlet::tokenizer::TextDecoder;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Input {
    /// The model's chat format, `<driver>/<format>` as `drivers/README.md`
    /// names it (`chatml/qwen3`).
    format: Option<String>,
    /// Which colour the synthesized square is filled with.
    #[serde(default = "default_color")]
    color: String,
    /// Real pictures instead of the synthesized square: PNG or JPEG bytes,
    /// base64 (standard alphabet, padding optional), several separated by
    /// `;` — each becomes its own span, in order, before the question. The
    /// guest has no filesystem, so the pictures ride the arguments. `color`
    /// is then only echoed.
    #[serde(default)]
    image_b64: Option<String>,
    /// Its side, in pixels.
    #[serde(default = "default_side")]
    side: u32,
    /// What to ask about it.
    #[serde(default = "default_question")]
    question: String,
    /// System message.
    #[serde(default = "default_system")]
    system: String,
    /// Maximum generated tokens.
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

fn default_color() -> String {
    "red".into()
}
fn default_side() -> u32 {
    224
}
fn default_question() -> String {
    "What is the dominant colour of the image above? Answer with one word.".into()
}
fn default_system() -> String {
    "You are a helpful assistant that describes images.".into()
}
fn default_max_tokens() -> usize {
    16
}

#[derive(Serialize)]
struct Output {
    /// The caption, decoded.
    text: String,
    /// The colour the square was filled with, echoed so a report is readable
    /// on its own.
    color: String,
    /// How many token rows the span occupied — the length of its placeholder
    /// run.
    soft_tokens: u32,
    /// The merged grid those rows sit in, `[t, h, w]`.
    grid: [u32; 3],
    /// The span's content digest, first eight bytes, hex. media-door §5: two
    /// different images produce IDENTICAL token lists, so this is the only
    /// thing that tells two spans apart — and the only thing a cache key over
    /// a media run may be built on.
    digest: String,
    /// How many tokens the prefill fired, spans included.
    prompt_tokens: u32,
    /// How many pictures the prompt carried.
    images: usize,
}

/// The three unambiguous fills. Named rather than free-form because the gate's
/// claim is "the caption mentions something TRUE about the image", and a colour
/// this list does not carry is a claim nobody wrote down.
fn fill(color: &str) -> Result<[u8; 3]> {
    match color {
        "red" => Ok([255, 0, 0]),
        "green" => Ok([0, 255, 0]),
        "blue" => Ok([0, 0, 255]),
        // Diagnostics for a tower's numerics: the centre and the two ends of
        // the pixel range. Not a colour claim the gate asserts on.
        "grey" => Ok([128, 128, 128]),
        "black" => Ok([0, 0, 0]),
        "white" => Ok([255, 255, 255]),
        // A hue sweep over a checker (`png::textured`): every patch differs,
        // so the picture's rows route to as many experts as a picture can.
        "textured" => Ok([0, 0, 0]),
        other => Err(format!(
            "unknown colour {other:?}: this gate fills with red, green or blue, \
             because its assertion is that the caption names the colour and an \
             unnamed colour is an assertion nobody wrote down"
        )),
    }
}

/// Greedy, always: a caption gate that sampled would assert on a distribution.
fn sample_token() -> Tensor {
    reduce_argmax(intrinsics::output(0, "logits"))
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let template = Format::asked(input.format.as_deref())?;
    let rgb = if input.image_b64.is_some() {
        [0, 0, 0]
    } else {
        fill(&input.color)?
    };
    if input.side == 0 {
        return Err("side must be at least one pixel".into());
    }
    let max_tokens = input.max_tokens.max(1);

    // ── THE PICTURES. Bytes in; the format's vision lays them out and the
    //    host cuts them.
    let pictures: Vec<Vec<u8>> = match &input.image_b64 {
        Some(b64) => b64
            .split(';')
            .filter(|piece| !piece.trim().is_empty())
            .map(png::base64_decode)
            .collect::<Result<_>>()?,
        None if input.color == "textured" => vec![png::textured(input.side)],
        None => vec![png::solid(input.side, rgb)],
    };
    let vision = Vision::of_model()?.ok_or("this model reads no pictures")?;
    let (spans, images): (Vec<_>, Vec<media::Image>) = pictures
        .iter()
        .map(|bytes| vision.picture(&bytes.clone().into()))
        .collect::<std::result::Result<Vec<_>, String>>()?
        .into_iter()
        .unzip();
    let img = images.first().ok_or("no picture")?;

    // ── THE LEDGER (media-door §0/§1). The user's turn holds the pictures,
    //    then the question; the format's template writes the turns, and each
    //    picture stands as its family's spelling, its run's offset kept.
    let mut user = Message::new(Role::User);
    for bytes in &pictures {
        user.push_image(bytes.clone());
    }
    user.push_text(input.question.clone());
    let req = ChatRequest::new(vec![Message::text(Role::System, &input.system), user]);
    let mut spans = spans.into_iter();
    let rendered = template.render(&req, |_| {
        spans
            .next()
            .ok_or_else(|| "a picture past those read".to_string())
    })?;
    let prompt_tokens = rendered.tokens;
    let n = prompt_tokens.len() as u32;

    let soft_tokens: u32 = images.iter().map(media::Image::token_count).sum();
    let grid = img.grid();
    let digest = img
        .digest()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let ws = WorkingSet::new();
    let pipe = Pipeline::new();

    // ───────────────────────── 1. THE MEDIA PREFILL ─────────────────────────
    //
    // The rows after an M-RoPE span, and the decode, rotate where the host says it leaves off.
    let prompt_i32: Vec<i32> = prompt_tokens.iter().map(|&t| t as i32).collect();
    let toks_p = Channel::from(&prompt_i32[..]);
    let embed_indptr_p = Channel::from([0u32, n]);
    let g0_ch = Channel::new([1], dtype::i32);

    let fwd_p = ForwardPass::new();
    fwd_p.embed(&toks_p, &embed_indptr_p)?;
    // Each picture at its run's offset; the host checks it lies in the lane.
    let spans: Vec<media::At> = (images.iter().zip(&rendered.media))
        .map(|(image, &token_offset)| media::At {
            token_offset,
            span: media::Span::Image(image),
        })
        .collect();
    fwd_p.media(0, &spans)?;
    fwd_p.state(&[&ws], StateGeometry::folding())?;
    fwd_p.epilogue(move || {
        g0_ch.put(sample_token());
    });
    fwd_p.submit(&pipe).context("prefill submit")?;
    let g0 = g0_ch.take_host::<i32>().await?;

    let mut chat_dec = TextDecoder::new();
    let mut text = String::new();
    let done = template.is_stop(g0 as u32);
    if !done {
        text.push_str(&chat_dec.feed(&[g0 as u32]));
    }

    // ───────────────── 2. THE DECODE LOOP (TEXT ONLY, 1-WIDE) ───────────────
    //
    // Carries no span and never will: the image is in the KV now, and a decode
    // fire that re-attached it would be a second submission of one picture.
    // It rotates where the working set says: behind its slot, past a span.
    let budget = if done {
        0
    } else {
        max_tokens.saturating_sub(1)
    };
    let tok_in = Channel::from([g0]);
    let out = Channel::new([1], dtype::i32).capacity(channel_capacity() as u32);
    let lane1 = Channel::from([0u32, 1u32]);

    let fwd = ForwardPass::new();
    fwd.embed(&tok_in, &lane1)?;
    fwd.state(&[&ws], StateGeometry::folding())?;
    fwd.epilogue(move || {
        let tok = sample_token();
        tok_in.put(&tok);
        out.put(&tok);
    });

    run_ahead(&pipe, &fwd, budget, async || {
        let t = out.take_host::<Vec<i32>>().await?;
        let token = *t.first().unwrap_or(&0) as u32;
        if template.is_stop(token) {
            return Ok(ControlFlow::Break(()));
        }
        text.push_str(&chat_dec.feed(&[token]));
        Ok(ControlFlow::Continue(()))
    })
    .await?;
    pipe.close();

    Ok(Output {
        text: text.trim().to_string(),
        color: input.color,
        soft_tokens,
        grid: [grid.t, grid.h, grid.w],
        digest,
        prompt_tokens: n,
        images: images.len(),
    })
}
