//! Generates with attention sinks and a sliding recent-token window.
//!
//! The prompt is prefilled once with normal causal attention. During decoding,
//! each query attends to the first `sink_size` positions and the most recent
//! `window_size` positions; `sink_size: 0` is a plain sliding window. Masked
//! KV remains allocated in this example.
//!
//! Nothing is folded: a mask speaks only of the rows past a set's committed
//! boundary (column `c` is slot `folded + c`), and this one hides committed
//! rows between the sink and the window, so the set keeps every row
//! unfolded and its boundary at 0, where columns are slots.
//!
//! On a model with recurrent layers too, the sink/window mask is a mask over
//! the ATTENTION layers only: a recurrence has no key it can decline to read.
//! Unfolded, its rows stay in the buffer and each fire replays them, so a
//! decode past the largest activation rung's tokens is refused by name there
//! until a fold can commit some rows and drop others.

use compat::formats::named::Format;
use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Input {
    /// The model's chat format, `<driver>/<format>` as `drivers/README.md`
    /// names it (`chatml/qwen3`).
    format: Option<String>,
    #[serde(default = "default_prompt")]
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_sink_size")]
    sink_size: u32,
    #[serde(default = "default_window_size")]
    window_size: u32,
}

fn default_prompt() -> String {
    "Tell me a long story about a cat.".into()
}

fn default_max_tokens() -> usize {
    512
}

fn default_sink_size() -> u32 {
    4
}

fn default_window_size() -> u32 {
    64
}

/// The report every KV-policy program here answers with (`tova-attention`,
/// `snapkv-eviction`, ...): the text, the counts, and what the policy did.
/// A benchmark client (pie-project/benchmarks' `pie_bench.py`) reads `count`; a
/// bare string is not a reply it can parse.
#[derive(Serialize)]
struct Output {
    sampler: &'static str,
    /// The continuation, greedily decoded.
    text: String,
    /// How many tokens it is.
    count: usize,
    /// Prompt tokens, chat-templated.
    prompt_len: u32,
    /// Leading positions every decode query may see.
    sink_size: u32,
    /// Recent positions a decode query may see (the input, floored at 1).
    window_size: u32,
    /// KV positions live at the last fire: the prompt plus every token fed
    /// back.
    kv_len: u32,
    /// Keys the last fire's query could see, counted from the same rule that
    /// built the first decode row (the rows after it evolve on the device).
    /// The prefill is causal and sees the whole prompt; a decode row sees at
    /// most `sink_size + window_size`.
    visible_kv: u32,
}

fn host_sink_window_mask(span: u32, query: u32, sink: u32, window: u32) -> Vec<bool> {
    (0..span)
        .map(|key| key <= query && (key < sink || key.saturating_add(window) > query))
        .collect()
}

/// The report after `fires` decode fires over an `n`-token prompt.
fn report(generated: &[u32], n: u32, sink: u32, window: u32, fires: u32) -> Result<Output> {
    let kv_len = n + fires;
    let visible_kv = if fires == 0 {
        n
    } else {
        host_sink_window_mask(kv_len, kv_len - 1, sink, window)
            .iter()
            .filter(|visible| **visible)
            .count() as u32
    };
    Ok(Output {
        sampler: "attention-sink",
        text: model::decode(generated)?,
        count: generated.len(),
        prompt_len: n,
        sink_size: sink,
        window_size: window,
        kv_len,
        visible_kv,
    })
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let template = Format::asked(input.format.as_deref())?;
    let sink = input.sink_size;
    let window = input.window_size.max(1);

    let mut prompt = template.prompt(Some("You are a helpful assistant."), &input.prompt, None)?;
    if prompt.is_empty() {
        prompt.push(0);
    }
    let n = prompt.len() as u32;
    if input.max_tokens == 0 {
        return Ok(Output {
            sampler: "attention-sink",
            text: String::new(),
            count: 0,
            prompt_len: n,
            sink_size: sink,
            window_size: window,
            kv_len: 0,
            visible_kv: 0,
        });
    }
    let span = n + input.max_tokens as u32 + 1;

    let ws = WorkingSet::new();

    let pipeline = Pipeline::new();
    let tokens = Channel::from_iter(prompt.iter().map(|&t| t as i32));
    let embed_indptr = Channel::from([0u32, n]);
    let causal = Channel::from_shaped(
        [n, span],
        (0..n)
            .flat_map(|query| (0..span).map(move |key| key <= query))
            .collect::<Vec<_>>(),
    );
    let first_out = Channel::new([1], dtype::i32);

    let prefill = ForwardPass::new();
    prefill.embed(&tokens, &embed_indptr)?;
    prefill.mask(&causal)?;
    prefill.state(&[&ws], StateGeometry::default())?;
    prefill.epilogue(move || {
        first_out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]));
    });
    prefill
        .submit(&pipeline)
        .context("attention-sink prefill")?;
    let first = first_out.take_host::<i32>().await? as u32;

    let mut generated = Vec::with_capacity(input.max_tokens);
    if !template.is_stop(first) {
        generated.push(first);
    }
    if generated.len() >= input.max_tokens || template.is_stop(first) {
        pipeline.close();
        return report(&generated, n, sink, window, 0);
    }

    let token_in = Channel::from([first as i32]);
    let fill = Channel::from([n + 1]);
    let mask = Channel::from_shaped([1, span], host_sink_window_mask(span, n, sink, window));
    let token_out = Channel::new([1], dtype::i32).capacity(channel_capacity() as u32);

    let decode = ForwardPass::new();
    let decode_indptr = Channel::from([0u32, 1]);
    decode.embed(&token_in, &decode_indptr)?;
    decode.mask(&mask)?;
    decode.state(&[&ws], StateGeometry::default())?;
    decode.epilogue(move || {
        let base = fill.take();
        let token = reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]);
        let next_mask = reshape(sink_window_mask(&base, span, sink, window), [1, span]);

        token_in.put(&token);
        token_out.put(&token);
        fill.put(&base + 1u32);
        mask.put(&next_mask);
    });

    let budget = input.max_tokens.saturating_sub(generated.len());
    // Decode fires whose token came back — a stop token's fire wrote its KV
    // position like any other, so it counts toward `kv_len`.
    let mut fires = 0u32;
    run_ahead(&pipeline, &decode, budget, async || {
        let token = token_out.take_host::<i32>().await? as u32;
        fires += 1;
        if template.is_stop(token) {
            return Ok(ControlFlow::Break(()));
        }
        generated.push(token);
        Ok(ControlFlow::Continue(()))
    })
    .await?;
    // Any fire still in flight after an early stop is left untaken; close
    // releases the scheduler wait-set and reclaims them.
    pipeline.close();
    report(&generated, n, sink, window, fires)
}
