//! Exact Rust WASM equivalent of `tests/adapter_bodies/inferlet.py` for M1 HF-reference parity verification.

use inferlet::eta::adapter::{Site, mm};
use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Input {
    layers: usize,
    rank: usize,
    hidden: usize,
    #[serde(default)]
    in_dim: Option<usize>,
    scale: f32,
    decode: usize,
    prompts: Vec<Vec<u32>>,
    adapter: bool,
    #[serde(default)]
    salt_offset: u64,
}

#[derive(Serialize)]
struct Output {
    tokens: Vec<Vec<i32>>,
    logprobs: Vec<Vec<f32>>,
}

fn plane(n: usize, salt: u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i as u64 + salt).wrapping_mul(2654435761) % 1000;
            (v as f32 - 500.0) * scale
        })
        .collect()
}

async fn read_step(
    pipe: &Pipeline,
    sets: &[WorkingSet],
    seqs: &[Vec<i32>],
    lora: Option<&(Channel, Channel)>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    let mut toks: Vec<i32> = Vec::new();
    let mut indptr: Vec<u32> = vec![0];
    let mut readout: Vec<u32> = Vec::new();
    for s in seqs {
        toks.extend_from_slice(s);
        indptr.push(toks.len() as u32);
        readout.push((toks.len() - 1) as u32);
    }
    let k = sets.len() as u32;
    let v = model::output_vocab_size();
    let fwd = ForwardPass::new();
    let c_toks = Channel::from(&toks[..]);
    let c_indptr = Channel::from(&indptr[..]);
    let c_readout = Channel::from(&readout[..]);
    fwd.embed(&c_toks, &c_indptr)?;
    let refs: Vec<&WorkingSet> = sets.iter().collect();
    fwd.state(&refs, StateGeometry::folding())?;
    fwd.readout(&c_readout)?;
    if let Some((a, b)) = lora {
        fwd.adapter(Site::O, |x, y| y + mm(b, mm(a, x)))?;
    }
    let tok_out = Channel::new([k], dtype::i32);
    let lp_out = Channel::new([k], dtype::f32);
    fwd.epilogue(move || {
        let x = reshape(intrinsics::output(0, "logits"), [k, v]);
        let tok = reshape(reduce_argmax(&x), [k]);
        tok_out.put(&tok);
        let lp = scalar_gather(log_softmax(&x), cast(&tok, dtype::u32));
        lp_out.put(&lp);
    });
    fwd.submit(pipe)?;
    let t: Vec<i32> = tok_out.take_host().await?;
    let lp: Vec<f32> = lp_out.take_host().await?;
    Ok((t, lp))
}

#[inferlet::main]
async fn main(inp: Input) -> Result<Output> {
    let lora = if inp.adapter {
        let in_d = inp.in_dim.unwrap_or(inp.hidden);
        let na = inp.layers * inp.rank * in_d;
        let nb = inp.layers * inp.hidden * inp.rank;
        let a_data = plane(na, inp.salt_offset, inp.scale);
        let b_data = plane(nb, inp.salt_offset + na as u64, inp.scale);
        let a = Channel::from_shaped([inp.layers as u32, inp.rank as u32, in_d as u32], &a_data[..]);
        let b = Channel::from_shaped([inp.layers as u32, inp.hidden as u32, inp.rank as u32], &b_data[..]);
        Some((a, b))
    } else {
        None
    };

    let pipe = Pipeline::new();
    let sets: Vec<WorkingSet> = (0..inp.prompts.len()).map(|_| WorkingSet::new()).collect();
    let mut toks: Vec<Vec<i32>> = vec![Vec::with_capacity(inp.decode); sets.len()];
    let mut lps: Vec<Vec<f32>> = vec![Vec::with_capacity(inp.decode); sets.len()];
    let prompts_i32: Vec<Vec<i32>> = inp
        .prompts
        .iter()
        .map(|p| p.iter().map(|&t| t as i32).collect())
        .collect();

    let (mut t, mut lp) = read_step(&pipe, &sets, &prompts_i32, lora.as_ref()).await?;
    for _ in 0..inp.decode {
        for i in 0..sets.len() {
            toks[i].push(t[i]);
            lps[i].push(lp[i]);
        }
        let next: Vec<Vec<i32>> = t.iter().map(|&x| vec![x]).collect();
        (t, lp) = read_step(&pipe, &sets, &next, lora.as_ref()).await?;
    }
    Ok(Output { tokens: toks, logprobs: lps })
}
