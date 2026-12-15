//! The embed driver: OpenAI's `/v1/embeddings` over a model whose graph
//! pools each lane to one vector (`"embeddings"`, one row a lane).
//!
//! `main` reads the request ([`inferlet_wire::embeddings`]), encodes each
//! text (after the request's `prefix`, if any) and wraps it in the tokens
//! the model gives the roles `bos` and `eos`, each only where the model
//! states it; ids a request sends are taken as they are. The inputs go one
//! lane each into as few passes as the deployment's fire carries, and each
//! lane's row comes back as its vector.

use inferlet::eta::prelude::*;
use inferlet_wire::embeddings::{self, EmbeddingRequest, Input};
use inferlet_wire::{ApiError, Envelope, emit_error, is_emitted};

#[inferlet::main]
async fn main(input: String) -> Result<String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    envelope.asks_for("/v1/embeddings").map_err(emit_error)?;
    let req = embeddings::parse(&envelope.body).map_err(emit_error)?;
    let (vectors, tokens) = embed(&req).await.map_err(|e| {
        if is_emitted(&e) {
            return e;
        }
        emit_error(ApiError::openai_server(e))
    })?;
    Ok(embeddings::body(
        &model::name(),
        &vectors,
        req.encoding,
        tokens,
    ))
}

/// Each input's ids: a text (after the request's prefix) encoded whole by
/// `encode` and wrapped in the model's `bos` and `eos` (where it states
/// them), a request's ids as sent.
fn tokens(
    req: &EmbeddingRequest,
    encode: impl Fn(&str) -> Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
) -> Vec<Vec<u32>> {
    req.inputs
        .iter()
        .map(|input| match input {
            Input::Tokens(ids) => ids.clone(),
            Input::Text(text) => {
                let text = match &req.prefix {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text.clone(),
                };
                bos.into_iter().chain(encode(&text)).chain(eos).collect()
            }
        })
        .collect()
}

/// The most lanes one pass binds. A pass's epilogue reads each lane's row
/// as its own output, so its program grows with its lanes and is built anew
/// for each count it has not seen: passes of 64, 32, 16, 8, 4, 2 or 1 lanes
/// keep both bounded (at most seven programs, each warm after its first
/// fire; the compiler cuts an epilogue past 32 lanes into regions that
/// launch in turn).
const MOST_LANES: usize = 64;

/// The inputs split into passes, in order: each the largest power of two
/// of lanes, at most [`MOST_LANES`], whose rows one fire carries (`max`).
fn batches(ids: &[Vec<u32>], max: u32) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let mut lanes = MOST_LANES.min(ids.len() - start);
        lanes = 1 << lanes.ilog2();
        while lanes > 1 {
            let rows: usize = ids[start..start + lanes].iter().map(Vec::len).sum();
            if rows <= max as usize {
                break;
            }
            lanes /= 2;
        }
        out.push(start..start + lanes);
        start += lanes;
    }
    out
}

async fn embed(req: &EmbeddingRequest) -> Result<(Vec<Vec<f32>>, u64)> {
    let lane = model::lane_of(&[]).map_err(|e| format!("this model binds no plain lane: {e}"))?;
    let width = lane
        .outputs
        .iter()
        .find(|o| o.name == "embeddings")
        .map(|o| o.width)
        .ok_or("this model reads out no `embeddings`; the embed driver serves embedders")?;
    embeddings::dimensions_fit(req.dimensions, width).map_err(emit_error)?;
    let ids = tokens(req, model::encode, model::role("bos"), model::role("eos"));
    let seat = model::max_sequence_tokens();
    for (i, ids) in ids.iter().enumerate() {
        embeddings::input_fits(i, ids.len() as u32, seat).map_err(emit_error)?;
    }
    let used: u64 = ids.iter().map(|ids| ids.len() as u64).sum();

    let max = model::max_pass_rows().max(1);
    let batches = batches(&ids, max);

    let pipe = Pipeline::new();
    let mut vectors = Vec::with_capacity(ids.len());
    for batch in batches {
        let inputs = &ids[batch];
        let pass = ForwardPass::new();
        pass.release_on_drop();
        let (mut flat, mut indptr, mut last) = (Vec::new(), vec![0u32], Vec::new());
        for ids in inputs {
            flat.extend(ids.iter().map(|&id| id as i32));
            let end = indptr[indptr.len() - 1] + ids.len() as u32;
            indptr.push(end);
            last.push(end - 1);
        }
        pass.embed(&Channel::from(flat), &Channel::from(indptr))?;
        pass.readout(&Channel::from(last))?;
        if lane.state {
            let sets: Vec<WorkingSet> = inputs.iter().map(|_| WorkingSet::new()).collect();
            pass.state(&sets.iter().collect::<Vec<_>>(), StateGeometry::default())?;
        }
        let out: Vec<Channel> = inputs
            .iter()
            .map(|_| Channel::new([1, width], dtype::f32))
            .collect();
        let rows = out.clone();
        pass.epilogue(move || {
            for (i, ch) in rows.iter().enumerate() {
                ch.put(intrinsics::output_rows(i as u32, "embeddings", 1));
            }
        });
        pass.submit(&pipe)?;
        for ch in out {
            let v: Vec<f32> = ch.take_host().await?;
            ch.release();
            vectors.push(v);
        }
    }
    Ok((vectors, used))
}

#[cfg(test)]
mod golden;
