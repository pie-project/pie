//! The embed driver: OpenAI's `/v1/embeddings` over a model whose graph
//! pools each lane to one vector (`"embeddings"`, one row a lane).
//!
//! `main` reads the request ([`inferlet_wire::embeddings`]), encodes each
//! text (after the request's `prefix`, if any) and wraps it in the tokens
//! the model gives the roles `bos` and `eos`, each only where the model
//! states it; ids a request sends are taken as they are. Where the model
//! reads every input at one length (the deployment's `driver_args`,
//! [`Args`]), each is cut or padded to it. The inputs go one lane each into
//! as few passes as the deployment's fire carries, and each lane's row
//! comes back as its vector.

use inferlet::eta::prelude::*;
use inferlet_wire::embeddings::{self, EmbeddingRequest, Input};
use inferlet_wire::{ApiError, Envelope, emit_error, is_emitted};
use serde_json::Value;

#[inferlet::main]
async fn main(input: String) -> Result<String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    envelope.asks_for("/v1/embeddings").map_err(emit_error)?;
    let args =
        Args::of(&envelope.driver_args).map_err(|e| emit_error(ApiError::openai_server(e)))?;
    let req = embeddings::parse(&envelope.body).map_err(emit_error)?;
    let (vectors, tokens) = embed(&req, &args).await.map_err(|e| {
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

/// The deployment's `driver_args`.
#[derive(Debug, Default, PartialEq)]
struct Args {
    /// The one length the model reads every input at.
    pad_to: Option<usize>,
}

impl Args {
    /// What `driver_args` states, a key this driver does not read and a
    /// length that is none refused by name.
    fn of(args: &Value) -> Result<Self> {
        let mut stated = Self::default();
        for (key, value) in args.as_object().into_iter().flatten() {
            match key.as_str() {
                "pad_to" => {
                    let length = value.as_u64().and_then(|n| usize::try_from(n).ok());
                    stated.pad_to = Some(length.filter(|&n| n > 0).ok_or_else(|| {
                        format!("`driver_args.pad_to` is a length in tokens, not {value}")
                    })?);
                }
                other => {
                    return Err(format!(
                        "the embed driver reads `pad_to` from `driver_args`, not `{other}`"
                    ));
                }
            }
        }
        Ok(stated)
    }
}

/// `ids` at exactly `length`, as a release's processor cuts and pads them
/// (`padding="max_length", truncation=True`): past it, cut on the right with
/// the closing `eos` kept; short of it, filled on the right with `pad`.
fn fit(ids: &mut Vec<u32>, length: usize, pad: u32, eos: Option<u32>) {
    if ids.len() > length {
        let closing = ids.last().copied().filter(|last| Some(*last) == eos);
        ids.truncate(length);
        if let (Some(closing), Some(last)) = (closing, ids.last_mut()) {
            *last = closing;
        }
    }
    ids.resize(length, pad);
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

async fn embed(req: &EmbeddingRequest, args: &Args) -> Result<(Vec<Vec<f32>>, u64)> {
    let lane = model::lane_of(&[]).map_err(|e| format!("this model binds no plain lane: {e}"))?;
    let width = lane
        .outputs
        .iter()
        .find(|o| o.name == "embeddings")
        .map(|o| o.width)
        .ok_or("this model reads out no `embeddings`; the embed driver serves embedders")?;
    embeddings::dimensions_fit(req.dimensions, width).map_err(emit_error)?;
    let eos = model::role("eos");
    let mut ids = tokens(req, model::encode, model::role("bos"), eos);
    let mut used: u64 = ids.iter().map(|ids| ids.len() as u64).sum();
    if let Some(length) = args.pad_to {
        let pad = model::role("pad")
            .ok_or("`driver_args.pad_to` pads each input, and this model names no `pad` token")?;
        // What is read of each input, its padding not counted.
        used = ids.iter().map(|ids| ids.len().min(length) as u64).sum();
        for ids in &mut ids {
            fit(ids, length, pad, eos);
        }
    }
    let seat = model::max_sequence_tokens();
    for (i, ids) in ids.iter().enumerate() {
        embeddings::input_fits(i, ids.len() as u32, seat).map_err(emit_error)?;
    }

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

#[cfg(test)]
mod tests {
    use super::{Args, fit};
    use serde_json::json;

    #[test]
    fn an_input_is_cut_or_padded_to_the_one_length() {
        let fitted = |ids: &[u32], eos| {
            let mut ids = ids.to_vec();
            fit(&mut ids, 4, 0, eos);
            ids
        };
        assert_eq!(fitted(&[7, 8, 1], Some(1)), [7, 8, 1, 0]);
        assert_eq!(fitted(&[7, 8, 9, 1], Some(1)), [7, 8, 9, 1]);
        // Past it, the closing `eos` is kept; what closes with none is cut.
        assert_eq!(fitted(&[7, 8, 9, 5, 6, 1], Some(1)), [7, 8, 9, 1]);
        assert_eq!(fitted(&[7, 8, 9, 5, 6], Some(1)), [7, 8, 9, 5]);
        assert_eq!(fitted(&[7, 8, 9, 5, 6], None), [7, 8, 9, 5]);
    }

    #[test]
    fn driver_args_state_the_length_or_are_refused_by_name() {
        assert_eq!(Args::of(&json!({})).unwrap(), Args::default());
        let stated = Args::of(&json!({"pad_to": 64})).unwrap();
        assert_eq!(stated.pad_to, Some(64));
        for (args, named) in [
            (json!({"pad_to": 0}), "pad_to"),
            (json!({"pad_to": "64"}), "pad_to"),
            (json!({"padding": 64}), "padding"),
        ] {
            let why = Args::of(&args).unwrap_err();
            assert!(why.contains(named), "{why}");
        }
    }
}
