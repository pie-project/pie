//! The embed driver: OpenAI's `/v1/embeddings` over a model whose graph
//! pools each lane to one vector (`"embeddings"`, one row a lane).
//!
//! `main` reads the request ([`compat::embeddings`]), encodes each
//! text (after the request's `prefix`, if any) and wraps it in the tokens
//! the model gives the roles `bos` and `eos`, each only where the model
//! states it, then pads it with the role `pad` to the rows its format names;
//! ids a request sends are taken as they are. Each input is a
//! pass of one lane, so one program serves them all, and the passes a fire
//! can carry go out together. Each pass's row comes back as its vector, cut
//! to the request's `dimensions` where the deployment names how ([`Cut`],
//! its `args`).

use compat::embeddings::{self, EmbeddingRequest, Input, Widths};
use compat::{ApiError, Incoming};
use inferlet::eta::prelude::*;
use serde_json::Value;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let incoming = Incoming::of(&req)?;
    incoming.asks_for("/v1/embeddings")?;
    let req = embeddings::parse(&incoming.body)?;
    let cut = Cut::of_args(&args).map_err(ApiError::openai_server)?;
    let lane = model::lane_of(&[])
        .map_err(|e| ApiError::openai_server(format!("this model binds no plain lane: {e}")))?;
    let width = lane
        .outputs
        .iter()
        .find(|o| o.name == "embeddings")
        .map(|o| o.width)
        .ok_or_else(|| {
            ApiError::openai_server(
                "this model reads out no `embeddings`; the embed driver serves embedders",
            )
        })?;
    embeddings::dimensions_fit(req.dimensions, width, &cut.widths)?;
    let pad = match cut.pad_to {
        Some(rows) => Some((
            rows as usize,
            model::role("pad").ok_or_else(|| {
                ApiError::openai_server("this format pads its texts and the model states no `pad`")
            })?,
        )),
        None => None,
    };
    let ids = tokens(
        &req,
        model::encode,
        model::role("bos"),
        model::role("eos"),
        pad,
    );
    let seat = model::max_sequence_tokens();
    for (i, ids) in ids.iter().enumerate() {
        embeddings::input_fits(i, ids.len() as u32, seat)?;
    }
    let tokens: u64 = ids.iter().map(|ids| ids.len() as u64).sum();
    let vectors = embed(&req, &cut, &lane, width, &ids)
        .await
        .map_err(ApiError::openai_server)?;
    let body = embeddings::body(&model::name(), &vectors, req.encoding, tokens);
    Ok(compat::reply(&body))
}

/// How a release's vectors are cut, as its model card says.
struct Format {
    name: &'static str,
    widths: fn() -> Widths,
    /// Whether the whole vector's mean is taken off before the cut.
    centered: bool,
    /// The rows a text is padded to, the release pooling the last of them.
    pad_to: Option<u32>,
}

const FORMATS: &[Format] = &[
    // Qwen3-Embedding: any width from 32 up to the size's own.
    Format {
        name: "qwen3",
        widths: || Widths::From(32),
        centered: false,
        pad_to: None,
    },
    // gte-multilingual-base: 128 to 768.
    Format {
        name: "gte",
        widths: || Widths::From(128),
        centered: false,
        pad_to: None,
    },
    // snowflake-arctic-embed v2.0.
    Format {
        name: "arctic_v2",
        widths: || Widths::Of(vec![256]),
        centered: false,
        pad_to: None,
    },
    // nomic-embed-text-v1.5, whose example normalizes the layer first.
    Format {
        name: "nomic_v1p5",
        widths: || Widths::Of(vec![64, 128, 256, 512]),
        centered: true,
        pad_to: None,
    },
    // SigLIP and SigLIP 2, whose texts are padded to 64 rows.
    Format {
        name: "siglip",
        widths: || Widths::Whole,
        centered: false,
        pad_to: Some(64),
    },
];

/// The cut the route's `args` name, as `{"format": "qwen3"}`.
/// With none named a vector is only served whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Cut {
    widths: Widths,
    centered: bool,
    pad_to: Option<u32>,
}

impl Cut {
    fn of_args(args: &Value) -> std::result::Result<Self, String> {
        if args.is_null() {
            return Ok(Self::default());
        }
        let args = args
            .as_object()
            .ok_or_else(|| format!("the embed driver's `args` is a table, not {args}"))?;
        if let Some(other) = args.keys().find(|key| *key != "format") {
            return Err(format!(
                "the embed driver reads `format` from `args`, not `{other}`"
            ));
        }
        let Some(stated) = args.get("format") else {
            return Ok(Self::default());
        };
        let format = FORMATS.iter().find(|f| stated == f.name).ok_or_else(|| {
            let names: Vec<&str> = FORMATS.iter().map(|f| f.name).collect();
            format!(
                "the embed driver's `args.format` is one of {}, not {stated}",
                names.join(", ")
            )
        })?;
        Ok(Self {
            widths: (format.widths)(),
            centered: format.centered,
            pad_to: format.pad_to,
        })
    }
}

/// Each input's ids: a text (after the request's prefix) encoded whole by
/// `encode`, wrapped in the model's `bos` and `eos` (where it states them)
/// and padded to `pad`'s rows with its id; a request's ids as sent.
fn tokens(
    req: &EmbeddingRequest,
    encode: impl Fn(&str) -> Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<(usize, u32)>,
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
                let mut ids: Vec<u32> = bos.into_iter().chain(encode(&text)).chain(eos).collect();
                if let Some((rows, id)) = pad {
                    ids.resize(ids.len().max(rows), id);
                }
                ids
            }
        })
        .collect()
}

/// The most inputs one group holds: its passes are submitted together.
const MOST_LANES: usize = 64;

/// The inputs split into groups, in order: each the largest power of two of
/// lanes, at most [`MOST_LANES`], whose rows one fire carries (`max`), so the
/// device meets few widths of fire.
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

/// The vector of each input of `ids` (`req`'s, each fitting the model),
/// read out of `lane`'s `width` columns and cut as `cut` says.
async fn embed(
    req: &EmbeddingRequest,
    cut: &Cut,
    lane: &model::LaneDecl,
    width: u32,
    ids: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>> {
    let max = model::max_pass_rows().max(1);
    let batches = batches(ids, max);

    let mut vectors = Vec::with_capacity(ids.len());
    for batch in batches {
        // Every pipeline opens before a pass is submitted: a fire waits for
        // the open pipelines until one is left to submit, so a group is one
        // fire and its last pass the next.
        let group: Vec<(&Vec<u32>, Pipeline)> = ids[batch]
            .iter()
            .map(|ids| (ids, Pipeline::new()))
            .collect();
        let mut landing = Vec::with_capacity(group.len());
        for (ids, pipe) in &group {
            let (pass, out) = pass(ids, lane.state, width, pipe)?;
            landing.push((pass, out, pipe));
        }
        for (pass, out, pipe) in landing {
            let mut v: Vec<f32> = out.take_host().await?;
            if let Some(width) = req.dimensions {
                embeddings::cut(&mut v, width as usize, cut.centered);
            }
            // Its channels go with it, the one just read among them.
            drop(pass);
            pipe.close();
            vectors.push(v);
        }
    }
    Ok(vectors)
}

/// One input's pass, submitted on `pipe`, and the channel its vector lands
/// in: a pass dropped lets go of its channels, so it is kept until then.
fn pass(ids: &[u32], state: bool, width: u32, pipe: &Pipeline) -> Result<(ForwardPass, Channel)> {
    let pass = ForwardPass::new();
    pass.release_on_drop();
    let rows = ids.len() as u32;
    let tokens: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    pass.embed(&Channel::from(tokens), &Channel::from([0u32, rows]))?;
    pass.readout(&Channel::from([rows - 1]))?;
    if state {
        pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
    }
    let out = Channel::new([1, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, "embeddings", 1)));
    pass.submit(pipe)?;
    Ok((pass, out))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_cut_is_named_by_its_format_and_refused_by_name() {
        let cut = |widths, centered| {
            Ok(Cut {
                widths,
                centered,
                pad_to: None,
            })
        };
        assert_eq!(Cut::of_args(&Value::Null), cut(Widths::Whole, false));
        assert_eq!(Cut::of_args(&json!({})), cut(Widths::Whole, false));
        assert_eq!(
            Cut::of_args(&json!({"format": "qwen3"})),
            cut(Widths::From(32), false)
        );
        assert_eq!(
            Cut::of_args(&json!({"format": "nomic_v1p5"})),
            cut(Widths::Of(vec![64, 128, 256, 512]), true)
        );
        assert_eq!(
            Cut::of_args(&json!({"format": "siglip"})).map(|c| c.pad_to),
            Ok(Some(64))
        );
        for (args, why) in [
            (json!([]), "a table"),
            (json!({"widths": 3}), "`widths`"),
            (
                json!({"format": "bert"}),
                "qwen3, gte, arctic_v2, nomic_v1p5, siglip",
            ),
            (json!({"format": 3}), "not 3"),
        ] {
            let e = Cut::of_args(&args).unwrap_err();
            assert!(e.contains(why), "{args}: {e}");
        }
    }

    #[test]
    fn a_text_is_padded_to_its_format_s_rows_and_ids_are_not() {
        let req = embeddings::parse(&json!({"input": ["ab"]})).unwrap();
        let encode = |t: &str| t.bytes().map(u32::from).collect::<Vec<u32>>();
        let ids = tokens(&req, encode, None, Some(1), Some((5, 0)));
        assert_eq!(ids, vec![vec![97, 98, 1, 0, 0]]);
        let req = embeddings::parse(&json!({"input": [[7, 8]]})).unwrap();
        assert_eq!(
            tokens(&req, encode, None, Some(1), Some((5, 0))),
            vec![vec![7, 8]]
        );
    }
}
