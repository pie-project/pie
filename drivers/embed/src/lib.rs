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
//!
//! A text's `outputs` ([`Output`]) are read beside its vector, by the same
//! pass, a row a token ([`Read`]): the lexical weight of each of its tokens
//! and the vector of each past the `bos` it is wrapped in, as BGE-M3's
//! release reads them.
//!
//! The model's readings are told apart by their lanes ([`reading::Reading`]):
//! texts and ids go to the one that reads tokens and writes `embeddings`, a
//! picture (an `image_url` part) to the one whose only input is three
//! channels of pixels and that writes `embeddings` ([`Reading::sees`]). A
//! picture is decoded, resampled and cropped by the host as the model's
//! `meta` states ([`compat::look::Look`]), and its vector is its lane's row.
//!
//! `/v1/rerank` is a reranker's ([`compat::rerank`]): each document paired
//! with the query as the model's meta states (`rerank`), each pair a pass of
//! one lane read out of its `logits` or `scores`, scored as the meta says.
//! A model of two towers whose meta states its `similarity` ranks too
//! ([`matched`]): a picture against labels, a text against pictures, each
//! embedded and read through the scale it learned. An embedder of neither
//! asked to rank, or a reranker asked for vectors, is told which route
//! serves it.

mod reading;

use compat::embeddings::{self, Beside, EmbeddingRequest, Input, Lexical, Output, Widths};
use compat::image::Picture;
use compat::look::Look;
use compat::rerank::{self, RerankRequest, Roles, Rule, Similarity};
use compat::{ApiError, Incoming};
use inferlet::eta::prelude::*;
use inferlet::media;
use reading::Reading;
use serde_json::Value;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let incoming = Incoming::of(&req).await?;
    let meta = inferlet::meta::meta_value().map_err(ApiError::openai_server)?;
    let rule = Rule::of_meta(&meta).map_err(ApiError::openai_unservable)?;
    if incoming.asks_options() {
        // A ranker's prompt is its rule, and pictures are embedded whole; an
        // embedder of text alone cuts it as its format states.
        if rule.is_none() && !Reading::all().iter().any(Reading::sees) {
            Cut::stated(&meta, &args).map_err(ApiError::openai_unservable)?;
        }
        return Ok(compat::served());
    }
    let asked = incoming.body.get("model").and_then(Value::as_str);
    compat::models::serve(asked, &args).map_err(ApiError::openai_no_model)?;
    if incoming.path.trim_end_matches('/') == RERANK {
        incoming.asks_for(RERANK)?;
        let similarity = Similarity::of_meta(&meta).map_err(ApiError::openai_unservable)?;
        if let Some(similarity) = similarity {
            let req = rerank::parse(&incoming.body)?;
            let cut = Cut::stated(&meta, &args).map_err(ApiError::openai_unservable)?;
            let scores = matched(&req, similarity, &cut).await?;
            return Ok(compat::reply(&rerank::body(&req, &scores)));
        }
        let Some(rule) = rule else {
            return Err(ApiError::openai(
                format!("this model embeds: `/v1/embeddings` serves it, not `{RERANK}`"),
                None,
            )
            .into());
        };
        let req = rerank::parse(&incoming.body)?;
        compat::args::Args::of("embed", &meta, &args)
            .and_then(compat::args::Args::finish)
            .map_err(ApiError::openai_unservable)?;
        let scores = ranked(&req, &rule).await?;
        return Ok(compat::reply(&rerank::body(&req, &scores)));
    }
    incoming.asks_for("/v1/embeddings")?;
    if rule.is_some() {
        return Err(ApiError::openai(
            format!("this model ranks documents: `{RERANK}` serves it, not `/v1/embeddings`"),
            None,
        )
        .into());
    }
    let req = embeddings::parse(&incoming.body)?;
    // A text is cut as the format its model states; pictures are served
    // whole, so a request of pictures alone reads no format.
    let texts = (req.inputs.iter()).any(|input| !matches!(input, Input::Image(_)));
    let cut = if texts {
        Cut::stated(&meta, &args).map_err(ApiError::openai_unservable)?
    } else {
        Cut::default()
    };
    let (all, tokens) = vectors(&req, &cut).await?;
    let body = embeddings::body(&model::name(), &all, req.encoding, tokens);
    Ok(compat::reply(&body))
}

/// Each of `req`'s documents' probability against its query, by a model of
/// two towers: the cosine of their vectors, scaled and shifted by what its
/// text reading writes as `match` and read through `similarity`.
async fn matched(
    req: &RerankRequest,
    similarity: Similarity,
    cut: &Cut,
) -> std::result::Result<Vec<f32>, ApiError> {
    let inputs = std::iter::once(&req.query)
        .chain(&req.documents)
        .cloned()
        .collect();
    let req = EmbeddingRequest::of(inputs);
    let (all, _) = vectors(&req, cut).await?;
    let [(query, _), documents @ ..] = &all[..] else {
        return Err(ApiError::openai_server("no vector of the query"));
    };
    let cosines: Vec<f32> = (documents.iter())
        .map(|(document, _)| query.iter().zip(document).map(|(a, b)| a * b).sum())
        .collect();
    // The two are the model's own, the same beside any text: read of none.
    let readings = Reading::all();
    let reading = readings
        .iter()
        .find(|r| r.embeds() && r.output("match") == Some(2))
        .ok_or_else(|| {
            ApiError::openai_unservable(
                "this model states a `similarity`, and no reading of tokens writes its `match`",
            )
        })?;
    let read = Read {
        output: "match",
        width: 2,
        each: false,
    };
    let none = EmbeddingRequest::of(vec![Input::Text(String::new())]);
    let rows = lanes(reading, &[read], &tokens(&none, cut)?)
        .await
        .map_err(ApiError::openai_server)?;
    let [scale, shift] = rows[0][0][..] else {
        return Err(ApiError::openai_server("`match` is a scale and a shift"));
    };
    Ok(similarity.scores(&cosines, scale, shift))
}

/// The vector of each input of `req`, in order, a text's cut as `cut` says,
/// what it has beside it, and how many tokens they read.
async fn vectors(
    req: &EmbeddingRequest,
    cut: &Cut,
) -> std::result::Result<(Vec<(Vec<f32>, Beside)>, u64), ApiError> {
    let readings = Reading::all();
    let pictures = req
        .inputs
        .iter()
        .any(|input| matches!(input, Input::Image(_)));
    let texts = req
        .inputs
        .iter()
        .any(|input| !matches!(input, Input::Image(_)));
    let text = readings.iter().find(|r| r.embeds() && r.width().is_some());
    let seeing = readings.iter().find(|r| r.sees());
    let text = match text {
        Some(text) => Some(text),
        None if texts => {
            return Err(ApiError::openai_unservable(
                "this model reads out no `embeddings` of tokens; the embed driver serves \
                 embedders",
            ));
        }
        None => None,
    };
    let seeing = match seeing {
        Some(seeing) if pictures => Some(seeing),
        None if pictures => {
            return Err(ApiError::openai(
                "this model embeds no pictures: none of its readings reads pixels",
                Some("input"),
            ));
        }
        _ => None,
    };
    for output in &req.outputs {
        let name = output.name();
        let why = if pictures {
            format!("a picture has no `{name}`: `outputs` are a text's")
        } else if text.is_none_or(|text| text.output(name).is_none()) {
            format!("this model writes no `{name}` beside its vectors")
        } else {
            continue;
        };
        return Err(ApiError::openai(why, Some("outputs")));
    }
    for reading in text.into_iter().chain(seeing) {
        let width = reading.width().unwrap_or(0);
        embeddings::dimensions_fit(req.dimensions, width, &cut.widths)?;
    }
    // A model's tokenizer is read only for its texts: a picture-only
    // embedder may state none.
    let ids = match texts {
        true => tokens(req, cut)?,
        false => Vec::new(),
    };
    if let Some(text) = text {
        let most = most_tokens(
            text.lane.state,
            model::max_sequence_tokens(),
            model::max_pass_rows(),
        );
        for (i, ids) in ids.iter().enumerate() {
            embeddings::input_fits(i, ids.len() as u32, most)?;
        }
    }
    let tokens: u64 = ids.iter().map(|ids| ids.len() as u64).sum();
    let mut vectors = match text {
        Some(text) => embed(req, cut, text, &ids)
            .await
            .map_err(ApiError::openai_server)?,
        None => Vec::new(),
    }
    .into_iter();
    let look = match seeing {
        Some(_) => Some(
            model::meta_value()
                .and_then(|meta| Look::of_meta(&meta))
                .map_err(ApiError::openai_unservable)?,
        ),
        None => None,
    };
    // Each picture, sized as the model reads it, then their vectors.
    let mut frames = Vec::new();
    for (i, input) in req.inputs.iter().enumerate() {
        let (Input::Image(picture), Some(look)) = (input, &look) else {
            continue;
        };
        let bytes = match picture {
            Picture::Bytes(bytes) => bytes.clone(),
            Picture::Remote(url) => compat::fetch::get(url)
                .await
                .map_err(|why| ApiError::openai(format!("input {i}: {why}"), Some("input")))?,
        };
        frames.push(
            look.frames(&bytes)
                .map_err(|why| ApiError::openai(format!("input {i}: {why}"), Some("input")))?,
        );
    }
    let mut seen = match (seeing, &look) {
        (Some(seeing), Some(look)) if !frames.is_empty() => see(seeing, look, &frames)
            .await
            .map_err(ApiError::openai_server)?,
        _ => Vec::new(),
    }
    .into_iter();
    // Each input's vector, in order.
    let mut all = Vec::with_capacity(req.inputs.len());
    for input in &req.inputs {
        let v = match input {
            Input::Image(_) => {
                let mut v = seen.next().unwrap_or_default();
                if let Some(width) = req.dimensions {
                    embeddings::cut(&mut v, width as usize, cut.centered);
                }
                (v, Beside::default())
            }
            _ => vectors.next().unwrap_or_default(),
        };
        all.push(v);
    }
    Ok((all, tokens))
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
    // CLIP: a text read to its end, its vector whole.
    Format {
        name: "clip",
        widths: || Widths::Whole,
        centered: false,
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

/// The cut the model's meta names, as `{"format": "qwen3"}`.
/// With none named a vector is only served whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Cut {
    widths: Widths,
    centered: bool,
    pad_to: Option<u32>,
}

impl Cut {
    /// The cut of the `format` the model `model` states; its route's `args`
    /// state nothing.
    fn stated(model: &Value, args: &Value) -> std::result::Result<Self, String> {
        compat::args::Args::of("embed", model, args)?.finish()?;
        let Some(stated) = model.get("format") else {
            return Ok(Self::default());
        };
        let format = FORMATS.iter().find(|f| stated == f.name).ok_or_else(|| {
            let names: Vec<&str> = FORMATS.iter().map(|f| f.name).collect();
            format!(
                "the model's `format` is {stated}, and the embed driver holds {}",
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

/// Each text input's ids by the model's tokenizer, wrapped and padded as its
/// roles and `cut` say ([`wrapped`]).
fn tokens(req: &EmbeddingRequest, cut: &Cut) -> std::result::Result<Vec<Vec<u32>>, ApiError> {
    let pad = match cut.pad_to {
        Some(rows) => Some((
            rows as usize,
            model::role("pad").ok_or_else(|| {
                ApiError::openai_unservable(
                    "this format pads its texts and the model states no `pad`",
                )
            })?,
        )),
        None => None,
    };
    let (bos, eos) = (model::role("bos"), model::role("eos"));
    Ok(wrapped(req, model::encode, bos, eos, pad))
}

/// Each text input's ids, in order: a text (after the request's prefix)
/// encoded whole by `encode`, wrapped in the model's `bos` and `eos` (where
/// it states them) and padded to `pad`'s rows with its id; a request's ids
/// as sent. A picture has none.
fn wrapped(
    req: &EmbeddingRequest,
    encode: impl Fn(&str) -> Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<(usize, u32)>,
) -> Vec<Vec<u32>> {
    req.inputs
        .iter()
        .filter_map(|input| match input {
            Input::Image(_) => None,
            Input::Tokens(ids) => Some(ids.clone()),
            Input::Text(text) => {
                let text = match &req.prefix {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text.clone(),
                };
                let mut ids: Vec<u32> = bos.into_iter().chain(encode(&text)).chain(eos).collect();
                if let Some((rows, id)) = pad {
                    ids.resize(ids.len().max(rows), id);
                }
                Some(ids)
            }
        })
        .collect()
}

/// The most tokens one text holds (0: unbounded): the `seat` its kv
/// sequence has, or, where its reading keeps no `state`, the rows one fire
/// carries (`fire`), as a pass with nothing kept between fires runs in one.
fn most_tokens(state: bool, seat: u32, fire: u32) -> u32 {
    if state { seat } else { fire }
}

/// The most inputs one group holds: its passes are submitted together.
const MOST_LANES: usize = 64;

/// The inputs of `rows` rows each split into groups, in order: each the
/// largest power of two of lanes, at most [`MOST_LANES`], whose rows one
/// fire carries (`max`), so the device meets few widths of fire.
fn batches(rows: &[usize], max: u32) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let mut lanes = MOST_LANES.min(rows.len() - start);
        lanes = 1 << lanes.ilog2();
        while lanes > 1 {
            let rows: usize = rows[start..start + lanes].iter().sum();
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
/// read out of `reading`'s `embeddings` and cut as `cut` says, and beside it
/// the `outputs` the request names.
async fn embed(
    req: &EmbeddingRequest,
    cut: &Cut,
    reading: &Reading,
    ids: &[Vec<u32>],
) -> Result<Vec<(Vec<f32>, Beside)>> {
    let read = |output, each| Read {
        output,
        width: reading.output(output).unwrap_or(0),
        each,
    };
    let reads: Vec<Read> = std::iter::once(read("embeddings", false))
        .chain(req.outputs.iter().map(|output| read(output.name(), true)))
        .collect();
    let unread: Vec<u32> = (["bos", "eos", "pad", "unk"].into_iter())
        .filter_map(model::role)
        .collect();
    let mut out = Vec::with_capacity(ids.len());
    for (ids, rows) in ids.iter().zip(lanes(reading, &reads, ids).await?) {
        let mut rows = rows.into_iter();
        let mut vector = rows.next().unwrap_or_default();
        if let Some(width) = req.dimensions {
            embeddings::cut(&mut vector, width as usize, cut.centered);
        }
        let mut beside = Beside::default();
        for (output, rows) in req.outputs.iter().zip(rows) {
            match output {
                Output::Lexical => {
                    let weights = embeddings::lexical(ids, &rows, &unread);
                    let spelled = weights
                        .into_iter()
                        .map(|(id, weight)| {
                            let token = model::decode(&[id]).map_err(|e| format!("{e:?}"))?;
                            Ok(Lexical { id, token, weight })
                        })
                        .collect::<Result<_>>()?;
                    beside.lexical = Some(spelled);
                }
                Output::Colbert => {
                    // The row of the token a text opens with is no token's of it.
                    let opens = usize::from(ids.first().copied() == model::role("bos"));
                    let width = (rows.len() / ids.len().max(1)).max(1);
                    let vectors = rows.chunks(width).skip(opens).map(<[f32]>::to_vec);
                    beside.colbert = Some(vectors.collect());
                }
            }
        }
        out.push((vector, beside));
    }
    Ok(out)
}

/// One output a pass is read by: `width` values a row, a row a token
/// (`each`) or the lane's one.
#[derive(Clone, Copy)]
struct Read {
    output: &'static str,
    width: u32,
    each: bool,
}

/// One input's pass, submitted on `pipe`, and the channels its `reads` land
/// in: a pass dropped lets go of its channels, so it is kept until then.
fn pass(
    ids: &[u32],
    reading: &Reading,
    reads: &[Read],
    pipe: &Pipeline,
) -> Result<(ForwardPass, Vec<Channel>)> {
    let pass = ForwardPass::new();
    pass.release_on_drop();
    switch(&pass, reading)?;
    let rows = ids.len() as u32;
    let tokens: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    pass.embed(&Channel::from(tokens), &Channel::from([0u32, rows]))?;
    // An output a token is read at the rows read out.
    if reads.iter().any(|read| read.each) {
        pass.readout(&Channel::from_iter(0..rows))?;
    } else {
        pass.readout(&Channel::from([rows - 1]))?;
    }
    if reading.lane.state {
        pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
    }
    let outs: Vec<(Read, u32, Channel)> = (reads.iter())
        .map(|&read| {
            let rows = if read.each { rows } else { 1 };
            (read, rows, Channel::new([rows, read.width], dtype::f32))
        })
        .collect();
    let landing = outs.iter().map(|(_, _, out)| *out).collect();
    pass.epilogue(move || {
        for (read, rows, out) in &outs {
            out.put(intrinsics::output_rows(0, read.output, *rows));
        }
    });
    pass.submit(pipe)?;
    Ok((pass, landing))
}

/// The path a reranker serves.
const RERANK: &str = "/v1/rerank";

/// Each of `req`'s documents' score against its query, in order: each pair
/// written and cut as `rule` says, a pass of one lane, its row of the output
/// `rule` reads ([`rerank::Score::output`]) scored as it says. The pairs go in groups as texts do ([`batches`]).
async fn ranked(req: &RerankRequest, rule: &Rule) -> std::result::Result<Vec<f32>, ApiError> {
    let output = rule.score.output();
    let readings = Reading::all();
    let (reading, width) = readings
        .iter()
        .filter(|r| r.embeds())
        .find_map(|r| Some((r, r.output(output)?)))
        .ok_or_else(|| {
            ApiError::openai_unservable(format!(
                "this model's `rerank` reads `{output}`, and no reading of tokens writes it"
            ))
        })?;
    let (query, documents) = req.texts()?;
    let encode = inferlet::pieces::encode_marked;
    let words = match &rule.score {
        rerank::Score::YesNo { yes, no } => Some((word(yes, &encode)?, word(no, &encode)?)),
        rerank::Score::Sigmoid => None,
    };
    let roles = match (model::role("bos"), model::role("eos"), model::role("sep")) {
        (Some(bos), Some(eos), Some(sep)) => Some(Roles { bos, eos, sep }),
        _ => None,
    };
    let most = most_tokens(
        reading.lane.state,
        model::max_sequence_tokens(),
        model::max_pass_rows(),
    ) as usize;
    let instruction = req
        .instruction
        .as_deref()
        .or(rule.instruction.as_deref())
        .unwrap_or_default();
    // Every pair before anything runs: a query that leaves no room is
    // refused whole.
    let pairs = documents
        .into_iter()
        .map(|document| rerank::pair(rule, instruction, query, document, most, roles, &encode))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|why| ApiError::openai(why, Some("query")))?;
    let read = Read {
        output,
        width,
        each: false,
    };
    let rows = lanes(reading, &[read], &pairs)
        .await
        .map_err(ApiError::openai_server)?;
    rows.iter()
        .enumerate()
        .map(|(i, rows)| {
            rerank::score(&rule.score, &rows[0], words)
                .map_err(|why| ApiError::openai_server(format!("document {i}: {why}")))
        })
        .collect()
}

/// The one token a score's `word` is, by the model's tokenizer.
fn word(
    word: &str,
    encode: &impl Fn(&[(inferlet::pieces::Mark, &str)]) -> std::result::Result<Vec<u32>, String>,
) -> std::result::Result<u32, ApiError> {
    match encode(&[(inferlet::pieces::Mark::Data, word)])
        .map_err(ApiError::openai_server)?
        .as_slice()
    {
        [id] => Ok(*id),
        ids => Err(ApiError::openai_unservable(format!(
            "the model's `rerank.score` reads the word `{word}`, which its tokenizer spells as \
             {} tokens: a score's word is one token",
            ids.len()
        ))),
    }
}

/// What each of `reads` holds, its rows one after another, of each pass of
/// `ids` over `reading`, in order: the passes in groups ([`batches`]), one
/// lane each.
async fn lanes(reading: &Reading, reads: &[Read], ids: &[Vec<u32>]) -> Result<Vec<Vec<Vec<f32>>>> {
    let max = model::max_pass_rows().max(1);
    let rows: Vec<usize> = ids.iter().map(Vec::len).collect();
    let mut out = Vec::with_capacity(ids.len());
    for batch in batches(&rows, max) {
        // Every pipeline opens before a pass is submitted: a fire waits for
        // the open pipelines until one is left to submit, so a group is one
        // fire and its last pass the next.
        let group: Vec<(&Vec<u32>, Pipeline)> = ids[batch]
            .iter()
            .map(|ids| (ids, Pipeline::new()))
            .collect();
        let mut landing = Vec::with_capacity(group.len());
        for (ids, pipe) in &group {
            let (pass, chs) = pass(ids, reading, reads, pipe)?;
            landing.push((pass, chs, pipe));
        }
        for (pass, chs, pipe) in landing {
            let mut rows: Vec<Vec<f32>> = Vec::with_capacity(chs.len());
            for ch in chs {
                rows.push(ch.take_host().await?);
            }
            // Its channels go with it, the ones just read among them.
            drop(pass);
            pipe.close();
            out.push(rows);
        }
    }
    Ok(out)
}

/// The vectors of the pictures `frames`, each sized as the model reads
/// it: its pixels seen by `seeing`, its lane's row. The pictures go in
/// groups as texts do ([`batches`]), one lane each, a group one fire.
async fn see(seeing: &Reading, look: &Look, frames: &[media::Frames]) -> Result<Vec<Vec<f32>>> {
    let max = model::max_pass_rows().max(1);
    // A picture's rows: its patches and the rows the model makes past them;
    // where the model states no patch, a fire's whole.
    let rows: Vec<usize> = frames
        .iter()
        .map(|f| match look.patch {
            Some(p) => (look.plus + (f.height() / p) * (f.width() / p)) as usize,
            None => max as usize,
        })
        .collect();
    let input = seeing.pixels().unwrap_or_default();
    let mut vectors = Vec::with_capacity(frames.len());
    for batch in batches(&rows, max) {
        let group = &frames[batch];
        // Every pipeline opens before the first pass is submitted: a
        // group's passes are one fire. A fire waits on every pipeline open,
        // so each closes once its pass is read.
        let pipes: Vec<Pipeline> = group.iter().map(|_| Pipeline::new()).collect();
        // Seeded host-side: the pixels never enter the driver.
        let mut pixels = Vec::with_capacity(group.len());
        for f in group {
            let ch = Channel::seeded([f.height(), f.width(), 3], dtype::f32);
            ch.set_frames(f)?;
            pixels.push(ch);
        }
        let read = pixels
            .iter()
            .zip(&pipes)
            .map(|(ch, pipe)| embedding(seeing, &[(input, ch)], pipe))
            .collect::<Result<Vec<_>>>()?;
        for ((pass, out), pipe) in read.into_iter().zip(pipes) {
            let v: Vec<f32> = out.take_host().await?;
            drop(pass);
            pipe.close();
            vectors.push(v);
        }
    }
    Ok(vectors)
}

/// `reading`'s pass over the inputs `bound`, submitted on `pipe`, and the
/// channel its `embeddings` land in: its lane's first row.
fn embedding(
    reading: &Reading,
    bound: &[(&str, &Channel)],
    pipe: &Pipeline,
) -> Result<(ForwardPass, Channel)> {
    let width = reading.width().unwrap_or(0);
    let pass = ForwardPass::new();
    pass.release_on_drop();
    switch(&pass, reading)?;
    for (name, ch) in bound {
        pass.input(0, name, ch)?;
    }
    pass.readout(&Channel::from([0u32]))?;
    if reading.lane.state {
        pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
    }
    let out = Channel::new([1, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, "embeddings", 1)));
    pass.submit(pipe)?;
    Ok((pass, out))
}

/// Selects `reading` on `pass`'s lane, where the model has switches.
fn switch(pass: &ForwardPass, reading: &Reading) -> Result<()> {
    if let Some((name, value)) = &reading.switch {
        pass.switch(0, name, value)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// What the program `spelling` (`qwen3_embed(size=embedding_4b)`)
    /// publishes of itself (its meta).
    fn meta(spelling: &str) -> Value {
        let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
        let (stem, args) = spelling.split_once('(').unwrap_or((spelling, ")"));
        let args = args
            .strip_suffix(')')
            .expect("a spelling closes its arguments");
        let args = if args.is_empty() {
            poem::Args::new()
        } else {
            poem::Args::parse(args.split(',')).expect("a spelling's arguments parse")
        };
        let source = poem::star::Source::dir(models);
        let program = poem::star::Program::open_with_args(&source, &format!("{stem}.poem"), &args)
            .unwrap_or_else(|e| panic!("`{spelling}`: {e:#}"));
        serde_json::from_str(&program.meta()).expect("meta is JSON")
    }

    /// A cacheless encoder has no kv sequence to bound a text (seat 0), so
    /// its fire does; a cached one's text may run in several fires.
    #[test]
    fn a_text_is_bounded_by_its_seat_or_its_one_fire() {
        assert_eq!(most_tokens(false, 0, 512), 512);
        assert_eq!(most_tokens(true, 32768, 2048), 32768);
        assert_eq!(most_tokens(true, 0, 2048), 0);
    }

    /// Every program `drivers/README.md` routes here states no format or
    /// one this driver holds.
    #[test]
    fn every_served_program_states_a_format_this_driver_holds() {
        let readme = include_str!("../../README.md");
        let served = readme.lines().filter_map(|line| {
            let program = line.strip_prefix("| `")?.split('`').next()?;
            line.contains("driver = \"embed.wasm\"").then_some(program)
        });
        let mut formats = 0;
        for program in served {
            let meta = meta(program);
            formats += usize::from(meta.get("format").is_some());
            let cut = Cut::stated(&meta, &json!({}));
            assert!(cut.is_ok(), "{program}: {}", cut.unwrap_err());
        }
        assert!(
            formats > 0,
            "no program the README routes here states a format"
        );
    }

    #[test]
    fn a_cut_is_named_by_its_format_and_refused_by_name() {
        let cut = |widths, centered| {
            Ok(Cut {
                widths,
                centered,
                pad_to: None,
            })
        };
        let none = json!({});
        let of = |format: &str| Cut::stated(&json!({ "format": format }), &none);
        assert_eq!(
            Cut::stated(&Value::Null, &Value::Null),
            cut(Widths::Whole, false)
        );
        assert_eq!(Cut::stated(&none, &none), cut(Widths::Whole, false));
        assert_eq!(of("qwen3"), cut(Widths::From(32), false));
        assert_eq!(
            of("nomic_v1p5"),
            cut(Widths::Of(vec![64, 128, 256, 512]), true)
        );
        assert_eq!(of("siglip").map(|c| c.pad_to), Ok(Some(64)));
        for (model, args, why) in [
            (none.clone(), json!([]), "a table"),
            (none.clone(), json!({"widths": 3}), "`widths`"),
            (
                none.clone(),
                json!({"format": "qwen3"}),
                "stated by its meta",
            ),
            (
                json!({"format": "bert"}),
                none.clone(),
                "qwen3, gte, arctic_v2, nomic_v1p5, clip, siglip",
            ),
            (json!({"format": 3}), none.clone(), "is 3"),
        ] {
            let e = Cut::stated(&model, &args).unwrap_err();
            assert!(e.contains(why), "{model} {args}: {e}");
        }
    }

    #[test]
    fn a_text_is_padded_to_its_format_s_rows_and_ids_are_not() {
        let req = embeddings::parse(&json!({"input": ["ab"]})).unwrap();
        let encode = |t: &str| t.bytes().map(u32::from).collect::<Vec<u32>>();
        let ids = wrapped(&req, encode, None, Some(1), Some((5, 0)));
        assert_eq!(ids, vec![vec![97, 98, 1, 0, 0]]);
        let req = embeddings::parse(&json!({"input": [[7, 8]]})).unwrap();
        assert_eq!(
            wrapped(&req, encode, None, Some(1), Some((5, 0))),
            vec![vec![7, 8]]
        );
    }
}
