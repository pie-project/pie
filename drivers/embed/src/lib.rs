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
//! The model's readings are told apart by their lanes ([`look::Reading`]):
//! texts and ids go to the one that reads tokens and writes `embeddings`, a
//! picture (an `image_url` part) to the one whose only input is three
//! channels of pixels, or through it to the one that reads the rows it
//! writes ([`look::Seeing`]). A picture is decoded, resampled and cropped by
//! the host as the model's `meta` states ([`look::Look`]), and its vector
//! is its last lane's first row.

mod look;

use compat::embeddings::{self, EmbeddingRequest, Input, Widths};
use compat::image::Picture;
use compat::{ApiError, Incoming};
use inferlet::eta::prelude::*;
use inferlet::media;
use look::{Look, Reading, Seeing};
use serde_json::Value;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let incoming = Incoming::of(&req)?;
    incoming.asks_for("/v1/embeddings")?;
    let req = embeddings::parse(&incoming.body)?;
    let readings = Reading::all();
    let pictures = req
        .inputs
        .iter()
        .any(|input| matches!(input, Input::Image(_)));
    let texts = req
        .inputs
        .iter()
        .any(|input| !matches!(input, Input::Image(_)));
    // A text is cut as the format its model states; pictures are served
    // whole, so a request of pictures alone reads no format.
    let cut = if texts {
        inferlet::meta::meta_value()
            .and_then(|meta| Cut::stated(&meta, &args))
            .map_err(ApiError::openai_server)?
    } else {
        Cut::default()
    };
    let text = readings.iter().find(|r| r.embeds() && r.width().is_some());
    let seeing = Seeing::of(&readings);
    let text = match text {
        Some(text) => Some(text),
        None if texts => {
            return Err(ApiError::openai_server(
                "this model reads out no `embeddings` of tokens; the embed driver serves \
                 embedders",
            )
            .into());
        }
        None => None,
    };
    let seeing = match seeing {
        Some(seeing) if pictures => Some(seeing),
        None if pictures => {
            return Err(ApiError::openai(
                "this model embeds no pictures: none of its readings reads pixels",
                Some("input"),
            )
            .into());
        }
        _ => None,
    };
    for reading in text.into_iter().chain(seeing.as_ref().map(Seeing::last)) {
        let width = reading.width().unwrap_or(0);
        embeddings::dimensions_fit(req.dimensions, width, &cut.widths)?;
    }
    // A model's tokenizer is read only for its texts: a picture-only
    // embedder may state none.
    let pad = match cut.pad_to {
        Some(rows) if texts => Some((
            rows as usize,
            model::role("pad").ok_or_else(|| {
                ApiError::openai_server("this format pads its texts and the model states no `pad`")
            })?,
        )),
        _ => None,
    };
    let ids = match texts {
        true => tokens(
            &req,
            model::encode,
            model::role("bos"),
            model::role("eos"),
            pad,
        ),
        false => Vec::new(),
    };
    let seat = model::max_sequence_tokens();
    for (i, ids) in ids.iter().enumerate() {
        embeddings::input_fits(i, ids.len() as u32, seat)?;
    }
    let tokens: u64 = ids.iter().map(|ids| ids.len() as u64).sum();
    let mut vectors = match text {
        Some(text) => embed(&req, &cut, text, &ids)
            .await
            .map_err(ApiError::openai_server)?,
        None => Vec::new(),
    }
    .into_iter();
    let look = match seeing {
        Some(_) => Some(
            model::meta_value()
                .and_then(|meta| Look::of_meta(&meta))
                .map_err(ApiError::openai_server)?,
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
    let mut seen = match (&seeing, &look) {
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
                v
            }
            _ => vectors.next().unwrap_or_default(),
        };
        all.push(v);
    }
    let body = embeddings::body(&model::name(), &all, req.encoding, tokens);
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

/// Each text input's ids, in order: a text (after the request's prefix)
/// encoded whole by `encode`, wrapped in the model's `bos` and `eos` (where
/// it states them) and padded to `pad`'s rows with its id; a request's ids
/// as sent. A picture has none.
fn tokens(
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
/// read out of `reading`'s `embeddings` and cut as `cut` says.
async fn embed(
    req: &EmbeddingRequest,
    cut: &Cut,
    reading: &Reading,
    ids: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>> {
    let width = reading.width().unwrap_or(0);
    let max = model::max_pass_rows().max(1);
    let rows: Vec<usize> = ids.iter().map(Vec::len).collect();
    let batches = batches(&rows, max);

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
            let (pass, out) = pass(ids, reading, width, pipe)?;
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
fn pass(
    ids: &[u32],
    reading: &Reading,
    width: u32,
    pipe: &Pipeline,
) -> Result<(ForwardPass, Channel)> {
    let pass = ForwardPass::new();
    pass.release_on_drop();
    switch(&pass, reading)?;
    let rows = ids.len() as u32;
    let tokens: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    pass.embed(&Channel::from(tokens), &Channel::from([0u32, rows]))?;
    pass.readout(&Channel::from([rows - 1]))?;
    if reading.lane.state {
        pass.state(&[&WorkingSet::new()], StateGeometry::default())?;
    }
    let out = Channel::new([1, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, "embeddings", 1)));
    pass.submit(pipe)?;
    Ok((pass, out))
}

/// The vectors of the pictures `frames`, each sized as the model reads
/// it: its pixels seen by `seeing`, through its stem where it has one, and
/// the last lane's first row. The pictures go in groups as texts do
/// ([`batches`]), one lane each, each reading of a group one fire.
async fn see(seeing: &Seeing<'_>, look: &Look, frames: &[media::Frames]) -> Result<Vec<Vec<f32>>> {
    let patch = match seeing {
        Seeing::Two { .. } => Some(look.patch.ok_or(
            "this model sees a picture in two readings and its `image` states no `patch`: the \
             rows its stem cuts",
        )?),
        Seeing::One(_) => look.patch,
    };
    let max = model::max_pass_rows().max(1);
    // A picture's rows: its patches and the rows read ahead of them; where
    // the model states no patch, a fire's whole.
    let grid = |f: &media::Frames| patch.map(|p| (f.height() / p, f.width() / p));
    let rows: Vec<usize> = frames
        .iter()
        .map(|f| match grid(f) {
            Some((h, w)) => (look.lead + h * w) as usize,
            None => max as usize,
        })
        .collect();
    let mut vectors = Vec::with_capacity(frames.len());
    for batch in batches(&rows, max) {
        let group = &frames[batch];
        // Every pipeline of a reading opens before its first pass is
        // submitted: a group's passes of one reading are one fire. A fire
        // waits on every pipeline open, so each closes once its pass is read,
        // and the next reading's open after.
        let open = || group.iter().map(|_| Pipeline::new()).collect::<Vec<_>>();
        // Seeded host-side: the pixels never enter the driver.
        let mut pixels = Vec::with_capacity(group.len());
        for f in group {
            let ch = Channel::seeded([f.height(), f.width(), 3], dtype::f32);
            ch.set_frames(f)?;
            pixels.push(ch);
        }
        let pipes;
        let read = match seeing {
            Seeing::One(reading) => {
                pipes = open();
                pixels
                    .iter()
                    .zip(&pipes)
                    .map(|(ch, pipe)| {
                        embedding(reading, &[(reading.pixels().unwrap_or_default(), ch)], pipe)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Seeing::Two {
                stem,
                rows,
                width,
                then,
                grid: reads_grid,
            } => {
                let stems = open();
                let mut cuts = Vec::with_capacity(group.len());
                for ((f, ch), pipe) in group.iter().zip(&pixels).zip(&stems) {
                    let (h, w) = grid(f).unwrap_or((0, 0));
                    let count = h * w;
                    let pass = ForwardPass::new();
                    pass.release_on_drop();
                    switch(&pass, stem)?;
                    pass.input(0, stem.pixels().unwrap_or_default(), ch)?;
                    let cut = Channel::new([count, *width], dtype::f32);
                    let name = rows.clone();
                    pass.epilogue(move || cut.put(intrinsics::output_rows(0, &name, count)));
                    pass.submit(pipe)?;
                    cuts.push((pass, cut, count, (h, w)));
                }
                let mut inputs = Vec::with_capacity(group.len());
                for ((pass, cut, count, (h, w)), pipe) in cuts.into_iter().zip(stems) {
                    let cut: Vec<f32> = cut.take_host().await?;
                    drop(pass);
                    // Closed once read: a fire waits on the pipelines open.
                    pipe.close();
                    // The rows it reads ahead of the stem's are its own: zeros here.
                    let lead = look.lead;
                    let mut all = vec![0.0f32; (lead * width) as usize];
                    all.extend(cut);
                    let patches = Channel::from_shaped([lead + count, *width], all.as_slice());
                    let grid = Channel::from_shaped([2], [h as f32, w as f32].as_slice());
                    inputs.push((patches, reads_grid.then_some(grid)));
                }
                pipes = open();
                inputs
                    .iter()
                    .zip(&pipes)
                    .map(|((patches, grid), pipe)| {
                        let mut bound = vec![(rows.as_str(), patches)];
                        if let Some(grid) = grid {
                            bound.push((look::GRID, grid));
                        }
                        embedding(then, &bound, pipe)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        };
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
        let ids = tokens(&req, encode, None, Some(1), Some((5, 0)));
        assert_eq!(ids, vec![vec![97, 98, 1, 0, 0]]);
        let req = embeddings::parse(&json!({"input": [[7, 8]]})).unwrap();
        assert_eq!(
            tokens(&req, encode, None, Some(1), Some((5, 0))),
            vec![vec![7, 8]]
        );
    }
}
