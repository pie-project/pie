//! The latent driver: `/v1/images/generations` and
//! `/v1/images/edits` over a model that states a latent space and its
//! schedule: its `schedule` reading, or the fact where it has none; an
//! edit's pictures are read in its `reference` stream ([`reference`]), or
//! its one picture is where the drawing starts ([`start`]), or both, or, for a
//! one-step restorer its meta states, restored larger ([`restore`]);
//! `/v1/audio/generations` ([`audio`]) over one
//! whose latent decodes to a waveform (its meta's `audio`); and
//! `/v1/videos/generations` ([`video`]) over one whose latent compresses
//! time (its `latent`'s `temporal_compression`). Its text encoder
//! reads a prompt as the route's `args` write it ([`template`]).
//!
//! A denoiser that is its model's language model draws over its prompt's own
//! words, of the sizes its release does ([`sequence`]), and after an edit's
//! pictures and what it writes itself, where its release does so ([`opened`]).
//!
//! `main` reads the request ([`compat::images`]: JSON, or an edit's form)
//! and runs one flat sampler, the text-to-image path of
//! `examples/text-to-media`: one text pass for every picture's prompt rows,
//! a `vae.encode` pass for each reference picture, the one denoise loop
//! ([`sampler`]) over each picture's latent, a clip of one frame (picture
//! `i` seeded `seed + i`; its group the prompt's lane, the latent's, and a
//! `reference` lane a picture), the VAE's decode (past what one fire of it
//! seats, a tile at a time where the driver's `args` state its release's
//! tiling: [`tile`]), and each picture back as a PNG. An edit that names
//! no `size` is the size of its first picture as the model reads it. A
//! denoiser whose latent space states `guidance = "cfg"` is guided free of
//! a classifier where the request's `guidance` is past 1 (one that states `"embedded"` reads `guidance`
//! itself; a request naming no `steps` or `guidance` samples at its
//! release's, where the meta states them, `sampling`): each picture denoised beside the empty prompt (zeros where a
//! prompt's inputs go, where its latent space says `negative = "zeros"`, as for a sound: [`audio`]),
//! less the blocks its program says an unconditional leaves out ([`skips`]).
//! A denoiser reading `image_size` reads the picture's `[height, width]`
//! in pixels, one reading `references` how many pictures its edit reads. A
//! stream whose rows beside a picture the model's latent
//! states (`stream_rows`), reading a latent of its own in rows, is denoised
//! beside the picture, as many rows as stated. With `trace: true` the reply
//! carries what was handed the host ([`Trace`]), recorded as
//! text-to-media records it.

use std::collections::BTreeMap;
use std::rc::Rc;

use compat::{ApiError, Incoming, images};
use inferlet::frames::ImageFormat;
use inferlet::latent::prelude::*;
use inferlet::media;
use inferlet::model::InputAxis;

use compat::formats::latent as template;

mod audio;
mod compose;
mod ends;
mod opened;
mod opening;
mod reference;
mod restore;
mod sampler;
mod sequence;
mod skips;
mod start;
mod stored;
mod tile;
mod video;

fn lane(reading: &str, stream: &str) -> Result<model::LaneDecl> {
    model::lane_of(&[("reading", reading), ("stream", stream)])
}

fn on(pass: &ForwardPass, at: u32, reading: &str, stream: &str) -> Result<()> {
    pass.switch(at, "reading", reading)?;
    pass.switch(at, "stream", stream)?;
    Ok(())
}

/// A decode pass's `pictures` (tiles of one, or the whole), a group each:
/// the picture's lane, then a lane for each stream of the rows its decode
/// appends beside it (`appended`, [`video::decode_streams`]), of its ids
/// `0..n`, the program embedding them. The lanes a picture takes, `1 +`
/// the streams'; picture `k`'s first is `k` times that.
fn decode_lanes(pass: &ForwardPass, appended: &[(String, u32)], pictures: u32) -> Result<u32> {
    let per = 1 + appended.len() as u32;
    let (mut ids, mut indptr) = (Vec::new(), vec![0u32]);
    for k in 0..pictures {
        let first = k * per;
        on(pass, first, "vae.decode", "latents")?;
        if appended.is_empty() {
            continue;
        }
        pass.group(first, k)?;
        indptr.push(indptr[indptr.len() - 1]);
        for (i, (name, n)) in appended.iter().enumerate() {
            let at = first + 1 + i as u32;
            on(pass, at, "vae.decode", name)?;
            pass.group(at, k)?;
            ids.extend(0..*n as i32);
            indptr.push(indptr[indptr.len() - 1] + n);
        }
    }
    if !appended.is_empty() {
        pass.embed(&Channel::from(ids), &Channel::from(indptr))?;
    }
    Ok(per)
}

/// The rows the decode appends that the program embeds by id, a lane a
/// stream beside the picture's in its group, and whether a lane of the
/// decode holds state (`stateful`, its picture's lane's).
fn decode_appended(stateful: bool) -> Result<(Vec<(String, u32)>, bool)> {
    let appended = video::decode_streams(video::stated_decode_streams()?, |name| {
        lane("vae.decode", name).is_ok()
    })?;
    let mut stateful = stateful;
    for (name, _) in &appended {
        stateful |= lane("vae.decode", name)?.state;
    }
    Ok((appended, stateful))
}

/// A decode pass's state, where a lane of it holds any: a set a lane.
fn decode_state(pass: &ForwardPass, lanes: u32, stateful: bool) -> Result<Vec<WorkingSet>> {
    if !stateful {
        return Ok(Vec::new());
    }
    let sets: Vec<WorkingSet> = (0..lanes).map(|_| WorkingSet::new()).collect();
    pass.state(&sets.iter().collect::<Vec<_>>(), StateGeometry::default())?;
    Ok(sets)
}

/// What the `text` reading makes of a prompt: its hidden rows, zero-padded to
/// the rows `context` takes, their count, and what else it reads out of each
/// row that an input of the denoiser is named for.
struct Encoded {
    hidden: Channel,
    length: Channel,
    beside: Vec<(String, Channel)>,
    /// Its rows, and those of them each picture's run takes (`from..to`).
    rows: u32,
    runs: Vec<(u32, u32)>,
}

/// Each prompt [`Encoded`]: one text pass, a lane and group a prompt, each read in
/// `template` by the tokenizer the model states its `text` reading reads
/// by ([`model::text_tokenizer`]). The first `template.drop` rows of each,
/// the template's own, are left out. Where the model states
/// its text padding ([`model::TextPad`]), each prompt is read padded, no row
/// attending a pad, and its pads' rows are the prompt's too. `inputs` are
/// the denoiser's.
///
/// # Errors
///
/// A prompt is longer than the sequence its encoder reads it in holds
/// ([`inferlet::step::prompt_fits`]).
fn encode(
    fires: &mut sampler::Fires,
    context: &model::InputDecl,
    inputs: &[&model::InputDecl],
    template: &PromptTemplate,
    prompts: &[&str],
    trace: &mut Option<Trace>,
) -> Result<Vec<Encoded>> {
    let tok = model::text_tokenizer()?;
    let marked = |run: &[(inferlet::pieces::Mark, &str)]| {
        Ok::<_, String>(inferlet::pieces::encode_marked_by(&tok, run))
    };
    let read = |prompt: &str| template.tokens(prompt, (tok.role("bos"), tok.role("eos")), marked);
    let suffix = &template.suffix(tok.role("eos"), marked)?;
    let drop = template.drop;
    let TextReading {
        reading,
        lane: text,
        width,
        beside,
    } = TextReading::of(context, inputs)?;
    let pad = model::text_pad()?;
    let stated_cut = model::text_cut()?;
    let max = stated_cut.map(|c| c.tokens);
    let pass = ForwardPass::new();
    let (mut tokens, mut indptr, mut lens) = (Vec::new(), vec![0u32], Vec::new());
    // Each prompt's ids before its padding.
    let mut owns = Vec::with_capacity(prompts.len());
    let mut out = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        // Cut where the model's text encoder stops reading, as its
        // release's tokenizer does.
        let mut ids = match stated_cut {
            Some(model::TextCut {
                tokens,
                span: model::CutSpan::End,
            }) => cut(read(prompt)?, tokens, tok.role("eos")),
            Some(model::TextCut {
                tokens,
                span: model::CutSpan::Prompt,
            }) => cut_prompt(read(prompt)?, tokens, suffix)?,
            None => read(prompt)?,
        };
        let own = ids.len() as u32;
        if let Some(pad) = pad {
            let pad_id = tok
                .role("pad")
                .ok_or("the `text` reading's tokenizer gives no token the role `pad`")?;
            ids.resize(pad.rows(own, max) as usize, pad_id);
        }
        owns.push(own);
        if let Some(trace) = trace {
            trace.prompts.push(ids.clone());
        }
        let total = ids.len() as u32;
        // A prompt no sequence holds is refused for its length here, before
        // any size is judged beside its rows: a smaller picture would not
        // seat it.
        if text.state {
            inferlet::step::prompt_fits(ids.len())?;
        }
        let len = (total.checked_sub(drop).filter(|&len| len > 0)).ok_or_else(|| {
            format!("the prompt is {total} rows and its template cuts the first {drop}")
        })?;
        let rows = match context.rows {
            None => len,
            Some(model::RowCount::Exact(n)) if len <= n => n,
            // (its own rows, within the most it reads)
            Some(model::RowCount::Most(n)) if len <= n => len,
            Some(
                model::RowCount::Multiple(n)
                | model::RowCount::MultipleUpTo(model::MultipleUpTo { multiple: n, .. }),
            ) => len.next_multiple_of(n),
            Some(rows) => {
                return Err(format!(
                    "the prompt is {len} tokens and `context` takes {rows:?} rows"
                ));
            }
        };
        pass.switch(i as u32, "reading", &reading)?;
        if prompts.len() > 1 {
            pass.group(i as u32, i as u32)?;
        }
        tokens.extend(ids.iter().map(|&id| id as i32));
        indptr.push(indptr[i] + total);
        lens.push((total, len, rows));
        out.push(Encoded {
            hidden: once([rows, width]),
            length: Channel::from([len as f32]),
            beside: (beside.iter())
                .map(|(name, width)| {
                    let ch = once([rows, *width]);
                    (name.clone(), ch)
                })
                .collect(),
            rows,
            runs: Vec::new(),
        });
    }
    let all = indptr[prompts.len()];
    pass.embed(&Channel::from(tokens), &Channel::from(indptr))?;
    pass.readout(&Channel::from_iter(0..all))?;
    // Padded, a row attends its prompt's own ids at or before it, and a pad
    // reads where the model states.
    let positions = match pad {
        Some(pad) => {
            let keys = lens.iter().map(|&(total, ..)| total).max().unwrap_or(0);
            let mut mask = Vec::with_capacity((all * keys) as usize);
            let mut at = Vec::with_capacity(all as usize);
            for (&(total, ..), &own) in lens.iter().zip(&owns) {
                for row in 0..total {
                    mask.extend((0..keys).map(|key| key <= row && key < own));
                    at.push(match pad.position {
                        Some(position) if row >= own => position,
                        _ => row,
                    });
                }
            }
            pass.mask(&Channel::from_shaped([all, keys], mask))?;
            pad.position.map(|_| Channel::from(at))
        }
        None => None,
    };
    if text.state {
        let sets: Vec<WorkingSet> = prompts.iter().map(|_| WorkingSet::new()).collect();
        let geometry = StateGeometry {
            positions: positions.as_ref(),
            ..StateGeometry::default()
        };
        pass.state(&sets.iter().collect::<Vec<_>>(), geometry)?;
        fires.sets.extend(sets);
    } else if positions.is_some() {
        return Err(
            "`text.pad.position` places a pad, and this text encoder holds no state to place it in"
                .into(),
        );
    }
    let read_out: Vec<Vec<(String, u32, Channel)>> = (out.iter())
        .map(|o| {
            std::iter::once(("hidden".to_string(), width, o.hidden))
                .chain((beside.iter().zip(&o.beside)).map(|((n, w), (_, ch))| (n.clone(), *w, *ch)))
                .collect()
        })
        .collect();
    pass.epilogue(move || {
        for (i, (&(total, len, rows), outs)) in lens.iter().zip(&read_out).enumerate() {
            let r = iota(rows);
            let keep = cast(lt(&r, len), dtype::f32);
            for (name, width, ch) in outs {
                let h = gather(
                    intrinsics::output_rows(i as u32, name, total),
                    min_elem(&r + drop, total - 1),
                );
                ch.put(&h * &broadcast(reshape(&keep, [rows, 1]), [rows, *width]));
            }
        }
    });
    fires.passes.push(pass);
    if let Some(trace) = trace {
        trace.passes.push("text".into());
    }
    Ok(out)
}

/// The reading that encodes a prompt, as the model names it
/// (`meta.text.reading`), and what it reads out for the denoiser: its lane,
/// the width of its `hidden` rows, and its other outputs that an input of the
/// denoiser is named for, with their widths.
struct TextReading {
    reading: String,
    lane: model::LaneDecl,
    width: u32,
    beside: Vec<(String, u32)>,
}

impl TextReading {
    fn of(context: &model::InputDecl, inputs: &[&model::InputDecl]) -> Result<TextReading> {
        let reading = model::text_reading()?;
        let lane = model::lane_of(&[("reading", &reading)])
            .map_err(|_| format!("this model has no reading `{reading}`, its `text.reading`"))?;
        let hidden = lane.outputs.iter().find(|o| o.name == "hidden");
        let width = hidden.map_or(0, |o| o.width);
        if width != context.width {
            return Err(format!(
                "`{reading}` reads out {width}-wide rows and `context` takes {}",
                context.width
            ));
        }
        let beside = (lane.outputs.iter())
            .filter(|o| o.name != "hidden" && inputs.iter().any(|i| i.name == o.name))
            .map(|o| (o.name.clone(), o.width))
            .collect();
        Ok(TextReading {
            reading,
            lane,
            width,
            beside,
        })
    }
}

/// A channel one pass puts and later passes read, put but once: one cell, not
/// a ring of them, as a prompt's rows are megabytes a cell, an edit's
/// hundreds.
fn once(shape: [u32; 2]) -> Channel {
    Channel::new(shape, dtype::f32).capacity(1).queued()
}

/// [`encode`] of an edit's `prompt` after its pictures (`seen`), as their
/// release writes them, whole and unpadded: a picture a pass over one
/// state, the prompt in the last's, so a deployment seats one picture's
/// patches however many an edit reads.
fn encode_seen(
    fires: &mut sampler::Fires,
    context: &model::InputDecl,
    inputs: &[&model::InputDecl],
    template: &PromptTemplate,
    prompt: &str,
    seen: &reference::Sights,
    trace: &mut Option<Trace>,
) -> std::result::Result<Encoded, Failed> {
    let text = TextReading::of(context, inputs)?;
    // (a release's cut of the prompt is of its own ids, its pictures' whole)
    let most = match model::text_cut()? {
        None => None,
        Some(model::TextCut {
            tokens,
            span: model::CutSpan::Prompt,
        }) if *template == PromptTemplate::default() => Some(tokens),
        Some(_) => return Err("an edit's text is read with its pictures whole, not cut".into()),
    };
    // (a stored sequence leaves its template's own rows out itself)
    let stored = stored::reading(&inferlet::meta::meta_value()?).is_some();
    if model::text_pad()?.is_some() || (template.drop > 0 && !stored) {
        return Err("an edit's text is read with its pictures whole, not padded".into());
    }
    let tok = model::text_tokenizer()?;
    let mut encoded = seen.tokens(template, prompt, |run| {
        Ok(inferlet::pieces::encode_marked_by(&tok, run))
    })?;
    // (each run is closed by a token, its picture's last row)
    let ends: Vec<u32> = (encoded.media.iter().zip(&seen.stills))
        .map(|(&at, still)| at + still.token_count() + 1)
        .collect();
    if let (Some(most), Some(&end)) = (most, ends.last()) {
        encoded.tokens.truncate((end + most) as usize);
    }
    let rows = encoded.tokens.len() as u32;
    if let Some(trace) = trace {
        trace.prompts.push(encoded.tokens.clone());
    }
    seen_refusal(
        rows,
        &ends,
        (seen.stills.iter().map(media::Image::token_count)).max(),
        model::max_sequence_tokens(),
        model::max_picture_blocks(),
    )
    .map_or(Ok(()), Err)?;
    let outs: Vec<(String, u32)> = std::iter::once(("hidden".to_string(), text.width))
        .chain(text.beside.iter().cloned())
        .collect();
    let whole: Vec<Channel> = (outs.iter())
        .map(|(_, width)| once([rows, *width]))
        .collect();
    let set = WorkingSet::new();
    let last = seen.stills.len() - 1;
    let mut from = 0;
    for (k, still) in seen.stills.iter().enumerate() {
        let to = if k == last { rows } else { ends[k] };
        let n = to - from;
        let ids = encoded.tokens[from as usize..to as usize].iter();
        let pass = ForwardPass::new();
        pass.switch(0, "reading", &text.reading)?;
        pass.embed(
            &Channel::from(ids.map(|&id| id as i32).collect::<Vec<_>>()),
            &Channel::from([0u32, n]),
        )?;
        pass.media(
            0,
            &[media::At {
                token_offset: encoded.media[k] - from,
                span: media::Span::Image(still),
            }],
        )?;
        pass.readout(&Channel::from_iter(0..n))?;
        if text.lane.state {
            pass.state(&[&set], StateGeometry::default())?;
        }
        // (each pass lays its rows among those before it: gathered from parts
        // at the last, the whole would be held once for every part)
        let (names, whole) = (outs.clone(), whole.clone());
        pass.epilogue(move || {
            for ((name, width), ch) in names.iter().zip(&whole) {
                let held = if k == 0 {
                    broadcast(Tensor::constant([0f32]), [rows, *width])
                } else {
                    ch.take()
                };
                let own = intrinsics::output_rows(0, name, n);
                ch.put(scatter_set(held, &iota(n) + from, own));
            }
        });
        fires.passes.push(pass);
        if let Some(trace) = trace {
            trace.passes.push("text".into());
        }
        from = to;
    }
    fires.sets.push(set);
    Ok(Encoded {
        hidden: whole[0],
        length: Channel::from([rows as f32]),
        beside: (text.beside.into_iter().map(|(name, _)| name))
            .zip(whole[1..].iter().copied())
            .collect(),
        rows,
        runs: (encoded.media.iter().zip(&seen.stills))
            .map(|(&at, still)| (at, at + still.token_count()))
            .collect(),
    })
}

/// The refusal of an edit whose text side a deployment does not hold: `rows`
/// tokens, its pictures' runs ending at `ends`, the longest of `longest`;
/// `seat` the tokens one sequence holds (0: unbounded), `blocks` the longest
/// run one pass carries (0: unbounded). It names the pictures that do fit.
fn seen_refusal(
    rows: u32,
    ends: &[u32],
    longest: Option<u32>,
    seat: u32,
    blocks: u32,
) -> Option<ApiError> {
    let sent = ends.len();
    let why = if blocks > 0 && longest.is_some_and(|longest| longest > blocks) {
        format!(
            "reads a picture as {} tokens; this deployment carries at most {blocks} of one in \
                 one pass",
            longest.unwrap_or(0)
        )
    } else if seat > 0 && rows > seat {
        let prompt = rows - ends.last().copied().unwrap_or(0);
        let fits = ends.iter().filter(|&&end| end + prompt <= seat).count();
        format!(
            "reads this edit as {rows} tokens; this deployment holds at most {seat} a sequence \
             (`[engine] max_context`): send at most {fits} of the {sent} pictures"
        )
    } else {
        return None;
    };
    Some(ApiError::openai(
        format!("this model's text encoder {why}"),
        Some("image"),
    ))
}

/// The release's sampler defaults the model's meta states (`sampling`),
/// each where it states it: what its pipeline samples a request naming
/// none of them at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sampling {
    steps: Option<u32>,
    /// `guidance`: its number, or the first of one an expert
    /// ([`guidance_by_expert`]).
    guidance: Option<f32>,
    /// `size`, `{"width", "height"}` in pixels: read by pictures and clips.
    size: Option<(u32, u32)>,
    /// `frames`: a clip's, where a request names none.
    frames: Option<u32>,
    /// `least_frames`: the fewest such a clip is cut to.
    least_frames: Option<u32>,
}

impl Sampling {
    fn of(meta: &serde_json::Value) -> std::result::Result<Sampling, String> {
        let at = |key: &str| meta.get("sampling").and_then(|s| s.get(key)).cloned();
        let count = |key: &str| (at(key)?.as_u64()).and_then(|v| u32::try_from(v).ok());
        let size = match at("size") {
            None => None,
            Some(size) => {
                let side = |key: &str| {
                    (size.get(key))
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&v| v > 0)
                };
                let (Some(width), Some(height)) = (side("width"), side("height")) else {
                    return Err(format!(
                        "`sampling.size` is `{{\"width\", \"height\"}}` in pixels, not {size}"
                    ));
                };
                Some((width, height))
            }
        };
        Ok(Sampling {
            steps: count("steps"),
            guidance: guidance_by_expert(meta)?
                .first()
                .copied()
                .or_else(|| at("guidance").and_then(|v| v.as_f64()).map(|g| g as f32)),
            size,
            frames: count("frames"),
            least_frames: count("least_frames"),
        })
    }
}

/// The guidance the meta states one an expert (`sampling.guidance` a list,
/// in its experts' order: Wan 2.2 A14B's high-noise expert's, then its
/// low-noise one's); empty where it states one number, or none.
fn guidance_by_expert(meta: &serde_json::Value) -> std::result::Result<Vec<f32>, String> {
    match meta.get("sampling").and_then(|s| s.get("guidance")) {
        Some(serde_json::Value::Array(each)) => (each.iter())
            .map(|g| g.as_f64().map(|g| g as f32))
            .collect::<Option<Vec<f32>>>()
            .filter(|each| !each.is_empty())
            .ok_or_else(|| {
                format!("`sampling.guidance` is a number or one an expert, not {each:?}")
            }),
        _ => Ok(Vec::new()),
    }
}

/// What the bound model's meta states of its release's sampling
/// ([`Sampling::of`]).
fn sampling() -> std::result::Result<Sampling, String> {
    Sampling::of(&inferlet::model::meta_value()?)
}

/// The negative prompt the release's own code guides away from where a request
/// names none, where the meta states one (`sampling.negative_prompt`).
fn stated_negative(meta: &serde_json::Value) -> std::result::Result<Option<String>, String> {
    match meta.pointer("/sampling/negative_prompt") {
        None => Ok(None),
        Some(serde_json::Value::String(text)) if !text.is_empty() => Ok(Some(text.clone())),
        Some(said) => Err(format!(
            "`sampling.negative_prompt` is the release's own text, not {said}"
        )),
    }
}

/// What the model's latent decodes to, read from its facts in this one
/// place: the route it is served at and the sampler that answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modality {
    /// Pictures: a latent that decodes to pixels.
    Image,
    /// A waveform: a latent whose meta states the `audio` it decodes to.
    Audio,
    /// A clip: a latent that compresses time (`temporal_compression`),
    /// whatever else the model decodes beside it.
    Video,
}

impl Modality {
    fn of_model() -> std::result::Result<Modality, String> {
        Ok(Modality::of(model::latent()?, model::audio()?.is_some()))
    }

    /// A latent of pictures over time (compressing both space and time) is
    /// a clip's, whatever it decodes beside it; else one whose model states
    /// the `audio` it decodes to is a waveform's (its time compressed, no
    /// space); else a picture's.
    fn of(latent: Option<model::LatentSpace>, audio: bool) -> Modality {
        match latent {
            Some(space) if space.temporal_compression > 1 && space.spatial_compression > 1 => {
                Modality::Video
            }
            _ if audio => Modality::Audio,
            _ => Modality::Image,
        }
    }

    /// The routes it is served at, the first its own.
    fn routes(self) -> &'static [&'static str] {
        match self {
            Modality::Image => &["/v1/images/generations", "/v1/images/edits"],
            Modality::Audio => &["/v1/audio/generations"],
            Modality::Video => &["/v1/videos/generations"],
        }
    }
}

/// Whether a request's body is a form (an edit's files), not JSON.
fn is_form(req: &inferlet::Request) -> bool {
    req.content_type().is_some_and(|t| {
        t.trim_start()
            .to_ascii_lowercase()
            .starts_with("multipart/form-data")
    })
}

#[inferlet::driver(passes = tile::passes)]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let incoming = if is_form(&req) {
        Incoming::of_head(&req)
    } else {
        Incoming::of(&req).await?
    };
    // (a program it cannot sample before any prompt it cannot read)
    streamed(model::switch("stream").is_some())?;
    let meta = inferlet::meta::meta_value().map_err(ApiError::openai_unservable)?;
    let modality = Modality::of_model().map_err(ApiError::openai_unservable)?;
    let routes = modality.routes();
    let asked = incoming.path.trim_end_matches('/');
    let options = incoming.asks_options();
    if !options {
        incoming.asks_for(routes.iter().find(|r| **r == asked).unwrap_or(&routes[0]))?;
    }
    // A one-step restorer reads no prompt: it draws its edit's picture
    // larger from the picture's own latent ([`restore`]).
    if let Some(restorer) = restore::Restore::stated(&meta).map_err(ApiError::openai_unservable)? {
        if options {
            return Ok(compat::served());
        }
        return serve_restore(&incoming, &req, &restorer).await;
    }
    let args = tile::held(args);
    let template = template::stated(&meta, &args).map_err(ApiError::openai_unservable)?;
    if options {
        return Ok(compat::served());
    }
    match modality {
        Modality::Image => serve_image(&incoming, &req, &template).await,
        Modality::Audio => serve_audio(&incoming, &template).await,
        Modality::Video => serve_video(&incoming, &template).await,
    }
}

/// A picture's step count and guidance: the request's, else its release's
/// the meta states (`stated`, `sampling`: what its pipeline samples a plain
/// request at). A distilled model's pinned schedule (`pinned` sigmas)
/// counts its own steps, which a stated count does not override; guidance
/// none names nor states is 1, unguided.
fn picture_sampling(
    steps: Option<u32>,
    guidance: Option<f32>,
    pinned: u32,
    stated: Sampling,
) -> std::result::Result<(u32, f32), ApiError> {
    let steps = match (steps, pinned, stated.steps) {
        (Some(steps), _, _) => steps,
        (None, 1.., _) => pinned,
        (None, 0, Some(stated)) => stated,
        (None, 0, None) => return Err(images::steps_required()),
    };
    Ok((steps, guidance.or(stated.guidance).unwrap_or(1.0)))
}

/// A picture's size: the request's where it names one, else its release's
/// the meta states (`sampling.size`), else the API's default.
fn picture_size(req: &images::ImageRequest, stated: Sampling) -> (u32, u32) {
    match (req.sized, stated.size) {
        (true, _) => (req.width, req.height),
        (false, Some(size)) => size,
        (false, None) => images::DEFAULT_SIZE,
    }
}

/// The most `k`, fewer than `asked`, that `fits`, as what `k` sizes grows
/// with it: bisected, a check a halving; `None` where not even `0` fits.
fn most_below(
    asked: u32,
    mut fits: impl FnMut(u32) -> std::result::Result<bool, Failed>,
) -> std::result::Result<Option<u32>, Failed> {
    if asked == 0 || !fits(0)? {
        return Ok(None);
    }
    // `lo` fits, `hi` does not.
    let (mut lo, mut hi) = (0, asked);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Some(lo))
}

/// The rows `stream`'s latent takes beside a picture, as the model's latent
/// states them (`stream_rows`).
fn rows_beside_a_picture(meta: &serde_json::Value, stream: &str) -> Option<u32> {
    let rows = meta
        .get("latent")?
        .get("stream_rows")?
        .get(stream)?
        .as_u64()?;
    u32::try_from(rows).ok()
}

/// The largest picture `meta` states (`largest`: its `pixels`, `source`, and
/// `enforced`, whether its release's code refuses a larger one), its latents
/// at the meta's compression; `None` where it states none.
fn largest_stated(
    meta: &serde_json::Value,
) -> std::result::Result<Option<images::Largest<'_>>, String> {
    let Some(largest) = meta.get("largest").filter(|l| l.is_object()) else {
        return Ok(None);
    };
    let pixels = largest["pixels"].as_u64().ok_or_else(|| {
        format!(
            "`largest.pixels` is a count of pixels, not {}",
            largest["pixels"]
        )
    })?;
    let source = largest["source"]
        .as_str()
        .ok_or_else(|| format!("`largest.source` names a source, not {}", largest["source"]))?;
    let enforced = largest["enforced"].as_bool().ok_or_else(|| {
        format!(
            "`largest.enforced` says whether its release's code refuses a larger picture, not {}",
            largest["enforced"]
        )
    })?;
    let f = meta
        .pointer("/latent/spatial_compression")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1)
        .max(1);
    Ok(Some(images::Largest {
        latents: u32::try_from(pixels / (f * f)).unwrap_or(u32::MAX),
        pixels,
        source,
        enforced,
    }))
}

/// The sizes a model is made for, where it states them (`made_for.sizes`, each
/// `{"width", "height"}` in pixels), another drawn with faults; empty where
/// it states none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct MadeFor(Vec<(u32, u32)>);

/// The header a reply says in that it was drawn at none of the sizes its
/// model is made for ([`MadeFor::header`]).
const MADE_FOR: &str = "x-made-for";

impl MadeFor {
    fn of(meta: &serde_json::Value) -> std::result::Result<MadeFor, String> {
        let Some(sizes) = meta.pointer("/made_for/sizes") else {
            return Ok(MadeFor::default());
        };
        let side = |size: &serde_json::Value, key: &str| {
            (size.get(key)?.as_u64())
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
        };
        (sizes.as_array().into_iter().flatten())
            .map(|size| Some((side(size, "width")?, side(size, "height")?)))
            .collect::<Option<Vec<_>>>()
            .filter(|sizes| !sizes.is_empty())
            .map(MadeFor)
            .ok_or_else(|| {
                format!(
                    "`made_for.sizes` is a list of `{{\"width\", \"height\"}}` in pixels, not {sizes}"
                )
            })
    }

    /// Whether it states any: a clip naming no size keeps its default's.
    fn stated(&self) -> bool {
        !self.0.is_empty()
    }

    /// `1280x704 and 704x1280; other sizes may show faults`.
    fn said(&self) -> String {
        let sizes: Vec<String> = (self.0.iter()).map(|(w, h)| format!("{w}x{h}")).collect();
        format!("{}; other sizes may show faults", sizes.join(" and "))
    }

    /// The [`MADE_FOR`] header of a drawing at `size`, none where it is made
    /// for it.
    fn header(&self, size: (u32, u32)) -> Option<(String, String)> {
        (self.stated() && !self.0.contains(&size)).then(|| (MADE_FOR.to_string(), self.said()))
    }

    /// `refused`, a refusal that a smaller `size` answers saying what one
    /// costs: more memory keeps the size.
    fn beside(&self, refused: ApiError) -> ApiError {
        if !self.stated() || refused.param() != Some("size") {
            return refused;
        }
        video::invalid(
            format!(
                "{}. This model is made for {}; more memory ([engine.memory] budget_device, or \
                 a larger card) draws those",
                refused.message(),
                self.said()
            ),
            "size",
        )
    }
}

/// The sizes a program draws a picture at: `sc` pixels a latent, and each
/// side a multiple of `grid` latents (its `latent.size_multiple`, in pixels:
/// the grids its denoiser reads group bounds at and the patch it cuts tokens
/// by; a latent where it states none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SizeStep {
    sc: u32,
    grid: u32,
}

impl SizeStep {
    /// The model's, of its meta and `sc` pixels a latent.
    fn of(meta: &serde_json::Value, sc: u32) -> std::result::Result<SizeStep, String> {
        let grid = match meta.pointer("/latent/size_multiple") {
            None => 1,
            Some(stated) => stated
                .as_u64()
                .and_then(|m| u32::try_from(m).ok())
                .filter(|&m| m > 0 && m % sc == 0)
                .map(|m| m / sc)
                .ok_or_else(|| {
                    format!("`latent.size_multiple` is pixels, a multiple of {sc}, not {stated}")
                })?,
        };
        Ok(SizeStep { sc, grid })
    }

    /// A side's step in pixels.
    fn pixels(self) -> u32 {
        self.sc * self.grid
    }

    /// `latents` as pixels: `WIDTHxHEIGHT`.
    fn named(self, (w, h): (u32, u32)) -> String {
        format!("{}x{}", w * self.sc, h * self.sc)
    }

    /// The latents a picture asked at `asked` pixels is judged at: `latents`
    /// where the grid divides them; else, where `drawn` admits either size
    /// on the grid short of and past them, the refusal naming its step and
    /// those it admits (`Err`); else the size short of them, which the
    /// caller refuses by what it does draw.
    fn on_grid(
        self,
        asked: (u32, u32),
        (w, h): (u32, u32),
        mut drawn: impl FnMut((u32, u32)) -> std::result::Result<bool, Failed>,
    ) -> std::result::Result<std::result::Result<(u32, u32), ApiError>, Failed> {
        let g = self.grid;
        if w % g == 0 && h % g == 0 {
            return Ok(Ok((w, h)));
        }
        let below = ((w / g).max(1) * g, (h / g).max(1) * g);
        let above = (w.next_multiple_of(g), h.next_multiple_of(g));
        let mut named = Vec::new();
        for at in [below, above] {
            if drawn(at)? {
                named.push(self.named(at));
            }
        }
        if named.is_empty() {
            return Ok(Ok(below));
        }
        let step = self.pixels();
        Ok(Err(video::invalid(
            format!(
                "this model draws a picture whose sides are multiples of {step} pixels; {}x{} \
                 was asked: ask for a `size` of {}",
                asked.0,
                asked.1,
                named.join(" or ")
            ),
            "size",
        )))
    }

    /// The latents `(width, height)` of a picture in the shape of `latents`
    /// (each side a multiple of the grid), `long` grids along its longer
    /// side: the other scaled as it, rounded down to a grid, at least one
    /// (`latents` itself at its own longer side).
    fn in_shape(self, (w, h): (u32, u32), long: u32) -> (u32, u32) {
        let g = self.grid;
        let scaled = |side: u32, of: u32| {
            u32::try_from(u64::from(long) * u64::from(side / g) / u64::from((of / g).max(1)))
                .unwrap_or(u32::MAX)
                .max(1)
        };
        let (w, h) = if w >= h {
            (long, scaled(h, w))
        } else {
            (scaled(w, h), long)
        };
        (w * g, h * g)
    }

    /// The largest picture in the shape of `latents` (which `refusal`
    /// refuses) that `refusal` (a picture of those latents: the checks that
    /// admit it, `None` where it is drawn) admits, its longer side bisected
    /// in grids: the most pixels in that shape, as a side's grids grow with
    /// it; `None` where not even the smallest, one grid along its longer
    /// side, is.
    fn largest_in_shape(
        self,
        latents: (u32, u32),
        mut refusal: impl FnMut((u32, u32)) -> std::result::Result<Option<ApiError>, Failed>,
    ) -> std::result::Result<Option<(u32, u32)>, Failed> {
        let long = latents.0.max(latents.1) / self.grid;
        let most = most_below(long.saturating_sub(1), |k| {
            Ok(refusal(self.in_shape(latents, k + 1))?.is_none())
        })?;
        Ok(most.map(|k| self.in_shape(latents, k + 1)))
    }

    /// The smallest picture in the shape of `latents`, as pixels.
    fn smallest(self, latents: (u32, u32)) -> String {
        self.named(self.in_shape(latents, 1))
    }
}

/// The refusal of `frames` latent frames of a tile of `tile` latents, where a
/// fire of `vae.decode` seats fewer (`seat`; none: any).
pub(crate) fn tile_refusal(seat: Option<u32>, frames: u32, tile: u32) -> Option<ApiError> {
    let most = seat.filter(|&most| frames.saturating_mul(tile) > most)?;
    Some(video::invalid(
        format!(
            "this deployment seats {most} latents a decode, less than {frames} frames of a tile \
             of {tile}"
        ),
        "size",
    ))
}

/// The refusal of a decode of `frames` frames of `latents` latents each,
/// that one fire seating `seat` latents (its program's) reads neither whole
/// nor, where the driver's `args` tile it (`tiling`), a tile at a time; `None`
/// where it reads it either way, or nothing bounds it.
pub(crate) fn decode_refusal(
    tiling: Option<tile::Tiling>,
    seat: Option<u32>,
    frames: u32,
    latents: u32,
) -> Option<ApiError> {
    let most = seat?;
    let whole = frames.saturating_mul(latents);
    let of = match frames {
        1 => String::new(),
        _ => format!("{frames} frames of "),
    };
    let why = match tiling {
        Some(tiling) if tiling.seats(most, whole, frames) => return None,
        Some(tiling) => format!("{of}a tile of {}", tiling.latents()),
        None if whole <= most => return None,
        // (no tiling stated: it decodes whole, or not at all)
        None => format!("{of}{latents}, decoded whole"),
    };
    Some(video::invalid(
        format!("this deployment seats {most} latents a decode, less than {why}"),
        "size",
    ))
}

/// Each prompt's inputs (`made`), and, where the unconditional is zeros
/// (`zeros`: its latent space says `negative = "zeros"` and the request
/// names no negative), after each a group of zeros in their shapes, the
/// channels to zero beside them.
pub(crate) fn beside_zeros(
    made: Vec<BTreeMap<String, Channel>>,
    zeros: bool,
) -> (Vec<BTreeMap<String, Channel>>, Vec<Channel>) {
    if !zeros {
        return (made, Vec::new());
    }
    let mut zeroed = Vec::new();
    let made = (made.into_iter())
        .flat_map(|cond| {
            let uncond: BTreeMap<String, Channel> = (cond.iter())
                .map(|(name, ch)| (name.clone(), Channel::new(ch.shape(), ch.dtype()).queued()))
                .collect();
            zeroed.extend(uncond.values().copied());
            [cond, uncond]
        })
        .collect();
    (made, zeroed)
}

/// The negative prompt a request names (`named`), as its sampler reads one:
/// the text its unconditional lanes read where it guides beside them (`cfg`,
/// under its model's `guidance` at `scale`); where it names none, its release's
/// own (`stated`, [`stated_negative`]), else the empty one. Text where no
/// negative runs is a 400 naming why; an empty one is none, whatever the
/// release's, and passes.
pub(crate) fn negative<'a>(
    named: Option<&'a str>,
    stated: Option<&'a str>,
    guidance: model::Guidance,
    scale: f32,
    cfg: bool,
) -> std::result::Result<&'a str, ApiError> {
    let named = named.unwrap_or(stated.filter(|_| cfg).unwrap_or(""));
    let why = match guidance {
        _ if named.is_empty() => return Ok(named),
        model::Guidance::Embedded => {
            "its guidance is embedded in its denoiser (`latent.guidance` `embedded`), which \
             reads no negative"
                .to_string()
        }
        model::Guidance::Unguided => {
            "its release samples without guidance (`latent.guidance` `none`), which reads no \
             negative"
                .to_string()
        }
        model::Guidance::Cfg if !cfg => format!(
            "at `guidance` {scale} no negative runs beside the prompt: a `guidance` past 1 \
             guides away from it"
        ),
        model::Guidance::Cfg => return Ok(named),
    };
    Err(video::invalid(
        format!("`negative_prompt` is not read by this model: {why}; send none, or an empty one"),
        "negative_prompt",
    ))
}

/// The header a reply says in that it was guided away from its release's own
/// negative prompt, its request naming none (`default`).
const NEGATIVE: &str = "x-negative-prompt";

/// The [`NEGATIVE`] header of a request drawn beside a negative (`cfg`) that
/// names none (`named`), where its model states its release's (`stated`).
pub(crate) fn default_negative(
    named: Option<&str>,
    stated: Option<&str>,
    cfg: bool,
) -> Option<(String, String)> {
    (cfg && named.is_none() && stated.is_some())
        .then(|| (NEGATIVE.to_string(), "default".to_string()))
}

/// The headers a reply says something of its drawing in, said on stderr (the
/// worker's log) too, in their words.
fn logged(
    headers: impl IntoIterator<Item = (String, String)>,
) -> impl Iterator<Item = (String, String)> {
    (headers.into_iter()).inspect(|(name, said)| eprintln!("{name}: {said}"))
}

/// The one log line naming the keys of a picture request nothing reads,
/// none where it names none: never their values, which may hold a user's
/// text. The keys are a client's text too, so each is quoted (a line break
/// in one writes no line of its own), cut to its first 40 characters, and
/// only the first 8 named, with their count.
fn unread_line(keys: &[String]) -> Option<String> {
    const SHOWN: usize = 8;
    const CHARS: usize = 40;
    if keys.is_empty() {
        return None;
    }
    let named: Vec<String> = (keys.iter().take(SHOWN))
        .map(|key| {
            let cut: String = key.chars().take(CHARS).collect();
            if cut.len() < key.len() {
                format!("{cut:?}...")
            } else {
                format!("{cut:?}")
            }
        })
        .collect();
    let more = if keys.len() > SHOWN { ", ..." } else { "" };
    Some(format!(
        "images: the request's {} key(s) nothing reads: {}{more}",
        keys.len(),
        named.join(", ")
    ))
}

/// A request for more than one of what a route answers one of (`what`, a
/// clip or a sound) a request is refused by name; `n` 1, or none, passes.
pub(crate) fn one_asked(n: Option<u32>, what: &str) -> std::result::Result<(), ApiError> {
    match n {
        None | Some(1) => Ok(()),
        Some(n) => Err(video::invalid(
            format!("`n` {n} is not served: this route answers {what} a request, `n` 1"),
            "n",
        )),
    }
}

/// The 400 for a guidance asked of a model whose release samples without
/// it (`latent.guidance` `none`).
pub(crate) fn unguided(guidance: f32) -> ApiError {
    video::invalid(
        format!("this model isn't guided; leave `guidance` out (asked for {guidance})"),
        "guidance",
    )
}

/// The 400 for `steps` past the most the model's schedule holds (`most`,
/// [`inferlet::latent::most_steps`]); `None` where it holds them, or
/// states no bound.
pub(crate) fn steps_refusal(steps: u32, most: Option<u32>) -> Option<ApiError> {
    let most = most.filter(|&most| steps > most)?;
    Some(video::invalid(
        format!(
            "{steps} steps were asked: this model's schedule holds at most {most}; ask for \
             at most {most} `steps`"
        ),
        "steps",
    ))
}

/// The key of the first reference's noise, past every sample's of an item
/// ([`sampler`]).
const REFERENCE_NOISE: u32 = 1 << 16;

/// What a deployment that draws not even the smallest size answers with:
/// no `size` would, more memory would.
const MORE_MEMORY: &str =
    "more memory would ([engine.memory] budget_device, or a larger card), not a smaller `size`";

/// The refusal of a picture asked at `asked` pixels (`default`: the size a
/// request naming no `size` gets, its release's or its first picture's),
/// drawn at `latents`, where `refusal` ([`SizeStep::largest_in_shape`])
/// refuses it: off `step`'s grid, the sizes beside it on the grid that are
/// drawn ([`SizeStep::on_grid`]); else the largest size in its shape that
/// is drawn, in pixels, each side a multiple of the step; else, where not
/// even the smallest is, that no size is.
fn size_refusal(
    step: SizeStep,
    asked: (u32, u32),
    default: bool,
    latents: (u32, u32),
    mut refusal: impl FnMut((u32, u32)) -> std::result::Result<Option<ApiError>, Failed>,
) -> std::result::Result<Option<ApiError>, Failed> {
    let latents = match step.on_grid(asked, latents, |at| Ok(refusal(at)?.is_none()))? {
        Ok(latents) => latents,
        Err(refused) => return Ok(Some(refused)),
    };
    let Some(refused) = refusal(latents)? else {
        return Ok(None);
    };
    let (width, height) = asked;
    let asked = if default {
        format!("this request names no `size`, and gets {width}x{height}")
    } else {
        format!("{width}x{height} was asked")
    };
    let message = match step.largest_in_shape(latents, refusal)? {
        Some(most) => {
            let most = step.named(most);
            format!(
                "this deployment draws at most {most} in this shape; {asked}: ask for a `size` \
                 of at most {most}"
            )
        }
        None => format!(
            "this deployment serves no picture of this model, not even {} ({}); {asked}: \
             {MORE_MEMORY}",
            step.smallest(latents),
            refused.message()
        ),
    };
    Ok(Some(ApiError::openai(message, Some("size"))))
}

/// The largest square side, in pixels, a reference is staged at: under its
/// layout's `short_edge` or `max_pixels` (a megapixel for FLUX.2, as its
/// release scales a larger one), each side a whole `multiple`; `None` where it states none.
fn largest_reference(layout: reference::Layout) -> Option<u32> {
    let m = layout.multiple.max(1);
    let side = match layout.short_edge {
        Some(edge) => edge.max,
        None => u32::try_from(layout.max_pixels?.isqrt()).unwrap_or(u32::MAX),
    };
    Some((side / m).max(1) * m)
}

/// The refusal of an edit whose reference pictures (`staged`, as the model
/// reads them, in pixels) pass one pass beside the picture asked at `asked`
/// pixels (`latents`, on `step`'s grid), where smaller ones would not:
/// `drawn(side, latents)` admits a picture of `latents` beside every
/// reference cut to a square of `side` pixels, the checks that admit the
/// picture itself. It names the largest square reference drawn beside the
/// picture asked (each side a whole `multiple`, at most `largest`, the most
/// the model stages; where it states none, the longest side sent, so no
/// reference past the pictures sent is tried), then, where the model states
/// its most, the largest picture in its shape drawn beside references of
/// it; where
/// no reference is drawn beside it, the largest square picture drawn beside
/// references of its own size. `None` where the references are not what
/// refuses it: the largest reference staged beside it, or none at all,
/// leaves the picture refused alike (the picture's own refusal stands).
/// A picture of fewer pixels than `least` is drawn at that many and scaled
/// down: none is named, nor a smaller `size` where the canvas is that small.
/// No memory is named: what bounds these is the rows of one pass.
fn reference_refusal(
    step: SizeStep,
    (asked, default): ((u32, u32), bool),
    latents: (u32, u32),
    least: u64,
    staged: &[(u32, u32)],
    (multiple, stated): (u32, Option<u32>),
    mut drawn: impl FnMut(u32, (u32, u32)) -> std::result::Result<bool, Failed>,
) -> std::result::Result<Option<ApiError>, Failed> {
    let m = multiple.max(1);
    let sent = staged.iter().map(|&(w, h)| w.max(h)).max().unwrap_or(m);
    let largest = stated.unwrap_or((sent / m).max(1) * m);
    let steps = (largest / m).max(1);
    // (the most `k` that `(k + 1) · m` is drawn at, `None` where not `m`)
    let side = most_below(steps, |k| drawn((k + 1) * m, latents))?.map(|k| (k + 1) * m);
    // (references no larger than the largest drawn beside it: not theirs)
    if side.is_some_and(|side| {
        staged
            .iter()
            .all(|&(w, h)| u64::from(w) * u64::from(h) <= u64::from(side) * u64::from(side))
    }) {
        return Ok(None);
    }
    let named = |sides: &[(u32, u32)]| {
        sides
            .iter()
            .map(|(w, h)| format!("{w}x{h}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let these = match staged.len() {
        1 => format!("this reference ({}) does", named(staged)),
        n => format!("these {n} references ({}) together do", named(staged)),
    };
    let (w, h) = asked;
    let picture = if default {
        format!("the {w}x{h} picture it gets, as no `size` is named")
    } else {
        format!("the {w}x{h} picture asked")
    };
    let pixels = |(w, h): (u32, u32)| u64::from(w * step.sc) * u64::from(h * step.sc);
    let drawn_at = (latents.0 * step.sc, latents.1 * step.sc);
    let picture = if drawn_at == asked {
        picture
    } else {
        let (w, h) = drawn_at;
        format!("{picture} (drawn at {w}x{h}, this model's least, and scaled down)")
    };
    let head = format!("{these} not fit in one pass beside {picture}");
    let each = if staged.len() > 1 { " each" } else { "" };
    let message = match side {
        Some(side) => {
            let full = match stated {
                None => None,
                Some(largest) => Some(step.largest_in_shape(latents, |at| {
                    Ok((!drawn(largest, at)?).then(|| ApiError::openai(String::new(), None)))
                })?),
            };
            let full = match full {
                None => String::new(),
                Some(Some(most)) if pixels(most) >= least => format!(
                    "; references of {largest}x{largest}{each} fit beside a picture of at most \
                     {}",
                    step.named(most)
                ),
                Some(_) => format!(
                    "; no picture this deployment draws fits beside references of \
                     {largest}x{largest}{each}"
                ),
            };
            // (too many pixels, though its short side is within the square)
            let long = |&(w, h): &(u32, u32)| {
                w.min(h) <= side && u64::from(w) * u64::from(h) > u64::from(side).pow(2)
            };
            let squarer = if staged.iter().any(long) {
                "squarer "
            } else {
                ""
            };
            let fewer = if staged.len() > 1 {
                ", fewer of them"
            } else {
                ""
            };
            let smaller = if pixels(latents) > least {
                ", ask a smaller `size`"
            } else {
                ""
            };
            format!(
                "{head}: send {squarer}references of at most {side}x{side}{each}{fewer}{smaller}, \
                 or a shorter prompt{full}"
            )
        }
        None => {
            // (square pictures, each beside references of its own size)
            let g = step.grid;
            let long = latents.0.max(latents.1).max(g) / g;
            let most = most_below(long, |k| {
                let at = ((k + 1) * g, (k + 1) * g);
                drawn((at.0 * step.sc).min(largest), at)
            })?;
            match most {
                Some(k) if pixels(((k + 1) * g, (k + 1) * g)) >= least => {
                    let at = step.named(((k + 1) * g, (k + 1) * g));
                    format!(
                        "{head}, at any reference size: an edit here draws at most {at} beside \
                         references of {at}{each}"
                    )
                }
                _ => format!("{head}: this deployment draws no edit beside these references"),
            }
        }
    };
    Ok(Some(ApiError::openai(message, Some("image"))))
}

/// The refusal of an edit asked at `asked` pixels beside which no size of its
/// references fits (`sent`, at most as `laid` out), though a model of
/// `layout` reads them smaller: the largest size in its shape (`latents`, or
/// the largest in it that is seated) drawn beside one, what the references
/// are read at there, and, where a request naming no `size` takes the
/// picture's (`follows`, the one that makes it), the size both then are.
/// `fits` is whether references so laid out fit beside a picture of so many
/// latents. `None` where the references are read at one size, or no size is
/// drawn beside them: more memory would.
fn room_refusal(
    step: SizeStep,
    (asked, latents): ((u32, u32), (u32, u32)),
    layout: &reference::Layout,
    (sent, laid): (&[(u32, u32)], &[reference::Fitted]),
    follows: Option<usize>,
    mut fits: impl FnMut(&[reference::Fitted], (u32, u32)) -> std::result::Result<bool, Failed>,
) -> std::result::Result<Option<ApiError>, Failed> {
    let Some(least) = layout.least(sent, laid) else {
        return Ok(None);
    };
    let none = || ApiError::openai(String::new(), None);
    let most = if fits(&least, latents)? {
        Some(latents)
    } else {
        step.largest_in_shape(latents, |at| Ok((!fits(&least, at)?).then(none)))?
    };
    let Some(most) = most else {
        return Ok(None);
    };
    let read = reference::settled(Some(layout), sent, laid.to_vec(), Some(none()), |laid| {
        fits(laid, most)
    })?;
    let Ok(read) = read else {
        return Ok(None);
    };
    let named = |laid: &[reference::Fitted]| {
        let sizes = laid.iter().map(reference::Fitted::size);
        (sizes.map(|(w, h)| format!("{w}x{h}")).collect::<Vec<_>>()).join(", ")
    };
    let alike = match follows {
        None => None,
        Some(first) => {
            reference::settled(Some(layout), sent, laid.to_vec(), Some(none()), |laid| {
                let (w, h) = laid[first].size();
                let at = (w / step.sc, h / step.sc);
                let on_grid = at.0.is_multiple_of(step.grid) && at.1.is_multiple_of(step.grid);
                Ok(on_grid && fits(laid, at)?)
            })?
            .ok()
            .map(|laid| (laid[first].size(), named(&laid)))
        }
    };
    let (w, h) = asked;
    let (beside, these) = match sent.len() {
        1 => ("a reference".to_string(), "this one"),
        n => (format!("{n} references"), "these"),
    };
    let alike = alike.map_or(String::new(), |((w, h), read)| {
        format!("; one naming no `size` is drawn at {w}x{h}, beside {these} at {read}")
    });
    Ok(Some(ApiError::openai(
        format!(
            "this deployment draws at most {} in this shape beside {beside}, and reads {these} at \
             {} there; {w}x{h} was asked: ask for a smaller `size`{alike}",
            step.named(most),
            named(&read),
        ),
        Some("size"),
    )))
}

/// An image request of `http`, a form or a JSON body, and the whole body
/// its pictures are read from; what it names that is not read is logged.
async fn image_request(
    incoming: &Incoming,
    http: &inferlet::Request,
) -> std::result::Result<(images::ImageRequest, inferlet::serve::Blob), inferlet::Response> {
    // (a JSON body is read by now, its pictures with it)
    let form = compat::incoming::whole(http).await?;
    let req = if is_form(http) {
        images::parse_form(http.header("content-type").unwrap_or_default(), &form)?
    } else {
        images::parse(&incoming.body)?
    };
    req.edits(&incoming.path)?;
    if let Some(line) = unread_line(&req.unread) {
        eprintln!("{line}");
    }
    Ok((req, form))
}

/// An edit of `http` restored by the model `restorer` states.
async fn serve_restore(
    incoming: &Incoming,
    http: &inferlet::Request,
    restorer: &restore::Restore,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let (req, form) = image_request(incoming, http).await?;
    let (png, size) = restore::draw(&req, &form, restorer)
        .await
        .map_err(Failed::into_error)?;
    Ok(compat::reply(&images::body(
        incoming.time,
        &[png],
        size,
        None,
        None,
        None,
        None,
    )))
}

async fn serve_image(
    incoming: &Incoming,
    http: &inferlet::Request,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let (mut req, form) = image_request(incoming, http).await?;
    let read: Vec<_> = req.references.iter().collect();
    req.seed = drawn_at((req.seed, req.seeded), &req.prompt, &read, &form)?;
    let stated = sampling().map_err(ApiError::openai_server)?;
    // (an edit naming no size still takes its first picture's)
    (req.width, req.height) = picture_size(&req, stated);
    // Each picture the request edits, laid out as the model reads it.
    let meta = inferlet::meta::meta_value().map_err(ApiError::openai_server)?;
    let own = sequence::Sequence::of(&meta).map_err(ApiError::openai_server)?;
    let among = own.as_ref().is_some_and(|own| own.pictures.is_some());
    // (one that edits where it is asked to says so, whatever it could draw over)
    let reads = among
        || reference::lane_of_model().is_ok()
        || meta.pointer("/reference/argument").is_some();
    let from = start::asked(&req, &form, &meta, reads)
        .await
        .map_err(Failed::into_error)?;
    let unread = from.as_ref().is_some_and(|from| !from.read);
    let pictures = if req.references.is_empty() || unread || among {
        reference::Pictures::default()
    } else {
        reference::lane_of_model()?;
        reference::pictures(&req, &form)
            .await
            .map_err(Failed::into_error)?
    };
    // A model whose schedule is a reading states no fact, and no step count.
    let pinned = model::schedule()
        .map_err(ApiError::openai_server)?
        .map_or(0, |fact| fact.pinned_sigmas.len() as u32);
    let (steps, guidance) = picture_sampling(req.steps, req.guidance, pinned, stated)?;
    // (what an edit asks past the deployment's memory, its pictures ask)
    let drawing = async {
        if let Some(refused) = steps_refusal(steps, inferlet::latent::most_steps()) {
            return Err(refused.into());
        }
        // (what a model reads and writes before it draws, whole)
        let opened = match &own {
            Some(own) => opened::open(&req, &form, own).await?,
            None => None,
        };
        let from = from.as_ref();
        generate(&req, pictures, from, opened, template, steps, guidance).await
    };
    let drawn = drawing
        .await
        .map_err(|failed| match failed {
            Failed::Broke(why) if !req.references.is_empty() && why.contains("[never_fits] ") => {
                Failed::Broke(format!("{why}; send fewer pictures"))
            }
            failed => failed,
        })
        .map_err(Failed::into_error)?;
    let trace = (drawn.trace)
        .map(|t| serde_json::to_value(t).map_err(|e| e.to_string()))
        .transpose()?;
    let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
    if let Some(smaller) = drawn.smaller {
        headers.push(smaller.logged().header());
    }
    if let Some(smaller) = &drawn.read_smaller {
        let (name, said) = smaller.header();
        eprintln!("{name}: {said}");
        headers.push((name, said));
    }
    headers.extend(logged(drawn.negative));
    let body = images::body(
        incoming.time,
        &drawn.pngs,
        drawn.size,
        drawn.smaller.map(|smaller| smaller.field()),
        drawn.read_smaller.map(|smaller| smaller.field()),
        Some(req.seed),
        trace,
    );
    Ok(inferlet::Response::bytes(200, &headers, body.as_bytes()))
}

/// The header a reply of bare bytes states the seed it was drawn at in; one
/// of JSON states it in the field `seed`.
const SEED: &str = "x-seed";

/// The seed a request of `seed` (and whether it names it) is drawn at, which
/// its reply states: one of its own where it names none and reads something
/// ([`images::seed_of`]).
fn drawn_at(
    (seed, named): (u32, bool),
    prompt: &str,
    read: &[&images::Reference],
    body: &inferlet::serve::Blob,
) -> std::result::Result<u32, ApiError> {
    if named || read.is_empty() {
        return Ok(seed);
    }
    images::seed_of(prompt, read, body).map_err(|why| ApiError::openai(why, Some("image")))
}

async fn serve_audio(
    incoming: &Incoming,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let mut req = audio::parse(&incoming.body)?;
    let read: Vec<_> = req.audio.iter().collect();
    let none = inferlet::serve::Blob::from_bytes(&[], "");
    req.seed = drawn_at((req.seed, req.seeded), &req.prompt, &read, &none)?;
    let clip = audio::generate(&req, template)
        .await
        .map_err(Failed::into_error)?;
    let (bytes, content_type) = clip.encoded(req.raw).map_err(ApiError::openai_server)?;
    let mut headers = vec![
        ("content-type".to_string(), content_type.to_string()),
        (SEED.to_string(), req.seed.to_string()),
    ];
    headers.extend(logged(clip.negative));
    Ok(inferlet::Response::bytes(200, &headers, &bytes))
}

async fn serve_video(
    incoming: &Incoming,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let mut req = video::parse(&incoming.body)?;
    let read: Vec<_> = [&req.first_frame, &req.last_frame, &req.video]
        .into_iter()
        .flatten()
        .collect();
    let none = inferlet::serve::Blob::from_bytes(&[], "");
    req.seed = drawn_at((req.seed, req.seeded), &req.prompt, &read, &none)?;
    let clip = video::generate(&req, template)
        .await
        .map_err(Failed::into_error)?;
    let (bytes, content_type) = clip
        .encoded(incoming.time, req.seed)
        .map_err(ApiError::openai_server)?;
    let mut headers = vec![("content-type".to_string(), content_type.to_string())];
    if let Some(smaller) = clip.smaller.filter(|_| clip.reply != video::Reply::Png) {
        headers.push(smaller.logged().header());
    }
    if clip.reply != video::Reply::Png {
        headers.push((SEED.to_string(), req.seed.to_string()));
    }
    headers.extend(logged(clip.said));
    Ok(inferlet::Response::bytes(200, &headers, &bytes))
}

/// What no request to this deployment can be served, the program its model
/// is being one this driver cannot sample: a 501 saying what it lacks, in
/// the driver's own words (no host failure to cut).
fn unservable(why: impl Into<String>) -> ApiError {
    ApiError::openai_unservable(why)
}

/// Whether the program's `denoise` states the `stream` switch this driver
/// lays its lanes out by (the prompt's, each latent's, each reference's):
/// without it no lane of `denoise` can be asked for.
fn streamed(stated: bool) -> std::result::Result<(), ApiError> {
    if stated {
        return Ok(());
    }
    Err(unservable(
        "this deployment cannot serve its program: the program's `denoise` states no \
         `stream` switch, by which this driver lays out the lanes it samples",
    ))
}

/// Why a generation stopped: a request the deployment cannot carry, or a
/// failure of the model's.
enum Failed {
    Refused(ApiError),
    Broke(String),
}

impl Failed {
    fn into_error(self) -> ApiError {
        match self {
            Failed::Refused(error) => error,
            Failed::Broke(why) => ApiError::openai_server(why),
        }
    }
}

impl From<ApiError> for Failed {
    fn from(error: ApiError) -> Failed {
        Failed::Refused(error)
    }
}

impl From<String> for Failed {
    fn from(why: String) -> Failed {
        Failed::Broke(why)
    }
}

impl From<&str> for Failed {
    fn from(why: &str) -> Failed {
        Failed::Broke(why.to_string())
    }
}

/// The header a reply says a [`Smaller`] drawing in; one of JSON says it in
/// the field `drawn_smaller` too. What an edit's references were read
/// smaller at is said beside it ([`reference::ReadSmaller`]).
pub const DRAWN_SMALLER: &str = "x-drawn-smaller";

/// A drawing short of its default, of a request that named no size (or, of
/// a clip, no length) where this deployment does not seat the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smaller {
    pub size: (u32, u32),
    pub default: (u32, u32),
    /// A clip's frames drawn, and its default's.
    pub frames: Option<(u32, u32)>,
}

impl Smaller {
    /// `None` where the default is what was drawn.
    #[must_use]
    pub fn of(
        size: (u32, u32),
        default: (u32, u32),
        frames: Option<(u32, u32)>,
    ) -> Option<Smaller> {
        (size != default || frames.is_some_and(|(drawn, default)| drawn != default)).then_some(
            Smaller {
                size,
                default,
                frames,
            },
        )
    }

    /// Itself, said on stderr (the worker's log, under the request) in the
    /// words of its header: a reply says it where its reader may not look.
    #[must_use]
    pub fn logged(self) -> Smaller {
        let (name, said) = self.header();
        eprintln!("{name}: {said}");
        self
    }

    /// `size=832x480 frames=21 default=832x480 default_frames=81`.
    #[must_use]
    pub fn header(&self) -> (String, String) {
        let ((w, h), (dw, dh)) = (self.size, self.default);
        let said = match self.frames {
            Some((n, dn)) => {
                format!("size={w}x{h} frames={n} default={dw}x{dh} default_frames={dn}")
            }
            None => format!("size={w}x{h} default={dw}x{dh}"),
        };
        (DRAWN_SMALLER.to_string(), said)
    }

    /// The same, as the field of a JSON reply.
    #[must_use]
    pub fn field(&self) -> serde_json::Value {
        let ((w, h), (dw, dh)) = (self.size, self.default);
        let mut said =
            serde_json::json!({"size": format!("{w}x{h}"), "default": format!("{dw}x{dh}")});
        if let Some((n, dn)) = self.frames {
            said["frames"] = n.into();
            said["default_frames"] = dn.into();
        }
        said
    }
}

/// What [`generate`] draws: each picture's PNG, the size drawn (the
/// request's, or what this deployment seats of a request naming none, said
/// where that is [`Smaller`] than its default), its references where they
/// were read smaller, and the trace where one was asked.
struct Drawn {
    pngs: Vec<Vec<u8>>,
    size: (u32, u32),
    smaller: Option<Smaller>,
    read_smaller: Option<reference::ReadSmaller>,
    /// The header of [`default_negative`].
    negative: Option<(String, String)>,
    trace: Option<Trace>,
}

/// The latents a picture naming no size is drawn at: `latents`, its
/// default, where `refusal` passes them; else the largest in their shape
/// that it passes, on the model's grid ([`SizeStep::largest_in_shape`], the
/// size the 400 of a named one names); else `latents`, refused by name. A
/// default off the grid is left to the size check.
fn unsized_latents(
    step: SizeStep,
    latents: (u32, u32),
    mut refusal: impl FnMut((u32, u32)) -> std::result::Result<Option<ApiError>, Failed>,
) -> std::result::Result<(u32, u32), Failed> {
    if !latents.0.is_multiple_of(step.grid)
        || !latents.1.is_multiple_of(step.grid)
        || refusal(latents)?.is_none()
    {
        return Ok(latents);
    }
    Ok(step.largest_in_shape(latents, refusal)?.unwrap_or(latents))
}

async fn generate(
    req: &images::ImageRequest,
    pictures: reference::Pictures,
    from: Option<&start::From>,
    opened: Option<opened::Opened>,
    template: &PromptTemplate,
    steps: u32,
    guidance: f32,
) -> std::result::Result<Drawn, Failed> {
    // An edit that names no size makes its lone picture's canvas and
    // answers the picture's window of it.
    let reference::Pictures {
        sent: pictures,
        mut laid,
        seen,
        canvas: first,
    } = pictures;
    let seen = seen.as_ref();
    let sent: Vec<(u32, u32)> = pictures.iter().map(|p| (p.width(), p.height())).collect();
    let window_of = |laid: &[reference::Fitted]| {
        let window = laid.first().zip(sent.first());
        window
            .and_then(|(fitted, &sent)| fitted.window(sent))
            .filter(|_| !req.sized)
    };
    let images = req.n as usize;
    let space = model::latent()?.ok_or("this model states no latent space")?;
    if space.temporal_compression > 1 {
        return Err("this model makes video; images/generations makes pictures".into());
    }
    let (sc, c) = (space.spatial_compression, space.channels);
    // An edit that names no size is one of its pictures'.
    let (width, height) = match laid.get(first) {
        Some(fitted) if !req.sized => fitted.size(),
        _ => (req.width, req.height),
    };
    let meta = inferlet::meta::meta_value()?;
    let step = SizeStep::of(&meta, sc)?;
    // (a drawing that starts from a picture is its size, cut to the grid, or
    // the size it is read at where the model reads it too)
    let cut = |side: u32| (side / (step.grid * sc)).max(1) * step.grid * sc;
    let (width, height) = match from {
        Some(from) if !req.sized && !from.read => {
            (cut(from.picture.width()), cut(from.picture.height()))
        }
        _ => (width, height),
    };
    // (a sequence of the model's own is of a size its release draws)
    let own = sequence::Sequence::of(&meta)?;
    let own = own.map(|own| {
        let (at, size) = match &opened {
            Some(opened) => (opened.size, own.sizes()[opened.size]),
            None => own.nearest((width, height)),
        };
        (own, at, size)
    });
    let (width, height) = own.as_ref().map_or((width, height), |(_, _, size)| *size);
    let asked = (width, height);
    // A picture under the least its model draws is drawn on a canvas of its
    // shape and resized to what was asked.
    let least = (meta.pointer("/latent/least_pixels")).and_then(serde_json::Value::as_u64);
    let canvas = least
        .map(|least| {
            let pixels = u64::from(width) * u64::from(height);
            reference::scaled(width, height, pixels.max(least) as f64, step.grid * sc)
        })
        .filter(|&canvas| canvas != asked);
    let least = least.unwrap_or(0);
    let (width, height) = canvas.unwrap_or(asked);
    let (mut lh, mut lw) = ((height / sc).max(1), (width / sc).max(1));
    // (a size the model's grid does not divide is refused with the sizes
    // beside it that are drawn, by the size check before the loop)
    // Each picture a clip of one frame, beside its prompt's `context` lane
    // (over its prompt's words, in a sequence of the model's own).
    let latents = lane("denoise", "latents")?;
    let context = match own {
        None => Some(lane("denoise", "context")?),
        Some(_) => None,
    };
    let vae = lane("vae.decode", "latents")?;
    let alpha = vae
        .outputs
        .iter()
        .any(|o| o.name == "pixels" && o.width == 4);
    if req.background == images::Background::Transparent && !alpha {
        return Err(ApiError::openai(
            "this model draws no transparency: `background` is `opaque` or `auto`",
            Some("background"),
        )
        .into());
    }
    // A size past the latents a reading reads a lane is the request's to
    // fix. The bound is what this deployment seats (its input's `most`);
    // where the meta states the largest picture, its latents and source are
    // named beside it, and whether its release refuses past it
    // ([`images::voxels_fit`]).
    let release = largest_stated(&meta)?;
    // A decode the `args` tile reads a picture past what one fire of
    // it seats a tile a fire, so only its denoiser bounds the picture.
    let tiling = tile::Tiling::stated(&tile::args(), sc)?;
    let mut one_fire = None;
    let mut bounds = Vec::new();
    for (reading, decl) in [("denoise", &latents), ("vae.decode", &vae)] {
        for input in decl.inputs.iter().filter(|i| i.name == "latents") {
            if let Some(most) = input.rows.and_then(model::RowCount::most) {
                if reading == "vae.decode" {
                    one_fire = Some(most);
                    if tiling.is_some() {
                        continue;
                    }
                }
                bounds.push((reading, most));
            }
        }
    }
    // A size on the grid past what a reading seats is refused before the
    // prompt is encoded, by those seats alone; the fire's rows, which the
    // prompt's make, are judged with them before the loop (as is a size off
    // the grid, whose neighbours are named only where both admit them).
    let seated = |(w, h): (u32, u32)| -> std::result::Result<Option<ApiError>, Failed> {
        for &(reading, most) in &bounds {
            if let Err(refused) = images::voxels_fit(reading, w * h, most, release) {
                return Ok(Some(refused));
            }
        }
        Ok(decode_refusal(tiling, one_fire, 1, w * h))
    };
    // A request naming no size, nor editing a picture, is drawn at its
    // default where this deployment seats it, else at the largest size in
    // its shape that it does ([`unsized_latents`]); a size a request names
    // is drawn as asked, or refused.
    let named_none = !req.sized && pictures.is_empty() && own.is_none();
    let default = window_of(&laid).map_or((lw * sc, lh * sc), |(_, _, w, h)| (w, h));
    if named_none {
        (lw, lh) = unsized_latents(step, (lw, lh), seated)?;
    }
    // A reference picture this deployment encodes neither whole nor a tile
    // a fire, or that is past what its lane reads, is refused before anything
    // is encoded or denoised.
    let edit = seen.and_then(|_| stored::reading(&meta));
    let read_most = match laid.is_empty() || edit.is_some() {
        true => None,
        false => reference::read_most()?,
    };
    let encoded = |laid: &[reference::Fitted]| -> std::result::Result<Option<ApiError>, Failed> {
        for (i, fitted) in laid.iter().enumerate() {
            let refused = reference::refusal(i, fitted.size())?;
            let refused = refused.or_else(|| reference::unread(read_most, sc, fitted.size()));
            if refused.is_some() {
                return Ok(refused);
            }
        }
        Ok(None)
    };
    let on_grid = |(w, h): (u32, u32)| w % step.grid == 0 && h % step.grid == 0;
    let refused = match encoded(&laid)? {
        None if on_grid((lw, lh)) => size_refusal(step, asked, !req.sized, (lw, lh), seated)?,
        refused => refused,
    };
    // A reference too large for that, or, once the prompt's rows are known,
    // for the passes it is read in, is read smaller where its model takes one
    // of any size ([`reference::settled`]): the drawing's size follows it
    // where it is the picture's, and is never what gives way where one is
    // named. One read in a sequence is read at one size.
    let layout = if laid.is_empty() || edit.is_some() {
        None
    } else {
        Some(reference::Layout::of(meta.get(reference::STREAM), sc)?)
    };
    let follows = !req.sized && own.is_none() && canvas.is_none();
    let drawn_at = |laid: &[reference::Fitted], own: (u32, u32)| match laid.get(first) {
        Some(fitted) if follows => (fitted.size().0 / sc, fitted.size().1 / sc),
        _ => own,
    };
    let (as_laid, unread) = (laid.clone(), refused.clone());
    let settled = reference::settled(layout.as_ref(), &sent, laid, refused, |laid| {
        let at = drawn_at(laid, (lw, lh));
        Ok(on_grid(at) && encoded(laid)?.is_none() && seated(at)?.is_none())
    })?;
    // (a size named beside which none fits is refused once the prompt's rows
    // are known, with the largest one does beside: [`room_refusal`])
    let smallest = (layout.as_ref()).and_then(|layout| layout.least(&sent, &as_laid));
    let smallest = smallest.filter(|_| req.sized && canvas.is_none() && on_grid((lw, lh)));
    let mut unseated = false;
    laid = match (settled, smallest) {
        (Ok(laid), _) => laid,
        (Err(refused), None) => return Err(refused.into()),
        (Err(refused), Some(smallest)) => {
            if seated((lw, lh))?.is_some() {
                let seated = step.largest_in_shape((lw, lh), seated)?;
                (lw, lh) = seated.ok_or(refused)?;
            }
            unseated = true;
            smallest
        }
    };
    (lw, lh) = drawn_at(&laid, (lw, lh));
    let (mut width, mut height) = (lw * sc, lh * sc);
    let mut lat = [1, lh, lw, c];
    let mut n = lh * lw;
    let mut sched = SamplingSchedule::of_model(steps, n).await?;
    if (context.iter()).any(|lane| !lane.inputs.iter().any(|i| i.name == "context")) {
        return Err("`denoise` reads no `context`".into());
    }
    let cfg = match space.guidance {
        model::Guidance::Embedded => false,
        model::Guidance::Cfg => guidance > 1.0,
        model::Guidance::Unguided if guidance == 1.0 => false,
        model::Guidance::Unguided => {
            return Err(crate::unguided(guidance).into());
        }
    };
    let mut streams: Vec<sampler::Stream> = (context.into_iter())
        .map(|decl| sampler::Stream {
            name: "context".into(),
            decl,
            sample: None,
            given: Vec::new(),
        })
        .collect();
    streams.push(sampler::Stream {
        name: "latents".into(),
        decl: latents,
        sample: Some(sampler::Sample {
            input: "latents".into(),
            shape: sampler::Shape::Clip(lat),
            velocity: "velocity".into(),
        }),
        given: Vec::new(),
    });
    // A stream whose rows beside a picture the model's latent states
    // (`latent.stream_rows`) and which denoises rows of its own is a sample
    // of that many rows, denoised beside the picture, its noise drawn after
    // the picture's.
    for beside in sampler::streams(|name, decl| {
        if name == "latents" {
            return Ok(None);
        }
        let inputs: Vec<(&str, InputAxis, u32)> = (decl.inputs.iter())
            .map(|i| (i.name.as_str(), i.axis, i.width))
            .collect();
        let outputs: Vec<&str> = decl.outputs.iter().map(|o| o.name.as_str()).collect();
        let rows = rows_beside_a_picture(&meta, name);
        let beside = ("a picture", "latent.stream_rows");
        let sample = video::sample_of(name, &inputs, &outputs, [1, lh, lw], rows, beside)?;
        Ok(sample.filter(|s| matches!(s.shape, sampler::Shape::Rows(_))))
    })? {
        if beside.sample.is_some() {
            streams.push(beside);
        }
    }

    let mut trace = req.trace.then(Trace::default);
    let pipe = (opened.as_ref()).map_or_else(|| Rc::new(Pipeline::new()), |o| o.pipe.clone());
    if let (Some(trace), Some(opened)) = (&mut trace, &opened) {
        trace.passes.extend(opened.passes.iter().cloned());
    }
    // (each picture's prompt, and its negative (its release's own where it
    // names none, else the empty one), its unconditional, beside it under
    // guidance where the model reads it so; zeros where it reads those, in the shape of what the
    // prompt makes)
    let release_s = stated_negative(&inferlet::model::meta_value()?)?;
    let named_negative = req.negative_prompt.as_deref();
    let said_negative = default_negative(named_negative, release_s.as_deref(), cfg);
    let negative = negative(
        named_negative,
        release_s.as_deref(),
        space.guidance,
        guidance,
        cfg,
    )?;
    let skips = skips::Skips::asked(
        &meta,
        req.negative_skip_layers.as_deref(),
        req.skip_layer_guidance.as_ref(),
        cfg,
    )?;
    // (zeros stand for no negative: one named is its text's)
    let zeros = cfg && space.zero_negative && negative.is_empty();
    let texts: Vec<&str> = (0..images)
        .flat_map(|_| {
            std::iter::once(req.prompt.as_str()).chain((cfg && !zeros).then_some(negative))
        })
        .collect();
    // (sent once the picture is known to fit beside what they make)
    let mut fires = sampler::Fires::default();
    // An edit whose sequence the model reads over a state: each prompt's
    // text, its references' latents (`(height, width)`) and the slots both
    // take before the picture drawn.
    let sequence = match seen.zip(edit) {
        None => None,
        Some((seen, reading)) => {
            let context = lane(reading, "context")?;
            let input = (context.inputs.iter())
                .find(|i| i.name == "context")
                .ok_or("a stored sequence reads no `context`")?;
            let prompts = &texts[..1 + usize::from(cfg && !zeros)];
            let encoded = (prompts.iter())
                .map(|text| encode_seen(&mut fires, input, &[], template, text, seen, &mut trace))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let sides: Vec<(u32, u32)> = (laid.iter())
                .map(|p| (p.size().1 / sc, p.size().0 / sc))
                .collect();
            // (a picture is read at one size, whatever is sent)
            let seats = |stream: &str| -> std::result::Result<Option<u32>, Failed> {
                Ok((lane(reading, stream)?.inputs.iter())
                    .find(|i| i.name == "latents")
                    .and_then(|i| i.rows.and_then(model::RowCount::most)))
            };
            let most = seats(reference::STREAM)?;
            // (a size named past what an edit draws is the request's to fix)
            if let Some(most) = seats("latents")? {
                images::voxels_fit(reading, lw * lh, most, None)?;
            }
            let widest = sides.iter().map(|(h, w)| h * w).max().unwrap_or(0);
            if let Some(most) = most.filter(|&most| widest > most) {
                return Err(ApiError::openai(
                    format!(
                        "this model reads a picture as {widest} latents, and this deployment \
                         seats at most {most} of one: {MORE_MEMORY}"
                    ),
                    Some("image"),
                )
                .into());
            }
            streams.retain(|s| s.sample.is_some());
            for stream in &mut streams {
                stream.decl = lane(reading, &stream.name)?;
            }
            Some((encoded, sides))
        }
    };
    let slots = sequence.as_ref().map_or(0, |(encoded, sides)| {
        (encoded
            .iter()
            .map(|e| stored::slots(e, template.drop, sides)))
        .max()
        .unwrap_or(0)
    });
    // A sequence of the model's own: each prompt's words.
    let words = match &own {
        None => Vec::new(),
        Some((own, at, _)) => (texts[..1 + usize::from(cfg)].iter().enumerate())
            .map(|(i, &text)| {
                let words = sequence::Words {
                    prompt: Some(text).filter(|text| i == 0 || !text.is_empty()),
                    beside: &req.prompt,
                    pictures: opened.as_ref().map_or(0, |o| o.pictures),
                    said: opened.as_ref().map_or(&[], |o| &o.said),
                    guided: i == 0,
                };
                own.tokens(*at, words, sequence::encoded)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    if let Some(trace) = &mut trace {
        trace.prompts.extend(words.iter().cloned());
        trace.passes.extend(words.iter().map(|_| "text".into()));
    }
    let longest = words.iter().map(|words| words.len() as u32 + 1).max();
    let seat = model::max_sequence_tokens();
    if let Some(refused) = longest.and_then(|slots| sequence::refusal(slots, n, seat)) {
        return Err(refused.into());
    }
    let made = match &sequence {
        None if own.is_none() => sampler::prompt_fires(
            (&pipe, &mut fires),
            &streams,
            template,
            &texts,
            seen,
            &mut trace,
        )?,
        _ => texts.iter().map(|_| BTreeMap::new()).collect(),
    };
    let (mut made, zeroed) = beside_zeros(made, zeros);
    // (the picture's `[height, width]`, and how many pictures its edit
    // reads, where the denoiser reads them)
    let size = Channel::from_shaped([2], [height as f32, width as f32]);
    let references = Channel::from([laid.len() as f32]);
    for inputs in &mut made {
        inputs.insert("image_size".into(), size);
        inputs.insert("references".into(), references);
    }

    // Each reference picture's latent and its place, read in its own lane of
    // the `reference` stream: a picture a lane in every picture's group.
    // (its latent a stand-in until the edit is known to be drawn: encoding
    // a large one takes a fire a tile)
    if !laid.is_empty() && sequence.is_none() {
        let ref_lane = reference::lane_of_model()?;
        for (k, fitted) in laid.iter().enumerate() {
            let (w, h) = fitted.size();
            let latent = Channel::new([1, h / sc, w / sc, c], dtype::f32);
            streams.push(sampler::Stream {
                name: reference::STREAM.into(),
                decl: ref_lane.clone(),
                sample: None,
                given: vec![
                    ("latents".into(), latent),
                    (reference::STREAM.into(), Channel::from([k as f32])),
                ],
            });
        }
    }
    if let Some(trace) = &mut trace {
        trace.seeds = (0..req.n).map(|i| req.seed + i).collect();
        trace.guidance = guidance;
        trace.cfg = cfg;
        // (the inputs the prompt's and the latent's lanes bind)
        trace.denoise_inputs = (streams.iter())
            .filter(|s| s.given.is_empty())
            .flat_map(|s| &s.decl.inputs)
            .map(|i| i.name.clone())
            .collect();
    }
    // A picture larger than this deployment draws is the request's to fix:
    // a 400 naming the largest size in its shape that it does draw, found by
    // the checks that admit it (the latents each reading seats, its decode
    // whole or a tile a fire, and the loop's refusal of its fires' rows,
    // [`sampler::refusal`]) for each size tried; or, where none is, that no
    // size would and more memory would.
    let mut readings: Vec<String> = (0..sched.steps()).map(|i| sched.reading(i)).collect();
    readings.dedup();
    let shape = |streams: &mut [sampler::Stream], lat: [u32; 4]| {
        for sample in streams.iter_mut().filter_map(|s| s.sample.as_mut()) {
            if let sampler::Shape::Clip(_) = sample.shape {
                sample.shape = sampler::Shape::Clip(lat);
            }
        }
    };
    let check = |streams: &mut Vec<sampler::Stream>,
                 (w, h): (u32, u32)|
     -> std::result::Result<Option<ApiError>, Failed> {
        for &(reading, most) in &bounds {
            if let Err(refused) = images::voxels_fit(reading, w * h, most, release) {
                return Ok(Some(refused));
            }
        }
        if let Some(refused) = decode_refusal(tiling, one_fire, 1, w * h) {
            return Ok(Some(refused));
        }
        if let Some((_, sides)) = &sequence {
            let each = sides.iter().map(|(h, w)| h * w).max().unwrap_or(0);
            let seat = model::max_sequence_tokens();
            let read = (sides.len() as u32, each);
            if let Some(refused) = stored::refusal(slots, w * h, seat, read) {
                return Ok(Some(refused));
            }
        }
        shape(streams, [1, h, w, c]);
        let d = sampler::Denoise {
            streams,
            made: &made,
            items: req.n,
            seed: req.seed,
            sched: &sched,
            cells: w * h,
            guidance,
            by_expert: Vec::new(),
            cfg,
            skips: skips.clone(),
            constants: Vec::new(),
            zeroed: Vec::new(),
            noised: Vec::new(),
            from: None,
            edit,
            stored: Vec::new(),
        };
        for reading in &readings {
            if let Some(refused) = sampler::refusal(&d, reading)? {
                return Ok(Some(refused));
            }
        }
        Ok(None)
    };
    let mut refusal = size_refusal(step, asked, !req.sized, (lw, lh), |at| {
        check(&mut streams, at)
    })?;
    if unseated {
        refusal = refusal.or_else(|| unread.clone());
    }
    // An edit whose pictures leave the picture asked no room in one pass is
    // refused for its pictures: the largest square reference that is drawn
    // beside it, and the largest picture beside a reference as large as the
    // model stages one ([`reference_refusal`]).
    if let Some((_, sides)) = &sequence
        && refusal.is_some()
    {
        // (its references are read at one size whatever is sent: fewer of
        // them, or a longer sequence, is what draws it)
        let each = sides.iter().map(|(h, w)| h * w).max().unwrap_or(0);
        let seat = model::max_sequence_tokens();
        refusal = stored::refusal(slots, lw * lh, seat, (sides.len() as u32, each)).or(refusal);
    } else if let Some(layout) = layout
        && refusal.is_some()
    {
        // (`check` beside references of `sizes`, in pixels)
        let mut beside =
            |sizes: &[(u32, u32)], at: (u32, u32)| -> std::result::Result<bool, Failed> {
                let mut held = Vec::new();
                let lanes = streams.iter_mut().filter(|s| s.name == reference::STREAM);
                for (stream, (w, h)) in lanes.zip(sizes) {
                    let stand_in = Channel::new([1, h / sc, w / sc, c], dtype::f32);
                    if let Some(given) = stream.given.iter_mut().find(|(n, _)| n == "latents") {
                        held.push(std::mem::replace(&mut given.1, stand_in));
                    }
                }
                let drawn = check(&mut streams, at).map(|refused| refused.is_none());
                let mut held = held.into_iter();
                for stream in streams.iter_mut().filter(|s| s.name == reference::STREAM) {
                    if let Some(given) = stream.given.iter_mut().find(|(n, _)| n == "latents")
                        && let Some(own) = held.next()
                    {
                        given.1 = own;
                    }
                }
                drawn
            };
        let mut fits =
            |laid: &[reference::Fitted], at: (u32, u32)| -> std::result::Result<bool, Failed> {
                let sizes: Vec<(u32, u32)> = laid.iter().map(reference::Fitted::size).collect();
                Ok(on_grid(at) && encoded(laid)?.is_none() && beside(&sizes, at)?)
            };
        let settled = match refusal.take() {
            Some(refused) if unseated => Err(refused),
            refused => reference::settled(Some(&layout), &sent, laid.clone(), refused, |laid| {
                fits(laid, drawn_at(laid, (lw, lh)))
            })?,
        };
        let room = match &settled {
            Err(_) if req.sized && canvas.is_none() && on_grid((lw, lh)) => {
                let whole = (sent.as_slice(), as_laid.as_slice());
                let follows = own.is_none().then_some(first);
                room_refusal(step, (asked, (lw, lh)), &layout, whole, follows, fits)?
            }
            _ => None,
        };
        match settled {
            Ok(smaller) => laid = smaller,
            Err(_) if room.is_some() => refusal = room,
            // (no size of it fits: what refuses it as it is laid out)
            Err(_) if unread.is_some() => refusal = unread,
            Err(refused) => {
                let staged: Vec<(u32, u32)> = laid.iter().map(reference::Fitted::size).collect();
                let squares = |side: u32, at: (u32, u32)| {
                    // (a picture the model scales up is read no smaller)
                    let sizes: Vec<(u32, u32)> = (0..staged.len())
                        .map(|k| layout.staged(side, k == 0 && !req.sized))
                        .map(|side| (side, side))
                        .collect();
                    beside(&sizes, at)
                };
                let named = reference_refusal(
                    step,
                    (asked, !req.sized),
                    (lw, lh),
                    least,
                    &staged,
                    (layout.multiple, largest_reference(layout)),
                    squares,
                )?;
                refusal = named.or(Some(refused));
            }
        }
    }
    // (a picture naming no size whose fires the prompt's rows leave short at
    // its seats' largest is drawn at the largest in its shape they leave, so
    // its size is the prompt's too)
    let fewer = match refusal {
        Some(_) if named_none => step.largest_in_shape((lw, lh), |at| check(&mut streams, at))?,
        // (or at the size of the picture it is of, read smaller)
        None => Some(drawn_at(&laid, (lw, lh))).filter(|&at| at != (lw, lh)),
        _ => None,
    };
    if let Some(at) = fewer {
        refusal = None;
        (lw, lh) = at;
        (width, height) = (lw * sc, lh * sc);
        lat = [1, lh, lw, c];
        n = lh * lw;
        sched = SamplingSchedule::of_model(steps, n).await?;
        let size = Channel::from_shaped([2], [height as f32, width as f32]);
        for inputs in &mut made {
            inputs.insert("image_size".into(), size);
        }
    }
    shape(&mut streams, lat);
    if let Some(refusal) = refusal {
        return Err(refusal.into());
    }
    let window = window_of(&laid);
    let read_smaller = (laid != as_laid).then(|| {
        let pairs = sent.iter().zip(&laid);
        reference::ReadSmaller(pairs.map(|(&sent, fitted)| [sent, fitted.size()]).collect())
    });
    let mut read = Vec::with_capacity(laid.len());
    for (i, (picture, fitted)) in pictures.into_iter().zip(&laid).enumerate() {
        // (one drawn over is read as it lies under the drawing: stretched,
        // not cut)
        read.push(match from.filter(|_| i == 0) {
            Some(from) => from.sized(fitted.size().0, fitted.size().1)?,
            None => (fitted.placed(picture))
                .map_err(|why| ApiError::openai(format!("image {i}: {why}"), Some("image")))?,
        });
    }
    let pictures = read;
    let picture = match from {
        None => None,
        Some(from) => {
            sched = sched.skip(from.over.skipped(steps)?);
            let picture = from.sized(width, height)?;
            if let Some(refused) = reference::refusal(0, (width, height))? {
                return Err(refused.into());
            }
            Some((picture, from.covered([lh, lw], sc)?))
        }
    };
    fires.submit(&pipe)?;
    let mut noised = Vec::new();
    let lanes = (streams.iter_mut()).filter(|s| s.name == reference::STREAM);
    for (k, (stream, picture)) in lanes.zip(&pictures).enumerate() {
        let mut latent = reference::encode(&pipe, picture).await?;
        if let Some(sigma) = reference::noise()? {
            let shape = [1, picture.height() / sc, picture.width() / sc, c];
            let to = Channel::new(shape, dtype::f32).queued();
            noised.push(sampler::Noised {
                from: latent,
                to,
                shape: sampler::Shape::Clip(shape),
                sigma,
                key: [req.seed, REFERENCE_NOISE + k as u32],
            });
            latent = to;
        }
        for (_, held) in stream.given.iter_mut().filter(|(n, _)| n == "latents") {
            *held = latent;
        }
    }
    if let Some(trace) = &mut trace {
        trace
            .passes
            .extend(pictures.iter().map(|_| "vae.encode".into()));
        let mut ts = sched.timesteps();
        ts.push(0.0); // where the last step lands
        trace.latent = lat.to_vec();
        trace.timesteps = ts;
        trace.sigmas.clone_from(&sched.sigmas);
    }
    // One seating less than a tile draws only what it decodes whole
    // ([`decode_refusal`], a size's check above).
    // A tiling that is its decoder's own way of working reads every picture
    // so, at its release's tile.
    let tiled = tiling.filter(|t| t.always || one_fire.is_some_and(|most| n > most));
    // Its tile is the largest one fire seats, the release's at least.
    let tiled = tiled.map(|tiling| one_fire.map_or(tiling, |most| tiling.seated(most, lh, lw)));
    let from = match &picture {
        None => None,
        Some((picture, drawn)) => Some(sampler::Started {
            latent: reference::encode(&pipe, picture).await?,
            drawn: *drawn,
        }),
    };
    // Each prompt's sequence is read once: every picture drawn of it goes on
    // from a fork.
    let mut sequences = (words.iter())
        .map(|words| {
            let held = opened.as_ref().map(|o| (&o.set, o.rows));
            sequence::read(&pipe, words, held)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if let Some((encoded, sides)) = &sequence {
        let mut latents = Vec::with_capacity(pictures.len());
        for picture in &pictures {
            latents.push(reference::encode(&pipe, picture).await?);
        }
        sequences = (encoded.iter())
            .map(|e| {
                stored::read(
                    &pipe,
                    edit.unwrap_or("edit"),
                    e,
                    template.drop,
                    &latents,
                    sides,
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
    }
    let mut read = Vec::new();
    for _ in 0..images {
        for sequence in &sequences {
            read.push(stored::Stored {
                set: sequence.set.fork(&pipe)?,
                slots: sequence.slots,
                position: sequence.position,
            });
        }
    }
    let denoised = sampler::denoise(
        &pipe,
        sampler::Denoise {
            streams: &streams,
            made: &made,
            items: req.n,
            seed: req.seed,
            sched: &sched,
            cells: n,
            guidance,
            by_expert: Vec::new(),
            cfg,
            skips: skips.clone(),
            constants: Vec::new(),
            zeroed,
            noised,
            from,
            edit,
            stored: read,
        },
    )
    .await?;
    if let Some(trace) = &mut trace {
        trace.passes.extend(denoised.readings);
    }
    let at = (streams.iter().position(|s| s.name == "latents")).ok_or("a picture's stream")?;
    let xs: Vec<Channel> = denoised
        .samples
        .iter()
        .map(|item| item.get(at).copied().flatten().ok_or("a picture's latent"))
        .collect::<std::result::Result<_, _>>()?;

    // The decoder's pixels are RGB, or RGB and an alpha ([`drawn`]).
    let colours = (vae.outputs.iter().find(|o| o.name == "pixels")).map_or(0, |o| o.width);
    if colours < 3 {
        return Err(format!("`vae.decode` reads out {colours}-wide pixels, not RGB").into());
    }
    // (a picture asked opaque is shown over white)
    let shown = |picture: inferlet::frames::Frames| match req.background {
        images::Background::Opaque => picture.over((255, 255, 255)),
        _ => picture,
    };
    let (appended, stateful) = decode_appended(vae.state)?;
    // (an edit naming no size answers its window, a canvas the size asked)
    let answered = |picture: media::Frames| -> std::result::Result<media::Frames, String> {
        match (window, canvas) {
            (Some((left, top, w, h)), _) => picture.crop(left as i32, top as i32, w, h, (0, 0, 0)),
            (None, Some(_)) => picture.resize(asked.0, asked.1, media::Filter::Lanczos),
            (None, None) => match opened.as_ref().and_then(|o| o.answered) {
                Some((w, h)) => picture.resize(w, h, media::Filter::Lanczos),
                None => Ok(picture),
            },
        }
    };
    let mut pngs = Vec::with_capacity(images);
    for &x in &xs {
        if let Some(tiling) = tiled {
            let picture = decode_tiled(
                &pipe,
                &tiling,
                x,
                [lh, lw, c],
                (&appended, stateful, one_fire),
                colours,
                &mut trace,
            )
            .await?;
            pngs.push(
                shown(answered(picture)?)
                    .encode(ImageFormat::Png, None)?
                    .bytes(),
            );
            continue;
        }
        let (pixels, _held) =
            decode_whole(&pipe, x, [lh, lw, c], (&appended, stateful), colours, sc)?;
        if let Some(trace) = &mut trace {
            trace.passes.push("vae.decode".into());
        }
        let picture = answered(pixels.take_frames(width, height, 1, 24.0)?)?;
        // The reply carries each PNG as base64 JSON, so it reads the bytes.
        pngs.push(shown(picture).encode(ImageFormat::Png, None)?.bytes());
    }
    pipe.close();
    let drawn = if canvas.is_some() {
        asked
    } else {
        (width, height)
    };
    let drawn = (opened.as_ref().and_then(|o| o.answered)).unwrap_or(drawn);
    let size = window.map_or(drawn, |(_, _, w, h)| (w, h));
    let smaller = ((named_none && canvas.is_none()) || (follows && read_smaller.is_some()))
        .then(|| Smaller::of(size, default, None))
        .flatten();
    Ok(Drawn {
        pngs,
        size,
        smaller,
        read_smaller,
        negative: said_negative,
        trace,
    })
}

/// The colours a picture keeps of the `colours` a decoder reads out: RGB,
/// and the alpha of one that reads out four.
const fn drawn(colours: u32) -> u32 {
    if colours == 4 { 4 } else { 3 }
}

/// A picture's latent `x` (`[1, lh, lw, c]`) decoded in one fire of
/// `vae.decode` on `pipe`: its RGB pixels, `[lh * sc * lw * sc, 3]` in the
/// model's own range, [-1, 1], `sc` pixels a latent a side; a decoder
/// reading out `colours` past 3 has the rest left out. Beside it in its
/// group, the rows its decode appends (`appended`, [`decode_appended`]).
/// The working sets it returns hold a stateful decoder's state until its
/// pixels are read.
fn decode_whole(
    pipe: &Pipeline,
    x: Channel,
    [lh, lw, c]: [u32; 3],
    (appended, stateful): (&[(String, u32)], bool),
    colours: u32,
    sc: u32,
) -> std::result::Result<(Channel, Vec<WorkingSet>), Failed> {
    let pass = ForwardPass::new();
    let lanes = decode_lanes(&pass, appended, 1)?;
    let sets = decode_state(&pass, lanes, stateful)?;
    let frame = Channel::new([lh, lw, c], dtype::f32).queued();
    pass.input(0, "latents", &frame)?;
    pass.prologue(move || {
        frame.put(reshape(
            gather(
                reshape(x.read(), [1, lh * lw * c]),
                Tensor::constant([0u32]),
            ),
            [lh, lw, c],
        ));
    });
    let rows = lh * sc * lw * sc;
    let drawn = drawn(colours);
    let pixels = Channel::new([rows, drawn], dtype::f32);
    pass.epilogue(move || {
        frame.take();
        let read = intrinsics::output_rows(0, "pixels", rows);
        pixels.put(if colours == drawn {
            read
        } else {
            transpose(gather(transpose(read), Tensor::constant([0u32, 1, 2])))
        });
    });
    pass.submit(pipe)?;
    Ok((pixels, sets))
}

/// A picture's latent `x` (`[height, width, channels]` latents) decoded a
/// tile at a time as the model's meta states its release tiles it
/// ([`tile`]): a row of tiles as many a fire of `vae.decode` as the load
/// seats it (`one_fire`, latents), each beside the rows its decode appends
/// (`appended`) in its own group, read back and blended into its
/// neighbours, the picture made of the blend.
async fn decode_tiled(
    pipe: &Pipeline,
    tiling: &tile::Tiling,
    x: Channel,
    [lh, lw, c]: [u32; 3],
    (appended, stateful, one_fire): (&[(String, u32)], bool, Option<u32>),
    colours: u32,
    trace: &mut Option<Trace>,
) -> std::result::Result<inferlet::frames::Frames, Failed> {
    let sc = tiling.scale;
    let (height, width) = (lh * sc, lw * sc);
    let drawn = drawn(colours);
    let mut picture = tile::Pixels {
        frames: 1,
        height: height as usize,
        width: width as usize,
        colours: drawn as usize,
        values: vec![0.0; (height * width * drawn) as usize],
    };
    // As many tiles a fire as it seats, beside the rows each appends.
    let beside: u32 = appended.iter().map(|(_, n)| n).sum();
    let mut above: Option<Vec<tile::Pixels>> = None;
    for row in tiling.tiles(lh, lw) {
        let mut decoded = Vec::with_capacity(row.len());
        let each = row.first().map_or(1, |t| t.height * t.width + beside);
        let fits = one_fire.map_or(row.len() as u32, |most| (most / each).max(1));
        for chunk in row.chunks(fits as usize) {
            let pass = ForwardPass::new();
            let per = decode_lanes(&pass, appended, chunk.len() as u32)?;
            let _sets = decode_state(&pass, per * chunk.len() as u32, stateful)?;
            let mut parts = Vec::with_capacity(chunk.len());
            let mut outs = Vec::with_capacity(chunk.len());
            for (k, t) in chunk.iter().enumerate() {
                let (th, tw) = (t.height, t.width);
                // The tile's cells, by index: a seed the prologue reads.
                let cells = Channel::from(
                    (t.top..t.top + th)
                        .flat_map(|y| (t.left..t.left + tw).map(move |x| y * lw + x))
                        .collect::<Vec<u32>>(),
                );
                let part = Channel::new([th, tw, c], dtype::f32).queued();
                pass.input(k as u32 * per, "latents", &part)?;
                parts.push((part, cells, [th, tw]));
                outs.push((
                    k as u32 * per,
                    th * sc * tw * sc,
                    Channel::new([th * sc * tw * sc, drawn], dtype::f32),
                ));
            }
            let seeds = parts.clone();
            pass.prologue(move || {
                for (part, cells, [th, tw]) in &seeds {
                    part.put(reshape(
                        gather(reshape(x.read(), [lh * lw, c]), cells.read()),
                        [*th, *tw, c],
                    ));
                }
            });
            let reads = outs.clone();
            let taken: Vec<Channel> = parts.iter().map(|(part, _, _)| *part).collect();
            pass.epilogue(move || {
                for part in &taken {
                    part.take();
                }
                for (lane, rows, pixels) in &reads {
                    let read = intrinsics::output_rows(*lane, "pixels", *rows);
                    pixels.put(if colours == drawn {
                        read
                    } else {
                        transpose(gather(transpose(read), Tensor::constant([0u32, 1, 2])))
                    });
                }
            });
            pass.submit(pipe)?;
            if let Some(trace) = trace {
                trace.passes.push("vae.decode".into());
            }
            for ((_, rows, pixels), (_, cells, [th, tw])) in outs.into_iter().zip(parts) {
                let values = pixels.take_host::<Vec<f32>>().await?;
                debug_assert_eq!(values.len(), (rows * drawn) as usize);
                decoded.push(tile::Pixels {
                    frames: 1,
                    height: (th * sc) as usize,
                    width: (tw * sc) as usize,
                    colours: drawn as usize,
                    values,
                });
                pixels.release();
                cells.release();
            }
        }
        above = Some(tile::blend_row(
            tiling,
            &row,
            above.as_deref(),
            decoded,
            &mut picture,
        ));
    }
    Ok(inferlet::frames::Frames::from_rgb8(
        &picture.rgb8(),
        width,
        height,
        1,
        24.0,
    )?)
}

#[cfg(test)]
mod tests {
    /// A stream beside a picture takes the rows the model's latent states
    /// for it, and none where it states none.
    #[test]
    fn a_stream_beside_a_picture_takes_the_rows_its_latent_states() {
        let meta = serde_json::json!({"latent": {"stream_rows": {"audio": 4}}});
        assert_eq!(super::rows_beside_a_picture(&meta, "audio"), Some(4));
        assert_eq!(super::rows_beside_a_picture(&meta, "reference"), None);
        assert_eq!(
            super::rows_beside_a_picture(&serde_json::json!({}), "audio"),
            None
        );
    }

    /// The keys nothing reads are one log line, each quoted and cut, the
    /// first few named with their count.
    #[test]
    fn the_keys_nothing_reads_are_logged_on_one_line() {
        assert_eq!(super::unread_line(&[]), None);
        let mut keys = vec!["quality".to_string(), "a\nb".to_string(), "x".repeat(50)];
        let line = super::unread_line(&keys).expect("a line");
        assert!(!line.contains('\n'), "{line}");
        assert!(line.contains(r#""quality", "a\nb", ""#), "{line}");
        assert!(line.contains(&format!("{:?}...", "x".repeat(40))), "{line}");
        keys.extend((0..10_000).map(|i| format!("k{i}")));
        let line = super::unread_line(&keys).expect("a line");
        assert!(line.contains("10003 key(s)") && line.ends_with(", ...") && line.len() < 400);
    }

    /// A negative prompt is the unconditional's text where a pair guides by
    /// text; where none runs, text is a 400 naming the field and why, and the
    /// empty one passes as none does. Spaces are text.
    #[test]
    fn a_negative_prompt_is_read_where_a_negative_runs_and_refused_where_none_does() {
        use inferlet::model::Guidance::{Cfg, Embedded, Unguided};
        let negative = super::negative;
        assert_eq!(negative(Some("red"), None, Cfg, 7.5, true), Ok("red"));
        assert_eq!(negative(Some("  "), None, Cfg, 7.5, true), Ok("  "));
        assert_eq!(negative(Some(""), None, Cfg, 7.5, true), Ok(""));
        assert_eq!(negative(None, None, Cfg, 7.5, true), Ok(""));
        for (guidance, scale, cfg, why) in [
            (Embedded, 3.5, false, "embedded"),
            (Unguided, 1.0, false, "without guidance"),
            (Cfg, 1.0, false, "past 1"),
        ] {
            for named in [None, Some("")] {
                for stated in [None, Some("blurred")] {
                    assert_eq!(negative(named, stated, guidance, scale, cfg), Ok(""));
                }
            }
            for named in ["red", "  "] {
                let refused = negative(Some(named), Some("blurred"), guidance, scale, cfg)
                    .expect_err("no negative runs");
                assert_eq!(refused.status, 400);
                assert!(
                    refused.message().contains("`negative_prompt`")
                        && refused.message().contains(why),
                    "{}",
                    refused.message()
                );
            }
        }
    }

    /// Wan's program states its release's own negative: a request naming none
    /// is guided away from it and its reply says so; one naming its own, or
    /// the empty one, or guided by none, is as without it.
    #[test]
    fn a_request_naming_no_negative_is_guided_away_from_its_release_s_own() {
        use inferlet::model::Guidance::Cfg;
        let meta = serde_json::json!({"sampling": {"negative_prompt": "模糊"}});
        let stated = super::stated_negative(&meta).expect("a text");
        let stated = stated.as_deref();
        assert_eq!(stated, Some("模糊"));
        for (named, scale, cfg, read, said) in [
            (None, 5.0, true, "模糊", true),
            (Some(""), 5.0, true, "", false),
            (Some("red"), 5.0, true, "red", false),
            (None, 1.0, false, "", false),
            (Some(""), 1.0, false, "", false),
        ] {
            assert_eq!(super::negative(named, stated, Cfg, scale, cfg), Ok(read));
            let header = super::default_negative(named, stated, cfg);
            let default = || ("x-negative-prompt".to_string(), "default".to_string());
            assert_eq!(header, said.then(default), "{named:?} at {scale}");
        }
        assert_eq!(super::default_negative(None, None, true), None);
        assert_eq!(super::stated_negative(&serde_json::json!({})), Ok(None));
        for said in [serde_json::json!(""), serde_json::json!(7)] {
            let meta = serde_json::json!({"sampling": {"negative_prompt": said}});
            assert!(super::stated_negative(&meta).is_err());
        }
    }

    /// A model made for some sizes says so of a drawing at another, and of a
    /// refusal a smaller size answers; one stating none says nothing.
    #[test]
    fn a_drawing_at_a_size_its_model_is_not_made_for_says_so() {
        let size = |w, h| serde_json::json!({"width": w, "height": h});
        let stated = |sizes| MadeFor::of(&serde_json::json!({"made_for": {"sizes": sizes}}));
        let made = stated(serde_json::json!([size(1280, 704), size(704, 1280)])).expect("sizes");
        assert_eq!(made.header((1280, 704)), None);
        assert_eq!(made.header((704, 1280)), None);
        let (name, said) = made.header((640, 352)).expect("another size");
        assert_eq!(name, "x-made-for");
        assert_eq!(said, "1280x704 and 704x1280; other sizes may show faults");
        let refused = |param| ApiError::openai("too large", Some(param));
        let why = made.beside(refused("size"));
        assert!(
            why.message()
                .starts_with("too large. This model is made for 1280x704")
        );
        assert!(why.message().contains("budget_device"), "{}", why.message());
        assert_eq!(made.beside(refused("frames")).message(), "too large");

        for meta in [
            serde_json::json!({}),
            serde_json::json!({"made_for": null}),
            serde_json::json!({"made_for": {"pixels": 1_048_576}}),
        ] {
            let none = MadeFor::of(&meta).expect("no sizes");
            assert_eq!(none.header((640, 352)), None);
            assert_eq!(none.beside(refused("size")).message(), "too large");
        }
        for sizes in [serde_json::json!([]), serde_json::json!([size(0, 704)])] {
            assert!(stated(sizes).is_err());
        }
    }

    #[test]
    fn a_program_stating_no_stream_is_refused_as_unservable() {
        assert_eq!(super::streamed(true), Ok(()));
        let why = super::streamed(false).unwrap_err();
        assert_eq!(why.status, 501);
        assert!(
            why.message().contains("states no `stream`"),
            "{}",
            why.message()
        );
    }

    use super::*;

    #[test]
    fn a_plain_picture_request_samples_at_what_the_release_states() {
        // a program stating its release's sampling: a request naming
        // neither takes it, one naming either keeps its own
        let stated = Sampling {
            steps: Some(50),
            guidance: Some(7.5),
            size: Some((512, 512)),
            frames: None,
            least_frames: None,
        };
        assert_eq!(picture_sampling(None, None, 0, stated), Ok((50, 7.5)));
        assert_eq!(
            picture_sampling(Some(4), Some(1.0), 0, stated),
            Ok((4, 1.0))
        );
        let plain = images::parse(&serde_json::json!({"prompt": "x"})).expect("a request");
        assert_eq!(picture_size(&plain, stated), (512, 512));
        let sized = images::parse(&serde_json::json!({"prompt": "x", "size": "768x512"}))
            .expect("a request");
        assert_eq!(picture_size(&sized, stated), (768, 512));
        // one stating nothing answers as before: no steps is a 400, no
        // guidance unguided, no size the API's
        let none = Sampling::default();
        let why = picture_sampling(None, None, 0, none).unwrap_err();
        assert!(
            why.message().contains("`steps` is required"),
            "{}",
            why.message()
        );
        assert_eq!(picture_sampling(Some(30), None, 0, none), Ok((30, 1.0)));
        assert_eq!(picture_size(&plain, none), images::DEFAULT_SIZE);
        // a pinned schedule counts its own steps over a stated count
        assert_eq!(picture_sampling(None, None, 4, stated), Ok((4, 7.5)));
        // the meta states a size as its width and height, or it is refused
        let of =
            |sampling: serde_json::Value| Sampling::of(&serde_json::json!({"sampling": sampling}));
        assert_eq!(
            of(serde_json::json!({"size": {"width": 512, "height": 512}})).map(|s| s.size),
            Ok(Some((512, 512)))
        );
        assert!(of(serde_json::json!({"size": 512})).is_err());
        assert_eq!(of(serde_json::json!({})), Ok(Sampling::default()));
        // one guidance an expert: the first is a plain request's number
        assert_eq!(
            of(serde_json::json!({"guidance": [4.0, 3.0]})).map(|s| s.guidance),
            Ok(Some(4.0))
        );
        assert!(of(serde_json::json!({"guidance": []})).is_err());
    }

    #[test]
    fn a_picture_past_its_makers_largest_is_refused_at_the_seat_with_the_size_drawn() {
        // sdxl's makers state 1024x1024 (128x128 latents, 16384), which its
        // release refuses nothing past; a deployment seating 25600 latents
        // (160x160) draws 1280x1280, and refuses 1536x1536 at its seat,
        // naming the largest size it draws, not its makers' largest.
        let makers = images::Largest {
            latents: 16384,
            pixels: 1024 * 1024,
            source: "its makers",
            enforced: false,
        };
        let step = SizeStep { sc: 8, grid: 8 };
        let check = |asked: (u32, u32)| {
            let latents = (asked.0 / step.sc, asked.1 / step.sc);
            size_refusal(step, asked, false, latents, |(w, h)| {
                Ok(images::voxels_fit("denoise", w * h, 25600, Some(makers)).err())
            })
            .ok()
            .flatten()
        };
        assert!(
            check((1280, 1280)).is_none(),
            "1280x1280 is past n, within the seat"
        );
        let refused = check((1536, 1536)).expect("past the seat");
        assert_eq!((refused.status, refused.param()), (400, Some("size")));
        let said = refused.message();
        assert!(
            said.contains("draws at most 1280x1280 in this shape; 1536x1536 was asked"),
            "{said}"
        );
        assert!(!said.contains("1024x1024"), "{said}");
    }

    #[test]
    fn a_picture_too_large_names_the_largest_size_drawn_in_its_shape_in_pixels() {
        // `sc` pixels a latent; a denoiser seating `seat` latents a picture,
        // and a fire carrying `fire` rows (a picture's latents beside 77
        // context rows, twice under guidance).
        let check = |step: SizeStep, asked: (u32, u32), seat: u32, fire: u32| {
            let mut probes = 0;
            let latents = (asked.0 / step.sc, asked.1 / step.sc);
            let refusal = size_refusal(step, asked, false, latents, |(w, h)| {
                probes += 1;
                assert!(
                    w % step.grid == 0 && h % step.grid == 0,
                    "{w}x{h} off the grid"
                );
                Ok(images::voxels_fit("denoise", w * h, seat, None)
                    .and_then(|()| images::rows_fit(2 * (w * h + 77), w * h + 77, fire, 0))
                    .err())
            });
            (refusal.ok().flatten(), probes)
        };
        let message = |refusal: Option<ApiError>| {
            let refusal = refusal.expect("a refusal");
            assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
            refusal.message().to_owned()
        };
        let meta = |m: serde_json::Value| serde_json::json!({"latent": {"size_multiple": m}});
        let latent = SizeStep { sc: 8, grid: 1 };
        // Fits: no refusal, one check.
        let (refusal, probes) = check(latent, (1024, 576), 9216, 65536);
        assert!(refusal.is_none());
        assert_eq!(probes, 1);
        // Fits smaller in 16:9: 1024x576 (128x72 latents, 9216) is drawn,
        // 129x72 (9288) is past the seat; named in pixels, a handful of
        // checks. The most pixels in the shape: a side's latents grow with
        // the other's.
        let (refusal, probes) = check(latent, (2048, 1152), 9216, 65536);
        let said = message(refusal);
        assert!(
            said.contains("draws at most 1024x576 in this shape; 2048x1152 was asked"),
            "{said}"
        );
        assert!(!said.contains("latents"), "{said}");
        assert!(probes <= 10, "{probes} checks");
        // Its sides swapped, the size named is too, width first.
        let said = message(check(latent, (1152, 2048), 9216, 65536).0);
        assert!(said.contains("at most 576x1024 in this shape"), "{said}");
        // The same where a fire's rows bound it: 2*(w*h+77) <= 10000 at
        // 94x52 (4888 latents), not at 95x53.
        let said = message(check(latent, (2048, 1152), 9216, 10_000).0);
        assert!(said.contains("at most 752x416 in this shape"), "{said}");
        // sd15's: a UNet halving three times reads its groups at grids of 8
        // latents, so a side is a multiple of 64 pixels. A seat just past
        // 504x504 (63x63 latents, 3969) names 448x448, not 504x504 (which
        // its grid refuses), as 512x512 (4096) is past it.
        let unet = SizeStep { sc: 8, grid: 8 };
        let said = message(check(unet, (1024, 1024), 3970, 65536).0);
        assert!(said.contains("at most 448x448 in this shape"), "{said}");
        // ... and 504x504 asked is refused as off its grid, naming the two
        // sizes beside it that are drawn: both where the seat holds them,
        // 448x448 alone where it does not hold 512x512.
        let said = message(check(unet, (504, 504), 65536, 65536).0);
        assert_eq!(
            said,
            "this model draws a picture whose sides are multiples of 64 pixels; 504x504 was \
             asked: ask for a `size` of 448x448 or 512x512"
        );
        let said = message(check(unet, (504, 504), 3970, 65536).0);
        assert!(said.ends_with("ask for a `size` of 448x448"), "{said}");
        assert!(check(unet, (512, 512), 4096, 65536).0.is_none());
        // sd15 at 1100x1100 on a seat of 512x512 (4096 latents): neither
        // 1088x1088 nor 1152x1152 is drawn, so neither is named; the size
        // it does draw is.
        let said = message(check(unet, (1100, 1100), 4096, 65536).0);
        assert!(
            said.contains("draws at most 512x512 in this shape; 1100x1100 was asked"),
            "{said}"
        );
        assert!(!said.contains("1088") && !said.contains("1152"), "{said}");
        // Fits none: not even one grid's picture; memory would.
        let said = message(check(latent, (2048, 1152), 9216, 100).0);
        for figure in [
            "serves no picture",
            "8x8",
            "budget_device",
            "not a smaller `size`",
        ] {
            assert!(said.contains(figure), "{said}");
        }
        let said = message(check(unet, (1024, 1024), 3970, 100).0);
        assert!(said.contains("not even 64x64"), "{said}");
        // flux2's: its denoiser cuts a token of 2x2 latents, so a side is a
        // multiple of 16 pixels. A 784x784 edit on a seat that holds 31x31
        // latents (961, 248x248) and not 32x32 names 240x240, not 248x248
        // (whose odd latents its patch refuses).
        let flux2 = SizeStep::of(&meta(16.into()), 8).expect("flux2's step");
        assert_eq!(flux2, SizeStep { sc: 8, grid: 2 });
        let said = message(check(flux2, (784, 784), 1000, 65536).0);
        assert!(said.contains("at most 240x240 in this shape"), "{said}");
        let said = message(check(flux2, (248, 248), 65536, 65536).0);
        assert!(
            said.ends_with(
                "multiples of 16 pixels; 248x248 was asked: ask for a `size` of 240x240 or 256x256"
            ),
            "{said}"
        );
        // z_image's patch is flux2's (8 pixels a latent, 16 a side's step);
        // qwen_image's is one latent of 16 pixels, stating none. Each names
        // a multiple of 16: 62x62 and 63x63 latents of a seat of 3970.
        let z_image = SizeStep::of(&meta(16.into()), 8).expect("z_image's step");
        let qwen_image = SizeStep::of(&serde_json::json!({}), 16).expect("qwen_image's step");
        assert_eq!((z_image.pixels(), qwen_image.pixels()), (16, 16));
        let said = message(check(z_image, (1024, 1024), 3970, 65536).0);
        assert!(said.contains("at most 496x496 in this shape"), "{said}");
        let said = message(check(qwen_image, (1024, 1024), 3970, 65536).0);
        assert!(said.contains("at most 1008x1008 in this shape"), "{said}");
        // A stated step is pixels, a multiple of a latent's.
        assert_eq!(SizeStep::of(&meta(64.into()), 8), Ok(unet));
        assert_eq!(SizeStep::of(&serde_json::json!({}), 8), Ok(latent));
        assert!(SizeStep::of(&meta(60.into()), 8).is_err());
    }

    #[test]
    fn a_decode_seating_less_than_a_tile_draws_only_what_it_decodes_whole() {
        // qwen's tile: 16 latents a side (256), at 16 pixels a latent.
        let qwen = tile::Tiling::strided(16, 12, 64, 16);
        let check = |seat: u32| {
            size_refusal(
                SizeStep { sc: 16, grid: 1 },
                (1024, 1024),
                false,
                (64, 64),
                |(w, h)| Ok(decode_refusal(Some(qwen), Some(seat), 1, w * h)),
            )
            .ok()
            .flatten()
            .map(|refusal| {
                assert_eq!((refusal.status, refusal.param()), (400, Some("size")));
                refusal.message().to_owned()
            })
        };
        // A seat of a tile or more reads it a tile a fire: drawn.
        assert_eq!(check(256), None);
        // Less: what it decodes whole, at most 2x2 latents of 8, is named
        // as the size, before anything is denoised.
        let said = check(8).expect("past the seat, no tile");
        assert!(said.contains("draws at most 32x32 in this shape"), "{said}");
        // Not even one latent: no size would, memory would.
        let said = check(0).expect("no latent seated");
        for figure in [
            "serves no picture of this model, not even 16x16",
            "seats 0 latents a decode, less than a tile of 256",
            "budget_device",
            "not a smaller `size`",
        ] {
            assert!(said.contains(figure), "{said}");
        }
        // A clip's decode: its widest pass's frames of a tile each.
        assert!(decode_refusal(Some(qwen), Some(1024), 4, 64 * 64).is_none());
        let said =
            decode_refusal(Some(qwen), Some(1000), 4, 64 * 64).map(|r| r.message().to_owned());
        assert_eq!(
            said.as_deref(),
            Some(
                "this deployment seats 1000 latents a decode, less than 4 frames of a tile of 256"
            )
        );
        // Nothing bounds it: no refusal of its own.
        assert!(decode_refusal(Some(qwen), None, 1, 64 * 64).is_none());
        assert!(decode_refusal(None, None, 1, 64 * 64).is_none());
    }

    #[test]
    fn steps_past_the_schedule_and_guidance_on_an_unguided_model_are_the_requests_to_fix() {
        // sdxl's schedule row: 64 columns (SCHEDULE_WIDTH), 63 steps and
        // the terminal 0.
        let refused = steps_refusal(100, Some(63)).expect("100 past 63");
        assert_eq!((refused.status, refused.param()), (400, Some("steps")));
        assert!(
            refused.message().contains("holds at most 63"),
            "{}",
            refused.message()
        );
        assert!(steps_refusal(63, Some(63)).is_none());
        assert!(steps_refusal(100, None).is_none());
        let refused = unguided(3.5);
        assert_eq!((refused.status, refused.param()), (400, Some("guidance")));
        assert!(
            refused
                .message()
                .contains("isn't guided; leave `guidance` out (asked for 3.5)"),
            "{}",
            refused.message()
        );
    }

    #[test]
    fn a_padded_input_bounded_reaches_the_driver_as_its_most() {
        // z_image's denoiser: at most 16,384 latents, a multiple of 32, of
        // 8 pixels in tokens of 2x2. Read as its most, 3072x2048 (384x256
        // latents) is refused by its seat, naming the largest size in its
        // shape the seat holds, before the prompt is encoded.
        let rows = model::RowCount::MultipleUpTo(model::MultipleUpTo {
            multiple: 32,
            most: 16384,
        });
        assert_eq!(rows.most(), Some(16384));
        assert_eq!(model::RowCount::Most(16384).most(), Some(16384));
        assert_eq!(model::RowCount::Multiple(32).most(), None);
        let most = rows.most().expect("a most");
        let refused = size_refusal(
            SizeStep { sc: 8, grid: 2 },
            (3072, 2048),
            false,
            (384, 256),
            |(w, h)| Ok(images::voxels_fit("denoise", w * h, most, None).err()),
        )
        .ok()
        .flatten()
        .expect("98304 latents past 16384");
        assert_eq!((refused.status, refused.param()), (400, Some("size")));
        assert!(
            refused
                .message()
                .contains("draws at most 1248x832 in this shape"),
            "{}",
            refused.message()
        );
    }

    /// An edit's pictures a sequence does not hold are refused with the
    /// number that fits beside the prompt, a picture past a pass's patches
    /// by its own.
    #[test]
    fn an_edit_of_too_many_pictures_names_how_many_fit() {
        let ends = [990, 1980, 2970, 3960];
        assert!(seen_refusal(4060, &ends, Some(980), 0, 0).is_none());
        assert!(seen_refusal(4060, &ends, Some(980), 4096, 1171).is_none());
        let said = |seat, blocks| {
            let refused = seen_refusal(4060, &ends, Some(980), seat, blocks).expect("refused");
            assert_eq!((refused.status, refused.param()), (400, Some("image")));
            refused.message().to_string()
        };
        assert!(said(4000, 0).contains("at most 3 of the 4 pictures"));
        assert!(said(0, 900).contains("a picture as 980 tokens"));
    }

    /// An edit whose references pass one pass beside the picture asked is
    /// refused for its references: the largest square reference drawn
    /// beside it (exactly: that size passes, a step larger does not), each
    /// of several, and the largest picture beside a megapixel reference;
    /// where none is drawn beside it, the largest square edit; no memory.
    /// References that fit leave the picture's own refusal.
    #[test]
    fn an_edit_too_large_for_one_pass_names_the_largest_reference_drawn() {
        // flux2: 8 pixels a latent, a token 2x2 latents; a reference's
        // token 16 pixels square; a pass of at most `top` tokens beside a
        // prompt of 512
        let step = SizeStep { sc: 8, grid: 2 };
        let fits = |top: u32, refs: u32| {
            move |side: u32, (w, h): (u32, u32)| -> std::result::Result<bool, Failed> {
                Ok(w * h / 4 + refs * (side / 16) * (side / 16) + 512 <= top)
            }
        };
        let refused = |top, refs: &[(u32, u32)], asked: (u32, u32)| {
            reference_refusal(
                step,
                (asked, false),
                (asked.0 / 8, asked.1 / 8),
                0,
                refs,
                (16, Some(1024)),
                fits(top, refs.len() as u32),
            )
            .ok()
            .expect("checked")
        };
        let said = |refusal: Option<ApiError>| {
            let refusal = refusal.expect("refused");
            assert_eq!((refusal.status, refusal.param()), (400, Some("image")));
            let message = refusal.message().to_string();
            assert!(
                !message.contains("budget_device") && !message.contains("memory"),
                "{message}"
            );
            message
        };
        let mega = [(1024, 1024)];
        // 512x512 beside a megapixel photo, 4096 tokens a pass: 800x800 is
        // the largest beside it, and no picture beside the photo itself
        let message = said(refused(4096, &mega, (512, 512)));
        assert!(message.contains("this reference (1024x1024) does not fit in one pass beside the 512x512 picture asked"), "{message}");
        assert!(
            message.contains("references of at most 800x800,"),
            "{message}"
        );
        assert!(
            message
                .contains("no picture this deployment draws fits beside references of 1024x1024"),
            "{message}"
        );
        assert!(fits(4096, 1)(800, (64, 64)).ok().expect("checked"));
        assert!(!fits(4096, 1)(816, (64, 64)).ok().expect("checked"));
        // two of them: the bound is their sum, named for each
        let message = said(refused(4096, &[(1024, 1024), (1024, 768)], (512, 512)));
        assert!(
            message.contains("these 2 references (1024x1024, 1024x768) together do not fit"),
            "{message}"
        );
        assert!(
            message.contains("references of at most 560x560 each"),
            "{message}"
        );
        assert!(fits(4096, 2)(560, (64, 64)).ok().expect("checked"));
        assert!(!fits(4096, 2)(576, (64, 64)).ok().expect("checked"));
        // 8192 tokens a pass, 1024x1024 asked: 944x944 beside it, and a
        // megapixel photo beside a picture of 944x944
        let message = said(refused(8192, &mega, (1024, 1024)));
        assert!(
            message.contains("references of at most 944x944,"),
            "{message}"
        );
        assert!(
            message.contains("references of 1024x1024 fit beside a picture of at most 944x944"),
            "{message}"
        );
        assert!(fits(8192, 1)(1024, (118, 118)).ok().expect("checked"));
        assert!(!fits(8192, 1)(1024, (120, 120)).ok().expect("checked"));
        // a picture no reference fits beside: the largest square edit
        let message = said(refused(4096, &mega, (1024, 1024)));
        assert!(message.contains("at any reference size: an edit here draws at most 672x672 beside references of 672x672"), "{message}");
        assert!(fits(4096, 1)(672, (84, 84)).ok().expect("checked"));
        assert!(!fits(4096, 1)(688, (86, 86)).ok().expect("checked"));
        // references that fit: the picture's own refusal stands
        assert!(refused(4096, &[(512, 512)], (512, 512)).is_none());
        // no size named: the picture it gets, said so
        let named_none = reference_refusal(
            step,
            ((1024, 1024), true),
            (128, 128),
            0,
            &mega,
            (16, Some(1024)),
            fits(4096, 1),
        )
        .ok()
        .expect("checked");
        let message = said(named_none);
        assert!(
            message.contains("beside the 1024x1024 picture it gets, as no `size` is named"),
            "{message}"
        );
        // a model that draws no fewer than a megapixel, 512x512 asked: the
        // canvas is named, no smaller `size`, and no picture under it
        let canvas = reference_refusal(
            step,
            ((512, 512), false),
            (128, 128),
            1024 * 1024,
            &[(2048, 512)],
            (16, Some(1024)),
            fits(8191, 1),
        )
        .ok()
        .expect("checked");
        let message = said(canvas);
        assert!(
            message.contains("the 512x512 picture asked (drawn at 1024x1024,"),
            "{message}"
        );
        assert!(
            message.contains("send squarer references of at most 944x944, or a shorter prompt;"),
            "{message}"
        );
        assert!(!message.contains("`size`"), "{message}");
        assert!(
            message.contains("no picture this deployment draws fits"),
            "{message}"
        );
        // a model stating no most: nothing past the longest side sent is
        // tried (a 4000x3000 photo, its rows in u64), and no megapixel named
        let mut tried = 0u32;
        let wide = reference_refusal(
            step,
            ((512, 512), false),
            (64, 64),
            0,
            &[(4000, 3000)],
            (16, None),
            |side: u32, (w, h): (u32, u32)| -> std::result::Result<bool, Failed> {
                tried = tried.max(side);
                Ok(u64::from(w * h / 4) + u64::from(side / 16).pow(2) + 512 <= 4096)
            },
        )
        .ok()
        .expect("checked");
        assert!(tried <= 4000, "{tried}");
        let message = said(wide);
        assert!(message.contains("this reference (4000x3000)"), "{message}");
        assert!(
            message.contains(
                "references of at most 800x800, ask a smaller `size`, or a shorter prompt"
            ),
            "{message}"
        );
        assert!(
            !message.contains("fit beside a picture")
                && !message.contains("no picture this deployment"),
            "{message}"
        );
    }

    /// A size named beside which no size of its reference fits is refused
    /// with the largest drawn beside one, and what the reference is read at
    /// there: figures that a request of them is then drawn at, every
    /// reference at its floor or over it.
    #[test]
    fn a_size_with_no_room_for_a_reference_names_the_largest_drawn_beside_one() {
        // a pass of 10,240 rows, a token 16 pixels square, a prompt of 80; a
        // lane of 40,960 latents
        let step = SizeStep { sc: 8, grid: 2 };
        let fits = |laid: &[reference::Fitted], (w, h): (u32, u32)| {
            let tokens = |(w, h): (u32, u32)| (w / 16) * (h / 16);
            let read: u32 = laid.iter().map(|laid| tokens(laid.size())).sum();
            Ok(w * h <= 40_960 && w * h / 4 + read + 80 <= 10_240)
        };
        let stated = serde_json::json!({
            "max_pixels": 1048576, "multiple": 16,
            "alone": {"max_pixels": 4194304, "min_side": 64, "max_side": 4096, "mirror": "reflect"},
        });
        let refused = |stated: &serde_json::Value, sent: &[(u32, u32)], asked, latents| {
            let layout = reference::Layout::of(Some(stated), 8).expect("a layout");
            let laid: Vec<_> = (sent.iter())
                .map(|&(w, h)| match layout.alone.filter(|_| sent.len() == 1) {
                    Some(alone) => layout.fit_alone(&alone, w, h),
                    None => layout.fit(w, h, false).expect("laid out"),
                })
                .collect();
            let whole = (sent, laid.as_slice());
            (room_refusal(step, (asked, latents), &layout, whole, Some(0), fits).ok())
                .expect("checked")
        };
        let one = [(2048, 2048)];
        for (asked, latents, most, read) in [
            ((1824, 1424), (228, 178), "1792x1392", "320x320"),
            // (past what is seated: from the largest that is)
            ((2048, 2048), (202, 202), "1584x1584", "288x288"),
        ] {
            let refused = refused(&stated, &one, asked, latents).expect("refused");
            assert_eq!((refused.status, refused.param()), (400, Some("size")));
            let said = refused.message();
            let (w, h) = asked;
            for figure in [
                format!("draws at most {most} in this shape beside a reference"),
                format!("reads this one at {read} there; {w}x{h} was asked"),
                "no `size` is drawn at 1136x1136, beside this one at 1136x1136".to_string(),
            ] {
                assert!(said.contains(&figure), "{figure}: {said}");
            }
            assert!(!said.contains("memory"), "{said}");
        }
        // two of them, read alike
        let two = [(2048, 2048), (1024, 1024)];
        let two = refused(&stated, &two, (1616, 1616), (202, 202)).expect("refused");
        assert!(
            (two.message()).contains("beside 2 references, and reads these at 256x256, 256x256"),
            "{}",
            two.message()
        );
        // references read at one size keep their own refusal
        let fixed = serde_json::json!({"pixels": 1048576, "multiple": 16});
        assert_eq!(refused(&fixed, &one, (1824, 1424), (228, 178)), None);
    }

    #[test]
    fn a_latent_is_a_clips_a_waveforms_or_a_pictures() {
        let space = |spatial, temporal| model::LatentSpace {
            channels: 16,
            spatial_compression: spatial,
            temporal_compression: temporal,
            first_frames: 1,
            causal_context: false,
            zero_negative: false,
            guidance: model::Guidance::Cfg,
        };
        // Wan's clip; a joint model's clip with its sound; Stable Audio's
        // waveform (2048 samples a latent frame, no space); a picture.
        assert_eq!(Modality::of(Some(space(8, 4)), false), Modality::Video);
        assert_eq!(Modality::of(Some(space(32, 8)), true), Modality::Video);
        assert_eq!(Modality::of(Some(space(1, 2048)), true), Modality::Audio);
        assert_eq!(Modality::of(Some(space(8, 1)), false), Modality::Image);
    }

    /// A picture naming no size (or `auto`) is drawn at its default where
    /// the deployment seats it, else at the largest square on the model's
    /// grid it does, the size a named one's 400 names; where the prompt's
    /// rows leave less, less again. A named size is never shrunk, and where
    /// nothing is seated the refusal stays.
    #[test]
    fn a_picture_naming_no_size_is_drawn_at_the_largest_square_seated() {
        // flux2: 8 pixels a latent, its sides multiples of 2 latents; a
        // denoiser seating `seat` latents, its fire `fire` rows of a
        // picture's latents beside a prompt of `prompt` rows
        let step = SizeStep { sc: 8, grid: 2 };
        let refusal = |seat: u32, fire: u32, prompt: u32| {
            move |(w, h): (u32, u32)| -> std::result::Result<Option<ApiError>, Failed> {
                Ok(images::voxels_fit("denoise", w * h, seat, None)
                    .and_then(|()| images::rows_fit(w * h + prompt, w * h + prompt, fire, 0))
                    .err())
            }
        };
        let auto =
            images::parse(&serde_json::json!({"prompt": "x", "size": "auto"})).expect("a request");
        let plain = images::parse(&serde_json::json!({"prompt": "x"})).expect("a request");
        assert!(!auto.sized && !plain.sized);
        let none = Sampling::default();
        assert_eq!(picture_size(&auto, none), picture_size(&plain, none));
        let (w, h) = picture_size(&plain, none);
        let default = (w / step.sc, h / step.sc);
        assert_eq!(default, (128, 128));
        let drawn = |seat, fire, prompt| {
            unsized_latents(step, default, refusal(seat, fire, prompt))
                .ok()
                .expect("a size")
        };
        // seated past the default: the default
        assert_eq!(drawn(25600, 65536, 512), (128, 128));
        // seated short of it: the largest square on the grid it seats
        // (flux on an L40S, about 896²), what a named 1024²'s 400 names
        let short = drawn(12800, 65536, 512);
        assert_eq!(short, (112, 112));
        assert!(short.0 * short.1 <= 12800 && (short.0 + 2) * (short.1 + 2) > 12800);
        let named = size_refusal(
            step,
            (1024, 1024),
            false,
            default,
            refusal(12800, 65536, 512),
        )
        .ok()
        .expect("checked")
        .expect("refused");
        assert_eq!((named.status, named.param()), (400, Some("size")));
        assert!(
            named
                .message()
                .contains("draws at most 896x896 in this shape"),
            "{}",
            named.message()
        );
        // the fire's rows leave less beside a longer prompt: smaller still
        assert_eq!(drawn(12800, 12544 + 512, 512), (112, 112));
        assert_eq!(drawn(12800, 12544 + 512, 2048), (104, 104));
        // nothing seated: the default, which the size check refuses by name
        assert_eq!(drawn(1, 65536, 512), default);
        let nothing = size_refusal(step, (1024, 1024), true, default, refusal(1, 65536, 512))
            .ok()
            .expect("checked")
            .expect("refused");
        assert!(
            nothing.message().contains("this request names no `size`"),
            "{}",
            nothing.message()
        );
        // a default off the grid is left to the size check
        assert_eq!(
            unsized_latents(step, (127, 127), refusal(1, 65536, 0))
                .ok()
                .expect("a size"),
            (127, 127)
        );
    }

    #[test]
    fn a_drawing_short_of_its_default_says_both() {
        let clip = Smaller::of((832, 480), (832, 480), Some((21, 81))).expect("shorter");
        let (_, said) = clip.header();
        assert_eq!(
            said,
            "size=832x480 frames=21 default=832x480 default_frames=81"
        );
        assert_eq!(clip.field()["default_frames"], 81);
        let picture = Smaller::of((800, 800), (1024, 1024), None).expect("smaller");
        assert_eq!(picture.header().1, "size=800x800 default=1024x1024");
        assert_eq!(picture.field()["default"], "1024x1024");
        assert_eq!(Smaller::of((832, 480), (832, 480), Some((81, 81))), None);
    }
}
