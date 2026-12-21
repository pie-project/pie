//! The latent driver: OpenAI's `/v1/images/generations` over a model that
//! states a latent space and its schedule: its `schedule` reading, or the
//! fact where it has none; `/v1/audio/generations` ([`audio`]) over one
//! whose latent decodes to a waveform (its meta's `audio`); and
//! `/v1/videos/generations` ([`video`]) over one whose latent compresses
//! time (its `latent`'s `temporal_compression`). Its text encoder
//! reads a prompt as the route's `args` write it ([`template`]).
//!
//! `main` reads the request ([`compat::images`]) and runs one flat
//! sampler, the text-to-image path of `examples/text-to-media`: one text
//! pass for every picture's prompt rows, rectified-flow Euler over each
//! picture's latent (picture `i` seeded `seed + i`), the VAE's decode, and
//! each picture back as a PNG. With `trace: true` the reply carries what
//! was handed the host ([`Trace`]), recorded as text-to-media records it.

use std::collections::BTreeMap;

use compat::{ApiError, Incoming, images};
use inferlet::frames::ImageFormat;
use inferlet::latent::prelude::*;

use compat::formats::latent as template;

mod audio;
mod video;

fn lane(reading: &str, stream: &str) -> Result<model::LaneDecl> {
    model::lane_of(&[("reading", reading), ("stream", stream)])
}

fn on(pass: &ForwardPass, at: u32, reading: &str, stream: &str) -> Result<()> {
    pass.switch(at, "reading", reading)?;
    pass.switch(at, "stream", stream)?;
    Ok(())
}

/// Each prompt's hidden rows, zero-padded to the rows `context` takes, and
/// their count: one text pass, a lane and group a prompt. The first `drop`
/// rows of each, its template's own, are left out.
fn encode(
    pipe: &Pipeline,
    context: &model::InputDecl,
    prompts: &[&str],
    read: impl Fn(&str) -> Result<Vec<u32>>,
    drop: u32,
    trace: &mut Option<Trace>,
) -> Result<Vec<(Channel, Channel)>> {
    let text =
        model::lane_of(&[("reading", "text")]).map_err(|_| "this model has no text reading")?;
    let width = text
        .outputs
        .iter()
        .find(|o| o.name == "hidden")
        .map_or(0, |o| o.width);
    if width != context.width {
        return Err(format!(
            "`text` reads out {width}-wide rows and `context` takes {}",
            context.width
        ));
    }
    let pass = ForwardPass::new();
    let (mut tokens, mut indptr, mut lens) = (Vec::new(), vec![0u32], Vec::new());
    let mut out = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        // Cut where the model's text encoder stops reading, as its
        // release's tokenizer does.
        let ids = match model::text_max_tokens()? {
            Some(max) => cut(read(prompt)?, max, model::role("eos")),
            None => read(prompt)?,
        };
        if let Some(trace) = trace {
            trace.prompts.push(ids.clone());
        }
        let total = ids.len() as u32;
        let len = (total.checked_sub(drop).filter(|&len| len > 0)).ok_or_else(|| {
            format!("the prompt is {total} rows and its template cuts the first {drop}")
        })?;
        let rows = match context.rows {
            None => len,
            Some(model::RowCount::Exact(n)) if len <= n => n,
            Some(model::RowCount::Multiple(n)) => len.next_multiple_of(n),
            Some(rows) => {
                return Err(format!(
                    "the prompt is {len} tokens and `context` takes {rows:?} rows"
                ));
            }
        };
        pass.switch(i as u32, "reading", "text")?;
        if prompts.len() > 1 {
            pass.group(i as u32, i as u32)?;
        }
        tokens.extend(ids.iter().map(|&id| id as i32));
        indptr.push(indptr[i] + total);
        lens.push((total, len, rows));
        out.push((
            Channel::new([rows, width], dtype::f32).queued(),
            Channel::from([len as f32]),
        ));
    }
    let all = indptr[prompts.len()];
    pass.embed(&Channel::from(tokens), &Channel::from(indptr))?;
    pass.readout(&Channel::from_iter(0..all))?;
    if text.state {
        let sets: Vec<WorkingSet> = prompts.iter().map(|_| WorkingSet::new()).collect();
        pass.state(&sets.iter().collect::<Vec<_>>(), StateGeometry::default())?;
    }
    let hidden: Vec<Channel> = out.iter().map(|o| o.0).collect();
    pass.epilogue(move || {
        for (i, (&(total, len, rows), h_ch)) in lens.iter().zip(&hidden).enumerate() {
            let r = iota(rows);
            let keep = cast(lt(&r, len), dtype::f32);
            let h = gather(
                intrinsics::output_rows(i as u32, "hidden", total),
                min_elem(&r + drop, total - 1),
            );
            h_ch.put(&h * &broadcast(reshape(&keep, [rows, 1]), [rows, width]));
        }
    });
    pass.submit(pipe)?;
    if let Some(trace) = trace {
        trace.passes.push("text".into());
    }
    Ok(out)
}

/// The release's sampler defaults the model's meta states (`sampling`:
/// `steps`, `guidance`), each where it states it.
fn sampling() -> std::result::Result<(Option<u32>, Option<f32>), String> {
    let meta = inferlet::model::meta_value()?;
    let at = |key: &str| meta.get("sampling").and_then(|s| s.get(key)).cloned();
    Ok((
        at("steps")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        at("guidance").and_then(|v| v.as_f64()).map(|g| g as f32),
    ))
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

    fn route(self) -> &'static str {
        match self {
            Modality::Image => "/v1/images/generations",
            Modality::Audio => "/v1/audio/generations",
            Modality::Video => "/v1/videos/generations",
        }
    }
}

/// A lane a denoise pass places: its index, its group, whether it is a
/// context lane, and its rows.
#[derive(Clone, Copy, Debug)]
struct Placed {
    lane: u32,
    group: u32,
    context: bool,
    rows: u32,
}

/// The attention mask of a model whose context rows attend causally, over
/// the lanes as `placed`: a row's columns are its group's rows, the group's
/// lanes in lane order, as the host packs them. A context row admits the
/// context rows of its group up to its own; any other row, every row of its
/// group. Each row of each lane in lane order, and the columns each holds
/// (the widest group's rows; a narrower group's past its own admit none).
fn causal_context_mask(placed: &mut [Placed]) -> (Vec<bool>, u32) {
    placed.sort_by_key(|p| p.lane);
    let placed = &*placed;
    let columns = |group: u32| -> Vec<bool> {
        (placed.iter().filter(|p| p.group == group))
            .flat_map(|p| std::iter::repeat_n(p.context, p.rows as usize))
            .collect()
    };
    let cols = (placed.iter().map(|p| columns(p.group).len() as u32))
        .max()
        .unwrap_or(0);
    let mut bits = Vec::new();
    for (i, lane) in placed.iter().enumerate() {
        let kinds = columns(lane.group);
        let start: u32 = (placed[..i].iter().filter(|p| p.group == lane.group))
            .map(|p| p.rows)
            .sum();
        for row in 0..lane.rows {
            let own = (start + row) as usize;
            bits.extend((0..cols as usize).map(|col| match kinds.get(col) {
                None => false,
                Some(&context) => !lane.context || (context && col <= own),
            }));
        }
    }
    (bits, cols)
}

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let incoming = Incoming::of(&req)?;
    let template = inferlet::meta::meta_value()
        .and_then(|meta| template::stated(&meta, &args))
        .map_err(ApiError::openai_server)?;
    let modality = Modality::of_model().map_err(ApiError::openai_server)?;
    incoming.asks_for(modality.route())?;
    match modality {
        Modality::Image => serve_image(&incoming, &template).await,
        Modality::Audio => serve_audio(&incoming, &template).await,
        Modality::Video => serve_video(&incoming, &template).await,
    }
}

async fn serve_image(
    incoming: &Incoming,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let req = images::parse(&incoming.body)?;
    // A model whose schedule is a reading states no fact, and no step count.
    let pinned = model::schedule()
        .map_err(ApiError::openai_server)?
        .map_or(0, |fact| fact.pinned_sigmas.len() as u32);
    let steps = match req.steps {
        Some(steps) => steps,
        None if pinned > 0 => pinned,
        None => return Err(images::steps_required().into()),
    };
    let (pngs, trace) = generate(&req, template, steps)
        .await
        .map_err(Failed::into_error)?;
    let trace = trace
        .map(|t| serde_json::to_value(t).map_err(|e| e.to_string()))
        .transpose()?;
    Ok(compat::reply(&images::body(incoming.time, &pngs, trace)))
}

async fn serve_audio(
    incoming: &Incoming,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let req = audio::parse(&incoming.body)?;
    let clip = audio::generate(&req, template)
        .await
        .map_err(Failed::into_error)?;
    let (bytes, content_type) = clip.encoded(req.raw).map_err(ApiError::openai_server)?;
    Ok(inferlet::Response::bytes(
        200,
        &[("content-type".to_string(), content_type.to_string())],
        &bytes,
    ))
}

async fn serve_video(
    incoming: &Incoming,
    template: &PromptTemplate,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let req = video::parse(&incoming.body)?;
    let clip = video::generate(&req, template)
        .await
        .map_err(Failed::into_error)?;
    let (bytes, content_type) = clip
        .encoded(incoming.time)
        .map_err(ApiError::openai_server)?;
    Ok(inferlet::Response::bytes(
        200,
        &[("content-type".to_string(), content_type.to_string())],
        &bytes,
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

async fn generate(
    req: &images::ImageRequest,
    template: &PromptTemplate,
    steps: u32,
) -> std::result::Result<(Vec<Vec<u8>>, Option<Trace>), Failed> {
    let images = req.n as usize;
    let space = model::latent()?.ok_or("this model states no latent space")?;
    if space.temporal_compression > 1 {
        return Err("this model makes video; images/generations makes pictures".into());
    }
    let (sc, c) = (space.spatial_compression, space.channels);
    let width = (req.width / sc).max(1) * sc;
    let height = (req.height / sc).max(1) * sc;
    let (lh, lw) = (height / sc, width / sc);
    let lat = [1, lh, lw, c];
    let n = lh * lw;

    let sched = SamplingSchedule::of_model(steps, n).await?;
    let mut ts = sched.timesteps();
    ts.push(0.0); // where the last step lands

    let latents = lane("denoise", "latents")?;
    let context = lane("denoise", "context")?;
    let context_in = context
        .inputs
        .iter()
        .find(|i| i.name == "context")
        .ok_or("`denoise` reads no `context`")?;
    let guidance = req.guidance.unwrap_or(1.0);

    let mut trace = req.trace.then(Trace::default);
    let pipe = Pipeline::new();
    let texts: Vec<&str> = vec![req.prompt.as_str(); images];
    // What each picture's prompt makes of the denoiser's inputs, by name: as
    // the model states, else its `text` reading's rows as `context`.
    let stated = model::conditions()?;
    let conds: Vec<BTreeMap<String, Channel>> = if stated.is_empty() {
        let read = |prompt: &str| {
            let roles = (model::role("bos"), model::role("eos"));
            template.tokens(prompt, roles, inferlet::pieces::encode_marked)
        };
        (encode(&pipe, context_in, &texts, read, template.drop, &mut trace)?.into_iter())
            .map(|(ctx, len)| BTreeMap::from([("context".into(), ctx), ("length".into(), len)]))
            .collect()
    } else {
        let inputs: Vec<&model::InputDecl> = context.inputs.iter().chain(&latents.inputs).collect();
        conditioned(&pipe, &stated, &inputs, template, &texts, &mut trace)?
    };

    let xs: Vec<Channel> = (0..images)
        .map(|_| Channel::new(lat, dtype::f32).queued())
        .collect();
    let num_steps = sched.steps();
    if let Some(trace) = &mut trace {
        trace.latent = lat.to_vec();
        trace.seeds = (0..req.n).map(|i| req.seed + i).collect();
        trace.timesteps.clone_from(&ts);
        trace.sigmas.clone_from(&sched.sigmas);
        trace.guidance = guidance;
        trace.cfg = false;
        trace.denoise_inputs = context
            .inputs
            .iter()
            .chain(&latents.inputs)
            .map(|i| i.name.clone())
            .collect();
    }
    let k = Channel::new([1], dtype::u32).queued();
    let t = Channel::new([1], dtype::f32).queued();
    // The timestep the step lands on, which a flow map reads beside its own.
    let lands = [&context, &latents]
        .iter()
        .any(|lane| lane.inputs.iter().any(|i| i.name == "target_timestep"))
        .then(|| Channel::new([1], dtype::f32).queued());
    let ts = Channel::from(ts);
    let sigmas = Channel::from(sched.sigmas.clone());
    let guidance_ch = Channel::from([guidance]);
    // (picture i's noise keyed by `seed + i`)
    let seeds: Vec<Channel> = (0..req.n)
        .map(|i| Channel::from([req.seed + i, 0u32]))
        .collect();
    let xs_pro = xs.clone();
    let prologue = move || {
        let zero = Tensor::constant([0u32]);
        for (x, sd) in xs_pro.iter().zip(&seeds) {
            x.put(normal(
                scatter_set(sd.read(), Tensor::constant([1u32]), &zero),
                lat,
            ));
        }
        k.put(&zero);
        t.put(at(&ts.read(), &zero));
        if let Some(lands) = lands {
            lands.put(at(&ts.read(), &Tensor::constant([1u32])));
        }
    };
    let denoise = |reading: &str, first: bool| -> std::result::Result<ForwardPass, Failed> {
        let pass = ForwardPass::new();
        let mut placed = Vec::new();
        // each picture its group: a context lane and a latents lane
        for (g, (made, x)) in conds.iter().zip(&xs).enumerate() {
            for (s, (stream, lane)) in [("context", &context), ("latents", &latents)]
                .into_iter()
                .enumerate()
            {
                let at = 2 * g as u32 + s as u32;
                on(&pass, at, reading, stream)?;
                pass.group(at, g as u32)?;
                let context = stream == "context";
                let rows = match made.get("context") {
                    Some(ctx) if context => ctx.shape().dims()[0],
                    _ if context => 0,
                    _ => n,
                };
                placed.push(Placed {
                    lane: at,
                    group: g as u32,
                    context,
                    rows,
                });
                for decl in &lane.inputs {
                    let ch = match (decl.name.as_str(), &lands) {
                        ("latents", _) => x,
                        ("timestep", _) => &t,
                        ("target_timestep", Some(lands)) => lands,
                        ("guidance", _) => &guidance_ch,
                        (other, _) if made.contains_key(other) => &made[other],
                        (other, _) => {
                            return Err(format!(
                                "`denoise` reads `{other}`, which this sampler does not bind"
                            )
                            .into());
                        }
                    };
                    pass.input(at, &decl.name, ch)?;
                }
            }
        }
        if space.causal_context {
            let (bits, cols) = causal_context_mask(&mut placed);
            if let Some(rows) = (bits.len() as u32).checked_div(cols) {
                pass.mask(&Channel::from_shaped([rows, cols], bits))?;
            }
        }
        // A size wider than one fire carries is the request's to fix: a 400
        // naming both figures, before the pass is sent.
        let rows = pass.rows()?;
        images::rows_fit(
            rows.total,
            rows.widest_lane.unwrap_or(0),
            model::max_pass_rows(),
            model::max_sequence_tokens(),
        )?;
        if first {
            pass.prologue(prologue.clone());
        }
        let xs_ep = xs.clone();
        pass.epilogue(move || {
            let step = k.take();
            let next = &step + 1u32;
            let sig = sigmas.read();
            // (each picture's velocity: its latents lane's)
            for (i, xi) in xs_ep.iter().enumerate() {
                let v = intrinsics::output_rows(2 * i as u32 + 1, "velocity", n);
                let x1 = euler_step(
                    &reshape(xi.take(), [n, c]),
                    &v,
                    &(&at(&sig, &next) - &at(&sig, &step)),
                );
                xi.put(reshape(&x1, lat));
            }
            t.take();
            t.put(at(&ts.read(), &next));
            if let Some(lands) = lands {
                // (past the last step, the terminal 0 once more)
                let after = min_elem(&next + 1u32, num_steps);
                lands.take();
                lands.put(at(&ts.read(), &after));
            }
            k.put(&next);
        });
        Ok(pass)
    };
    // A pass for each expert's reading (the schedule's `expert` row; one
    // `denoise` where it states none) and position, built once.
    let mut passes: Vec<((String, bool), ForwardPass)> = Vec::new();
    for step in 0..num_steps {
        let key = (sched.reading(step), step == 0);
        let i = match passes.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                passes.push((key.clone(), denoise(&key.0, key.1)?));
                passes.len() - 1
            }
        };
        passes[i].1.submit(&pipe)?;
        if let Some(trace) = &mut trace {
            trace.passes.push(key.0);
        }
    }

    let vae = lane("vae.decode", "latents")?;
    // The decoder's pixels are RGB, then any channel it reads out past them
    // (an alpha), which a picture here leaves out.
    let colours = (vae.outputs.iter().find(|o| o.name == "pixels")).map_or(0, |o| o.width);
    if colours < 3 {
        return Err(format!("`vae.decode` reads out {colours}-wide pixels, not RGB").into());
    }
    let mut pngs = Vec::with_capacity(images);
    for &x in &xs {
        let ws = WorkingSet::new();
        let pass = ForwardPass::new();
        on(&pass, 0, "vae.decode", "latents")?;
        if vae.state {
            pass.state(&[&ws], StateGeometry::default())?;
        }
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
        let rows = height * width;
        let pixels = Channel::new([rows, 3], dtype::f32);
        pass.epilogue(move || {
            frame.take();
            let read = intrinsics::output_rows(0, "pixels", rows);
            pixels.put(if colours == 3 {
                read
            } else {
                transpose(gather(transpose(read), Tensor::constant([0u32, 1, 2])))
            });
        });
        pass.submit(&pipe)?;
        if let Some(trace) = &mut trace {
            trace.passes.push("vae.decode".into());
        }
        let picture = pixels.take_frames(width, height, 1, 24.0)?;
        // The reply carries each PNG as base64 JSON, so it reads the bytes.
        pngs.push(picture.encode(ImageFormat::Png)?.bytes());
    }
    pipe.close();
    Ok((pngs, trace))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane(lane: u32, group: u32, context: bool, rows: u32) -> Placed {
        Placed {
            lane,
            group,
            context,
            rows,
        }
    }

    #[test]
    fn a_causal_context_mask_reads_the_lanes_as_placed() {
        // Group 0 its latents lane ahead of its context lane, group 1 the
        // other way round and one row wider, stated out of lane order.
        let mut placed = [
            lane(3, 1, false, 2),
            lane(0, 0, false, 2),
            lane(2, 1, true, 2),
            lane(1, 0, true, 1),
        ];
        let (bits, cols) = causal_context_mask(&mut placed);
        assert_eq!(cols, 4);
        let rows: Vec<String> = bits
            .chunks(cols as usize)
            .map(|row| row.iter().map(|&b| if b { '1' } else { '.' }).collect())
            .collect();
        assert_eq!(
            rows,
            [
                // group 0: latents rows 0-1 see all three, the context row only itself
                "111.", "111.", "..1.",
                // group 1: context rows causal over themselves, latents rows all
                "1...", "11..", "1111", "1111",
            ]
        );
    }

    #[test]
    fn a_latent_is_a_clips_a_waveforms_or_a_pictures() {
        let space = |spatial, temporal| model::LatentSpace {
            channels: 16,
            spatial_compression: spatial,
            temporal_compression: temporal,
            first_frames: 1,
            causal_context: false,
        };
        // Wan's clip; a joint model's clip with its sound; Stable Audio's
        // waveform (2048 samples a latent frame, no space); a picture.
        assert_eq!(Modality::of(Some(space(8, 4)), false), Modality::Video);
        assert_eq!(Modality::of(Some(space(32, 8)), true), Modality::Video);
        assert_eq!(Modality::of(Some(space(1, 2048)), true), Modality::Audio);
        assert_eq!(Modality::of(Some(space(8, 1)), false), Modality::Image);
    }
}
