//! The latent driver: OpenAI's `/v1/images/generations` over a model that
//! states a latent space and a schedule.
//!
//! `main` reads the request ([`inferlet_wire::images`]) and runs one flat
//! sampler, the text-to-image path of `examples/text-to-media`: one text
//! pass for every picture's prompt rows, rectified-flow Euler over each
//! picture's latent (picture `i` seeded `seed + i`), the VAE's decode, and
//! each picture back as a PNG. With `trace: true` the reply carries what
//! was handed the host ([`Trace`]), recorded as text-to-media records it.

use inferlet::frames::ImageFormat;
use inferlet::latent::prelude::*;
use inferlet_wire::{ApiError, Envelope, emit_error, images, is_emitted};

fn lane(reading: &str, stream: &str) -> Result<model::LaneDecl> {
    model::lane_of(&[("reading", reading), ("stream", stream)])
}

fn on(pass: &ForwardPass, at: u32, reading: &str, stream: &str) -> Result<()> {
    pass.switch(at, "reading", reading)?;
    pass.switch(at, "stream", stream)?;
    Ok(())
}

/// A prompt's turn as the text encoder reads it, in the tokens its model
/// states as roles: one `bos` before it (a template may have written it), then
/// up to the template's cue, or with no template (T5 reads the text alone) up
/// to `eos`. A role the model does not state adds nothing.
fn wrapped(turn: Vec<u32>, cue: Vec<u32>, (bos, eos): (Option<u32>, Option<u32>)) -> Vec<u32> {
    let written = turn.first().copied();
    let mut ids: Vec<u32> = bos
        .filter(|&bos| written != Some(bos))
        .into_iter()
        .collect();
    ids.extend(turn);
    if cue.is_empty() {
        ids.extend(eos);
    } else {
        ids.extend(cue);
    }
    ids
}

/// Each prompt's hidden rows, zero-padded to the rows `context` takes, and
/// their count: one text pass, a lane and group a prompt.
fn encode(
    pipe: &Pipeline,
    context: &model::InputDecl,
    prompts: &[&str],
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
        let ids = wrapped(
            inferlet::chat::first_user(prompt),
            inferlet::chat::cue(),
            (model::role("bos"), model::role("eos")),
        );
        if let Some(trace) = trace {
            trace.prompts.push(ids.clone());
        }
        let len = ids.len() as u32;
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
        indptr.push(indptr[i] + len);
        lens.push((len, rows));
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
        for (i, (&(len, rows), h_ch)) in lens.iter().zip(&hidden).enumerate() {
            let r = iota(rows);
            let keep = cast(lt(&r, len), dtype::f32);
            let h = gather(
                intrinsics::output_rows(i as u32, "hidden", len),
                min_elem(&r, len - 1),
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

#[inferlet::main]
async fn main(input: String) -> Result<String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    envelope
        .asks_for("/v1/images/generations")
        .map_err(emit_error)?;
    let req = images::parse(&envelope.body).map_err(emit_error)?;
    let (pngs, trace) = generate(&req).await.map_err(|e| {
        if is_emitted(&e) {
            return e;
        }
        emit_error(ApiError::openai_server(e))
    })?;
    let trace = trace
        .map(|t| serde_json::to_value(t).map_err(|e| e.to_string()))
        .transpose()?;
    Ok(images::body(envelope.time, &pngs, trace))
}

async fn generate(req: &images::ImageRequest) -> Result<(Vec<Vec<u8>>, Option<Trace>)> {
    let images = req.n as usize;
    let space = model::latent().ok_or("this model states no latent space")?;
    if space.temporal_compression > 1 {
        return Err("this model makes video; images/generations makes pictures".into());
    }
    let (sc, c) = (space.spatial_compression, space.channels);
    let width = (req.width / sc).max(1) * sc;
    let height = (req.height / sc).max(1) * sc;
    let (lh, lw) = (height / sc, width / sc);
    let lat = [1, lh, lw, c];
    let n = lh * lw;

    let fact = model::schedule().ok_or("this model states no schedule")?;
    let steps = match req.steps {
        None if !fact.pinned_sigmas.is_empty() => fact.pinned_sigmas.len() as u32,
        None => return Err("`steps` is required for this model".into()),
        Some(steps) => steps,
    };
    let sched = FlowMatchEuler::of_model(steps, n).await?;
    let mut ts = sched.timesteps();
    ts.push(0.0);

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
    let conds = encode(&pipe, context_in, &texts, &mut trace)?;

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
    };
    let denoise = |reading: &str, first: bool| -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        // each picture its group: a context lane and a latents lane
        for (g, ((ctx, len), x)) in conds.iter().zip(&xs).enumerate() {
            for (s, (stream, lane)) in [("context", &context), ("latents", &latents)]
                .into_iter()
                .enumerate()
            {
                let at = 2 * g as u32 + s as u32;
                on(&pass, at, reading, stream)?;
                pass.group(at, g as u32)?;
                for decl in &lane.inputs {
                    let ch = match decl.name.as_str() {
                        "latents" => x,
                        "timestep" => &t,
                        "guidance" => &guidance_ch,
                        "context" => ctx,
                        "length" => len,
                        other => {
                            return Err(format!(
                                "`denoise` reads `{other}`, which this sampler does not bind"
                            ));
                        }
                    };
                    pass.input(at, &decl.name, ch)?;
                }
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
            pixels.put(intrinsics::output_rows(0, "pixels", rows));
        });
        pass.submit(&pipe)?;
        if let Some(trace) = &mut trace {
            trace.passes.push("vae.decode".into());
        }
        let picture = pixels.take_frames(width, height, 1, 24.0)?;
        pngs.push(picture.encode(ImageFormat::Png)?);
    }
    pipe.close();
    Ok((pngs, trace))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_ends_at_its_cue_or_in_one_stated_eos() {
        let eos = (None, Some(1));
        assert_eq!(wrapped(vec![7, 8], vec![], eos), [7, 8, 1]);
        assert_eq!(wrapped(vec![], vec![], eos), [1]);
        assert_eq!(wrapped(vec![7, 8], vec![], (None, None)), [7, 8]);
        assert_eq!(wrapped(vec![7, 8], vec![5, 6], eos), [7, 8, 5, 6]);
    }

    #[test]
    fn a_prompt_starts_with_one_stated_bos() {
        let bos = (Some(2), None);
        assert_eq!(wrapped(vec![7, 8], vec![], bos), [2, 7, 8]);
        assert_eq!(wrapped(vec![], vec![], bos), [2]);
        // A template that writes it already, and one that does not.
        assert_eq!(wrapped(vec![2, 7], vec![5], bos), [2, 7, 5]);
        assert_eq!(wrapped(vec![7], vec![5], bos), [2, 7, 5]);
        assert_eq!(wrapped(vec![7], vec![], (Some(2), Some(1))), [2, 7, 1]);
    }
}
