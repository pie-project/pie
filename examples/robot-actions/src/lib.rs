//! Robot actions: a robot's camera pictures, its state and a task in words
//! in, the next chunk of its actions out.
//!
//! A vision-language-action policy (`models/smolvla.poem`, `models/pi0.poem`)
//! reads the pictures and the task once (`reading = vlm`) into a working
//! set, frozen from then on; its action expert (`reading = action`) then
//! turns noise into actions past it, a pass a step along the flow. What the
//! two policies do otherwise their programs say: the state is an input of the
//! prefix's lane or of the actions', a `memory` lane beside the actions
//! carries what the prefix wrote out for them, and `meta.policy` states the
//! chunk, the steps, the pictures' side and whom an action's row reads.

use inferlet::eta::prelude::*;
use inferlet::media::{At, Filter, Frames, Image, Span};
use inferlet::model::{LaneDecl, lane_of, meta_value, role, switch};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// What the robot is to do.
    task: String,
    /// The attached pictures' names, a camera each, in the order the policy
    /// was trained on (`front,wrist`).
    cameras: String,
    /// The robot's state, as its sensors give it: `0.1,-0.4,...`.
    state: String,
    /// The attached statistics' name, a JSON object of what the policy was
    /// trained by: `state_mean`, `state_std`, `action_mean`, `action_std`.
    /// Without it the state goes in and the actions come out as they are.
    stats: String,
    /// Steps along the flow; the policy's own if 0.
    steps: u32,
    seed: u32,
    /// The attached starting noise's name (little-endian f32, a chunk of
    /// the policy's own width), in place of one drawn by the seed.
    noise: String,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            task: String::new(),
            cameras: "camera".into(),
            state: String::new(),
            stats: String::new(),
            steps: 0,
            seed: 0,
            noise: String::new(),
        }
    }
}

/// `meta.policy`.
#[derive(Deserialize)]
struct Policy {
    /// The actions of a chunk.
    chunk: u32,
    steps: u32,
    /// The task's tokens read, at most.
    task_tokens: usize,
    /// The side of the square a picture is set in, black around it.
    picture_side: u32,
    /// Whether the picture is centered there, else in the right lower corner.
    picture_centered: bool,
    /// Whether an action's row reads the whole chunk, else those before it.
    whole_chunk: bool,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Stats {
    state_mean: Vec<f32>,
    state_std: Vec<f32>,
    action_mean: Vec<f32>,
    action_std: Vec<f32>,
}

#[derive(Serialize)]
struct Output {
    /// An action a row, the first to be done first.
    actions: Vec<Vec<f32>>,
}

fn file(name: &str) -> Result<Vec<u8>> {
    inferlet::session::file(name)
        .map(|blob| blob.bytes())
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))
}

/// The camera picture `name`, shrunk or grown to fit the policy's square.
fn picture(name: &str, policy: &Policy) -> Result<Image> {
    let named = |why| format!("`{name}`: {why}");
    let blob = inferlet::session::file(name)
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?;
    let frames = Frames::decode(&blob).map_err(named)?;
    let side = policy.picture_side;
    let longest = frames.width().max(frames.height());
    let fit = |len: u32| (len * side / longest).max(1);
    let (w, h) = (fit(frames.width()), fit(frames.height()));
    let (mut left, mut top) = ((side - w) as i32, (side - h) as i32);
    if policy.picture_centered {
        (left, top) = (left / 2, top / 2);
    }
    let framed = frames
        .resize(w, h, Filter::BilinearNoAntialias)
        .and_then(|f| f.crop(-left, -top, side, side, (0, 0, 0)))
        .map_err(named)?;
    Image::from_frames(&framed).map_err(named)
}

fn width_of(lane: &LaneDecl, input: &str) -> Option<u32> {
    lane.inputs
        .iter()
        .find(|i| i.name == input)
        .map(|i| i.width)
}

/// `values` as `f(value, mean, std)`, where statistics are given.
fn scaled(
    values: &[f32],
    mean: &[f32],
    std: &[f32],
    f: fn(f32, f32, f32) -> f32,
) -> Result<Vec<f32>> {
    if mean.is_empty() {
        return Ok(values.to_vec());
    }
    if mean.len() != values.len() || std.len() != values.len() {
        return Err(format!(
            "stats: {} means and {} deviations for {} values",
            mean.len(),
            std.len(),
            values.len()
        ));
    }
    let by = mean.iter().zip(std);
    Ok(values
        .iter()
        .zip(by)
        .map(|(&v, (&m, &s))| f(v, m, s))
        .collect())
}

/// Binds the robot's state where `lane` reads it: its row, one of `rows`.
fn bind_state(pass: &ForwardPass, state: &Channel, row: u32, rows: u32) -> Result<()> {
    let is_state: Vec<f32> = (0..rows).map(|r| f32::from(u8::from(r == row))).collect();
    pass.input(0, "state", state)?;
    pass.input(0, "is_state", &Channel::from_shaped([rows, 1], is_state))
}

/// Which of its pass's `rows` rows each reads.
fn mask(rows: u32, reads: impl Fn(u32, u32) -> bool) -> Channel {
    let reads = &reads;
    let cells: Vec<bool> = (0..rows)
        .flat_map(|row| (0..rows).map(move |of| reads(row, of)))
        .collect();
    Channel::from_shaped([rows, rows], cells)
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let policy: Policy = serde_json::from_value(meta_value()?["policy"].take())
        .map_err(|_| "this model is no policy: it states no `meta.policy`".to_string())?;
    let stats: Stats = if input.stats.is_empty() {
        Stats::default()
    } else {
        serde_json::from_slice(&file(&input.stats)?).map_err(|e| format!("stats: {e}"))?
    };
    let vlm = lane_of(&[("reading", "vlm")])?;
    let expert = lane_of(&[("reading", "action")])?;
    let state_leads = width_of(&expert, "state").is_some();
    let state_width = (width_of(&vlm, "state").or(width_of(&expert, "state")))
        .ok_or("the model reads no `state`")?;
    let action_width = width_of(&expert, "actions").ok_or("the model reads no `actions`")?;

    // The state, padded with zeros to the policy's width.
    let state = (input.state.split(',').map(str::trim))
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().map_err(|_| format!("state: `{v}` is no number")))
        .collect::<Result<Vec<f32>>>()?;
    if state.is_empty() || state.len() > state_width as usize {
        return Err(format!(
            "a state of {} values, where the policy reads 1 to {state_width}",
            state.len()
        ));
    }
    let mut state = scaled(&state, &stats.state_mean, &stats.state_std, |v, m, s| {
        (v - m) / (s + 1e-8)
    })?;
    state.resize(state_width as usize, 0.0);
    let state = Channel::from(state);

    // The prefix: the pictures' runs, the task, its line's end, and the
    // state's row where the prefix reads it.
    let images = (input.cameras.split(','))
        .map(|name| picture(name.trim(), &policy))
        .collect::<Result<Vec<Image>>>()?;
    let mut tokens: Vec<i32> = Vec::new();
    let mut spans = Vec::new();
    for image in &images {
        spans.push(At {
            token_offset: tokens.len() as u32,
            span: Span::Image(image),
        });
        tokens.resize(tokens.len() + image.token_count() as usize, 0);
    }
    let line = format!("{}\n", input.task.trim_end_matches('\n'));
    let words = role("bos").into_iter().chain(model::encode(&line));
    tokens.extend(words.take(policy.task_tokens).map(|t| t as i32));
    if !state_leads {
        tokens.push(0);
    }
    let prefix = tokens.len() as u32;

    let steps = if input.steps == 0 {
        policy.steps
    } else {
        input.steps
    };
    // The starting noise: the caller's, else drawn as the prefix is read.
    let cells = policy.chunk * action_width;
    let given = if input.noise.is_empty() {
        None
    } else {
        let bytes = file(&input.noise)?;
        if bytes.len() != cells as usize * 4 {
            return Err(format!(
                "noise: {} bytes, where a chunk is {} x {action_width} f32",
                bytes.len(),
                policy.chunk
            ));
        }
        let values = bytes.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
        Some(values.collect::<Vec<f32>>())
    };
    let drawn = (given.is_none()).then(|| Channel::new([cells], dtype::f32));
    let seed = Channel::from([input.seed, 0]);

    let pipe = Pipeline::new();
    let set = WorkingSet::new();
    let read = ForwardPass::new();
    read.switch(0, "reading", "vlm")?;
    read.embed(&Channel::from(tokens), &Channel::from([0, prefix]))?;
    read.media(0, &spans)?;
    read.state(&[&set], StateGeometry::folding())?;
    // Pictures and words read each other, not the state, which reads all.
    if state_leads {
        read.mask(&mask(prefix, |_, _| true))?;
    } else {
        let last = prefix - 1;
        bind_state(&read, &state, last, prefix)?;
        read.mask(&mask(prefix, move |row, of| row == last || of != last))?;
    }
    let memory = switch("stream").map(|_| {
        let written = vlm.outputs.iter().find(|o| o.name == "kv");
        Channel::new([prefix, written.map_or(0, |o| o.width)], dtype::f32).queued()
    });
    read.epilogue(move || {
        if let Some(memory) = memory {
            memory.put(intrinsics::output_rows(0, "kv", prefix));
        }
        if let Some(drawn) = drawn {
            drawn.put(normal(seed.read(), [cells]));
        }
    });
    read.submit(&pipe).map_err(|e| format!("prefix: {e}"))?;

    // The flow: from noise at time 1 to the actions at 0, Euler's steps. The
    // chunk lies behind the state's row where the actions' lane reads it.
    let lead = u32::from(state_leads);
    let rows = lead + policy.chunk;
    let mut noise = vec![0f32; (lead * action_width) as usize];
    noise.extend(match (given, drawn) {
        (Some(given), _) => given,
        (None, Some(drawn)) => drawn.take_host::<Vec<f32>>().await?,
        (None, None) => unreachable!("drawn where none is given"),
    });
    let x = Channel::from_shaped([rows, action_width], noise);
    let act = ForwardPass::new();
    act.switch(0, "reading", "action")?;
    let mut indptr = vec![0, rows];
    let mut slots: Vec<u32> = (prefix..prefix + rows).collect();
    let mut reach = vec![prefix + rows];
    let own = WorkingSet::new();
    let mut sets = vec![&set];
    if let Some(memory) = &memory {
        act.switch(1, "reading", "action")?;
        act.switch(1, "stream", "memory")?;
        act.group(0, 0)?;
        act.group(1, 0)?;
        act.input(1, "vlm_kv", memory)?;
        indptr.push(rows + prefix);
        slots.extend(0..prefix);
        reach.push(prefix);
        sets.push(&own);
    }
    // No row here is a word, and every step writes the same slots anew: a
    // pass takes both, and puts them back for the next.
    let laid = slots.len() as u32;
    let words = Channel::from(vec![0i32; slots.len()]);
    act.embed(&words, &Channel::from(indptr))?;
    let same_slots = Channel::from(slots.clone());
    let slots = Channel::from(slots);
    act.state(
        &sets,
        StateGeometry {
            slots: Some(&slots),
            kv_len: Some(&Channel::from(reach)),
            ..StateGeometry::default()
        },
    )?;
    if policy.whole_chunk {
        act.mask(&mask(rows, move |row, of| row >= lead || of <= row))?;
    }
    if state_leads {
        bind_state(&act, &state, 0, rows)?;
    }
    let time = Channel::from([1f32]);
    let step = Channel::from([0u32]);
    let out = Channel::new([rows, action_width], dtype::f32).capacity(steps);
    act.input(0, "timestep", &time)?;
    act.input(0, "actions", &x)?;
    act.readout(&Channel::from((0..rows).collect::<Vec<u32>>()))?;
    act.epilogue(move || {
        let velocity = intrinsics::output_rows(0, "velocity", rows);
        let next = step.take() + 1u32;
        time.take();
        time.put(1f32 - cast(&next, dtype::f32) / steps as f32);
        step.put(&next);
        words.put(broadcast(0i32, [laid]));
        slots.put(same_slots.read());
        let chunk = x.take() - velocity / steps as f32;
        out.put(&chunk);
        x.put(&chunk);
    });
    for _ in 0..steps {
        act.submit(&pipe).map_err(|e| format!("actions: {e}"))?;
    }
    let mut chunk: Vec<f32> = Vec::new();
    for _ in 0..steps {
        chunk = out.take_host().await?;
    }
    pipe.close();

    let width = action_width as usize;
    let kept = if stats.action_mean.is_empty() {
        width
    } else {
        stats.action_mean.len().min(width)
    };
    let actions: Result<Vec<Vec<f32>>> = (chunk.chunks_exact(width).skip(lead as usize))
        .map(|row| {
            scaled(
                &row[..kept],
                &stats.action_mean,
                &stats.action_std,
                |v, m, s| v * s + m,
            )
        })
        .collect();
    Ok(Output { actions: actions? })
}
