//! Block diffusion: an answer written a canvas of rows at a time. A canvas
//! opens on uniform noise and is denoised in place, every row reading every
//! other: each step samples it whole, keeps the rows whose entropies sum
//! under a bound, and noises the rest again, until two steps in a row agree
//! and are sure, or the steps run out. The last step's likeliest tokens are
//! the block; read causally, they are the prefix of the next.
//!
//! The model is one switch `mode`, `encode` or `denoise`, whose `denoise`
//! rows read the step before's distribution, its likeliest tokens and their
//! weights, as `self_cond_ids` and `self_cond_weights`. How a release
//! denoises is its meta's `canvas` ([`Canvas`]).

use super::{Sampling, prompt_fits};
use crate::eta::diffusion::prelude::*;
use crate::{media, model};
use serde::Deserialize;

/// How a canvas is denoised, as a model's `meta.canvas` states its release
/// does.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Canvas {
    pub rows: u32,
    /// The most steps one takes.
    pub steps: u32,
    /// The temperature falls from the first to the second.
    pub temperature: (f32, f32),
    pub entropy_bound: f32,
    /// The mean entropy under which a canvas that no longer moves is done.
    pub confidence: f32,
}

impl Canvas {
    /// The bound model's; none where it writes no canvas.
    ///
    /// # Errors
    ///
    /// Its meta states one that does not read.
    pub fn of_model() -> Result<Option<Self>> {
        let meta = crate::meta::meta_value()?;
        let Some(stated) = meta.get("canvas") else {
            return Ok(None);
        };
        Self::deserialize(stated)
            .map(Some)
            .map_err(|why| format!("the model's `meta.canvas` does not read: {why}"))
    }
}

/// The likeliest tokens of a row a cut draw is taken among, at most: a row
/// flat enough for its cut to keep more is all but never one a step accepts.
const AMONG: u32 = 1024;

/// What a step carries to the next beside its canvas.
struct Carried {
    /// The step's number.
    step: Tensor,
    rng: Tensor,
    /// The last step's likeliest tokens.
    before: Tensor,
}

/// What a step makes.
struct Denoised {
    canvas: Tensor,
    carried: Carried,
    read_on: ReadOn,
    /// Its one word to the host: its likeliest tokens, and whether the canvas
    /// is done.
    word: Tensor,
}

/// What the next step reads of a step's rows: their likeliest tokens, and
/// their weights.
struct ReadOn {
    ids: Tensor,
    weights: Tensor,
}

/// What a draw is cut by.
#[derive(Default)]
struct Cuts {
    ranks: Option<Tensor>,
    mass: Option<Tensor>,
    floor: Option<Tensor>,
}

/// What rows of a step's scores say.
struct Judged {
    /// Each row's largest score, and the sum of `e^(x - largest)`.
    most: Tensor,
    mass: Tensor,
    entropy: Tensor,
}

/// `x` down `rows` rows, `to` columns wide.
fn wide(x: &Tensor, rows: u32, to: u32) -> Tensor {
    broadcast(reshape(x, [rows, 1]), [rows, to])
}

/// `rows` rows of scores `x`, at the temperature they are judged at.
fn judged(x: &Tensor, rows: u32) -> Judged {
    let vocab = x.shape().dims()[1];
    // The entropy off the scores alone, `H = log Z + m - Σ x·e^(x-m) / Z`, so
    // no plane of probabilities stands beside them.
    let most = reduce_max(x);
    let below = x - &wide(&most, rows, vocab);
    // (each token's probability over its row's largest)
    let e = exp(&below);
    let mass = reduce_sum(&e);
    let entropy = &log(&mass) - &(&reduce_sum(&below * &e) / &mass);
    Judged {
        most,
        mass,
        entropy,
    }
}

/// What the next step reads of `rows` rows judged `its`: their likeliest
/// tokens `ids`, scored `top`.
fn read_on((top, ids): &(Tensor, Tensor), its: &Judged, rows: u32) -> ReadOn {
    let taps = top.shape().dims()[1];
    ReadOn {
        ids: cast(ids, dtype::i32),
        weights: &exp(top - &wide(&its.most, rows, taps)) / &wide(&its.mass, rows, taps),
    }
}

/// The first `to` columns of `x`, `rows` rows of `from`.
fn first(x: &Tensor, rows: u32, from: u32, to: u32) -> Tensor {
    let at = iota(rows * to);
    let at = &(&(&at / to) * from) + &(&at % to);
    reshape(gather(reshape(x, [rows * from]), at), [rows, to])
}

/// A token a row, drawn at `scale` times its scores among its likeliest
/// `ids`, scored `top`, less those `cuts` leaves out.
fn cut_draw(
    (top, ids): &(Tensor, Tensor),
    its: &Judged,
    cuts: &Cuts,
    scale: f32,
    rows: u32,
    r: &Tensor,
) -> Tensor {
    let among = top.shape().dims()[1];
    let e = exp(top - &wide(&its.most, rows, among));
    let rank = broadcast(reshape(iota(among), [1, among]), [rows, among]);
    // What is likelier than a token holds less than the cut's mass.
    let likelier = &cumsum(&e) - &e;
    let keep = [
        cuts.floor.as_ref().map(|c| ge(&e, c)),
        cuts.ranks.as_ref().map(|c| lt(&rank, c)),
        (cuts.mass.as_ref()).map(|c| lt(&likelier, wide(&(&its.mass * c), rows, among))),
    ];
    let keep = keep.into_iter().flatten().reduce(|a, b| and(&a, &b));
    let keep = keep.expect("a cut draw is cut by one");
    let at = gumbel_argmax(top, &keep, scale, r);
    gather_row(cast(ids, dtype::i32), at)
}

/// A step over `rows` rows of the output `logits`. `temperature` is the
/// draw's, where one is stated: it falls as the schedule does, by which a
/// step is judged whatever the draw is; at 0 each token is its row's
/// likeliest.
fn denoise(
    canvas: Canvas,
    temperature: Option<f32>,
    (rows, taps): (u32, u32),
    held: &Carried,
    cuts: &Cuts,
) -> Denoised {
    let (first_t, last) = canvas.temperature;
    let remaining = cast(&(canvas.steps - &held.step), dtype::f32);
    let t = reshape(
        &(&(&remaining / (canvas.steps as f32)) * (first_t - last)) + last,
        [],
    );
    let drawn = temperature.map(|stated| &t * (stated / first_t));
    let greedy = temperature.is_some_and(|stated| stated <= 0.0);
    // (read past what it is scaled by: an engine streams a row through both)
    let logits = &intrinsics::output(0, "logits");
    let vocab = logits.shape().dims()[1];
    let r = &held.rng;
    let cut = cuts.ranks.is_some() || cuts.mass.is_some() || cuts.floor.is_some();
    let ends = |entropy: &Tensor, argmax: &Tensor, sampled: &Tensor| {
        let accept = entropy_bound_accept(entropy, canvas.entropy_bound);
        let r_noise = r + iota(2);
        let fresh = cast(&rng(&r_noise, [rows]) * (vocab as f32), dtype::i32);
        let next = select(&accept, sampled, &fresh);
        let done = stable_and_confident(argmax, &held.before, entropy, canvas.confidence);
        (next, &r_noise + iota(2), done)
    };
    // Whole, and the likeliest tokens last of all: an engine that streams the
    // scores then lays none of them.
    let x = logits / &t;
    let its = judged(&x, rows);
    let (argmax, (next, rng, done), read_on) = if cut && !greedy {
        let argmax = reduce_argmax(&x);
        let among = AMONG.min(vocab).max(taps);
        let likeliest = top_k(&x, among);
        let scale = temperature.map_or(1.0, |stated| first_t / stated);
        let sampled = cut_draw(&likeliest, &its, cuts, scale, rows, r);
        let ends = ends(&its.entropy, &argmax, &sampled);
        let of = |x: &Tensor| first(x, rows, among, taps);
        let on = read_on(&(of(&likeliest.0), of(&likeliest.1)), &its, rows);
        (argmax, ends, on)
    } else {
        let sampled = match &drawn {
            _ if greedy => None,
            Some(drawn) => Some(gumbel_max(&(logits / drawn), r)),
            None => Some(gumbel_max(&x, r)),
        };
        let argmax = reduce_argmax(&x);
        let ends = ends(&its.entropy, &argmax, sampled.as_ref().unwrap_or(&argmax));
        (argmax, ends, read_on(&top_k(&x, taps), &its, rows))
    };
    let said = scatter_set(
        broadcast(0f32, [rows + 1]),
        iota(rows),
        cast(&argmax, dtype::f32),
    );
    let done = cast(reshape(&done, [1]), dtype::f32);
    Denoised {
        canvas: next,
        carried: Carried {
            step: &held.step + 1u32,
            rng,
            before: argmax,
        },
        read_on,
        word: scatter_set(&said, &(&iota(1) + rows), done),
    }
}

/// An answer in progress: the prompt read, and the canvases written so far.
pub struct Canvases {
    pipe: Pipeline,
    ws: WorkingSet,
    canvas: Canvas,
    /// The likeliest tokens of a step the next reads, a row.
    taps: u32,
    /// The draw's temperature, where the request states one.
    temperature: Option<f32>,
    /// Its seed, and what a row's draw is cut by.
    sampling: Sampling,
    /// The rows read causally: the prompt and the blocks before.
    read: u32,
    block: u32,
    /// The last block, not read yet.
    written: Vec<i32>,
    /// Tokens this answer may still hold.
    left: usize,
}

/// Reads the prompt on `pipe`, `images` where `at` says they stand in it,
/// for an answer of at most `budget` tokens.
///
/// # Errors
///
/// The prompt does not fit a sequence, or the model denoises no canvas.
pub fn canvas_prefill(
    pipe: Pipeline,
    tokens: &[u32],
    (images, at): (&[media::Picture], &[u32]),
    ends: &[u32],
    (canvas, temperature): (Canvas, Option<f32>),
    sampling: Sampling,
    budget: usize,
) -> Result<Canvases> {
    if tokens.is_empty() {
        return Err("a prefill needs at least one token".into());
    }
    prompt_fits(tokens.len())?;
    let lane = model::lane_of(&[("mode", "denoise")])?;
    let taps = (lane.inputs.iter())
        .find(|input| input.name == "self_cond_ids")
        .ok_or("the denoise lane reads no `self_cond_ids`")?
        .width;
    let mut run = Canvases {
        pipe,
        ws: WorkingSet::shared(ShareScope::Tenant)?,
        canvas,
        taps,
        temperature,
        sampling,
        read: 0,
        block: 0,
        written: Vec::new(),
        left: budget,
    };
    let spans: Vec<media::At> = (images.iter().zip(at))
        .map(|(picture, &at)| media::At {
            token_offset: at,
            span: picture.span(),
        })
        .collect();
    let tokens: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    read(&mut run, &tokens, &spans, ends)?;
    Ok(run)
}

/// `tokens` read causally into the set, past those it holds.
fn read(run: &mut Canvases, tokens: &[i32], spans: &[media::At], ends: &[u32]) -> Result<()> {
    let len = tokens.len() as u32;
    let base = run.read;
    let toks = Channel::from(tokens);
    let indptr = Channel::from([0u32, len]);
    // Stated, not appended: a block takes the place of its canvas.
    let slots = Channel::from_iter(base..base + len);
    let fwd = ForwardPass::new();
    fwd.release_on_drop();
    fwd.embed(&toks, &indptr)?;
    if !spans.is_empty() {
        fwd.media(0, spans)?;
    }
    fwd.state(
        &[&run.ws],
        StateGeometry {
            slots: Some(&slots),
            ..StateGeometry::folding()
        },
    )?;
    fwd.checkpoints(ends)?;
    // A fire with nothing to draw still runs a stage.
    let done = Channel::new([1], dtype::u32);
    fwd.epilogue(move || done.put(iota(1)));
    fwd.submit(&run.pipe).context("prefill submit")?;
    run.read += len;
    Ok(())
}

/// The next block's tokens, a canvas denoised; none where the answer has all
/// it may hold, or its sequence is full.
pub async fn canvas_take(run: &mut Canvases) -> Result<Option<Vec<u32>>> {
    let written = std::mem::take(&mut run.written);
    let room = match model::max_sequence_tokens() {
        0 => u32::MAX,
        most => most.saturating_sub(run.read + written.len() as u32),
    };
    let rows = run.canvas.rows.min(room);
    if run.left == 0 || rows == 0 {
        run.pipe.close();
        return Ok(None);
    }
    if !written.is_empty() {
        read(run, &written, &[], &[])?;
    }
    run.written = denoised(run, rows).await?;
    run.block += 1;
    let kept = run.left.min(rows as usize);
    run.left -= kept;
    Ok(Some(
        run.written[..kept].iter().map(|&id| id as u32).collect(),
    ))
}

/// The answer ended: nothing past the block just taken is written.
pub fn canvas_stop(run: &mut Canvases) {
    run.pipe.close();
}

/// Uniform tokens for a fresh canvas: xorshift32.
fn noise(seed: u32, rows: u32, vocab: u32) -> Vec<i32> {
    let mut x = seed | 1;
    (0..rows)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % vocab) as i32
        })
        .collect()
}

/// A canvas of `rows` past those read, denoised: its likeliest tokens at the
/// last step.
async fn denoised(run: &mut Canvases, rows: u32) -> Result<Vec<i32>> {
    let vocab = model::output_vocab_size();
    let Sampling {
        top_p,
        top_k: ranks,
        min_p,
        ..
    } = run.sampling;
    // (at 0 nothing is drawn, and a canvas opens on one noise)
    let seed = match run.temperature {
        Some(stated) if stated <= 0.0 => 0,
        _ => run.sampling.seed,
    };
    let seed = seed ^ run.block.wrapping_mul(0x9e37_79b9);
    let taps = run.taps;

    let indptr = Channel::from([0u32, rows]);
    let slots = Channel::from_iter(run.read..run.read + rows);
    let readout = Channel::from_iter(0..rows);
    let cells = (rows * taps) as usize;
    // Carried on the device from step to step: the step's number, the noise,
    // the last step's likeliest tokens (none at first), and what the next
    // reads of this one's distribution (nothing at first).
    let toks = Channel::from(noise(seed, rows, vocab));
    let step = Channel::from([0u32]);
    let rng_state = Channel::from([seed, 0]);
    let before = Channel::from(vec![-1i32; rows as usize]);
    let ids = Channel::from_shaped([rows, taps], vec![0i32; cells]);
    let weights = Channel::from_shaped([rows, taps], vec![0f32; cells]);
    // What a draw is cut by, where it is: read, never taken.
    let ranks = (ranks > 0).then(|| Channel::from([ranks]));
    let mass = (top_p < 1.0).then(|| Channel::from([top_p]));
    let floor = (min_p > 0.0).then(|| Channel::from([min_p]));
    let word = Channel::new([rows + 1], dtype::f32);

    let fwd = ForwardPass::new();
    fwd.release_on_drop();
    // Every step writes the same slots again.
    fwd.retractable()?;
    fwd.switch(0, "mode", "denoise")?;
    fwd.embed(&toks, &indptr)?;
    fwd.state(
        &[&run.ws],
        StateGeometry {
            slots: Some(&slots),
            ..StateGeometry::default()
        },
    )?;
    fwd.readout(&readout)?;
    fwd.input(0, "self_cond_ids", &ids)?;
    fwd.input(0, "self_cond_weights", &weights)?;
    let (canvas, temperature) = (run.canvas, run.temperature);
    fwd.epilogue(move || {
        slots.put(slots.take());
        let knob = |c: &Option<Channel>| c.as_ref().map(|c| reshape(c.read(), []));
        let its = denoise(
            canvas,
            temperature,
            (rows, taps),
            &Carried {
                step: step.take(),
                rng: rng_state.take(),
                before: before.take(),
            },
            &Cuts {
                ranks: knob(&ranks),
                mass: knob(&mass),
                floor: knob(&floor),
            },
        );
        toks.put(&its.canvas);
        step.put(&its.carried.step);
        rng_state.put(&its.carried.rng);
        before.put(&its.carried.before);
        let _ = ids.take();
        let _ = weights.take();
        ids.put(&its.read_on.ids);
        weights.put(&its.read_on.weights);
        word.put(&its.word);
    });

    let mut said = Vec::new();
    for _ in 0..canvas.steps {
        fwd.submit(&run.pipe).context("denoise submit")?;
        // (a token's id rides as an exact f32: a vocabulary is under 2^24)
        said = word.take_host::<Vec<f32>>().await?;
        if said[rows as usize] != 0.0 {
            break;
        }
    }
    said.truncate(rows as usize);
    Ok(said.into_iter().map(|id| id as i32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: u32 = 6;
    const VOCAB: u32 = 64;
    const TAPS: u32 = 5;

    /// What a step over scores drawn once makes, by the host interpreter, bit
    /// for bit: its canvas, its word to the host, and what the next reads of
    /// it; its noise from `seed`, its draw at `temperature`, cut to the `cut`
    /// likeliest tokens where one is given, and by a top-p that keeps them.
    fn made(temperature: Option<f32>, seed: u32, cut: Option<u32>) -> [Vec<u32>; 4] {
        use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
        use eta_dsl::eta::registry::{Axis, EngineCaps, OutputDecl};
        use eta_dsl::eta::validate::bind;
        use eta_dsl::prelude::*;
        let canvas = Canvas {
            rows: ROWS,
            steps: 48,
            temperature: (0.8, 0.4),
            entropy_bound: 4.0,
            confidence: 0.005,
        };
        let leak = |c: Channel| -> &'static Channel { Box::leak(Box::new(c)) };
        let at: Vec<u32> = (0..ROWS).collect();
        let toks = leak(Channel::new([ROWS], dtype::i32));
        let indptr = leak(Channel::from([0u32, ROWS]));
        let readout = leak(Channel::from(at.clone()));
        let out = [
            leak(Channel::new([ROWS], dtype::i32)),
            leak(Channel::new([ROWS + 1], dtype::f32)),
            leak(Channel::new([ROWS, TAPS], dtype::i32)),
            leak(Channel::new([ROWS, TAPS], dtype::f32)),
        ];
        toks.put(vec![0i32; ROWS as usize]);
        let decl = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: VOCAB,
            dtype: dtype::f32,
            layers: 0,
            readout: true,
        };
        let mut b = Builder::new(VOCAB, 4);
        b.outputs(vec![vec![decl.clone()]]);
        b.bind_port(Port::EmbedTokens, toks);
        b.bind_port(Port::EmbedIndptr, indptr);
        b.bind_port(Port::Readout, readout);
        b.stage(Stage::Epilogue, move || {
            toks.put(toks.take());
            let its = denoise(
                canvas,
                temperature,
                (ROWS, TAPS),
                &Carried {
                    step: Tensor::constant([3u32]),
                    rng: &iota(2) + seed,
                    before: Tensor::constant(vec![-1i32; ROWS as usize]),
                },
                &Cuts {
                    ranks: cut.map(Tensor::constant),
                    mass: cut.map(|_| Tensor::constant(0.9f32)),
                    floor: None,
                },
            );
            let made = [
                &its.canvas,
                &its.word,
                &its.read_on.ids,
                &its.read_on.weights,
            ];
            for (out, made) in out.into_iter().zip(made) {
                out.put(made);
            }
        });
        out.iter().for_each(|out| out.note_host_take());
        let traced = b.build().expect("the epilogue traces");
        let lanes = vec![vec![decl]];
        let bound = bind(traced.container().clone(), lanes, EngineCaps::default());
        let bound = bound.expect("the trace binds");
        let order = traced.channel_order();
        let place = |ch: &Channel| order.iter().position(|&gid| gid == ch.gid()).unwrap() as u32;
        let seeds = [
            (place(toks), Value::I32(vec![0; ROWS as usize])),
            (place(indptr), Value::U32(vec![0, ROWS])),
            (place(readout), Value::U32(at)),
        ];
        let mut instance = Instance::new(&bound, &seeds).expect("the trace instantiates");
        let scores = (0..ROWS * VOCAB).map(|at| at.wrapping_mul(2_654_435_761) >> 20);
        let scores = scores.map(|drawn| drawn as f32 / 800.0).collect();
        let inputs = PassInputs {
            outputs: vec![("logits".into(), 0, Value::F32(scores))],
        };
        (instance.step(&bound, &inputs, &mut NoKernels)).expect("a step runs");
        out.map(
            |out| match instance.host_take(&bound, place(out)).unwrap() {
                Value::I32(made) => made.iter().map(|&x| x as u32).collect(),
                Value::F32(made) => made.iter().map(|x| x.to_bits()).collect(),
                other => panic!("{other:?}"),
            },
        )
    }

    #[test]
    fn a_draw_cut_to_one_token_is_the_likeliest() {
        let (cut, cold) = (made(None, 7, Some(1)), made(Some(0.0), 7, None));
        assert_eq!(cut, cold);
        let (cut, whole) = (made(None, 7, Some(9)), made(None, 7, None));
        assert_eq!(cut[1..], whole[1..], "a cut is the draw's alone");
    }

    #[test]
    fn a_step_at_0_is_judged_as_the_release_s_and_draws_nothing() {
        let (cold, released) = (made(Some(0.0), 7, None), made(None, 7, None));
        assert_eq!(cold[1..], released[1..]);
        assert_ne!(cold[0], released[0], "the release's draws");
        assert_eq!(cold, made(Some(0.0), 7, Some(9)), "no cut is asked");
    }
}
