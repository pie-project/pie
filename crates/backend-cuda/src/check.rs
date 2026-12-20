//! CUDA's loads for the check of the estimate (`engine::load::check`): a
//! served-shape load of a model laying every rung to four times its fire
//! top, whose rungs and estimate the check weighs, and loads on the shell
//! the check sizes for each kind of its fires, every rung to the shell's
//! rows (`Knobs::every_rung`); their fires replayed as serving runs them
//! or walked eagerly (`Knobs::walked`) and dissected node by node
//! ([`crate::dissect`]).

use std::path::{Path, PathBuf};

use engine::load::CheckFire;
use engine::load::check::{Bench, Dissection, Fired, Loaded, Run, Shell, Weighed};

use crate::tune::{Shape, load, patches};

/// The lanes a served CUDA load is asked (`pie serve`'s); its tokens are
/// left to the engine (its fire top on the card).
const SERVED_LANES: u32 = engine::load::CUDA_FIRE_LANES;

/// The context a served-shape load is asked: the most tokens one prompt
/// holds, so the fire top it weighs is the model's, not a short context's.
/// The server card's working-set context (`ChunkProfile::SERVER_CUDA`).
const SERVED_CONTEXT: u32 = poem_compiler::chunk::ChunkProfile::SERVER_CUDA.context;

/// The page a check's loads lay their cache in: a served load's.
const PAGE: u32 = engine::load::CUDA_PAGE_SIZE;

/// One model's check loads on GPU 0, under the profile the device resolves
/// with the user's profiles.
pub struct Check {
    artifact: PathBuf,
    deployment: String,
    profiles: Option<PathBuf>,
}

/// The check bench of `artifact` (its deployment named), the user's
/// profiles under `profiles`.
#[must_use]
pub fn bench(artifact: &Path, deployment: &str, profiles: Option<&Path>) -> Check {
    Check {
        artifact: artifact.to_path_buf(),
        deployment: deployment.to_owned(),
        profiles: profiles.map(Path::to_path_buf),
    }
}

impl Bench for Check {
    fn load(&mut self, run: Run, shell: Option<Shell>) -> Result<Box<dyn Loaded + '_>, String> {
        // The served shape: a slot a lane, each one long prompt's context.
        let (slots, context, every_rung) = match shell {
            None => (SERVED_LANES, SERVED_CONTEXT, crate::EveryRung::PastTop),
            Some(shell) => (shell.slots, shell.context, crate::EveryRung::To(shell.rows)),
        };
        let knobs = crate::Knobs {
            profiles: self.profiles.clone(),
            every_rung: Some(every_rung),
            walked: run == Run::Walked,
            ..crate::Knobs::default()
        };
        let (shell, trace) = load(&self.artifact, &self.deployment, knobs, |trace| {
            let mut budget = poem_compiler::Budget::new(SERVED_LANES, 0);
            budget.readouts_per_lane = poem_compiler::arena::readouts_per_lane(trace);
            Shape {
                // A slot a lane: a decode-shaped rung's check fires a lane
                // a slot.
                slots,
                budget,
                patches: patches(trace, SERVED_LANES),
                page_size: PAGE,
                context,
            }
        })?;
        Ok(Box::new(CheckLoad {
            shell,
            trace,
            drain_ns: None,
        }))
    }
}

/// One check load: its shell and the trace it serves.
struct CheckLoad {
    shell: crate::Shell,
    trace: poem_ir::Trace,
    /// A drained pair around nothing (ns), taken at the first dissection.
    drain_ns: Option<f64>,
}

impl CheckLoad {
    /// One fire as the estimate weighs a rung: its lanes each on a fresh
    /// slot of its own, each its tokens; its wall time to its landing (ns)
    /// and whether it replayed a recorded body.
    fn fire_once(&mut self, fire: CheckFire) -> Result<Fired, String> {
        let token = |i: u32| 100 + (i * 7919) % 5000;
        let prompts: Vec<Vec<u32>> = (0..fire.lanes)
            .map(|lane| {
                (0..fire.tokens_per_lane)
                    .map(|i| token(lane * fire.tokens_per_lane + i))
                    .collect()
            })
            .collect();
        for slot in 0..fire.lanes {
            self.shell.open(slot).map_err(|e| e.to_string())?;
        }
        let word = self
            .trace
            .facts
            .word(&poem::Request::new(fire.tokens_per_lane, false));
        let lanes: Vec<crate::Lane> = prompts
            .iter()
            .enumerate()
            .map(|(slot, tokens)| crate::Lane {
                slot: slot as u32,
                word,
                tokens,
            })
            .collect();
        let hits = self.shell.body_stats().tally.hits;
        let (landed, _) = self.shell.fire_landed(&lanes).map_err(|e| e.to_string())?;
        Ok(Fired {
            ns: landed.as_secs_f64() * 1e9,
            replayed: self.shell.body_stats().tally.hits > hits,
        })
    }
}

impl Loaded for CheckLoad {
    fn weighed(&self) -> Result<Weighed, String> {
        let weighed = self.shell.weighed().ok_or_else(|| {
            "this device has no rates in its profile to estimate by: run `pie-tune cuda --rates`"
                .to_string()
        })?;
        Ok(Weighed {
            model: engine::load::model_class(&self.trace).to_owned(),
            rungs: weighed.rungs.clone(),
            estimate: weighed.estimate.clone(),
            live: weighed.live,
            fire_top: weighed.fire_top,
            laid: self.shell.budget().max_tokens,
        })
    }

    fn fire(&mut self, fire: CheckFire) -> Result<Fired, String> {
        self.fire_once(fire)
    }

    fn dissect(&mut self, fire: CheckFire) -> Result<Dissection, String> {
        if !matches!(self.shell.mode(), crate::Graphs::Off) {
            return Err("a dissection walks its fire, and this load captures its fires".into());
        }
        let drain_ns = match self.drain_ns {
            Some(ns) => ns,
            None => {
                // A drained pair around nothing: what each node's drains
                // cost beside its work.
                crate::dissect::start();
                for _ in 0..64 {
                    crate::dissect::enter();
                    crate::dissect::left("empty");
                }
                let ns = crate::dissect::take()
                    .first()
                    .map_or(0.0, |&(_, ns, n)| ns as f64 / f64::from(n));
                self.drain_ns = Some(ns);
                ns
            }
        };
        crate::dissect::start();
        let fired = self.fire_once(fire);
        let ops = crate::dissect::take();
        let fired = fired?;
        Ok(Dissection {
            wall_ns: fired.ns,
            ops: ops
                .into_iter()
                .map(|(op, ns, n)| (op.to_owned(), ns as f64, n))
                .collect(),
            drain_ns,
        })
    }
}

/// Per-position summary emitted by [`teacher_forced_logits`].
#[derive(Debug, Clone)]
pub struct TeacherForcedStep {
    pub pos: usize,
    pub input_token: u32,
    pub phase: &'static str,
    pub vocab_size: usize,
    pub top1_id: u32,
    pub top1_logit: f32,
    pub top1_logprob: f32,
    pub next_token_id: Option<u32>,
    pub next_logit: Option<f32>,
    pub next_logprob: Option<f32>,
    pub logits_hash: u64,
    pub top_k: Vec<(u32, f32, f32)>,
}

/// Summarizes one vocabulary logit vector into exact f64-normalized logprobs,
/// top-k entries, target next-token logprob, and an FNV-1a 64-bit hash.
#[must_use]
pub fn summarize_logits(
    pos: usize,
    input_token: u32,
    phase: &'static str,
    logits: &[f32],
    next_token_id: Option<u32>,
    top_k: usize,
) -> TeacherForcedStep {
    let vocab_size = logits.len();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut max_logit = f32::NEG_INFINITY;
    let mut top1_id = 0u32;
    for (idx, &v) in logits.iter().enumerate() {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if v > max_logit || (idx == 0 && max_logit == f32::NEG_INFINITY) {
            max_logit = v;
            top1_id = idx as u32;
        }
    }
    let max_f64 = f64::from(max_logit);
    let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_f64).exp()).sum();
    let lse = max_f64 + sum_exp.ln();
    let logprob = |v: f32| (f64::from(v) - lse) as f32;

    let k = top_k.max(1).min(vocab_size);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (idx, &v) in logits.iter().enumerate() {
        if top.len() < k || v > top[k - 1].1 {
            let pos_ins = top.partition_point(|&(_, x)| x >= v);
            top.insert(pos_ins, (idx as u32, v));
            if top.len() > k {
                top.pop();
            }
        }
    }
    let top_k_out: Vec<(u32, f32, f32)> =
        top.into_iter().map(|(id, v)| (id, v, logprob(v))).collect();
    let (next_logit, next_logprob) = match next_token_id.and_then(|id| logits.get(id as usize)) {
        Some(&v) => (Some(v), Some(logprob(v))),
        None => (None, None),
    };
    TeacherForcedStep {
        pos,
        input_token,
        phase,
        vocab_size,
        top1_id,
        top1_logit: max_logit,
        top1_logprob: logprob(max_logit),
        next_token_id,
        next_logit,
        next_logprob,
        logits_hash: hash,
        top_k: top_k_out,
    }
}

/// Loads a plane-layout `.zt` model package on `ordinal`, runs prefill on
/// `tokens[..prefill]`, then teacher-forces `tokens[prefill..]` one token at a
/// time, returning per-position logits/logprobs summaries and optionally
/// writing contiguous little-endian `f32` logit rows to `dump_logits`.
#[allow(clippy::too_many_arguments)]
pub fn teacher_forced_logits(
    artifact: &Path,
    deployment: &str,
    tokens: &[u32],
    prefill: usize,
    top_k: usize,
    ordinal: i32,
    profiles: Option<&Path>,
    measure: bool,
    dump_logits: Option<&Path>,
) -> Result<Vec<TeacherForcedStep>, String> {
    use std::io::Write as _;

    if tokens.is_empty() {
        return Err("teacher_forced_logits requires at least one token".into());
    }
    let prefill = prefill.clamp(1, tokens.len());
    let row = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("no catalog row `{deployment}`"))?;
    let trace = row.trace(poem::Platform::Cuda);
    let source = ztensor::Source::open(artifact).map_err(|e| e.to_string())?;
    // Read as serving reads a canonical artifact: lowered for the platform,
    // so a joined param resolves to the legs the file stores.
    let served = row.program();
    let contract = served
        .program
        .import_own(
            &source,
            poem::Platform::Cuda,
            &served.knobs,
            &row.lowering(poem::Platform::Cuda),
            row.deploy.tp,
        )
        .map_err(|e| e.to_string())?;
    drop(source);
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect =
        crate::weights::prospect(&trace, &contract, artifact, target).map_err(|e| e.to_string())?;
    let residency = crate::experts::Plan::cut(&prospect.ranking);

    let context = (tokens.len() as u32).next_multiple_of(PAGE).max(256);
    let mut budget = poem_compiler::Budget::new(1, (prefill as u32).max(64));
    budget.readouts_per_lane = poem_compiler::arena::readouts_per_lane(&trace);
    let knobs = crate::Knobs {
        profiles: profiles.map(Path::to_path_buf),
        measuring: engine::rates::Measuring::of(measure),
        ..crate::Knobs::default()
    };
    let mut shell = crate::Shell::load(crate::Boot {
        voxels: None,
        trace: trace.clone(),
        contract: &contract,
        checkpoint: artifact,
        budget,
        patches: patches(&trace, 1),
        page_size: PAGE,
        context,
        slots: 1,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal,
        knobs,
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency,
        world: crate::World::default(),
        expert: crate::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .map_err(|e| e.to_string())?;

    let mut dump_file = match dump_logits {
        Some(path) => Some(
            std::fs::File::create(path)
                .map_err(|e| format!("create dump file `{}`: {e}", path.display()))?,
        ),
        None => None,
    };

    shell.open(0).map_err(|e| e.to_string())?;
    let pages: Vec<u32> = (0..(context / PAGE)).collect();
    let word = |rows: u32| trace.facts.word(&poem::Request::new(rows, false));

    let mut steps = Vec::with_capacity(tokens.len() - prefill + 1);

    let mut record = |pos: usize, phase: &'static str, logits: &[f32]| -> Result<(), String> {
        if let Some(file) = dump_file.as_mut() {
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for &v in logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            file.write_all(&bytes)
                .map_err(|e| format!("write logits dump: {e}"))?;
        }
        steps.push(summarize_logits(
            pos,
            tokens[pos],
            phase,
            logits,
            tokens.get(pos + 1).copied(),
            top_k,
        ));
        Ok(())
    };

    // 1. Prefill `tokens[..prefill]`.
    let pre_seated = [crate::Seated {
        pages: &pages,
        held: Some(0),
        ..crate::Seated::of(crate::Lane {
            slot: 0,
            word: word(prefill as u32),
            tokens: &tokens[..prefill],
        })
    }];
    let pre_out = shell
        .fire_rows(&pre_seated, &[engine::fire::Readout::Last])
        .map_err(|e| e.to_string())?;
    record(prefill - 1, "prefill", &pre_out[0])?;

    // 2. Teacher-forced single-token decode for each remaining token.
    for pos in prefill..tokens.len() {
        let dec_seated = [crate::Seated {
            pages: &pages,
            held: Some(pos as u32),
            ..crate::Seated::of(crate::Lane {
                slot: 0,
                word: word(1),
                tokens: &tokens[pos..pos + 1],
            })
        }];
        let dec_out = shell
            .fire_rows(&dec_seated, &[engine::fire::Readout::Last])
            .map_err(|e| e.to_string())?;
        record(pos, "decode", &dec_out[0])?;
    }

    Ok(steps)
}

#[cfg(test)]
mod teacher_forced_tests {
    use super::summarize_logits;

    #[test]
    fn summarize_logits_computes_exact_logprobs_and_top_k() {
        let logits = [0.0f32, 2.0, 1.0, -1.0];
        let step = summarize_logits(3, 42, "decode", &logits, Some(2), 2);
        assert_eq!(step.pos, 3);
        assert_eq!(step.input_token, 42);
        assert_eq!(step.phase, "decode");
        assert_eq!(step.vocab_size, 4);
        assert_eq!(step.top1_id, 1);
        assert!((step.top1_logit - 2.0).abs() < 1e-6);
        let lse = (0.0f64.exp() + 2.0f64.exp() + 1.0f64.exp() + (-1.0f64).exp()).ln();
        assert!((f64::from(step.top1_logprob) - (2.0 - lse)).abs() < 1e-5);
        assert_eq!(step.next_token_id, Some(2));
        assert!((f64::from(step.next_logprob.unwrap()) - (1.0 - lse)).abs() < 1e-5);
        assert_eq!(step.top_k.len(), 2);
        assert_eq!(step.top_k[0].0, 1);
        assert_eq!(step.top_k[1].0, 2);
    }
}
