//! The wafer program ([`ArtifactModel`]) on a thread of its own (the SDK wants every runtime
//! call on the thread that made the first runtime): the engine sends it jobs ([`Wafer`]) and
//! waits on their answers.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use crate::artifact::{self, ArtifactModel};
use crate::sdk::{Platform, Runtime, Sdk};
use crate::units::UnitModel;

type R<T> = std::result::Result<T, String>;

/// Time spent waiting on the wafer thread's launches, all fires together.
pub(crate) static MODEL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds its lifetime to [`MODEL_NS`].
struct Busy(Instant);

impl Busy {
    fn start() -> Busy {
        Busy(Instant::now())
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        let ns = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        MODEL_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Which logits a forward hands back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

/// A launch of a ring's seats ([`ArtifactModel::ring_launch`]), and whether its last pass's logits
/// are read.
pub struct Launch {
    pub first: Vec<u32>,
    pub pos: Vec<usize>,
    pub force: Vec<Vec<u32>>,
    pub passes: usize,
    pub logits: bool,
    /// The seats' KV windows in the pool from this launch on, where they change.
    pub windows: Option<Vec<(usize, usize)>>,
    /// Each seat's rows streamed ahead of the laps ([`crate::artifact::seat_rows`]; none: laps
    /// alone).
    pub stream: Vec<usize>,
    /// Each seat's draw where it is not the argmax: the wafer's Gumbel draw or its EtaVm's.
    pub draw: Vec<Option<Draw>>,
}

/// A seat's draw on the wafer other than the argmax.
#[derive(Clone, Debug, PartialEq)]
pub enum Draw {
    /// The head's VM lanes' Gumbel draw.
    Gumbel(Sample),
    /// The guest's whole pass in the EtaVm's sockets ([`Vm`]).
    Vm(Vm),
}

impl Draw {
    #[must_use]
    pub fn gumbel(&self) -> Option<Sample> {
        match self {
            Draw::Gumbel(s) => Some(*s),
            Draw::Vm(_) => None,
        }
    }
}

/// A seat's pass in the EtaVm: its placed program and its bank (the channels when the want was
/// made). The same draw while it is the same instance's program, its knobs unchanged: the
/// slots its passes store are the sockets' own from the run's start.
#[derive(Clone, Debug)]
pub struct Vm {
    pub instance: u64,
    pub placed: std::sync::Arc<crate::vm::image::Placed>,
    pub knobs: u64,
    pub bank: std::sync::Arc<crate::vm::image::Bank>,
    /// The seat's run does not go on from where its last stopped (a new lane, or its rows past
    /// that run's dropped): the bank is put again, the channels' as they are.
    pub fresh: bool,
}

impl PartialEq for Vm {
    fn eq(&self, other: &Vm) -> bool {
        self.instance == other.instance
            && std::sync::Arc::ptr_eq(&self.placed, &other.placed)
            && self.knobs == other.knobs
    }
}

/// A seat's Gumbel draw (`vm_lane.csl`'s GARG): row `r`'s token the argmax of logits `scale` plus
/// Gumbel noise keyed `(key, c0 + r)`, as eta-ir's `GumbelArgmax` draws it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub scale: f32,
    pub key: u32,
    /// The rng counter at row 0: row `r`'s is `c0 + r` (wrapping).
    pub c0: u32,
}

enum Job {
    /// Answered on the posted channel.
    Ring(Launch),
    /// Rows of Pie's lanes, each over its own pages (a unit program's: [`UnitModel::rows`]).
    Rows(Vec<crate::units::Row>),
    Forward {
        tokens: Vec<u32>,
        start: usize,
        which: Logits,
    },
    Greedy {
        tokens: Vec<u32>,
        start: usize,
        extra: usize,
        /// Answered on the posted channel, not waited for.
        posted: bool,
    },
}

/// The argmax after each row, and the logits rows asked for.
pub type Answer = R<(Vec<u32>, Vec<Vec<f32>>)>;

/// The model a wafer program serves: the decode template's, or a program of stream units.
enum Model {
    Artifact(Box<ArtifactModel>),
    Units(Box<UnitModel>),
}

impl Model {
    /// (positions, vocab, hidden)
    fn sizes(&self) -> (usize, usize, usize) {
        match self {
            Model::Artifact(m) => (m.positions, m.vocab, m.hidden),
            Model::Units(m) => (m.positions, m.vocab, 0),
        }
    }

    /// Rows over their own pages: each row's argmax, and the logits of those that ask.
    fn rows(&mut self, rows: &[crate::units::Row]) -> Answer {
        match self {
            Model::Artifact(_) => {
                Err("the decode template runs one sequence, not paged rows".into())
            }
            Model::Units(m) => {
                let got = m.rows(rows)?;
                let argmax = got.iter().map(|g| g.0).collect();
                Ok((argmax, got.into_iter().filter_map(|g| g.1).collect()))
            }
        }
    }

    /// Its paging: (lane slots a launch, pages a lane may hold, positions a page); none for the
    /// template's.
    fn paging(&self) -> Option<(usize, u32, u32)> {
        match self {
            Model::Artifact(_) => None,
            Model::Units(m) => m.pages().map(|(p, s)| (m.lanes(), p, s)),
        }
    }

    /// The seats of the template's ring and the passes a launch may run (1 seat: no ring).
    fn ring(&self) -> (usize, usize) {
        match self {
            Model::Artifact(m) => (m.seats(), m.cap),
            Model::Units(_) => (1, 0),
        }
    }

    /// The ring's shared KV pool: its positions and rows (none: a fixed window a seat).
    fn pool(&self) -> Option<(usize, usize)> {
        match self {
            Model::Artifact(m) => m.pool(),
            Model::Units(_) => None,
        }
    }

    fn launch(&mut self, l: &Launch) -> Answer {
        let m = match self {
            Model::Artifact(m) => m,
            Model::Units(_) => return Err("a unit program has no ring".into()),
        };
        if let Some(w) = &l.windows {
            m.windows(w)?;
        }
        let winners = m.ring_launch(&l.first, &l.pos, &l.force, l.passes, &l.stream, &l.draw)?;
        let logits = if l.logits {
            vec![m.logits()?]
        } else {
            Vec::new()
        };
        Ok((winners, logits))
    }

    /// A unit program's lane slots a launch; none for the template's.
    fn lanes(&self) -> Option<usize> {
        match self {
            Model::Artifact(_) => None,
            Model::Units(m) => Some(m.lanes()),
        }
    }

    fn counts(&self) -> (u64, u64) {
        match self {
            Model::Artifact(m) => (m.launches, m.steps),
            Model::Units(m) => (m.launches, m.steps),
        }
    }

    fn greedy(&mut self, tokens: &[u32], start: usize, extra: usize) -> R<Vec<u32>> {
        match self {
            Model::Artifact(m) => m.greedy(tokens, start, extra),
            Model::Units(m) => m.greedy(tokens, start, extra),
        }
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        start: usize,
        logits: bool,
    ) -> R<(Vec<u32>, Option<Vec<f32>>)> {
        match self {
            Model::Artifact(m) => m.forward(tokens, start, logits),
            Model::Units(m) => m.forward(tokens, start, logits),
        }
    }
}

/// What a posted answer landing tells.
type Wake = std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<dyn Fn() + Send + Sync>>>>;

/// A [`Model`] on its own thread.
pub struct Wafer {
    jobs: Option<mpsc::Sender<Job>>,
    answers: mpsc::Receiver<Answer>,
    /// Posted token loops' answers, in order.
    posted: mpsc::Receiver<Answer>,
    /// Told each posted answer as it lands ([`Wafer::on_posted`]).
    wake: Wake,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The KV positions the sequence may hold.
    pub positions: usize,
    pub vocab: usize,
    pub hidden: usize,
    /// The program's posted-loop length (its plan's `LOOP`).
    pub posted_loop: usize,
    /// A unit program's paging: (lane slots a launch, pages a lane may hold, positions a page).
    pub paging: Option<(usize, u32, u32)>,
    /// A unit program's lane slots a launch (its rows: Pie's lanes run together).
    pub lanes: Option<usize>,
    /// The program's seats and the passes a launch of them may run (1 seat: no ring).
    pub ring: (usize, usize),
    /// The ring's shared KV pool: its positions and rows (none: a fixed window a seat).
    pub pool: Option<(usize, usize)>,
    /// Whether the program runs the token loop (a template's WL build; a unit program's rows).
    pub token_loop: bool,
    /// The EtaVm's sockets' arenas (none: the program has none).
    pub eta: Option<crate::vm::image::Arena>,
}

impl Wafer {
    /// Loads the compiled `program` (its [`artifact`]) on `platform` through the SDK in
    /// `sdk_lib`, places `weights` and returns once the model answers; `vocab`: the trace's.
    pub fn open(
        program: PathBuf,
        platform: Platform,
        vocab: usize,
        weights: artifact::Weights,
        sdk_lib: PathBuf,
    ) -> R<Wafer> {
        let art = artifact::read(&program)?;
        let posted_loop = art.host.loop_len as usize;
        let token_loop = art.host.token_loop;
        let eta = crate::vm::image::Arena::of(&art.host);
        let w = Wafer::spawn(posted_loop, token_loop, move || {
            let sdk = Sdk::open_at(&sdk_lib).map_err(|e| e.to_string())?;
            let mut rt =
                Runtime::new(sdk, &program, platform, "WARNING").map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            rt.load();
            rt.run();
            tracing::info!(s = t0.elapsed().as_secs_f64(), "artifact: program loaded");
            let m = ArtifactModel::open(Box::new(rt), &weights, &art, vocab)?;
            Ok(Model::Artifact(Box::new(m)))
        });
        w.map(|mut w| {
            w.eta = eta;
            w
        })
    }

    /// A decode program of stream units ([`UnitModel`]): `program` its files, `link` its link, its
    /// statics made from `checkpoint` as `contract` lands it.
    #[allow(clippy::too_many_arguments)]
    pub fn open_units(
        program: PathBuf,
        link: PathBuf,
        platform: Platform,
        sdk_lib: PathBuf,
        trace: poem_ir::Trace,
        contract: checkpoint::contract::ModelContract,
        checkpoint: PathBuf,
        positions: usize,
    ) -> R<Wafer> {
        Wafer::spawn(0, true, move || {
            let reading = crate::reading::Reading::open(&program)?;
            let landed = crate::prepare::land(&trace, &contract, &checkpoint)?;
            let sdk = Sdk::open_at(&sdk_lib).map_err(|e| e.to_string())?;
            let mut rt =
                Runtime::new(sdk, &link, platform, "WARNING").map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            rt.load();
            rt.run();
            tracing::info!(s = t0.elapsed().as_secs_f64(), "units: program loaded");
            let of = |name: &str, count: usize| crate::prepare::plane(&landed, name, count);
            let m = UnitModel::open(Box::new(rt), reading, trace, &of, positions)?;
            Ok(Model::Units(Box::new(m)))
        })
    }

    /// The model `open` makes, on a thread of its own taking jobs.
    fn spawn(
        posted_loop: usize,
        token_loop: bool,
        open: impl FnOnce() -> R<Model> + Send + 'static,
    ) -> R<Wafer> {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (ans_tx, ans_rx) = mpsc::channel::<Answer>();
        let (post_tx, post_rx) = mpsc::channel::<Answer>();
        let wake: Wake = Wake::default();
        let woken = std::sync::Arc::clone(&wake);
        let (ready_tx, ready_rx) = mpsc::channel::<
            R<(
                (usize, usize, usize),
                Option<(usize, u32, u32)>,
                Option<usize>,
                (usize, usize),
                Option<(usize, usize)>,
            )>,
        >();
        let thread = std::thread::Builder::new()
            .name("spatial-wafer".into())
            .spawn(move || {
                let mut m = match open() {
                    Ok(m) => {
                        let _ = ready_tx.send(Ok((
                            m.sizes(),
                            m.paging(),
                            m.lanes(),
                            m.ring(),
                            m.pool(),
                        )));
                        m
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let mut idle_from = Instant::now();
                for job in job_rx {
                    let t0 = Instant::now();
                    let (answer, to) = match job {
                        Job::Greedy {
                            tokens,
                            start,
                            extra,
                            posted,
                        } => {
                            let a = m.greedy(&tokens, start, extra).map(|a| (a, Vec::new()));
                            let (rows, steps, pos) = (tokens.len(), extra + 1, start);
                            let idle_ms = (t0 - idle_from).as_secs_f64() * 1e3;
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            if posted {
                                tracing::info!(
                                    rows,
                                    steps,
                                    pos,
                                    idle_ms,
                                    ms,
                                    "spatial wafer: artifact token loop launch (posted)"
                                );
                                (a, &post_tx)
                            } else {
                                tracing::info!(
                                    rows,
                                    steps,
                                    pos,
                                    idle_ms,
                                    ms,
                                    "spatial wafer: artifact token loop launch"
                                );
                                (a, &ans_tx)
                            }
                        }
                        Job::Forward {
                            tokens,
                            start,
                            which,
                        } => (forward(&mut m, &tokens, start, which), &ans_tx),
                        Job::Ring(l) => {
                            let a = m.launch(&l);
                            tracing::info!(
                                passes = l.passes,
                                idle_ms = (t0 - idle_from).as_secs_f64() * 1e3,
                                ms = t0.elapsed().as_secs_f64() * 1e3,
                                "spatial wafer: ring launch"
                            );
                            (a, &post_tx)
                        }
                        Job::Rows(rows) => (m.rows(&rows), &ans_tx),
                    };
                    idle_from = Instant::now();
                    let (launches, steps) = m.counts();
                    tracing::info!(launches, steps, "spatial wafer: totals");
                    if to.send(answer).is_err() {
                        break;
                    }
                    if std::ptr::eq(to, &post_tx)
                        && let Some(wake) = woken.lock().unwrap().clone()
                    {
                        wake();
                    }
                }
            })
            .map_err(|e| format!("spawning the wafer thread: {e}"))?;
        let ((positions, vocab, hidden), paging, lanes, ring, pool) = ready_rx
            .recv()
            .map_err(|_| "the wafer thread died while loading".to_string())??;
        Ok(Wafer {
            jobs: Some(job_tx),
            answers: ans_rx,
            posted: post_rx,
            wake,
            thread: Some(thread),
            positions,
            vocab,
            hidden,
            posted_loop,
            paging,
            lanes,
            ring,
            pool,
            token_loop,
            eta: None,
        })
    }

    fn send(&self, job: Job) -> R<()> {
        self.jobs
            .as_ref()
            .ok_or("the wafer is closed")?
            .send(job)
            .map_err(|_| "the wafer thread went away".to_string())
    }

    fn answer(&self) -> Answer {
        self.answers
            .recv()
            .map_err(|_| "the wafer thread went away".to_string())?
    }

    /// The token loop: `tokens` at `start..`, then `extra` steps each fed the argmax before; the
    /// argmax after each row.
    pub fn greedy(&mut self, tokens: &[u32], start: usize, extra: usize) -> R<Vec<u32>> {
        let _busy = Busy::start();
        self.send(Job::Greedy {
            tokens: tokens.to_vec(),
            start,
            extra,
            posted: false,
        })?;
        self.answer().map(|(argmax, _)| argmax)
    }

    /// Posts a token loop: its answer comes from [`Wafer::take_posted`], in order.
    pub fn post_greedy(&mut self, tokens: &[u32], start: usize, extra: usize) -> R<()> {
        self.send(Job::Greedy {
            tokens: tokens.to_vec(),
            start,
            extra,
            posted: true,
        })
    }

    /// A posted loop's argmax after each row (as [`Wafer::greedy`]'s): waiting for it, or `None`
    /// if it has not landed.
    pub fn take_posted(&mut self, wait: bool) -> Option<R<Vec<u32>>> {
        self.take_answer(wait)
            .map(|got| got.map(|(argmax, _)| argmax))
    }

    /// `wake` told each posted answer as it lands.
    pub fn on_posted(&self, wake: std::sync::Arc<dyn Fn() + Send + Sync>) {
        *self.wake.lock().unwrap() = Some(wake);
    }

    /// Posts a launch of the ring's seats, answered by [`Wafer::take_answer`].
    pub fn post_ring(&mut self, launch: Launch) -> R<()> {
        self.send(Job::Ring(launch))
    }

    /// The next posted answer: waiting for it, or `None` if it has not landed.
    pub fn take_answer(&mut self, wait: bool) -> Option<Answer> {
        let got = if wait {
            let _busy = Busy::start();
            self.posted
                .recv()
                .map_err(|_| "the wafer thread went away".to_string())
        } else {
            match self.posted.try_recv() {
                Ok(a) => Ok(a),
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(_) => Err("the wafer thread went away".to_string()),
            }
        };
        Some(got.and_then(|a| a))
    }

    /// Rows of Pie's lanes over their own pages: each row's argmax, and the logits of those that
    /// ask, in order.
    pub fn rows(&mut self, rows: Vec<crate::units::Row>) -> Answer {
        let _busy = Busy::start();
        self.send(Job::Rows(rows))?;
        self.answer()
    }

    pub fn forward(&mut self, tokens: &[u32], start: usize, which: Logits) -> Answer {
        let _busy = Busy::start();
        self.send(Job::Forward {
            tokens: tokens.to_vec(),
            start,
            which,
        })?;
        self.answer()
    }
}

/// A forward on the wafer's thread: every row's logits a row at a time.
fn forward(m: &mut Model, tokens: &[u32], start: usize, which: Logits) -> Answer {
    match which {
        Logits::None => m
            .forward(tokens, start, false)
            .map(|(a, _)| (a, Vec::new())),
        Logits::Last => m
            .forward(tokens, start, true)
            .map(|(a, l)| (a, l.into_iter().collect())),
        Logits::All => {
            let (mut argmax, mut rows) = (Vec::new(), Vec::new());
            for (i, &t) in tokens.iter().enumerate() {
                let (a, l) = m.forward(&[t], start + i, true)?;
                argmax.extend(a);
                rows.extend(l);
            }
            Ok((argmax, rows))
        }
    }
}

impl Drop for Wafer {
    fn drop(&mut self) {
        // Closing the job channel ends the thread, which stops the program.
        self.jobs = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
