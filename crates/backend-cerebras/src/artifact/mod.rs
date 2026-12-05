//! The wafer program in process ([`ArtifactModel`]): tokens at positions, a launch of S passes,
//! the token loop's out-token ring. The program is an [`Artifact`] (`wafer-compile link`'s
//! `artifact/`); the weights are the checkpoint's cut for its plan ([`Weights`]). It keeps one
//! sequence's state on the wafer; a pass at position 0 starts a new one, and a run that starts
//! behind the tokens the host has seen replays from 0.

pub mod place;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::kernels_cerebras::compile::artifact::Artifact;
use crate::kernels_cerebras::compile::emit::host::{HostLayout, SeatsHost};
use crate::kernels_cerebras::compile::floor;
use crate::kernels_cerebras::compile::npy::Npy;

use crate::device::Device;
use crate::sdk::Rect;
use crate::wafer;

type R<T> = std::result::Result<T, String>;

/// The artifact's directory in a compiled program.
pub const ARTIFACT: &str = "artifact";

/// Where a cut's tiles are, and their file prefix (`<dir>` or `<dir>:<prefix>`).
#[derive(Clone, Debug)]
pub struct Weights {
    pub prep: PathBuf,
    pub prefix: String,
}

impl Weights {
    pub fn parse(v: &str) -> R<Weights> {
        let (prep, prefix) = v.split_once(':').unwrap_or((v, ""));
        if prefix.contains(':') {
            return Err(format!("weights {v}: <dir>:<prefix>"));
        }
        Ok(Weights {
            prep: PathBuf::from(prep),
            prefix: prefix.to_string(),
        })
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.prep.join(format!("{}{name}", self.prefix))
    }

    pub fn npy(&self, name: &str) -> R<Npy> {
        Npy::open(&self.file(&format!("{name}.npy")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.file(&format!("{name}.npy")).exists()
    }
}

/// The artifact of the compiled program at `program`.
pub fn read(program: &Path) -> R<Artifact> {
    let dir = program.join(ARTIFACT);
    if !dir.join("program.json").exists() {
        return Err(format!(
            "{}: no artifact (wafer-compile build --plan <plan.json> --out <dir>, then wafer-compile link --build <dir>)",
            dir.display()
        ));
    }
    Artifact::read(&dir)
}

/// The wafer program on a loaded program. Everything program-specific comes from its
/// [`HostLayout`]; nothing here names a family.
pub struct ArtifactModel {
    pub dev: Box<dyn Device>,
    pub vocab: usize,
    pub hidden: usize,
    /// Passes a launch can run (the head control root's ring).
    pub cap: usize,
    pub positions: usize,
    /// Tokens the wafer has taken, from position 0.
    pub fed: Vec<u32>,
    pub launches: u64,
    pub steps: u64,
    /// Host time by part of a launch, all launches together (embedding row, `put`s, `compute`, the
    /// ring's read), ns.
    pub host_ns: [u64; 4],
    hl: HostLayout,
    /// Every CX row's x offset in the placed hidden vector ([`HostLayout::x_offsets`]).
    x_off: Vec<usize>,
    embed: Embed,
    eps: f32,
    /// `lgt`'s prescale (the plan's: the band head's 2^15 logits; 1 without one).
    lgt_scale: f32,
    /// A ring's seats' KV windows in its shared pool: (first position, positions); empty: fixed
    /// windows or one seat.
    wins: Vec<(usize, usize)>,
    /// The wafer holds `wins`' first positions (`sbase`).
    wins_put: bool,
    /// A ring's `spos` as the wafer holds it after the last launch (none: not known).
    spos: Option<Vec<u32>>,
    /// A ring's first-lap tokens whose x and per-layer inputs the wafer holds (`xs`, `pls`), and
    /// its `force` words (none: not known).
    kept: Option<Vec<u32>>,
    force: Option<Vec<u32>>,
    /// A ring's per-layer-input files by storage column (`pt<store>_<n>`).
    ple: Vec<Vec<Rows>>,
    /// The head's VM lanes draw by a seat's [`wafer::Sample`] (their `vseat` not all greedy), and
    /// they hold the head's constants (`vhead`).
    sampling: bool,
    vhead_put: bool,
    /// The draw words last put (`vseat`, `vscale`, `vkey`, `vsum`): put again only changed.
    draw_put: [Vec<u32>; 4],
    /// (debug) the last `vctr` put
    draw_ctr: Vec<u32>,
    /// What the EtaVm's sockets hold.
    eta: EtaPut,
}

/// The EtaVm's sockets' words last put: `emeta`, the seats' programs (`vcode`, `vrtab`,
/// `vprog`), and the draw each seat's bank was put for (its stores the sockets' since).
#[derive(Default)]
struct EtaPut {
    meta: bool,
    prog: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
    /// The programs `vcode` holds, in order (kept there while the seats' fit beside them).
    resident: Vec<std::sync::Arc<crate::vm::image::Placed>>,
    bank: Vec<Option<wafer::Vm>>,
}

/// Where a token's embedding row comes from: the head's tiles (`hemb`), the tied head's weight
/// tiles (`hw<half>`, f16 `[row][column][dims][VR]`, rounded to bf16 as the loop rounds them),
/// else the embedding table `embed` (bf16 [V][H]).
enum Embed {
    Tiles { hemb: Rows, words: u32 },
    Tied(Vec<Rows>),
    Table(Rows),
}

/// A `.npy` the host reads a token's row from at every launch, through a map of the file (a
/// head's tiles hold the row as one slice a head PE), by `pread` where it can't be mapped.
struct Rows {
    npy: Npy,
    map: Option<ztensor::Store>,
}

impl Rows {
    fn open(npy: Npy, path: &Path) -> Rows {
        let map = ztensor::Store::map(path, "npy")
            .ok()
            .filter(|m| m.bytes().is_some());
        if let Some(m) = &map {
            // the tiles were just placed from this file: prefetch keeps the first launches' reads
            // off disk
            let _ = m.prefetch(0, m.len());
        }
        Rows { npy, map }
    }

    /// Elements `at .. at + n` (flat C order), one a word, as [`Npy::words`].
    fn words(&self, at: usize, n: usize, out: &mut Vec<u32>) -> R<()> {
        let Some(bytes) = self.map.as_ref().and_then(|m| m.bytes()) else {
            return self.npy.words(at, n, out);
        };
        let elem = self.npy.elem;
        let from = self.npy.data_offset() as usize + at * elem;
        let b = bytes
            .get(from..from + n * elem)
            .ok_or_else(|| format!("embedding row {at}+{n} past the file"))?;
        if elem == 2 {
            out.extend(
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c) as u32),
            );
        } else {
            out.extend(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
        }
        Ok(())
    }
}

/// A ring's pool split evenly over its seats, each window from a multiple of the rows (none
/// without a pool).
fn even_windows(hl: &HostLayout) -> Vec<(usize, usize)> {
    let Some(s) = hl.seats.as_ref().filter(|s| s.pool > 0 && s.m > 1) else {
        return Vec::new();
    };
    let rows = hl.pool_rows() as usize;
    let span = s.pool as usize / s.m as usize / rows * rows;
    (0..s.m as usize)
        .map(|j| (j * span, span.min(hl.positions as usize)))
        .collect()
}

impl ArtifactModel {
    /// Places the prep on `dev` by `art`'s bindings ([`place::place`]) and runs init.
    pub fn open(
        mut dev: Box<dyn Device>,
        spec: &Weights,
        art: &Artifact,
        vocab: usize,
    ) -> R<ArtifactModel> {
        let hl = art.host.clone();
        let t1 = std::time::Instant::now();
        place::place(dev.as_mut(), art, &spec.prep, &spec.prefix)?;
        tracing::info!(s = t1.elapsed().as_secs_f64(), "artifact: placed");
        dev.call("init", &[]).map_err(|e| format!("init: {e}"))?;
        // A launch can return before every PE ran it: a read from every PE waits for each one's
        // init.
        dev.get("rcfg", rect(&floor::Rect::new(0, 0, hl.w, hl.h)), 1)?;
        let model = &art.header.model;
        let embed = if !hl.tied.is_empty() {
            let mut hw = Vec::new();
            while spec.has(&format!("hw{}", hw.len())) {
                let name = format!("hw{}", hw.len());
                hw.push(Rows::open(
                    spec.npy(&name)?,
                    &spec.file(&format!("{name}.npy")),
                ));
            }
            Embed::Tied(hw)
        } else if spec.has("hemb") {
            let hemb = spec.npy("hemb")?;
            let words = if hl.band.is_none() && hl.vocab_rows > 0 {
                hemb.shape[2] as u32 / hl.vocab_rows
            } else {
                hl.hemb_words
            };
            Embed::Tiles {
                hemb: Rows::open(hemb, &spec.file("hemb.npy")),
                words,
            }
        } else {
            Embed::Table(Rows::open(spec.npy("embed")?, &spec.file("embed.npy")))
        };
        let mut ple = Vec::new();
        for st in hl.seats.iter().flat_map(|s| &s.ple) {
            let mut files = Vec::new();
            while spec.has(&format!("pt{}_{}", st.store, files.len())) {
                let name = format!("pt{}_{}", st.store, files.len());
                files.push(Rows::open(
                    spec.npy(&name)?,
                    &spec.file(&format!("{name}.npy")),
                ));
            }
            ple.push(files);
        }
        Ok(ArtifactModel {
            vocab: vocab.min(model.vocab as usize),
            hidden: model.hidden as usize,
            cap: hl.cap as usize,
            positions: hl.positions as usize,
            fed: Vec::new(),
            launches: 0,
            steps: 0,
            host_ns: [0; 4],
            x_off: hl.x_offsets(),
            embed,
            eps: model.eps,
            lgt_scale: model.logit_scale,
            wins: even_windows(&hl),
            wins_put: false,
            spos: None,
            kept: None,
            force: None,
            ple,
            sampling: false,
            vhead_put: false,
            draw_put: Default::default(),
            draw_ctr: Vec::new(),
            eta: EtaPut::default(),
            hl,
            dev,
        })
    }

    /// The launch's first lap's token ids (a ring's seats', else one) to the PLE storage's lookup
    /// (`tin`), where the program has one.
    fn put_token(&mut self, v: &[u32]) -> R<()> {
        let Some(r) = self.hl.token_in else {
            return Ok(());
        };
        let words: Vec<u32> = (0..r.w * r.h).flat_map(|_| v.iter().copied()).collect();
        let t0 = Instant::now();
        let r = self.dev.put("tin", rect(&r), v.len(), &words);
        self.host_ns[1] += ns(t0);
        r
    }

    /// The head's VM lanes' words for a launch drawing by `draw` (`vm_lane.csl`): the head's
    /// constants once (`vhead`: the vocabulary, the final norm's 1 / hidden and eps, `lgt`'s
    /// prescale, the softcap), each seat's
    /// program (`vseat`: 1 its Gumbel draw, 0 the argmax), scale and key, each seat's rng counter
    /// at its first lap (`vctr`: seat `j`'s row `k` of the launch is row `pos[j] + k`, its first
    /// lap's row `stream[j]`; the wafer adds a lap's), and the streamed passes (`vsum`); each but
    /// `vctr` only where it changed. Nothing where no seat draws by a sample and none did the
    /// launch before.
    fn put_draws(
        &mut self,
        draw: &[Option<wafer::Draw>],
        pos: &[usize],
        stream: &[usize],
    ) -> R<()> {
        let on = draw.iter().any(Option::is_some);
        if !on && !self.sampling {
            return Ok(());
        }
        let r = self.hl.logits;
        let pes = (r.w * r.h) as usize;
        let every = |v: &[u32]| -> Vec<u32> { (0..pes).flat_map(|_| v.iter().copied()).collect() };
        let t0 = Instant::now();
        if !self.vhead_put {
            // the model's logits from `lgt`, as [`Self::logits`] makes them
            let head = [
                self.vocab as u32,
                (1.0 / self.hidden as f32).to_bits(),
                self.eps.to_bits(),
                (1.0 / self.lgt_scale).to_bits(),
                self.hl.softcap.unwrap_or(0.0).to_bits(),
            ];
            self.dev.put("vhead", rect(&r), head.len(), &every(&head))?;
            self.vhead_put = true;
        }
        let m = self.seats();
        let at = |j: usize| {
            draw.get(j)
                .and_then(Option::as_ref)
                .and_then(wafer::Draw::gumbel)
        };
        let seat: Vec<u32> = (0..m)
            .map(|j| match draw.get(j) {
                Some(Some(wafer::Draw::Gumbel(_))) => 1,
                Some(Some(wafer::Draw::Vm(_))) => 2,
                _ => 0,
            })
            .collect();
        let mut put = |dev: &mut Box<dyn Device>, k: usize, name: &str, v: Vec<u32>| -> R<()> {
            if self.draw_put[k] != v {
                dev.put(name, rect(&r), v.len(), &every(&v))?;
                self.draw_put[k] = v;
            }
            Ok(())
        };
        put(&mut self.dev, 0, "vseat", seat)?;
        if (0..m).any(|j| at(j).is_some()) {
            let scale: Vec<u32> = (0..m)
                .map(|j| at(j).map_or(0, |d| d.scale.to_bits()))
                .collect();
            let key: Vec<u32> = (0..m).map(|j| at(j).map_or(0, |d| d.key)).collect();
            let ctr: Vec<u32> = (0..m)
                .map(|j| {
                    let first =
                        pos.get(j).copied().unwrap_or(0) + stream.get(j).copied().unwrap_or(0);
                    at(j).map_or(0, |d| d.c0.wrapping_add(first as u32))
                })
                .collect();
            put(&mut self.dev, 1, "vscale", scale)?;
            put(&mut self.dev, 2, "vkey", key)?;
            self.dev.put("vctr", rect(&r), m, &every(&ctr))?;
            self.draw_ctr = ctr;
        }
        // (every drawn seat's lanes tell the streamed passes from the laps by it)
        let sum = stream.iter().sum::<usize>() as u32;
        put(&mut self.dev, 3, "vsum", vec![sum])?;
        self.put_eta(draw)?;
        self.sampling = on;
        self.host_ns[1] += ns(t0);
        Ok(())
    }

    /// The EtaVm's words for a launch drawing by `draw`: `emeta` once, the seats' programs where
    /// they changed, and the bank of each seat whose draw is new or fresh (the rest the
    /// sockets' own: read back where a fresh one is put beside them).
    fn put_eta(&mut self, draw: &[Option<wafer::Draw>]) -> R<()> {
        let m = self.seats();
        let vms: Vec<Option<&wafer::Vm>> = (0..m)
            .map(|j| match draw.get(j) {
                Some(Some(wafer::Draw::Vm(v))) => Some(v),
                _ => None,
            })
            .collect();
        self.eta.bank.resize(m, None);
        for (j, v) in vms.iter().enumerate() {
            if v.is_none() {
                self.eta.bank[j] = None;
            }
        }
        if vms.iter().all(Option::is_none) {
            return Ok(());
        }
        let (Some(e), Some(arena)) = (self.hl.eta.as_ref(), crate::vm::image::Arena::of(&self.hl))
        else {
            return Err("artifact: an EtaVm draw, the program has no EtaVm".into());
        };
        let er = e.rect;
        let all = rect(&er);
        let pes = (er.w * er.h) as usize;
        let every = |v: &[u32]| -> Vec<u32> { (0..pes).flat_map(|_| v.iter().copied()).collect() };
        if !self.eta.meta {
            self.dev
                .put("emeta", all, 1, &every(&[self.vocab as u32]))?;
            self.eta.meta = true;
        }
        let placed: Vec<Option<&crate::vm::image::Placed>> =
            vms.iter().map(|v| v.map(|v| &*v.placed)).collect();
        let keep: Vec<&crate::vm::image::Placed> = self.eta.resident.iter().map(|p| &**p).collect();
        let (code, table, prog, laid) = crate::vm::image::pack_keeping(&keep, &placed, &arena)?;
        let laid: Vec<std::sync::Arc<crate::vm::image::Placed>> = laid
            .into_iter()
            .map(|p| {
                vms.iter()
                    .flatten()
                    .map(|v| &v.placed)
                    .chain(&self.eta.resident)
                    .find(|q| std::ptr::eq(&***q, p))
                    .cloned()
                    .ok_or("artifact: a laid program of no seat")
            })
            .collect::<Result<_, _>>()?;
        self.eta.resident = laid;
        let packed = (code, table, prog);
        if self.eta.prog.as_ref() != Some(&packed) {
            let (code, table, prog) = &packed;
            // (only what changed: the seats' entries alone where the code holds their programs)
            let was = self.eta.prog.as_ref();
            if was.is_none_or(|w| w.0 != *code) {
                self.dev.put("vcode", all, code.len(), &every(code))?;
            }
            if was.is_none_or(|w| w.1 != *table) {
                self.dev.put("vrtab", all, table.len(), &every(table))?;
            }
            if was.is_none_or(|w| w.2 != *prog) {
                self.dev.put("vprog", all, prog.len(), &every(prog))?;
            }
            self.eta.prog = Some(packed);
        }
        let stale: Vec<usize> = (0..m)
            .filter(|&j| vms[j].is_some_and(|v| v.fresh || self.eta.bank[j].as_ref() != Some(v)))
            .collect();
        if stale.is_empty() {
            return Ok(());
        }
        let s0 = rect(&floor::Rect::new(er.x, er.y, 1, er.h));
        let (h, nb, wb, vr) = (
            er.h as usize,
            arena.bank as usize,
            arena.wide_bank as usize,
            arena.vr as usize,
        );
        // (the seats that go on keep their banks: read back to be put again beside)
        let keep = (0..m).any(|j| vms[j].is_some() && !stale.contains(&j));
        let mut narrow = if keep {
            self.dev.get("vbank", s0, m * nb)?
        } else {
            vec![0; h * m * nb]
        };
        for &j in &stale {
            let b = &vms[j]
                .ok_or("artifact: a stale seat without its draw")?
                .bank;
            for row in 0..h {
                let at = row * m * nb + j * nb;
                narrow[at..at + b.narrow.len()].copy_from_slice(&b.narrow);
            }
        }
        self.dev.put("vbank", s0, m * nb, &narrow)?;
        if stale
            .iter()
            .any(|&j| vms[j].is_some_and(|v| v.placed.device.wide_bank > 0))
        {
            let n = m * wb * vr;
            let mut wide = if keep {
                self.dev.get("vwbank", s0, n)?
            } else {
                vec![0; h * n]
            };
            for &j in &stale {
                let b = &vms[j]
                    .ok_or("artifact: a stale seat without its draw")?
                    .bank;
                for (row, w) in b.wide.iter().enumerate().take(h) {
                    let at = row * n + j * wb * vr;
                    wide[at..at + w.len()].copy_from_slice(w);
                }
            }
            self.dev.put("vwbank", s0, n, &wide)?;
        }
        for &j in &stale {
            self.eta.bank[j] = vms[j].cloned();
        }
        Ok(())
    }

    /// A ring's first lap's per-layer inputs, each seat's first token's (`pls`).
    fn put_ple(&mut self, s: &SeatsHost, first: &[u32]) -> R<()> {
        let t0 = Instant::now();
        for (st, files) in s.ple.iter().zip(&self.ple) {
            let (nt, lv, cols) = (st.tokens as usize, st.words as usize, st.cols as usize);
            let mut col: Vec<Vec<u32>> = vec![Vec::with_capacity(first.len() * (lv + 1)); cols];
            let mut h = Vec::with_capacity(lv);
            for &t in first {
                let r = t as usize / nt;
                let f = files.get(r / st.per as usize).ok_or_else(|| {
                    format!("artifact: no PLE file of store {} for token {t}", st.store)
                })?;
                for (c, w) in col.iter_mut().enumerate() {
                    h.clear();
                    let at = ((r % st.per as usize * cols + c) * nt + t as usize % nt) * lv;
                    f.words(at, lv, &mut h)?;
                    w.extend(h.iter().map(|&b| f16_bits(b as u16).to_bits()));
                    w.push(1f32.to_bits());
                }
            }
            for &(r, c0) in &st.cy {
                let words: Vec<u32> = (0..r.w as usize)
                    .flat_map(|i| col[c0 as usize + i].iter().copied())
                    .collect();
                self.dev
                    .put("pls", rect(&r), first.len() * (lv + 1), &words)?;
            }
        }
        self.host_ns[1] += ns(t0);
        Ok(())
    }

    /// Token `v`'s embedding row (bf16 bits), from the head's tiles or the table.
    pub fn embedding(&self, v: u32) -> R<Vec<u32>> {
        let (hemb, words) = match &self.embed {
            Embed::Tiles { hemb, words } => (hemb, *words as usize),
            Embed::Table(t) => {
                let mut out = Vec::with_capacity(self.hidden);
                t.words(v as usize * self.hidden, self.hidden, &mut out)?;
                return Ok(out);
            }
            Embed::Tied(hw) => {
                let vr = self.hl.vocab_rows as usize;
                let (q, k) = (v as usize / vr, v as usize % vr);
                let mut out = Vec::with_capacity(self.hidden);
                let mut c = 0;
                for f in hw {
                    let (cols, tile) = (f.npy.shape[1], f.npy.shape[2]);
                    for i in 0..cols {
                        let at = (q * cols + i) * tile + k;
                        for d in 0..self.hl.tied[c] as usize {
                            f.words(at + d * vr, 1, &mut out)?;
                        }
                        c += 1;
                    }
                }
                for w in &mut out {
                    *w = bf16_round(f16_bits(*w as u16));
                }
                return Ok(out);
            }
        };
        let vr = self.hl.vocab_rows;
        let (q, k) = ((v / vr) as usize, (v % vr) as usize);
        let mut out = Vec::new();
        match self.hl.band {
            // the band's tiles: [dims row][vocabulary column][VR][dims]
            Some((_, _, cols)) => {
                let hc = self.hl.row_dims as usize;
                for i in 0..self.hl.rows as usize {
                    let at = ((i * cols as usize + q) * vr as usize + k) * hc;
                    hemb.words(at, hc, &mut out)?;
                }
            }
            // a column head's tiles: [vocabulary row][dims column][VR][words]
            None => {
                let cols = self.hl.head_cols as usize;
                for c in 0..cols {
                    let at = (q * cols + c) * vr as usize * words + k * words;
                    hemb.words(at, words, &mut out)?;
                }
            }
        }
        Ok(out)
    }

    /// `v`'s embedding into unit 0's CX column (the next pass's x), by the x runs.
    fn put_x(&mut self, v: u32) -> R<()> {
        let t0 = Instant::now();
        let mut e: Vec<u32> = self.embedding(v)?.into_iter().map(|b| b << 16).collect();
        self.host_ns[0] += ns(t0);
        let t0 = Instant::now();
        let total = *self.x_off.last().unwrap();
        if e.len() < total {
            // (a padded hidden's dims past the model's are 0)
            e.resize(total, 0);
        }
        let cx = self.hl.first_cx;
        for &(r0, r1, dims, ly) in &self.hl.x_runs {
            let (a, b) = (self.x_off[r0 as usize], self.x_off[r1 as usize]);
            let r = floor::Rect::new(cx.x, cx.y + ly, 1, r1 - r0);
            self.dev.put("x", rect(&r), dims as usize, &e[a..b])?;
        }
        self.host_ns[1] += ns(t0);
        Ok(())
    }

    /// Each seat's first-lap x (`xs`, a seat's after another in each row).
    fn put_xs(&mut self, first: &[u32]) -> R<()> {
        let m = first.len();
        let t0 = Instant::now();
        let total = *self.x_off.last().unwrap();
        let mut es = Vec::with_capacity(m);
        for &t in first {
            let mut e: Vec<u32> = self.embedding(t)?.into_iter().map(|b| b << 16).collect();
            e.resize(total.max(e.len()), 0);
            es.push(e);
        }
        self.host_ns[0] += ns(t0);
        let t0 = Instant::now();
        let cx = self.hl.first_cx;
        for &(r0, r1, dims, ly) in &self.hl.x_runs {
            let mut w = Vec::with_capacity((r1 - r0) as usize * m * dims as usize);
            for r in r0 as usize..r1 as usize {
                for e in &es {
                    w.extend_from_slice(&e[self.x_off[r]..self.x_off[r + 1]]);
                }
            }
            let r = floor::Rect::new(cx.x, cx.y + ly, 1, r1 - r0);
            self.dev.put("xs", rect(&r), m * dims as usize, &w)?;
        }
        self.host_ns[1] += ns(t0);
        Ok(())
    }

    fn launch(&mut self, steps: usize, pos: usize) -> R<()> {
        let t0 = Instant::now();
        self.spos = None;
        self.kept = None;
        self.dev
            .call("compute", &[steps as u32, pos as u32])
            .map_err(|e| format!("compute({steps}, {pos}): {e}"))?;
        self.host_ns[2] += ns(t0);
        self.launches += 1;
        self.steps += steps as u64;
        Ok(())
    }

    /// The wafer's sequence brought to `start`: a run behind what it holds replays from 0.
    fn seat(&mut self, start: usize) -> R<()> {
        if start == self.fed.len() {
            return Ok(());
        }
        if start > self.fed.len() {
            return Err(format!(
                "artifact: a run at {start} past the wafer's {} tokens",
                self.fed.len()
            ));
        }
        let keep = self.fed[..start].to_vec();
        tracing::info!(
            rows = start,
            held = self.fed.len(),
            "artifact: sequence replayed from 0"
        );
        self.fed.clear();
        self.feed(&keep, 0)
    }

    /// `tokens` at `start..` one pass a launch (no reads).
    fn feed(&mut self, tokens: &[u32], start: usize) -> R<()> {
        for (i, &t) in tokens.iter().enumerate() {
            self.put_x(t)?;
            self.put_token(&[t])?;
            self.launch(1, start + i)?;
            self.fed.push(t);
        }
        Ok(())
    }

    /// The ring's first `n` winners. An id past the vocabulary (a padded
    /// head row: the prep pads with the last real row so none can win) is
    /// refused rather than handed on.
    fn ring(&mut self, n: usize) -> R<Vec<u32>> {
        let root = floor::Rect::new(self.hl.root.x, self.hl.root.y, 1, 1);
        let t0 = Instant::now();
        let ring = self.dev.get("ring", rect(&root), n)?;
        self.host_ns[3] += ns(t0);
        if let Some(&id) = ring.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(format!(
                "artifact: the token loop chose id {id}, past the vocabulary ({}): a padded head row \
                 won (re-prep: padded rows must copy the last real row)",
                self.vocab
            ));
        }
        Ok(ring)
    }

    /// The token loop: `tokens` at `start..`, then `extra` passes each fed the argmax before (one
    /// launch). The argmax after each row (rows before the feed's last: 0, unknown).
    pub fn greedy(&mut self, tokens: &[u32], start: usize, extra: usize) -> R<Vec<u32>> {
        // (a program without the token loop is refused at load unless the lookahead is 0)
        let n = tokens.len();
        self.seat(start)?;
        let extra = extra
            .min(self.cap - 1)
            .min(self.positions.saturating_sub(start + n));
        self.feed(&tokens[..n - 1], start)?;
        let last = start + n - 1;
        self.put_x(tokens[n - 1])?;
        self.put_token(&tokens[n - 1..n])?;
        self.launch(1 + extra, last)?;
        self.fed.push(tokens[n - 1]);
        let ring = self.ring(1 + extra)?;
        self.fed.extend_from_slice(&ring[..extra]);
        let mut out = vec![0u32; n - 1];
        out.extend(ring);
        Ok(out)
    }

    /// The seats' KV windows from here on, (first position, positions) a seat: each within the
    /// pool, from any position, none over another; no positions: a seat with no sequence.
    pub fn windows(&mut self, wins: &[(usize, usize)]) -> R<()> {
        let pool = self.hl.seats.as_ref().map_or(0, |s| s.pool as usize);
        let rows = self.hl.pool_rows() as usize;
        if pool == 0 || wins.len() != self.seats() {
            return Err(format!(
                "artifact: {} windows for {} seats over a pool of {pool}",
                wins.len(),
                self.seats()
            ));
        }
        let mut by: Vec<(usize, usize)> = wins.iter().copied().filter(|w| w.1 > 0).collect();
        by.sort_unstable();
        let fits = by
            .iter()
            .all(|&(b, n)| b + n <= pool && n <= self.positions)
            && by.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0);
        if !fits {
            return Err(format!(
                "artifact: windows {wins:?} over a pool of {pool} (rows {rows}, a seat at most {})",
                self.positions
            ));
        }
        self.wins_put &= self.wins == wins;
        self.wins = wins.to_vec();
        Ok(())
    }

    /// The positions seat `j` may run: its window's, else the program's.
    pub fn room(&self, j: usize) -> usize {
        self.wins.get(j).map_or(self.positions, |w| w.1)
    }

    /// The ring's shared KV pool: its positions and rows (none: fixed windows or one seat).
    pub fn pool(&self) -> Option<(usize, usize)> {
        let s = self.hl.seats.as_ref().filter(|s| s.pool > 0 && s.m > 1)?;
        Some((s.pool as usize, self.hl.pool_rows() as usize))
    }

    /// The sequences the program holds at once: its ring's seats (1 without one).
    pub fn seats(&self) -> usize {
        self.hl.seats.as_ref().map_or(1, |s| s.m as usize)
    }

    /// One launch of `n` passes round the seats in [`seat_rows`]' order: seat `j` starts at
    /// position `pos[j]` with token `first[j]`, its next rows taking `force[j]` (then its own
    /// argmax, a lap after the seat's row before). Every pass's winner.
    pub fn ring_launch(
        &mut self,
        first: &[u32],
        pos: &[usize],
        force: &[Vec<u32>],
        n: usize,
        stream: &[usize],
        draw: &[Option<wafer::Draw>],
    ) -> R<Vec<u32>> {
        let m = self.seats();
        if first.len() != m || pos.len() != m || force.len() != m || stream.len() > m {
            return Err(format!(
                "artifact: a ring launch of {} seats, the program's {m}",
                first.len()
            ));
        }
        if n == 0 || n > self.cap || stream.iter().sum::<usize>() > n {
            return Err(format!("artifact: {n} passes past the ring's {}", self.cap));
        }
        let order = seat_rows(m, stream, n);
        self.put_draws(draw, pos, stream)?;
        let mut rows = vec![0usize; m];
        for &(j, _) in &order {
            rows[j] += 1;
        }
        // (a seat of no window runs from 0, its KV unwritten)
        let idle = |j: usize| self.wins.get(j).is_some_and(|w| w.1 == 0) && pos[j] == 0;
        if let Some(j) = (0..m).find(|&j| !idle(j) && pos[j] + rows[j] > self.room(j)) {
            return Err(format!(
                "artifact: {} rows from {} past seat {j}'s {} positions",
                rows[j],
                pos[j],
                self.room(j)
            ));
        }
        // a row's token: the seat's first, its forced, else the argmax of its row before
        let token = |(j, k): (usize, usize)| match k {
            0 => Some(first[j]),
            _ => force[j].get(k - 1).copied(),
        };
        let root = rect(&floor::Rect::new(self.hl.root.x, self.hl.root.y, 1, 1));
        let t0 = Instant::now();
        let firsts: Vec<u32> = match self.hl.seats {
            None => {
                let laps = n.div_ceil(m);
                let mut fw = vec![0u32; laps * m];
                let mut nf = vec![0u32; m];
                for (j, f) in force.iter().enumerate() {
                    let k = f.len().min(laps);
                    nf[j] = k as u32;
                    for (lap, &t) in f[..k].iter().enumerate() {
                        fw[lap * m + j] = t;
                    }
                }
                self.dev.put("force", root, n, &fw[..n])?;
                self.dev.put("nforce", root, m, &nf)?;
                first.to_vec()
            }
            Some(_) => {
                // pass s's word is pass s + m's token: the host's, or none (the loop's argmax)
                let mut fw = vec![NOF; n];
                for s in 0..n.saturating_sub(m) {
                    let (j, k) = order[s + m];
                    match token((j, k)) {
                        Some(t) => fw[s] = t,
                        None if order[s] == (j, k - 1) => {}
                        None => {
                            return Err(format!(
                                "artifact: seat {j}'s row {k} takes the argmax of a row not a lap before it"
                            ));
                        }
                    }
                }
                if self.force.as_ref().and_then(|h| h.get(..n)) != Some(&fw[..]) {
                    self.dev.put("force", root, n, &fw)?;
                    let h = self.force.get_or_insert_with(Vec::new);
                    h.resize(h.len().max(n), NOF);
                    h[..n].copy_from_slice(&fw);
                }
                (0..m)
                    .map(|s| order.get(s).map_or(Some(0), |&r| token(r)))
                    .collect::<Option<Vec<u32>>>()
                    .ok_or("artifact: a first lap's row takes an argmax")?
            }
        };
        self.host_ns[1] += ns(t0);
        match self.hl.seats.clone() {
            None => {
                self.put_x(first[0])?;
                self.put_token(&first[..1])?;
                self.launch(n, pos[0])?;
            }
            Some(s) => {
                let first = &firsts;
                // (the wafer holds the launch before's last laps' x; a seat of no window takes any)
                let kept = self.kept.take().is_some_and(|kp| {
                    (0..m).all(|k| {
                        kp[k] == first[k]
                            || order.get(k).is_none_or(|&(j, _)| {
                                self.wins.get(j).is_some_and(|w| w.1 == 0) && pos[j] == 0
                            })
                    })
                });
                if !kept {
                    self.put_ple(&s, first)?;
                    self.put_xs(first)?;
                }
                let t0 = Instant::now();
                // (a seat's streamed rows above its position: CY's word holds a position in 16 bits)
                let sp: Vec<u32> = (0..m)
                    .map(|j| pos[j] as u32 | (stream.get(j).map_or(0, |&k| k as u32) << 16))
                    .collect();
                // (bit 23: a seat with no window, as CY's word to the attention carries it)
                let sb: Vec<u32> = self
                    .wins
                    .iter()
                    .map(|w| w.0 as u32 | if w.1 == 0 { 1 << 23 } else { 0 })
                    .collect();
                let held = self.spos.take().is_some_and(|h| h == sp);
                for r in &s.cy {
                    if !held {
                        let words: Vec<u32> =
                            (0..r.w * r.h).flat_map(|_| sp.iter().copied()).collect();
                        self.dev.put("spos", rect(r), m, &words)?;
                    }
                    if !sb.is_empty() && !self.wins_put {
                        let words: Vec<u32> =
                            (0..r.w * r.h).flat_map(|_| sb.iter().copied()).collect();
                        self.dev.put("sbase", rect(r), m, &words)?;
                    }
                }
                self.wins_put = true;
                self.host_ns[1] += ns(t0);
                self.launch(n, 0)?;
                // (the launch leaves each windowed seat's spos at its next row: CY's `end`)
                self.spos = Some(
                    (0..m)
                        .map(|j| match self.wins.get(j) {
                            Some(w) if w.1 == 0 => sp[j] & 0xffff,
                            _ => (pos[j] + rows[j]) as u32,
                        })
                        .collect(),
                );
            }
        }
        // (the one-sequence history no longer stands)
        self.fed.clear();
        let r = self.ring(n)?;
        // (the head sends every pass's token on: CX keeps the last laps' x, a slot each)
        if self.hl.seats.is_some() {
            let c = n.min(m);
            self.kept = Some(
                (0..m)
                    .map(|k| if k < c { r[n - c + k] } else { firsts[k] })
                    .collect(),
            );
        }
        Ok(r)
    }

    /// The head's logits of the last pass as read (`lgt`, f32 bits, the final norm's 1/rms left
    /// out).
    pub fn last_logits(&mut self) -> R<Vec<u32>> {
        let r = rect(&self.hl.logits);
        self.dev.get("lgt", r, self.hl.vocab_rows as usize)
    }

    /// `tokens` at `start..`; with `logits`, the last row's (`lgt` scaled by the final norm's
    /// 1/rms).
    pub fn forward(
        &mut self,
        tokens: &[u32],
        start: usize,
        logits: bool,
    ) -> R<(Vec<u32>, Option<Vec<f32>>)> {
        self.seat(start)?;
        self.feed(tokens, start)?;
        if !logits {
            return Ok((vec![0; tokens.len()], None));
        }
        let l = self.logits()?;
        let mut am = vec![0u32; tokens.len()];
        if let Some(best) = argmax(&l) {
            *am.last_mut().unwrap() = best;
        }
        Ok((am, Some(l)))
    }

    /// The last pass's logits (`lgt` scaled by the final norm's 1/rms).
    pub fn logits(&mut self) -> R<Vec<f32>> {
        let w = self
            .dev
            .get("lgt", rect(&self.hl.logits), self.hl.vocab_rows as usize)?;
        // `lgt` leaves out the final norm's 1/rms (argmax needs no scale): the last unit's x's rms.
        let mut ss = 0f64;
        let cx = self.hl.last_cx;
        for &(r0, r1, dims, ly) in &self.hl.x_runs {
            let r = floor::Rect::new(cx.x, cx.y + ly, 1, r1 - r0);
            let x = self.dev.get("x", rect(&r), dims as usize)?;
            ss += x
                .iter()
                .map(|&b| f64::from(f32::from_bits(b)).powi(2))
                .sum::<f64>();
        }
        // (over the model's hidden size: a padded hidden's dims past it hold 0)
        let n = self.hidden as f64;
        let scale = (1.0 / (ss / n + f64::from(self.eps)).sqrt()) as f32 / self.lgt_scale;
        let mut l: Vec<f32> = w.into_iter().map(|b| f32::from_bits(b) * scale).collect();
        // the head's padded rows (ids >= vocab) never reach sampling or the argmax
        l.truncate(self.vocab);
        if let Some(c) = self.hl.softcap {
            for v in l.iter_mut() {
                *v = c * (*v / c).tanh();
            }
        }
        Ok(l)
    }
}

/// The head's word for a pass whose next token is its seat's argmax (`head_ctl.csl`).
const NOF: u32 = u32::MAX;

/// A ring launch's `n` passes in order, each (seat, its row of the launch): seat `j`'s first
/// `stream[j]` rows a pass after another, a seat after another, then laps of the `m` seats.
#[must_use]
pub fn seat_rows(m: usize, stream: &[usize], n: usize) -> Vec<(usize, usize)> {
    let mut order: Vec<(usize, usize)> = (0..m)
        .flat_map(|j| (0..stream.get(j).copied().unwrap_or(0)).map(move |k| (j, k)))
        .take(n)
        .collect();
    let mut lap = 0;
    while order.len() < n {
        for j in (0..m).take(n - order.len()) {
            order.push((j, stream.get(j).copied().unwrap_or(0) + lap));
        }
        lap += 1;
    }
    order
}

/// `x` as bf16 bits, rounded to nearest even (the token loop's rounding of its f16 tile).
fn bf16_round(x: f32) -> u32 {
    let b = x.to_bits();
    (b + 0x7fff + ((b >> 16) & 1)) >> 16
}

/// An f16's value (bits) as f32, exactly.
fn f16_bits(h: u16) -> f32 {
    let (s, e, m) = (
        u32::from(h >> 15),
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let v = match e {
        0 => (m as f32) * (2f32).powi(-24),
        0x1f => {
            if m == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((e + 127 - 15) << 23) | (m << 13)),
    };
    if s == 1 { -v } else { v }
}

/// `t0`'s age in ns.
fn ns(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// The SDK's rectangle of a floor rectangle.
fn rect(r: &floor::Rect) -> Rect {
    Rect {
        x: r.x as i32,
        y: r.y as i32,
        w: r.w as i32,
        h: r.h as i32,
    }
}

/// The lowest index of the largest value (the wafer's tie rule).
pub fn argmax(l: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in l.iter().enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
}
