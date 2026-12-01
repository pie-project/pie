//! Grouped matmul (GMM) as a Mosaic kernel: activation rows sorted by expert
//! into row tiles, each tile multiplied by its expert's weights, which the
//! kernel's pipeline DMAs from HBM block by block. Only the experts a fire
//! routes to are read, with no per-expert dot launch: what XLA cannot do
//! (a dot over one expert's dynamic slice costs >= ~14 us on v6e; the whole
//! bank streams every expert).
//!
//! Operands (in order): `se` i32 `[tiles]`, the expert of each row tile
//! (entries past the tile count are ignored); `nt` i32 `[1]`, the tile
//! count; `xs` bf16 `[tiles·tm, K]`, the rows tile by tile; the bank. The
//! result is `[tiles·tm, out_width]` (f32, or bf16): row `r` of tile `t` against
//! expert `se[t]`, its `N` outputs starting at column `offsets()[se[t]]`.
//! Rows of tiles past the count are left unwritten.
//!
//! The bank is read in the layout the TPU keeps it in (`Orient`), so XLA
//! copies nothing in front of the call. Grid: `(n blocks, tiles)`, the tile
//! axis innermost, so a run of tiles on one expert reads its weights once;
//! steps past the tile count repeat the last block indices (no DMA) and
//! skip their dot. Weights convert to bf16 in VMEM (the VPU keeps up with
//! the DMA; measured: an e5m2 bank streams as fast with the dot as without).
//!
//! Tiling follows tpu-inference's megablox/`gmm_v2` (tokamax): a group-to-
//! tile schedule in scalar prefetch, the rhs block indexed by the tile's
//! group, the tile's rows masked by the caller.
//!
//! A plain bank under one whole-`N` block (`Gmm::prefetching`) is instead
//! copied by the kernel itself into two VMEM slots: a run's first tile
//! waits for its expert's copy and starts the next run's, so an expert's
//! weights stream in while the run before it computes (the pipeline
//! fetches a block one step ahead, one tile at most). Two more i32
//! `[tiles]` operands follow `nt`: each tile's run and the next run's
//! expert (-1 after the last).

use crate::lower::stablehlo::hlo::{Built, Elem, Malformed};
use crate::lower::stablehlo::mosaic::{
    Body, Compiled, Grid, ICmp, Kernel, MTy, Operand, Sem, Space, V, Window,
};

/// How the bank `[E·N, K]` sits in HBM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orient {
    /// `E·N` minor (the TPU's choice when K is not whole 128-lane tiles and
    /// `E·N` is): the kernel reads the free transpose `[K, E·N]`.
    KMajor,
    /// Row-major `[E·N, K]`.
    NMajor,
}

impl Orient {
    /// The layout the TPU gives a 2-d `[rows, k]` array by default (v6e,
    /// libtpu 0.0.48: it puts a 128-divisible axis minor when the declared
    /// minor axis is not).
    #[must_use]
    pub fn of(rows: i64, k: i64) -> Self {
        if k % 128 != 0 && rows % 128 == 0 {
            Self::KMajor
        } else {
            Self::NMajor
        }
    }
}

/// One grouped matmul's static shape.
#[derive(Clone, Copy, Debug)]
pub struct Gmm {
    /// Row tiles (the static bound; a fire's count is `nt`).
    pub tiles: i64,
    /// Rows per tile (a multiple of 16: bf16 rows pack in pairs).
    pub tm: i64,
    /// Weight bytes a block may hold (two are in flight, plus a bf16 copy).
    pub block_bytes: i64,
    pub vmem_cap: i64,
    pub k: i64,
    pub n: i64,
    pub experts: i64,
    /// The bank's element type (bf16, or f8 converted in VMEM; e2m1 codes
    /// with `scaled`).
    pub w: Elem,
    pub orient: Orient,
    /// An e8m0 exponent byte per 32 codes along `K` follows the bank, as
    /// `[K / 32, E·N]` bytes (`E·N`-minor bank only): the codes convert to
    /// bf16 in VMEM and take their block's power of two, exactly.
    pub scaled: bool,
    /// An f32 factor per 128 codes of K follows the bank, as `[K / 128,
    /// E·N]` (`E·N`-minor e4m3 bank only, the factors of its 128x128 blocks
    /// laid a column each): each 128 codes of K contract on their own and
    /// their partial takes its block's factors (`tile_dot`).
    pub tile: bool,
    /// A bf16 bias row per expert follows (`[E, 1, N]`, a blocked cut
    /// only), added to the f32 product before it rounds.
    pub bias: bool,
    /// The result's element: f32, or the product (and its bias) rounded to
    /// bf16 as the select's result is.
    pub out: Elem,
    /// Whether the kernel copies each expert's weights itself, the next
    /// run's while a run's tiles go (a plain bank under a whole-`N` block
    /// only: see [`Gmm::prefetching`]).
    pub prefetch: bool,
    /// A second f32 output beside the rows: each `sums`-wide head's sum of
    /// squares of the rows as stored, as the 128 lane-wise partial sums of
    /// its lanes (`[rows, N / sums * 128]`), for the per-head norm that
    /// follows a block-FP8 projection (`tile`, one expert, whole heads a
    /// block).
    pub sums: Option<i64>,
    /// Tiles a grid step takes at most, all of one expert's run (a
    /// prefetching kernel over a plain bank, no bias, whole-`N` blocks; 1:
    /// a step a tile). The step's rows go through one dot, so the MXU loads
    /// each weight tile once for up to `run · tm` rows.
    pub run: i64,
    /// The GLU a stepping kernel over a row-major bank of packed gate and
    /// up halves takes before its rows land: each row lands its halves'
    /// GLU times its weight (`ins[2]`, f32 `[rows, 128]`, the weight in
    /// every lane), `N / 2` wide, in bf16.
    pub glu: Option<crate::lower::stablehlo::linear::moe::ExpertGlu>,
    /// The bank lies in the u32 state pool (`rows` rows of 128 words), an
    /// expert at a time where the fire's table puts it (`Pooled`).
    pub pooled: Option<Pooled>,
}

/// A bank whose experts lie in the u32 pool: each expert's `[N, K]` bf16
/// weights as `K / 128` column panels of `[N, 128]`, a panel `N / 2` pool
/// rows in the packed rows order (two bf16 rows a pool row, which a
/// Mosaic bitcast of the pool reads back as `[N, 128]`), the panels in
/// order, the expert's first at `offset` past the row its table entry
/// names. The table (i32 `[E]`, each expert's row) follows the kernel's
/// other scalar-prefetched operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pooled {
    pub rows: i64,
    pub offset: i64,
}

impl Pooled {
    /// Pool rows an expert's `[n, k]` panels take.
    #[must_use]
    pub const fn expert_rows(n: i64, k: i64) -> i64 {
        k / 128 * (n / 2)
    }
}

/// How the weights are cut into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// `N / tn` blocks of `tn` outputs, block-indexed.
    Blocked { tn: i64 },
    /// One element-offset window of `width` columns per expert, starting at
    /// the 128-lane tile holding the expert's first column.
    Element { width: i64 },
}

/// Rows from which a block-FP8 tile widens its codes (`Gmm::widens`).
pub const WIDEN_ROWS: i64 = 512;

fn bad<T>(detail: impl Into<String>) -> Built<T> {
    Err(Malformed {
        op: "mosaic.gmm",
        detail: detail.into(),
    })
}

impl Gmm {
    fn wbytes(&self) -> i64 {
        i64::from(self.w.bits()) / 8
    }

    /// A block's bytes in HBM.
    fn block_dma(&self, cols: i64) -> i64 {
        self.k * cols * i64::from(self.w.bits()) / 8
    }

    /// A block-FP8 prompt in one tile widens its block of codes under their
    /// factors to bf16 once and contracts it a whole K deep: the 128-deep
    /// dots leave half of a v6e MXU idle, and the widening's VPU work is
    /// shared by the tile's rows (widened again for each of several tiles,
    /// it costs more than it saves).
    fn widens(&self) -> bool {
        self.tile && self.tiles == 1 && self.tm >= WIDEN_ROWS
    }

    fn cut(&self) -> Built<Cut> {
        let (k, n, e) = (self.k, self.n, self.experts);
        // An e2m1 block counts a byte a code: its bf16 copy in VMEM is what
        // bounds it; a block-FP8 one its bf16 slices, or its f32 widening.
        let per = if self.widens() {
            4
        } else if self.tile {
            2
        } else {
            self.wbytes().max(1)
        };
        let fits = |cols: i64| k * cols * per <= self.block_bytes;
        let blocked = (1..=n / 128)
            .rev()
            .map(|d| d * 128)
            .find(|&tn| n % tn == 0 && fits(tn));
        match self.orient {
            Orient::KMajor => {
                if let Some(tn) = blocked {
                    return Ok(Cut::Blocked { tn });
                }
                if n % 128 == 0 || (e * n) % 128 != 0 {
                    return bad(format!("no block of a [{k}, {e}x{n}] bank fits"));
                }
                let lag = (0..e).map(|i| i * n % 128).max().unwrap_or(0);
                let width = (n + lag + 127) / 128 * 128;
                if width > e * n || !fits(width) {
                    return bad(format!("a {width}-column window of a [{k}, {e}x{n}] bank"));
                }
                Ok(Cut::Element { width })
            }
            Orient::NMajor => {
                if let Some(tn) = blocked {
                    return Ok(Cut::Blocked { tn });
                }
                // Whole experts: the block's rows start at `e·N`, which the
                // f8/bf16 sublane tiling wants a multiple of 32.
                if n % 32 != 0 || !fits(n) {
                    return bad(format!("no block of a [{e}x{n}, {k}] bank fits"));
                }
                Ok(Cut::Blocked { tn: n })
            }
        }
    }

    /// Columns of a result row.
    pub fn out_width(&self) -> Built<i64> {
        Ok(match self.cut()? {
            Cut::Blocked { .. } if self.glu.is_some() => self.n / 2,
            Cut::Blocked { .. } => self.n,
            Cut::Element { width } => width,
        })
    }

    /// The bank operand's shape as the kernel takes it.
    #[must_use]
    pub fn bank_dims(&self) -> [i64; 2] {
        match self.orient {
            Orient::KMajor => [self.k, self.experts * self.n],
            Orient::NMajor => [self.experts * self.n, self.k],
        }
    }

    /// Whether the kernel fetches each expert's weights itself, the next
    /// expert's while the current one's tiles run (`kernel` then takes each
    /// tile's run and the next run's expert after `se` and `nt`).
    #[must_use]
    pub fn prefetching(&self) -> bool {
        // Two whole `E·N`-minor experts and the widened one beside the rows,
        // in VMEM: gpt-oss's 16.6 MB e5m2 gate/up experts at decode widths.
        let whole = || {
            let cols = self.out_width().unwrap_or(i64::MAX / 8);
            let convert = if self.w == Elem::Bf16 {
                0
            } else {
                self.k * cols * 2
            };
            2 * self.tm * self.k * 2
                + 2 * self.k * cols * self.wbytes()
                + convert
                + 2 * self.tm * cols * 4
                <= self.vmem_cap
        };
        self.prefetch
            && !self.scaled
            && !self.tile
            && match (self.orient, self.cut()) {
                (_, Ok(Cut::Blocked { tn })) if tn == self.n => !self.bias,
                (Orient::KMajor, Ok(Cut::Blocked { .. })) => whole(),
                (Orient::KMajor, Ok(Cut::Element { .. })) => !self.bias && whole(),
                _ => false,
            }
    }

    /// Whether a grid step takes up to `run` tiles of one expert's run
    /// ([`Gmm::run`]): `kernel` then takes, after `se` and `nt` (here each
    /// step's expert and the step count), each step's run, the next run's
    /// expert, its first tile and its tile count, all i32 `[tiles]`; the
    /// rows hold `run - 1` tiles past the last a step may start at.
    #[must_use]
    pub fn stepping(&self) -> bool {
        self.run > 1
            && self.prefetching()
            && !self.bias
            && matches!(self.cut(), Ok(Cut::Blocked { tn }) if tn == self.n)
    }

    /// The grid steps a stepping kernel runs at most: each expert's run of
    /// tiles cut into steps of `run` (the rows' last `run - 1` tiles are
    /// slack no step starts in).
    #[must_use]
    pub fn steps(&self) -> i64 {
        let tiles = (self.tiles - (self.run - 1)).max(1);
        let runs = self.experts.min(tiles);
        tiles.min((tiles + runs * (self.run - 1) + self.run - 1) / self.run)
    }

    fn kernel_steps(&self) -> Built<Compiled> {
        let (k, n, tm, j) = (self.k, self.n, self.tm, self.run);
        let rows = self.tiles * tm;
        let orient = self.orient;
        let (rb, cb) = match orient {
            Orient::NMajor => (n, k),
            Orient::KMajor => (k, n),
        };
        let out_elem = self.out;
        if !matches!(out_elem, Elem::F32 | Elem::Bf16) {
            return bad(format!("a {out_elem:?} result"));
        }
        fn last(b: &mut Body, g: &Grid) -> Built<V> {
            let zero = b.index(0);
            let nt = b.load(g.prefetch[1], &[zero])?;
            let one = b.i32(1);
            let top = b.subi(nt, one)?;
            let z = b.i32(0);
            let top = b.maxsi(top, z)?;
            b.minsi(g.ids[1], top)
        }
        // A step's rows: `run` tiles from its first, read whole (the rows
        // past its count are the next run's, or the slack).
        let xs = Operand {
            array: vec![rows, k],
            elem: Elem::Bf16,
            block: vec![j * tm, k],
            window: Window::Element,
            index: Box::new(move |b: &mut Body, g: &Grid| {
                let s = last(b, g)?;
                let si = b.as_index(s)?;
                let t = b.load(g.prefetch[4], &[si])?;
                let tt = b.i32(tm);
                let at = b.muli(t, tt)?;
                let at = b.assume_multiple(at, tm)?;
                Ok(vec![at, b.i32(0)])
            }),
        };
        let bank = self.bank_operand()?;
        let glu = self.glu;
        if glu.is_some() && (orient != Orient::NMajor || out_elem != Elem::Bf16 || n % 32 != 0) {
            return bad(format!("a GLU over {self:?}"));
        }
        // The rows' width as they land: half a packed GLU's.
        let wo = self.out_width()?;
        let out = Operand {
            array: vec![rows, wo],
            elem: out_elem,
            block: vec![rows, wo],
            window: Window::Any,
            index: Box::new(|b: &mut Body, _: &Grid| Ok(vec![b.i32(0), b.i32(0)])),
        };
        // Each row's weight, read as the rows are.
        let weights = glu.map(|_| Operand {
            array: vec![rows, 128],
            elem: Elem::F32,
            block: vec![j * tm, 128],
            window: Window::Element,
            index: Box::new(move |b: &mut Body, g: &Grid| {
                let s = last(b, g)?;
                let si = b.as_index(s)?;
                let t = b.load(g.prefetch[4], &[si])?;
                let tt = b.i32(tm);
                let at = b.muli(t, tt)?;
                let at = b.assume_multiple(at, tm)?;
                Ok(vec![at, b.i32(0)])
            }),
        });
        let wb = self.wbytes();
        let convert = if self.w == Elem::Bf16 { 0 } else { k * n * 2 };
        let ob = i64::from(out_elem.bits()) / 8;
        let vmem =
            2 * j * tm * k * 2 + 2 * k * n * wb + convert + j * tm * n * 4 + 2 * j * tm * wo * ob;
        let floor = (32 << 20).min(self.vmem_cap);
        let limit = (vmem * 2 + (8 << 20)).clamp(floor, self.vmem_cap);
        let steps = self.steps();
        let kernel = Kernel {
            name: "gmm".into(),
            grid: vec![1, steps],
            semantics: vec![Sem::Arbitrary, Sem::Arbitrary],
            prefetch: self.with_table(vec![
                vec![steps],
                vec![1],
                vec![steps],
                vec![steps],
                vec![steps],
                vec![steps],
            ]),
            ins: [Some(xs), Some(bank), weights]
                .into_iter()
                .flatten()
                .collect(),
            outs: vec![out],
            vmem_limit: Some(limit as u64),
            scratch: vec![
                self.slots_ty(rb, cb, self.w),
                MTy::Sem(vec![2]),
                MTy::Ref(vec![2, j * tm, wo], out_elem, Space::Vmem),
                MTy::Sem(vec![2]),
            ],
        };
        kernel.build(|b, blk| {
            let (wbuf, wsems, obuf, osems) = (
                blk.scratch[0],
                blk.scratch[1],
                blk.scratch[2],
                blk.scratch[3],
            );
            let bank = self.bank_ref(b, blk.ins[1])?;
            let outr = blk.outs[0];
            let pre = &blk.grid.prefetch;
            let table = self.pooled.map(|_| pre[pre.len() - 1]);
            let s = blk.grid.ids[1];
            // The copies of expert `ex`'s weights into slot `slot`.
            let wcopy = |b: &mut Body, ex: V, slot: V| -> Built<Vec<(V, V, V)>> {
                let z = b.i32(0);
                let dst = self.slot_ref(b, wbuf, slot, rb, cb)?;
                let sem = b.ref_slice(wsems, &[slot], &[1])?;
                let sem = b.ref_squeeze(sem)?;
                if let Some(table) = table {
                    return self.panels(b, bank, table, ex, dst, sem);
                }
                let nn = b.i32(n);
                let at = b.muli(ex, nn)?;
                let src = match orient {
                    Orient::NMajor => b.ref_slice(bank, &[at, z], &[n, k])?,
                    Orient::KMajor => b.ref_slice(bank, &[z, at], &[k, n])?,
                };
                Ok(vec![(src, dst, sem)])
            };
            // The copy of step `st`'s `c` tiles of result rows out of slot
            // `slot`.
            let ocopy = |b: &mut Body, st: V, slot: V, c: i64| -> Built<(V, V, V)> {
                let z = b.i32(0);
                let si = b.as_index(st)?;
                let t = b.load(pre[4], &[si])?;
                let tt = b.i32(tm);
                let at = b.muli(t, tt)?;
                let at = b.assume_multiple(at, tm)?;
                let src = b.ref_slice(obuf, &[slot, z, z], &[1, c * tm, wo])?;
                let src = b.ref_squeeze(src)?;
                let dst = b.ref_slice(outr, &[at, z], &[c * tm, wo])?;
                let sem = b.ref_slice(osems, &[slot], &[1])?;
                let sem = b.ref_squeeze(sem)?;
                Ok((src, dst, sem))
            };
            // Waits for step `st`'s copy out (its tile count read again).
            let owait = |b: &mut Body, st: V| -> Built<()> {
                let two = b.i32(2);
                let slot = b.remsi(st, two)?;
                let si = b.as_index(st)?;
                let cnt = b.load(pre[5], &[si])?;
                for c in 1..=j {
                    let cc = b.i32(c);
                    let is = b.cmpi(ICmp::Eq, cnt, cc)?;
                    b.when(is, |b| {
                        let (src, dst, sem) = ocopy(b, st, slot, c)?;
                        b.dma_wait(sem, src, dst)
                    })?;
                }
                Ok(())
            };
            let zero = b.index(0);
            let ns = b.load(pre[1], &[zero])?;
            let live = b.cmpi(ICmp::Slt, s, ns)?;
            b.when(live, |b| {
                let si = b.as_index(s)?;
                let r = b.load(pre[2], &[si])?;
                let two = b.i32(2);
                let wslot = b.remsi(r, two)?;
                let z = b.i32(0);
                let one = b.i32(1);
                let before = b.subi(s, one)?;
                let before = b.maxsi(before, z)?;
                let bi = b.as_index(before)?;
                let rp = b.load(pre[2], &[bi])?;
                let at0 = b.cmpi(ICmp::Eq, s, z)?;
                let moved = b.cmpi(ICmp::Ne, rp, r)?;
                let first = b.select(at0, at0, moved)?;
                b.when(at0, |b| {
                    let ex = b.load(pre[0], &[si])?;
                    for (src, dst, sem) in wcopy(b, ex, wslot)? {
                        b.dma_start(src, dst, sem)?;
                    }
                    Ok(())
                })?;
                b.when(first, |b| {
                    let z = b.i32(0);
                    let waits = wcopy(b, z, wslot)?;
                    for (src, dst, sem) in waits {
                        b.dma_wait(sem, src, dst)?;
                    }
                    let nx = b.load(pre[3], &[si])?;
                    let has = b.cmpi(ICmp::Sge, nx, z)?;
                    b.when(has, |b| {
                        let one = b.i32(1);
                        let other = b.subi(one, wslot)?;
                        for (src, dst, sem) in wcopy(b, nx, other)? {
                            b.dma_start(src, dst, sem)?;
                        }
                        Ok(())
                    })
                })?;
                // The slot this step lands in was last copied out two steps
                // back.
                let two = b.i32(2);
                let oslot = b.remsi(s, two)?;
                let back = b.subi(s, two)?;
                let had = b.cmpi(ICmp::Sge, back, z)?;
                b.when(had, |b| owait(b, back))?;
                let held = self.slot_ref(b, wbuf, wslot, rb, cb)?;
                let cnt = b.load(pre[5], &[si])?;
                for c in 1..=j {
                    let cc = b.i32(c);
                    let is = b.cmpi(ICmp::Eq, cnt, cc)?;
                    b.when(is, |b| {
                        let zi = b.index(0);
                        let x = b.vload(blk.ins[0], &[zi, zi], &[c * tm, k])?;
                        let y = match glu {
                            Some(act) => {
                                // Each half's dot over its rows of the
                                // expert's block, rounded to bf16 as the
                                // select's rows land, then the GLU and the
                                // weight in f32, rounded once.
                                let h = n / 2;
                                let half = |b: &mut Body, at: i64| -> Built<V> {
                                    let w = self.load_rows(b, held, at, h)?;
                                    let w = b.convert_f(w, Elem::Bf16)?;
                                    let acc = b.splat_f(&[c * tm, h], Elem::F32, 0.0)?;
                                    let y = b.matmul(x, w, acc, true)?;
                                    let y = b.convert_f(y, Elem::Bf16)?;
                                    b.convert_f(y, Elem::F32)
                                };
                                let g = half(b, 0)?;
                                let u = half(b, h)?;
                                let a = glu_of(b, act, g, u, &[c * tm, h])?;
                                let wv = b.vload(blk.ins[2], &[zi, zi], &[c * tm, 128])?;
                                let wv = b.slice(wv, &[0, 0], &[c * tm, 1])?;
                                let wv = b.broadcast(wv, &[c * tm, h])?;
                                let a = b.mulf(a, wv)?;
                                b.convert_f(a, out_elem)?
                            }
                            None => {
                                let w = if self.pooled.is_some() {
                                    self.load_rows(b, held, 0, n)?
                                } else {
                                    b.vload_all(held)?
                                };
                                let w = b.convert_f(w, Elem::Bf16)?;
                                let acc = b.splat_f(&[c * tm, n], Elem::F32, 0.0)?;
                                let y = b.matmul(x, w, acc, orient == Orient::NMajor)?;
                                b.convert_f(y, out_elem)?
                            }
                        };
                        let z = b.i32(0);
                        let dst = b.ref_slice(obuf, &[oslot, z, z], &[1, c * tm, wo])?;
                        let dst = b.ref_squeeze(dst)?;
                        b.vstore_all(y, dst)?;
                        let (src, dst, sem) = ocopy(b, s, oslot, c)?;
                        b.dma_start(src, dst, sem)
                    })?;
                }
                // The last step waits for its copy and the one before it.
                let one = b.i32(1);
                let end = b.subi(ns, one)?;
                let at_end = b.cmpi(ICmp::Eq, s, end)?;
                b.when(at_end, |b| {
                    let z = b.i32(0);
                    let one = b.i32(1);
                    let prev = b.subi(s, one)?;
                    let had = b.cmpi(ICmp::Sge, prev, z)?;
                    b.when(had, |b| owait(b, prev))?;
                    owait(b, s)
                })
            })
        })
    }

    /// The gate-up kernel (`self`, landing its rows' GLU) and the down
    /// kernel (`dn`) on the same schedule as one: each step's GLU rows go
    /// straight into the down product in VMEM, never landing between the
    /// legs, and each expert's two blocks stream in beside each other. Takes
    /// what `kernel` (stepping) takes and the down bank last; the result is
    /// the down kernel's.
    pub fn mlp_kernel(&self, dn: &Gmm) -> Built<Compiled> {
        self.admit_mlp(dn)?;
        let (k, n, tm, j) = (self.k, self.n, self.tm, self.run);
        let half = n / 2;
        let (dk, dnn) = (dn.k, dn.n);
        if !self.stepping()
            || !dn.stepping()
            || self.glu.is_none()
            || dn.glu.is_some()
            || self.orient != Orient::NMajor
            || self.out != Elem::Bf16
            || dn.out != Elem::Bf16
            || self.w != Elem::Bf16
            || dn.w != Elem::Bf16
            || n % 32 != 0
            || dn.tiles != self.tiles
            || dn.tm != tm
            || dn.run != j
            || dn.experts != self.experts
            || dk != half
            || dn.out_width()? != dnn
        {
            return bad(format!("one kernel over {self:?} and {dn:?}"));
        }
        if self.pooled.is_some() != dn.pooled.is_some() {
            return bad("one bank in the pool and one not");
        }
        let glu = self.glu.expect("checked");
        let rows = self.tiles * tm;
        let (drb, dcb) = match dn.orient {
            Orient::NMajor => (dnn, dk),
            Orient::KMajor => (dk, dnn),
        };
        fn last(b: &mut Body, g: &Grid) -> Built<V> {
            let zero = b.index(0);
            let nt = b.load(g.prefetch[1], &[zero])?;
            let one = b.i32(1);
            let top = b.subi(nt, one)?;
            let z = b.i32(0);
            let top = b.maxsi(top, z)?;
            b.minsi(g.ids[1], top)
        }
        // A step's rows and their weights: `run` tiles from its first.
        let rows_of = |width: i64, elem: Elem| Operand {
            array: vec![rows, width],
            elem,
            block: vec![j * tm, width],
            window: Window::Element,
            index: Box::new(move |b: &mut Body, g: &Grid| {
                let s = last(b, g)?;
                let si = b.as_index(s)?;
                let t = b.load(g.prefetch[4], &[si])?;
                let tt = b.i32(tm);
                let at = b.muli(t, tt)?;
                let at = b.assume_multiple(at, tm)?;
                Ok(vec![at, b.i32(0)])
            }),
        };
        let whole = |dims: [i64; 2], elem: Elem| Operand {
            array: dims.to_vec(),
            elem,
            block: dims.to_vec(),
            window: Window::Any,
            index: Box::new(|b: &mut Body, _: &Grid| Ok(vec![b.i32(0), b.i32(0)])),
        };
        let vmem = 2 * j * tm * k * 2
            + 2 * n * k * 2
            + 2 * drb * dcb * 2
            + j * tm * n * 4
            + j * tm * dnn * 4
            + 2 * j * tm * dnn * 2
            + 2 * j * tm * 128 * 4;
        let floor = (32 << 20).min(self.vmem_cap);
        let limit = (vmem * 2 + (8 << 20)).clamp(floor, self.vmem_cap);
        let steps = self.steps();
        let kernel = Kernel {
            name: "gmm_mlp".into(),
            grid: vec![1, steps],
            semantics: vec![Sem::Arbitrary, Sem::Arbitrary],
            // Pooled: the gate-up bank's table, then the down bank's.
            prefetch: dn.with_table(self.with_table(vec![
                vec![steps],
                vec![1],
                vec![steps],
                vec![steps],
                vec![steps],
                vec![steps],
            ])),
            ins: vec![
                rows_of(k, Elem::Bf16),
                self.bank_operand()?,
                rows_of(128, Elem::F32),
                dn.bank_operand()?,
            ],
            outs: vec![whole([rows, dnn], Elem::Bf16)],
            vmem_limit: Some(limit as u64),
            scratch: vec![
                self.slots_ty(n, k, Elem::Bf16),
                MTy::Sem(vec![2]),
                dn.slots_ty(drb, dcb, Elem::Bf16),
                MTy::Sem(vec![2]),
                MTy::Ref(vec![2, j * tm, dnn], Elem::Bf16, Space::Vmem),
                MTy::Sem(vec![2]),
            ],
        };
        let dorient = dn.orient;
        kernel.build(|b, blk| {
            let (ubuf, usems, dbuf, dsems, obuf, osems) = (
                blk.scratch[0],
                blk.scratch[1],
                blk.scratch[2],
                blk.scratch[3],
                blk.scratch[4],
                blk.scratch[5],
            );
            let ubank = self.bank_ref(b, blk.ins[1])?;
            let dbank = dn.bank_ref(b, blk.ins[3])?;
            let outr = blk.outs[0];
            let pre = &blk.grid.prefetch;
            let tables = self
                .pooled
                .map(|_| (pre[pre.len() - 2], pre[pre.len() - 1]));
            let s = blk.grid.ids[1];
            // The copies of expert `ex`'s two blocks into slot `slot`.
            let wcopy = |b: &mut Body, ex: V, slot: V| -> Built<Vec<(V, V, V)>> {
                let z = b.i32(0);
                let dst = self.slot_ref(b, ubuf, slot, n, k)?;
                let sem = b.ref_slice(usems, &[slot], &[1])?;
                let sem = b.ref_squeeze(sem)?;
                let ddst = dn.slot_ref(b, dbuf, slot, drb, dcb)?;
                let dsem = b.ref_slice(dsems, &[slot], &[1])?;
                let dsem = b.ref_squeeze(dsem)?;
                if let Some((ut, dt)) = tables {
                    let mut out = self.panels(b, ubank, ut, ex, dst, sem)?;
                    out.extend(dn.panels(b, dbank, dt, ex, ddst, dsem)?);
                    return Ok(out);
                }
                let nn = b.i32(n);
                let at = b.muli(ex, nn)?;
                let src = b.ref_slice(ubank, &[at, z], &[n, k])?;
                let dd = b.i32(dnn);
                let dat = b.muli(ex, dd)?;
                let dsrc = match dorient {
                    Orient::NMajor => b.ref_slice(dbank, &[dat, z], &[dnn, dk])?,
                    Orient::KMajor => b.ref_slice(dbank, &[z, dat], &[dk, dnn])?,
                };
                Ok(vec![(src, dst, sem), (dsrc, ddst, dsem)])
            };
            let ocopy = |b: &mut Body, st: V, slot: V, c: i64| -> Built<(V, V, V)> {
                let z = b.i32(0);
                let si = b.as_index(st)?;
                let t = b.load(pre[4], &[si])?;
                let tt = b.i32(tm);
                let at = b.muli(t, tt)?;
                let at = b.assume_multiple(at, tm)?;
                let src = b.ref_slice(obuf, &[slot, z, z], &[1, c * tm, dnn])?;
                let src = b.ref_squeeze(src)?;
                let dst = b.ref_slice(outr, &[at, z], &[c * tm, dnn])?;
                let sem = b.ref_slice(osems, &[slot], &[1])?;
                let sem = b.ref_squeeze(sem)?;
                Ok((src, dst, sem))
            };
            let owait = |b: &mut Body, st: V| -> Built<()> {
                let two = b.i32(2);
                let slot = b.remsi(st, two)?;
                let si = b.as_index(st)?;
                let cnt = b.load(pre[5], &[si])?;
                for c in 1..=j {
                    let cc = b.i32(c);
                    let is = b.cmpi(ICmp::Eq, cnt, cc)?;
                    b.when(is, |b| {
                        let (src, dst, sem) = ocopy(b, st, slot, c)?;
                        b.dma_wait(sem, src, dst)
                    })?;
                }
                Ok(())
            };
            let zero = b.index(0);
            let ns = b.load(pre[1], &[zero])?;
            let live = b.cmpi(ICmp::Slt, s, ns)?;
            b.when(live, |b| {
                let si = b.as_index(s)?;
                let r = b.load(pre[2], &[si])?;
                let two = b.i32(2);
                let wslot = b.remsi(r, two)?;
                let z = b.i32(0);
                let one = b.i32(1);
                let before = b.subi(s, one)?;
                let before = b.maxsi(before, z)?;
                let bi = b.as_index(before)?;
                let rp = b.load(pre[2], &[bi])?;
                let at0 = b.cmpi(ICmp::Eq, s, z)?;
                let moved = b.cmpi(ICmp::Ne, rp, r)?;
                let first = b.select(at0, at0, moved)?;
                b.when(at0, |b| {
                    let ex = b.load(pre[0], &[si])?;
                    for (src, dst, sem) in wcopy(b, ex, wslot)? {
                        b.dma_start(src, dst, sem)?;
                    }
                    Ok(())
                })?;
                b.when(first, |b| {
                    let z = b.i32(0);
                    let waits = wcopy(b, z, wslot)?;
                    for (src, dst, sem) in waits {
                        b.dma_wait(sem, src, dst)?;
                    }
                    let nx = b.load(pre[3], &[si])?;
                    let has = b.cmpi(ICmp::Sge, nx, z)?;
                    b.when(has, |b| {
                        let one = b.i32(1);
                        let other = b.subi(one, wslot)?;
                        for (src, dst, sem) in wcopy(b, nx, other)? {
                            b.dma_start(src, dst, sem)?;
                        }
                        Ok(())
                    })
                })?;
                let two = b.i32(2);
                let oslot = b.remsi(s, two)?;
                let back = b.subi(s, two)?;
                let had = b.cmpi(ICmp::Sge, back, z)?;
                b.when(had, |b| owait(b, back))?;
                let uheld = self.slot_ref(b, ubuf, wslot, n, k)?;
                let dheld = dn.slot_ref(b, dbuf, wslot, drb, dcb)?;
                let cnt = b.load(pre[5], &[si])?;
                for c in 1..=j {
                    let cc = b.i32(c);
                    let is = b.cmpi(ICmp::Eq, cnt, cc)?;
                    b.when(is, |b| {
                        let zi = b.index(0);
                        let x = b.vload(blk.ins[0], &[zi, zi], &[c * tm, k])?;
                        // Each half's dot rounded to bf16 as the select's rows
                        // land, the GLU and the weight in f32, rounded once:
                        // the rows the gate-up kernel lands.
                        let halfdot = |b: &mut Body, at: i64| -> Built<V> {
                            let w = self.load_rows(b, uheld, at, half)?;
                            let acc = b.splat_f(&[c * tm, half], Elem::F32, 0.0)?;
                            let y = b.matmul(x, w, acc, true)?;
                            let y = b.convert_f(y, Elem::Bf16)?;
                            b.convert_f(y, Elem::F32)
                        };
                        let g = halfdot(b, 0)?;
                        let u = halfdot(b, half)?;
                        let a = glu_of(b, glu, g, u, &[c * tm, half])?;
                        let wv = b.vload(blk.ins[2], &[zi, zi], &[c * tm, 128])?;
                        let wv = b.slice(wv, &[0, 0], &[c * tm, 1])?;
                        let wv = b.broadcast(wv, &[c * tm, half])?;
                        let a = b.mulf(a, wv)?;
                        let hrows = b.convert_f(a, Elem::Bf16)?;
                        // The down product of those rows, as the down kernel's.
                        let wd = if dn.pooled.is_some() {
                            dn.load_rows(b, dheld, 0, dnn)?
                        } else {
                            b.vload_all(dheld)?
                        };
                        let acc = b.splat_f(&[c * tm, dnn], Elem::F32, 0.0)?;
                        let y = b.matmul(hrows, wd, acc, dorient == Orient::NMajor)?;
                        let y = b.convert_f(y, Elem::Bf16)?;
                        let z = b.i32(0);
                        let dst = b.ref_slice(obuf, &[oslot, z, z], &[1, c * tm, dnn])?;
                        let dst = b.ref_squeeze(dst)?;
                        b.vstore_all(y, dst)?;
                        let (src, dst, sem) = ocopy(b, s, oslot, c)?;
                        b.dma_start(src, dst, sem)
                    })?;
                }
                let one = b.i32(1);
                let end = b.subi(ns, one)?;
                let at_end = b.cmpi(ICmp::Eq, s, end)?;
                b.when(at_end, |b| {
                    let z = b.i32(0);
                    let one = b.i32(1);
                    let prev = b.subi(s, one)?;
                    let had = b.cmpi(ICmp::Sge, prev, z)?;
                    b.when(had, |b| owait(b, prev))?;
                    owait(b, s)
                })
            })
        })
    }

    /// The bank operand: the bank as it lies, or the u32 pool.
    fn bank_operand(&self) -> Built<Operand> {
        let (array, elem) = match self.pooled {
            Some(p) => {
                if self.orient != Orient::NMajor
                    || self.w != Elem::Bf16
                    || self.k % 128 != 0
                    || self.n % 16 != 0
                {
                    return bad(format!("a pooled bank of {self:?}"));
                }
                (vec![p.rows, 128], Elem::U32)
            }
            None => (self.bank_dims().to_vec(), self.w),
        };
        Ok(Operand {
            block: array.clone(),
            array,
            elem,
            window: Window::Any,
            index: Box::new(|b: &mut Body, _: &Grid| Ok(vec![b.i32(0), b.i32(0)])),
        })
    }

    /// The scalar-prefetched operands, the pooled bank's table last.
    fn with_table(&self, mut prefetch: Vec<Vec<i64>>) -> Vec<Vec<i64>> {
        if self.pooled.is_some() {
            prefetch.push(vec![self.experts]);
        }
        prefetch
    }

    /// The bank's ref as the kernel reads it: a pool reads as bf16 rows.
    fn bank_ref(&self, b: &mut Body, bank: V) -> Built<V> {
        match self.pooled {
            Some(_) => b.ref_bitcast(bank, Elem::Bf16),
            None => Ok(bank),
        }
    }

    /// The copies of pooled expert `ex`'s panels into `dst` (`[N, K]`), on
    /// `sem`: one `[N, 128]` panel each.
    fn panels(
        &self,
        b: &mut Body,
        rows: V,
        table: V,
        ex: V,
        dst: V,
        sem: V,
    ) -> Built<Vec<(V, V, V)>> {
        let Some(p) = self.pooled else {
            return bad("panels of a bank not in the pool");
        };
        let (n, k) = (self.n, self.k);
        let ei = b.as_index(ex)?;
        let base = b.load(table, &[ei])?;
        let off = b.i32(p.offset);
        let base = b.addi(base, off)?;
        let two = b.i32(2);
        let at = b.muli(base, two)?;
        let at = b.assume_multiple(at, 16)?;
        let z = b.i32(0);
        // The panels lie back to back: one copy of `[K / 128, N, 128]`.
        let src = b.ref_slice(rows, &[at, z], &[k / 128 * n, 128])?;
        let src = b.ref_reshape(src, &[k / 128, n, 128])?;
        Ok(vec![(src, dst, sem)])
    }

    /// A weight slot's scratch, two slots: `[2, rb, cb]`, or a pooled
    /// bank's panels as they land, `[2, K / 128, N, 128]`.
    fn slots_ty(&self, rb: i64, cb: i64, elem: Elem) -> MTy {
        if self.pooled.is_some() {
            MTy::Ref(vec![2, self.k / 128, self.n, 128], Elem::Bf16, Space::Vmem)
        } else {
            MTy::Ref(vec![2, rb, cb], elem, Space::Vmem)
        }
    }

    /// Slot `slot` of a weight scratch ([`Gmm::slots_ty`]).
    fn slot_ref(&self, b: &mut Body, buf: V, slot: V, rb: i64, cb: i64) -> Built<V> {
        let z = b.i32(0);
        let r = if self.pooled.is_some() {
            b.ref_slice(buf, &[slot, z, z, z], &[1, self.k / 128, self.n, 128])?
        } else {
            b.ref_slice(buf, &[slot, z, z], &[1, rb, cb])?
        };
        b.ref_squeeze(r)
    }

    /// Rows `[at, at + rows)` of the expert a slot holds (its slot ref),
    /// `[rows, K]`: a pooled bank's panels side by side.
    fn load_rows(&self, b: &mut Body, held: V, at: i64, rows: i64) -> Built<V> {
        let zi = b.index(0);
        let ri = b.index(at);
        if self.pooled.is_none() {
            return b.vload(held, &[ri, zi], &[rows, self.k]);
        }
        let mut parts = Vec::with_capacity((self.k / 128) as usize);
        for j in 0..self.k / 128 {
            let ji = b.index(j);
            let v = b.vload(held, &[ji, ri, zi], &[1, rows, 128])?;
            parts.push(
                b.op(
                    "vector.shape_cast",
                    &[v],
                    "",
                    &[MTy::Vector(vec![rows, 128], Elem::Bf16)],
                )[0],
            );
        }
        if parts.len() == 1 {
            return Ok(parts[0]);
        }
        b.concat(&parts, 1)
    }

    fn kernel_prefetching(&self) -> Built<Compiled> {
        let (k, n, tm, e) = (self.k, self.n, self.tm, self.experts);
        let rows = self.tiles * tm;
        let orient = self.orient;
        // An element window's row turns by its lag after the product.
        let cols = self.out_width()?;
        let element = matches!(self.cut()?, Cut::Element { .. });
        let (rb, cb) = match orient {
            Orient::NMajor => (n, k),
            Orient::KMajor => (k, cols),
        };
        // Expert `ex`'s first column (an element window's lane tile).
        let start = move |b: &mut Body, ex: V| -> Built<V> {
            let nn = b.i32(n);
            let at = b.muli(ex, nn)?;
            if !element {
                return Ok(at);
            }
            let lane = b.i32(128);
            let at = b.divsi(at, lane)?;
            let at = b.muli(at, lane)?;
            let top = b.i32(e * n - cols);
            let at = b.minsi(at, top)?;
            b.assume_multiple(at, 128)
        };
        fn last(b: &mut Body, g: &Grid) -> Built<V> {
            let zero = b.index(0);
            let nt = b.load(g.prefetch[1], &[zero])?;
            let one = b.i32(1);
            let top = b.subi(nt, one)?;
            let z = b.i32(0);
            let top = b.maxsi(top, z)?;
            b.minsi(g.ids[1], top)
        }
        let xs = Operand {
            array: vec![rows, k],
            elem: Elem::Bf16,
            block: vec![tm, k],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![last(b, g)?, b.i32(0)])),
        };
        let bank = self.bank_operand()?;
        let out_elem = self.out;
        let out = Operand {
            array: vec![rows, cols],
            elem: out_elem,
            block: vec![tm, cols],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![last(b, g)?, b.i32(0)])),
        };
        let bias = self.bias.then(|| Operand {
            array: vec![e, 1, n],
            elem: Elem::Bf16,
            block: vec![1, 1, n],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| {
                let t = last(b, g)?;
                let ex = b.load(g.prefetch[0], &[t])?;
                Ok(vec![ex, b.i32(0), b.i32(0)])
            }),
        });
        if self.bias && out_elem != Elem::Bf16 {
            return bad(format!("a {out_elem:?} result beside a bias"));
        }
        let wb = self.wbytes();
        let convert = if self.w == Elem::Bf16 {
            0
        } else {
            k * cols * 2
        };
        let vmem = 2 * tm * k * 2 + 2 * k * cols * wb + convert + 2 * tm * cols * 4;
        let floor = (32 << 20).min(self.vmem_cap);
        let limit = (vmem * 2 + (8 << 20)).clamp(floor, self.vmem_cap);
        let kernel = Kernel {
            name: "gmm".into(),
            grid: vec![1, self.tiles],
            semantics: vec![Sem::Arbitrary, Sem::Arbitrary],
            prefetch: self.with_table(vec![
                vec![self.tiles],
                vec![1],
                vec![self.tiles],
                vec![self.tiles],
            ]),
            ins: [Some(xs), Some(bank), bias].into_iter().flatten().collect(),
            outs: vec![out],
            vmem_limit: Some(limit as u64),
            scratch: vec![self.slots_ty(rb, cb, self.w), MTy::Sem(vec![2])],
        };
        kernel.build(|b, blk| {
            let (wbuf, sems) = (blk.scratch[0], blk.scratch[1]);
            let bank = self.bank_ref(b, blk.ins[1])?;
            let pre = &blk.grid.prefetch;
            let table = self.pooled.map(|_| pre[pre.len() - 1]);
            let t = blk.grid.ids[1];
            // The copies of expert `ex`'s weights into slot `s`.
            let copy = |b: &mut Body, ex: V, s: V| -> Built<Vec<(V, V, V)>> {
                let z = b.i32(0);
                let dst = self.slot_ref(b, wbuf, s, rb, cb)?;
                let sem = b.ref_slice(sems, &[s], &[1])?;
                let sem = b.ref_squeeze(sem)?;
                if let Some(table) = table {
                    return self.panels(b, bank, table, ex, dst, sem);
                }
                let at = start(b, ex)?;
                let src = match orient {
                    Orient::NMajor => b.ref_slice(bank, &[at, z], &[n, k])?,
                    Orient::KMajor => b.ref_slice(bank, &[z, at], &[k, cols])?,
                };
                Ok(vec![(src, dst, sem)])
            };
            let zero = b.index(0);
            let nt = b.load(pre[1], &[zero])?;
            let live = b.cmpi(ICmp::Slt, t, nt)?;
            b.when(live, |b| {
                let ti = b.as_index(t)?;
                let r = b.load(pre[2], &[ti])?;
                let two = b.i32(2);
                let slot = b.remsi(r, two)?;
                let z = b.i32(0);
                let one = b.i32(1);
                let before = b.subi(t, one)?;
                let before = b.maxsi(before, z)?;
                let bi = b.as_index(before)?;
                let rp = b.load(pre[2], &[bi])?;
                let at0 = b.cmpi(ICmp::Eq, t, z)?;
                let moved = b.cmpi(ICmp::Ne, rp, r)?;
                let first = b.select(at0, at0, moved)?;
                b.when(at0, |b| {
                    let ex = b.load(pre[0], &[ti])?;
                    for (src, dst, sem) in copy(b, ex, slot)? {
                        b.dma_start(src, dst, sem)?;
                    }
                    Ok(())
                })?;
                b.when(first, |b| {
                    let z = b.i32(0);
                    let waits = copy(b, z, slot)?;
                    for (src, dst, sem) in waits {
                        b.dma_wait(sem, src, dst)?;
                    }
                    let nx = b.load(pre[3], &[ti])?;
                    let has = b.cmpi(ICmp::Sge, nx, z)?;
                    b.when(has, |b| {
                        let one = b.i32(1);
                        let other = b.subi(one, slot)?;
                        for (src, dst, sem) in copy(b, nx, other)? {
                            b.dma_start(src, dst, sem)?;
                        }
                        Ok(())
                    })
                })?;
                let held = self.slot_ref(b, wbuf, slot, rb, cb)?;
                let x = b.vload_all(blk.ins[0])?;
                let w = if self.pooled.is_some() {
                    self.load_rows(b, held, 0, n)?
                } else {
                    b.vload_all(held)?
                };
                let w = b.convert_f(w, Elem::Bf16)?;
                let acc = b.splat_f(&[tm, cols], Elem::F32, 0.0)?;
                let y = b.matmul(x, w, acc, orient == Orient::NMajor)?;
                let y = if self.bias {
                    let row = b.vload_all(blk.ins[2])?;
                    let row = b.op(
                        "vector.shape_cast",
                        &[row],
                        "",
                        &[MTy::Vector(vec![1, n], Elem::Bf16)],
                    )[0];
                    let row = b.convert_f(row, Elem::F32)?;
                    let row = b.op(
                        "vector.broadcast",
                        &[row],
                        "",
                        &[MTy::Vector(vec![tm, n], Elem::F32)],
                    )[0];
                    b.addf(y, row)?
                } else {
                    y
                };
                let y = if element {
                    let ex = b.load(pre[0], &[ti])?;
                    let nn = b.i32(n);
                    let col = b.muli(ex, nn)?;
                    let at = start(b, ex)?;
                    let lag = b.subi(col, at)?;
                    let wide = b.i32(cols);
                    let by = b.subi(wide, lag)?;
                    let by = b.remsi(by, wide)?;
                    b.op(
                        "tpu.dynamic_rotate",
                        &[y, by],
                        "dimension = 1 : si32",
                        &[MTy::Vector(vec![tm, cols], Elem::F32)],
                    )[0]
                } else {
                    y
                };
                let y = b.convert_f(y, out_elem)?;
                b.vstore_all(y, blk.outs[0])
            })
        })
    }

    /// Whether [`Gmm::kernel`] builds for this spec, decided from the spec
    /// alone (no kernel is built): what a caller picks an arm by.
    pub fn admit(&self) -> Built<()> {
        if self.tm % 16 != 0 || self.tiles < 1 || self.k < 1 || self.n < 1 || self.experts < 1 {
            return bad(format!("{self:?}"));
        }
        let out_ok = matches!(self.out, Elem::F32 | Elem::Bf16);
        if self.stepping() {
            if !out_ok {
                return bad(format!("a {:?} result", self.out));
            }
            if self.glu.is_some()
                && (self.orient != Orient::NMajor || self.out != Elem::Bf16 || self.n % 32 != 0)
            {
                return bad(format!("a GLU over {self:?}"));
            }
            return self.admit_bank();
        }
        if self.prefetching() {
            if self.bias && self.out != Elem::Bf16 {
                return bad(format!("a {:?} result beside a bias", self.out));
            }
            return self.admit_bank();
        }
        if !matches!(
            self.w,
            Elem::Bf16 | Elem::F8E5m2 | Elem::F8E4m3fn | Elem::F4E2m1fn
        ) || (self.w == Elem::F4E2m1fn) != self.scaled
            || (self.scaled && (self.orient != Orient::KMajor || self.k % 32 != 0))
            || (self.tile
                && (self.w != Elem::F8E4m3fn || self.orient != Orient::KMajor || self.k % 128 != 0))
        {
            return bad(format!("{:?} weights (scaled {})", self.w, self.scaled));
        }
        let cut = self.cut()?;
        let cols = match cut {
            Cut::Blocked { tn } => tn,
            Cut::Element { width } => width,
        };
        if let Some(h) = self.sums
            && (!self.tile
                || self.experts != 1
                || h <= 0
                || h % 128 != 0
                || cols % h != 0
                || !matches!(cut, Cut::Blocked { .. }))
        {
            return bad(format!("{h}-wide head sums over {cols}-column blocks"));
        }
        if self.orient == Orient::NMajor && matches!(cut, Cut::Element { .. }) {
            return bad("an element window over rows");
        }
        if self.bias && matches!(cut, Cut::Element { .. }) {
            return bad("a bias over an element window");
        }
        if !out_ok || (self.bias && self.out != Elem::Bf16) {
            return bad(format!("a {:?} result (bias {})", self.out, self.bias));
        }
        self.admit_bank()
    }

    /// The bank operand's own condition ([`Gmm::bank_operand`]).
    fn admit_bank(&self) -> Built<()> {
        if self.pooled.is_some()
            && (self.orient != Orient::NMajor
                || self.w != Elem::Bf16
                || self.k % 128 != 0
                || self.n % 16 != 0)
        {
            return bad(format!("a pooled bank of {self:?}"));
        }
        Ok(())
    }

    /// Whether [`Gmm::mlp_kernel`] builds over this gate-up and `dn`, from
    /// the specs alone.
    pub fn admit_mlp(&self, dn: &Gmm) -> Built<()> {
        let (n, tm, j) = (self.n, self.tm, self.run);
        if !self.stepping()
            || !dn.stepping()
            || self.glu.is_none()
            || dn.glu.is_some()
            || self.orient != Orient::NMajor
            || self.out != Elem::Bf16
            || dn.out != Elem::Bf16
            || self.w != Elem::Bf16
            || dn.w != Elem::Bf16
            || n % 32 != 0
            || dn.tiles != self.tiles
            || dn.tm != tm
            || dn.run != j
            || dn.experts != self.experts
            || dn.k != n / 2
            || dn.out_width()? != dn.n
        {
            return bad(format!("one kernel over {self:?} and {dn:?}"));
        }
        if self.pooled.is_some() != dn.pooled.is_some() {
            return bad("one bank in the pool and one not");
        }
        self.admit()?;
        dn.admit()
    }

    pub fn kernel(&self) -> Built<Compiled> {
        self.admit()?;
        if self.stepping() {
            return self.kernel_steps();
        }
        if self.prefetching() {
            return self.kernel_prefetching();
        }
        if !matches!(
            self.w,
            Elem::Bf16 | Elem::F8E5m2 | Elem::F8E4m3fn | Elem::F4E2m1fn
        ) || (self.w == Elem::F4E2m1fn) != self.scaled
            || (self.scaled && (self.orient != Orient::KMajor || self.k % 32 != 0))
            || (self.tile
                && (self.w != Elem::F8E4m3fn || self.orient != Orient::KMajor || self.k % 128 != 0))
        {
            return bad(format!("{:?} weights (scaled {})", self.w, self.scaled));
        }
        let cut = self.cut()?;
        let (k, n, tm, e) = (self.k, self.n, self.tm, self.experts);
        let rows = self.tiles * tm;
        let (cols, nblocks) = match cut {
            Cut::Blocked { tn } => (tn, n / tn),
            Cut::Element { width } => (width, 1),
        };
        if let Some(h) = self.sums
            && (!self.tile
                || e != 1
                || h <= 0
                || h % 128 != 0
                || cols % h != 0
                || !matches!(cut, Cut::Blocked { .. }))
        {
            return bad(format!(
                "{h}-wide head sums over {cols}-column blocks of a [{k}, {e}x{n}] bank"
            ));
        }
        let out_width = self.out_width()?;
        let orient = self.orient;

        // The last tile the fire has (tile 0 when it has none).
        fn last(b: &mut Body, g: &Grid) -> Built<V> {
            let zero = b.index(0);
            let nt = b.load(g.prefetch[1], &[zero])?;
            let one = b.i32(1);
            let top = b.subi(nt, one)?;
            let z = b.i32(0);
            let top = b.maxsi(top, z)?;
            b.minsi(g.ids[1], top)
        }
        fn expert(b: &mut Body, g: &Grid) -> Built<V> {
            let t = last(b, g)?;
            b.load(g.prefetch[0], &[t])
        }

        let xs = Operand {
            array: vec![rows, k],
            elem: Elem::Bf16,
            block: vec![tm, k],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![last(b, g)?, b.i32(0)])),
        };
        // e2m1 codes enter as their bits (`u4`): Mosaic here has no f4 vector.
        let welem = if self.scaled { Elem::U4 } else { self.w };
        let bank = match (orient, cut) {
            (Orient::KMajor, Cut::Blocked { tn }) => Operand {
                array: self.bank_dims().to_vec(),
                elem: welem,
                block: vec![k, tn],
                window: Window::Blocked,
                index: Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    let per = b.i32(n / tn);
                    let at = b.muli(ex, per)?;
                    let at = b.addi(at, g.ids[0])?;
                    Ok(vec![b.i32(0), at])
                }),
            },
            (Orient::KMajor, Cut::Element { width }) => Operand {
                array: self.bank_dims().to_vec(),
                elem: welem,
                block: vec![k, width],
                window: Window::Element,
                index: Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    let nn = b.i32(n);
                    let col = b.muli(ex, nn)?;
                    let lane = b.i32(128);
                    let col = b.divsi(col, lane)?;
                    let col = b.muli(col, lane)?;
                    let top = b.i32(e * n - width);
                    let col = b.minsi(col, top)?;
                    // `E·N - width` is whole lane tiles too.
                    let col = b.assume_multiple(col, 128)?;
                    Ok(vec![b.i32(0), col])
                }),
            },
            (Orient::NMajor, Cut::Blocked { tn }) => Operand {
                array: self.bank_dims().to_vec(),
                elem: self.w,
                block: vec![tn, k],
                window: Window::Blocked,
                index: Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    let per = b.i32(n / tn);
                    let at = b.muli(ex, per)?;
                    let at = b.addi(at, g.ids[0])?;
                    Ok(vec![at, b.i32(0)])
                }),
            },
            (Orient::NMajor, Cut::Element { .. }) => return bad("an element window over rows"),
        };
        // The exponent bytes of the block's codes: the bank's columns, a row
        // per 32 codes of K.
        let groups = if self.tile { k / 128 } else { k / 32 };
        let scales = (self.scaled || self.tile).then(|| {
            let window = bank.window;
            let index: crate::lower::stablehlo::mosaic::IndexMap = match cut {
                Cut::Blocked { tn } => Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    let per = b.i32(n / tn);
                    let at = b.muli(ex, per)?;
                    let at = b.addi(at, g.ids[0])?;
                    Ok(vec![b.i32(0), at])
                }),
                Cut::Element { width } => Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    let nn = b.i32(n);
                    let col = b.muli(ex, nn)?;
                    let lane = b.i32(128);
                    let col = b.divsi(col, lane)?;
                    let col = b.muli(col, lane)?;
                    let top = b.i32(e * n - width);
                    let col = b.minsi(col, top)?;
                    let col = b.assume_multiple(col, 128)?;
                    Ok(vec![b.i32(0), col])
                }),
            };
            Operand {
                array: vec![groups, e * n],
                elem: if self.tile { Elem::F32 } else { Elem::U8 },
                block: vec![groups, cols],
                window,
                index,
            }
        });
        let bias = match cut {
            Cut::Blocked { tn } if self.bias => Some(Operand {
                array: vec![e, 1, n],
                elem: Elem::Bf16,
                block: vec![1, 1, tn],
                window: Window::Blocked,
                index: Box::new(move |b: &mut Body, g: &Grid| {
                    let ex = expert(b, g)?;
                    Ok(vec![ex, b.i32(0), g.ids[0]])
                }),
            }),
            Cut::Blocked { .. } | Cut::Element { .. } if self.bias => {
                return bad("a bias over an element window");
            }
            _ => None,
        };
        if !matches!(self.out, Elem::F32 | Elem::Bf16) || (self.bias && self.out != Elem::Bf16) {
            return bad(format!("a {:?} result (bias {})", self.out, self.bias));
        }
        let out = Operand {
            array: vec![rows, out_width],
            elem: self.out,
            block: vec![tm, cols],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![last(b, g)?, g.ids[0]])),
        };
        let sums = self.sums.map(|h| Operand {
            array: vec![rows, n / h * 128],
            elem: Elem::F32,
            block: vec![tm, cols / h * 128],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![last(b, g)?, g.ids[0]])),
        });

        let convert = if self.w == Elem::Bf16 {
            0
        } else {
            k * cols * 2
        };
        // The scaled codes' exponents widen to f32 beside them.
        let scaling = if self.scaled {
            2 * groups * cols + 4 * k * cols
        } else if self.widens() {
            2 * 4 * groups * cols + 4 * k * cols + 4 * groups * 128 * cols
        } else if self.tile {
            2 * 4 * groups * cols + 4 * tm * cols
        } else {
            0
        };
        let vmem = 2 * tm * k * 2
            + 2 * self.block_dma(cols)
            + convert
            + scaling
            + 2 * tm * cols * 4
            + self.sums.map_or(0, |h| 2 * tm * (cols / h * 128) * 4);
        // At least the compiler's own scoped default, where the device has it.
        let floor = (32 << 20).min(self.vmem_cap);
        let limit = (vmem * 2 + (8 << 20)).clamp(floor, self.vmem_cap);
        let kernel = Kernel {
            name: "gmm".into(),
            grid: vec![nblocks, self.tiles],
            semantics: vec![Sem::Arbitrary, Sem::Arbitrary],
            prefetch: vec![vec![self.tiles], vec![1]],
            ins: [Some(xs), Some(bank), scales, bias]
                .into_iter()
                .flatten()
                .collect(),
            outs: [Some(out), sums].into_iter().flatten().collect(),
            vmem_limit: Some(limit as u64),
            scratch: vec![],
        };
        kernel.build(|b, blk| {
            let zero = b.index(0);
            let nt = b.load(blk.grid.prefetch[1], &[zero])?;
            let live = b.cmpi(ICmp::Slt, blk.grid.ids[1], nt)?;
            b.when(live, |b| {
                let y = if self.widens() {
                    widen_dot(b, blk, tm, groups, cols)?
                } else if self.tile {
                    tile_dot(b, blk, tm, groups, cols)?
                } else {
                    let x = b.vload_all(blk.ins[0])?;
                    let w = b.vload_all(blk.ins[1])?;
                    let w = if self.scaled {
                        let s = b.vload_all(blk.ins[2])?;
                        scale_codes(b, w, s, groups, cols)?
                    } else {
                        b.convert_f(w, Elem::Bf16)?
                    };
                    let acc = b.splat_f(&[tm, cols], Elem::F32, 0.0)?;
                    b.matmul(x, w, acc, orient == Orient::NMajor)?
                };
                let y = if self.bias {
                    use crate::lower::stablehlo::mosaic::MTy;
                    let r = blk.ins[blk.ins.len() - 1];
                    let row = b.vload_all(r)?;
                    let row = b.op(
                        "vector.shape_cast",
                        &[row],
                        "",
                        &[MTy::Vector(vec![1, cols], Elem::Bf16)],
                    )[0];
                    let row = b.convert_f(row, Elem::F32)?;
                    let row = b.op(
                        "vector.broadcast",
                        &[row],
                        "",
                        &[MTy::Vector(vec![tm, cols], Elem::F32)],
                    )[0];
                    b.addf(y, row)?
                } else {
                    y
                };
                let Cut::Element { width } = cut else {
                    let y = b.convert_f(y, self.out)?;
                    b.vstore_all(y, blk.outs[0])?;
                    if let Some(h) = self.sums {
                        head_sums(b, blk.outs[0], blk.outs[1], tm, cols, h)?;
                    }
                    return Ok(());
                };
                // The expert's outputs turned to column 0 in VMEM (gathering
                // the rows at a per-row column offset afterwards relays every
                // row out: v6e gpt-oss, 0.2 ms a layer at 4096 tokens).
                let ex = expert(b, &blk.grid)?;
                let nn = b.i32(n);
                let col = b.muli(ex, nn)?;
                let lane = b.i32(128);
                let start = b.divsi(col, lane)?;
                let start = b.muli(start, lane)?;
                let top = b.i32(e * n - width);
                let start = b.minsi(start, top)?;
                let lag = b.subi(col, start)?;
                let wide = b.i32(width);
                let by = b.subi(wide, lag)?;
                let by = b.remsi(by, wide)?;
                let y = b.op(
                    "tpu.dynamic_rotate",
                    &[y, by],
                    "dimension = 1 : si32",
                    &[MTy::Vector(vec![tm, width], Elem::F32)],
                )[0];
                let y = b.convert_f(y, self.out)?;
                b.vstore_all(y, blk.outs[0])?;
                Ok(())
            })
        })
    }
}

/// `act(g) · u` over f32 `dims` vectors, as `linear::mlp`'s GLUs take it:
/// SwiGLU `g · σ(g) · u`, GeGLU `0.5 g (1 + tanh(√(2/π) (g + 0.044715 g³))) u`.
pub(crate) fn glu_of(
    b: &mut Body,
    act: crate::lower::stablehlo::linear::moe::ExpertGlu,
    g: V,
    u: V,
    dims: &[i64],
) -> Built<V> {
    let k = |b: &mut Body, x: f64| b.splat_f(dims, Elem::F32, x);
    let a = match act {
        crate::lower::stablehlo::linear::moe::ExpertGlu::Swiglu => {
            let m = k(b, -1.0)?;
            let ng = b.mulf(g, m)?;
            let e = b.exp(ng)?;
            let one = k(b, 1.0)?;
            let d = b.addf(e, one)?;
            let one = k(b, 1.0)?;
            let s = b.divf(one, d)?;
            b.mulf(g, s)?
        }
        crate::lower::stablehlo::linear::moe::ExpertGlu::GegluTanh => {
            let x2 = b.mulf(g, g)?;
            let x3 = b.mulf(x2, g)?;
            let c = k(b, 0.044715)?;
            let x3 = b.mulf(x3, c)?;
            let inner = b.addf(g, x3)?;
            let c = k(b, (2.0 / std::f64::consts::PI).sqrt())?;
            let inner = b.mulf(inner, c)?;
            let t = b.op(
                "math.tanh",
                &[inner],
                "fastmath = #arith.fastmath<none>",
                &[MTy::Vector(dims.to_vec(), Elem::F32)],
            )[0];
            let one = k(b, 1.0)?;
            let t = b.addf(t, one)?;
            let half = k(b, 0.5)?;
            let hx = b.mulf(g, half)?;
            b.mulf(hx, t)?
        }
    };
    b.mulf(a, u)
}

/// Each `h`-wide head's lane-wise partial sums of squares of the rows just
/// stored in `rows` (`[tm, cols]`, as the norm reads them): a slab of 256
/// rows at a time, the head's `h / 128` lane tiles widened to f32, squared
/// and summed into one, stored as the head's tile of `out`.
fn head_sums(b: &mut Body, rows: V, out: V, tm: i64, cols: i64, h: i64) -> Built<()> {
    let slab = tm.min(256);
    for r in (0..tm).step_by(slab as usize) {
        let n = slab.min(tm - r);
        let row = b.index(r);
        for head in 0..cols / h {
            let mut acc = b.splat_f(&[n, 128], Elem::F32, 0.0)?;
            for t in 0..h / 128 {
                let at = b.index(head * h + t * 128);
                let v = b.vload(rows, &[row, at], &[n, 128])?;
                let v = b.convert_f(v, Elem::F32)?;
                let sq = b.mulf(v, v)?;
                acc = b.addf(acc, sq)?;
            }
            let at = b.index(head * 128);
            b.vstore(acc, out, &[row, at])?;
        }
    }
    Ok(())
}

/// e4m3 codes `w` (`[K, cols]`) as bf16, each times its 128-code block's
/// f32 factor (`s`: `[K / 128, cols]`), the product rounded once, as the
/// bf16 deployment holds the weight.
/// A prompt tile's rows against block-FP8 codes (`ins[1]`, `[K, cols]`)
/// under f32 factors a 128 of K (`ins[2]`): the codes widened a chunk of K at
/// a time (four 128-code blocks) and each chunk's dot taken as it lands, so
/// the VPU widens the next chunk while the MXU contracts this one. f32
/// `[tm, cols]`.
fn widen_dot(
    b: &mut Body,
    blk: &crate::lower::stablehlo::mosaic::Blocks,
    tm: i64,
    groups: i64,
    cols: i64,
) -> Built<V> {
    let zero = b.index(0);
    let mut acc = b.splat_f(&[tm, cols], Elem::F32, 0.0)?;
    let mut g = 0;
    while g < groups {
        let n = (groups - g).min(4);
        let at = b.index(g * 128);
        let x = b.vload(blk.ins[0], &[zero, at], &[tm, n * 128])?;
        let w = b.vload(blk.ins[1], &[at, zero], &[n * 128, cols])?;
        let row = b.index(g);
        let s = b.vload(blk.ins[2], &[row, zero], &[n, cols])?;
        let w = widen_codes(b, w, s, n, cols)?;
        acc = b.matmul(x, w, acc, false)?;
        g += n;
    }
    Ok(acc)
}

fn widen_codes(b: &mut Body, w: V, s: V, groups: i64, cols: i64) -> Built<V> {
    use crate::lower::stablehlo::mosaic::MTy;
    let k = groups * 128;
    let f32s = |d: &[i64]| MTy::Vector(d.to_vec(), Elem::F32);
    let w = b.convert_f(w, Elem::F32)?;
    let s = b.op("vector.shape_cast", &[s], "", &[f32s(&[groups, 1, cols])])[0];
    let s = b.op("vector.broadcast", &[s], "", &[f32s(&[groups, 128, cols])])[0];
    let s = b.op("vector.shape_cast", &[s], "", &[f32s(&[k, cols])])[0];
    let w = b.mulf(w, s)?;
    b.convert_f(w, Elem::Bf16)
}

/// A tile's rows against block-FP8 codes (`ins[1]`, `[K, cols]` e4m3) under
/// f32 factors a 128 of K (`ins[2]`, `[K / 128, cols]`): a dot a 128-code
/// block of K, its f32 partial scaled by the block's factors and summed, f32
/// `[tm, cols]`. The codes enter the dot as e4m3 against the bf16 rows (each
/// code exact): widening them to bf16 on the VPU first holds a v6e to 0.87
/// TB/s of codes, against 1.43 as they are; widening each to f32 under its
/// factor, to 0.6.
fn tile_dot(
    b: &mut Body,
    blk: &crate::lower::stablehlo::mosaic::Blocks,
    tm: i64,
    groups: i64,
    cols: i64,
) -> Built<V> {
    use crate::lower::stablehlo::mosaic::MTy;
    let zero = b.index(0);
    let mut acc = b.splat_f(&[tm, cols], Elem::F32, 0.0)?;
    for g in 0..groups {
        let at = b.index(g * 128);
        let x = b.vload(blk.ins[0], &[zero, at], &[tm, 128])?;
        let w = b.vload(blk.ins[1], &[at, zero], &[128, cols])?;
        let z = b.splat_f(&[tm, cols], Elem::F32, 0.0)?;
        let p = b.matmul(x, w, z, false)?;
        let row = b.index(g);
        let s = b.vload(blk.ins[2], &[row, zero], &[1, cols])?;
        let s = b.op(
            "vector.broadcast",
            &[s],
            "",
            &[MTy::Vector(vec![tm, cols], Elem::F32)],
        )[0];
        let p = b.mulf(p, s)?;
        acc = b.addf(acc, p)?;
    }
    Ok(acc)
}

/// e2m1 codes `w` (`[K, cols]`, as `u4`) as bf16, each times
/// `2^(s - 127)` of its 32-code block's exponent byte (`s`: `[K / 32, cols]`),
/// built as f32 bits: an exact product, the codes holding two significant
/// bits. A magnitude code `m >= 2` is `2^((m >> 1) - 1) · (1 + (m & 1) / 2)`,
/// so its bits are `m << 22` with the exponent `s - 1` added; `m = 1` (0.5) is
/// that exponent alone and `m = 0` is zero.
fn scale_codes(b: &mut Body, w: V, s: V, groups: i64, cols: i64) -> Built<V> {
    use crate::lower::stablehlo::mosaic::MTy;
    let k = groups * 32;
    let int = |d: &[i64]| MTy::Vector(d.to_vec(), Elem::I32);
    let full = int(&[k, cols]);
    let splat = |b: &mut Body, x: i64, t: &MTy| {
        b.op(
            "arith.constant",
            &[],
            &format!("value = dense<{x}> : {t}"),
            std::slice::from_ref(t),
        )[0]
    };
    let bin = |b: &mut Body, op: &str, x: V, y: V| {
        let t = b.ty(x).clone();
        let attrs = if matches!(op, "arith.shli" | "arith.addi" | "arith.subi") {
            "overflowFlags = #arith.overflow<none>"
        } else {
            ""
        };
        b.op(op, &[x, y], attrs, &[t])[0]
    };
    // The block's exponent, less one, in an f32 exponent field, every code's.
    let g = int(&[groups, cols]);
    let e = b.op("arith.extui", &[s], "", std::slice::from_ref(&g))[0];
    let one = splat(b, 1, &g);
    let e = bin(b, "arith.subi", e, one);
    let at = splat(b, 23, &g);
    let e = bin(b, "arith.shli", e, at);
    let e = b.op("vector.shape_cast", &[e], "", &[int(&[groups, 1, cols])])[0];
    let e = b.op("vector.broadcast", &[e], "", &[int(&[groups, 32, cols])])[0];
    let e = b.op("vector.shape_cast", &[e], "", std::slice::from_ref(&full))[0];
    let c = b.op("arith.extui", &[w], "", std::slice::from_ref(&full))[0];
    let seven = splat(b, 7, &full);
    let m = bin(b, "arith.andi", c, seven);
    let eight = splat(b, 8, &full);
    let sign = bin(b, "arith.andi", c, eight);
    let at = splat(b, 28, &full);
    let sign = bin(b, "arith.shli", sign, at);
    let at = splat(b, 22, &full);
    let big = bin(b, "arith.shli", m, at);
    let big = bin(b, "arith.addi", big, e);
    let zero = splat(b, 0, &full);
    let neg = bin(b, "arith.subi", zero, m);
    let small = bin(b, "arith.andi", e, neg);
    let two = splat(b, 2, &full);
    let low = b.op(
        "arith.cmpi",
        &[m, two],
        "predicate = 6 : i64",
        &[MTy::Vector(vec![k, cols], Elem::Pred)],
    )[0];
    let t = b.op(
        "arith.select",
        &[low, small, big],
        "",
        std::slice::from_ref(&full),
    )[0];
    let bits = bin(b, "arith.ori", t, sign);
    let f = b.op(
        "arith.bitcast",
        &[bits],
        "",
        &[MTy::Vector(vec![k, cols], Elem::F32)],
    )[0];
    b.convert_f(f, Elem::Bf16)
}

/// Each token's rows of a grouped matmul's result summed, `tb` tokens a
/// grid step. An expert's rows lie in token order, so the rows a block's
/// tokens hold are one run per expert: the step copies those runs into
/// VMEM in whole chunks of rows (the next block's while it sums this one)
/// and sums them into its tokens by one one-hot dot. A one-hot sum over
/// every row reads `rows · tokens` cells: at a 1792-token fire of
/// Gemma-4-26B's 32-expert cut, 288 us a layer (v6e).
///
/// The rows' tokens land in VMEM once, at the first step, and each chunk's
/// are copied beside its rows by the vector unit: a step's copies are
/// issued one by one, and at two copies a chunk issuing them cost more than
/// moving their bytes (v6e, Qwen3.6-35B-A3B's cut, 1792 tokens: 127 of the
/// sum's 148 us). A step waits its copies out on one descriptor.
///
/// Operands: `start`, `count`, `off` i32 `[blocks · experts]` (SMEM): the
/// first row a block copies of each expert's run (a chunk boundary), the
/// chunks it copies, and its first buffer row; `tok` i32 `[rows, 128]`,
/// each row's token in all 128 lanes (-1 for a row no pair holds); `ys`
/// `[rows, n]` bf16. The result is `[blocks · tb, n]` in `out`.
#[derive(Clone, Copy, Debug)]
pub struct SegmentSum {
    pub rows: i64,
    pub n: i64,
    pub experts: i64,
    pub blocks: i64,
    /// Tokens a block: the one-hot's 128 lanes.
    pub tb: i64,
    /// Rows a copy moves (whole bf16 sublane tiles).
    pub chunk: i64,
    /// Buffer rows a block copies at most.
    pub depth: i64,
    pub vmem_cap: i64,
    /// The result's element: f32, or the f32 sum rounded to bf16 once.
    pub out: Elem,
}

impl SegmentSum {
    /// The buffer rows a block of `tb` tokens at fan-out `top_k` copies at
    /// most: its pairs, and up to a chunk short of whole chunks at each end
    /// of each expert's run.
    #[must_use]
    pub fn depth_of(tb: i64, top_k: i64, experts: i64, chunk: i64) -> i64 {
        (tb * top_k + 2 * experts * (chunk - 1) + chunk - 1) / chunk * chunk
    }

    fn vmem(&self) -> i64 {
        let (r, n, tb) = (self.depth, self.n, self.tb);
        let ob = i64::from(self.out.bits()) / 8;
        self.rows * 128 * 4
            + 2 * r * n * 2
            + 2 * r * 128 * 4
            + r * tb * 2
            + r * n * 2
            + tb * n * 4
            + 2 * tb * n * ob
    }

    /// Whether the kernel's buffers fit VMEM.
    #[must_use]
    pub fn fits(&self) -> bool {
        self.vmem() + (8 << 20) <= self.vmem_cap
    }

    pub fn kernel(&self) -> Built<Compiled> {
        let (rows, n, e, nb, tb, c, r) = (
            self.rows,
            self.n,
            self.experts,
            self.blocks,
            self.tb,
            self.chunk,
            self.depth,
        );
        if !matches!(tb, 128 | 256)
            || c % 16 != 0
            || r % c != 0
            || n % 128 != 0
            || rows % c != 0
            || !matches!(self.out, Elem::F32 | Elem::Bf16)
            || !self.fits()
        {
            return bad(format!("{self:?}"));
        }
        let any = |array: Vec<i64>, elem: Elem| Operand {
            array: array.clone(),
            elem,
            block: array,
            window: Window::Any,
            index: Box::new(|b: &mut Body, _: &Grid| Ok(vec![b.i32(0), b.i32(0)])),
        };
        let out_elem = self.out;
        let out = Operand {
            array: vec![nb * tb, n],
            elem: out_elem,
            block: vec![tb, n],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![g.ids[0], b.i32(0)])),
        };
        let limit = (self.vmem() + (16 << 20)).min(self.vmem_cap);
        let kernel = Kernel {
            name: "segment_sum".into(),
            grid: vec![nb],
            semantics: vec![Sem::Arbitrary],
            prefetch: vec![vec![nb * e], vec![nb * e], vec![nb * e]],
            ins: vec![
                any(vec![rows, 128], Elem::I32),
                any(vec![rows, n], Elem::Bf16),
            ],
            outs: vec![out],
            vmem_limit: Some(limit as u64),
            scratch: vec![
                MTy::Ref(vec![2, r, n], Elem::Bf16, Space::Vmem),
                MTy::Ref(vec![2, r, 128], Elem::I32, Space::Vmem),
                MTy::Sem(vec![2]),
                MTy::Ref(vec![rows, 128], Elem::I32, Space::Vmem),
                MTy::Sem(vec![1]),
            ],
        };
        kernel.build(|b, blk| {
            let (ybuf, tbuf, ysems, tokv, tsem) = (
                blk.scratch[0],
                blk.scratch[1],
                blk.scratch[2],
                blk.scratch[3],
                blk.scratch[4],
            );
            let (tok, ys) = (blk.ins[0], blk.ins[1]);
            let pre = &blk.grid.prefetch;
            let s = blk.grid.ids[0];
            // Block `at`'s copies into slot `slot`: its rows' chunks started,
            // and their tokens copied from VMEM.
            let copies = |b: &mut Body, at: V, slot: V| -> Built<()> {
                let z = b.i32(0);
                let ee = b.i32(e);
                let one = b.i32(1);
                b.for_range(z, ee, one, |b, x| {
                    let ne = b.i32(e);
                    let i = b.muli(at, ne)?;
                    let i = b.addi(i, x)?;
                    let i = b.as_index(i)?;
                    let first = b.load(pre[0], &[i])?;
                    let cnt = b.load(pre[1], &[i])?;
                    let off = b.load(pre[2], &[i])?;
                    let z = b.i32(0);
                    let one = b.i32(1);
                    b.for_range(z, cnt, one, |b, q| {
                        let cc = b.i32(c);
                        let qc = b.muli(q, cc)?;
                        let from = b.addi(first, qc)?;
                        let from = b.assume_multiple(from, c)?;
                        let to = b.addi(off, qc)?;
                        let to = b.assume_multiple(to, c)?;
                        let z = b.i32(0);
                        let ysrc = b.ref_slice(ys, &[from, z], &[c, n])?;
                        let ydst = b.ref_slice(ybuf, &[slot, to, z], &[1, c, n])?;
                        let ydst = b.ref_squeeze(ydst)?;
                        let ysem = b.ref_slice(ysems, &[slot], &[1])?;
                        let ysem = b.ref_squeeze(ysem)?;
                        b.dma_start(ysrc, ydst, ysem)?;
                        let fi = b.as_index(from)?;
                        let zi = b.index(0);
                        let t = b.vload(tokv, &[fi, zi], &[c, 128])?;
                        let t = b.shape_cast(t, &[1, c, 128])?;
                        let si = b.as_index(slot)?;
                        let ti = b.as_index(to)?;
                        b.vstore(t, tbuf, &[si, ti, zi])
                    })
                })
            };
            // Block `at`'s copies into slot `slot` waited for: as many chunks
            // as it started, on one chunk's descriptor.
            let waits = |b: &mut Body, at: V, slot: V| -> Built<()> {
                let ne = b.i32(e);
                let one = b.i32(1);
                let last = b.addi(at, one)?;
                let last = b.muli(last, ne)?;
                let last = b.subi(last, one)?;
                let li = b.as_index(last)?;
                let cnt = b.load(pre[1], &[li])?;
                let off = b.load(pre[2], &[li])?;
                let cc = b.i32(c);
                let total = b.divsi(off, cc)?;
                let total = b.addi(total, cnt)?;
                let z = b.i32(0);
                b.for_range(z, total, one, |b, _| {
                    let z = b.i32(0);
                    let ysrc = b.ref_slice(ys, &[z, z], &[c, n])?;
                    let ydst = b.ref_slice(ybuf, &[slot, z, z], &[1, c, n])?;
                    let ydst = b.ref_squeeze(ydst)?;
                    let ysem = b.ref_slice(ysems, &[slot], &[1])?;
                    let ysem = b.ref_squeeze(ysem)?;
                    b.dma_wait(ysem, ysrc, ydst)
                })
            };
            let z = b.i32(0);
            let two = b.i32(2);
            let slot = b.remsi(s, two)?;
            let at0 = b.cmpi(ICmp::Eq, s, z)?;
            // The buffers start zeroed: a row no block copied yet holds no
            // NaN for the one-hot's zeros to meet. The rows' tokens land
            // whole.
            b.when(at0, |b| {
                let sem = b.ref_squeeze(tsem)?;
                b.dma_start(tok, tokv, sem)?;
                let zy = b.splat_f(&[1, r, n], Elem::Bf16, 0.0)?;
                let zt = b.splat_i(&[1, r, 128], -1)?;
                for slot in 0..2 {
                    let at = b.index(slot);
                    let zi = b.index(0);
                    b.vstore(zy, ybuf, &[at, zi, zi])?;
                    b.vstore(zt, tbuf, &[at, zi, zi])?;
                }
                b.dma_wait(sem, tok, tokv)?;
                let z = b.i32(0);
                copies(b, z, z)
            })?;
            waits(b, s, slot)?;
            let one = b.i32(1);
            let next = b.addi(s, one)?;
            let last = b.i32(nb);
            let more = b.cmpi(ICmp::Slt, next, last)?;
            b.when(more, |b| {
                let one = b.i32(1);
                let other = b.subi(one, slot)?;
                copies(b, next, other)
            })?;
            let z = b.i32(0);
            let held = b.ref_slice(tbuf, &[slot, z, z], &[1, r, 128])?;
            let held = b.ref_squeeze(held)?;
            let toks = b.vload_all(held)?;
            // Each row's token across the block's `tb` lanes.
            let toks = b.concat(&vec![toks; (tb / 128) as usize], 1)?;
            let tbb = b.i32(tb);
            let base = b.muli(s, tbb)?;
            let base = b.broadcast_i(base, &[r, tb])?;
            let rel = b.subi(toks, base)?;
            let lanes = b.iota(&[r, tb], 1);
            let hit = b.cmpi(ICmp::Eq, rel, lanes)?;
            let on = b.splat_f(&[r, tb], Elem::Bf16, 1.0)?;
            let off = b.splat_f(&[r, tb], Elem::Bf16, 0.0)?;
            let hot = b.select(hit, on, off)?;
            let rows = b.ref_slice(ybuf, &[slot, z, z], &[1, r, n])?;
            let rows = b.ref_squeeze(rows)?;
            let rows = b.vload_all(rows)?;
            let acc = b.splat_f(&[tb, n], Elem::F32, 0.0)?;
            let y = b.matmul_tl(hot, rows, acc)?;
            let y = b.convert_f(y, out_elem)?;
            b.vstore_all(y, blk.outs[0])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gmm(n: i64, orient: Orient) -> Gmm {
        Gmm {
            tiles: 48,
            tm: 16,
            block_bytes: crate::lower::stablehlo::tuning::Tuning::DEFAULT.moe_gmm_block_bytes,
            vmem_cap: crate::lower::stablehlo::tuning::Tuning::DEFAULT.vmem_cap(),
            k: 2880,
            n,
            experts: 32,
            w: Elem::F8E5m2,
            orient,
            scaled: false,
            tile: false,
            bias: false,
            out: Elem::F32,
            prefetch: false,
            sums: None,
            run: 1,
            glu: None,
            pooled: None,
        }
    }

    #[test]
    fn gpt_oss_banks_cut_into_aligned_blocks() {
        // gate/up: 45 lane tiles an expert, blocks of 15.
        let g = gmm(5760, Orient::KMajor);
        assert_eq!(g.cut().unwrap(), Cut::Blocked { tn: 1920 });
        assert_eq!(g.out_width().unwrap(), 5760);
        // down: 22.5 lane tiles an expert, one 23-tile window each.
        let d = gmm(2880, Orient::KMajor);
        assert_eq!(d.cut().unwrap(), Cut::Element { width: 2944 });
        // Each window's row turned by its lag (0 or 64 lanes) to column 0.
        let module = d.kernel().unwrap().module;
        assert!(module.contains("element_window") && module.contains("dynamic_rotate"));
    }
}
