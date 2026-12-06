//! The contraction skeletons: pie's own decode GEMMs (`gemv`, the few-rows
//! kernel, `skinny`), each a hand-written parallel skeleton
//! (`linear/contract.cuh`) that hands its products, a few elements of one
//! row of the product tile at a time, to an epilogue body through the hooks
//! of `TileHook`.
//!
//! - **The epilogue** ([`Epilogue`]): an anchored region's (poem-loop's
//!   [`Anchored`]) epilogue scheduled and printed by the row skeleton's printer
//!   ([`crate::kernels_cuda::synth::Body`]), whose hooks the tile hook provides, `f.ld(k,
//!   e)` reading the parts' products below the parts and the inputs above.
//!   No epilogue is the plain store: each product stored as it is. A
//!   pointwise region's body is the same at every width, so one epilogue
//!   serves every `n`; one that combines a head's columns (its span: a
//!   head's norm, a rotary pair), reads a column's index or lands its
//!   results in windows (a split's pieces) is of its own `n` alone, and
//!   only the skinny skeleton, whose tile holds whole heads, fires a span.
//!   An input is bf16, or i32 one element a row (a row's position).
//! - **The skeletons** ([`Skeleton`]): which shapes each covers, and its fire with
//!   an epilogue filled in.
//! - **Identity.** One generated unit a body, `linear/hooked/<hash>.cu`:
//!   the skeletons' header and the body's source; one kernel a skeleton, its
//!   shape class (warps, rows, splits) and the body's planes. The disk cache
//!   keys the unit's text, the headers and the instantiation, as it does a
//!   carried unit's.
//! - **Loading.** A kernel loads on its first fire, as a carried kernel
//!   does: the plain store's body is fixed, and the
//!   tuner fires it before a capture. An anchored region a load forms
//!   loads with the model, every kernel a fire of it may take
//!   ([`Epilogue::load_every`]).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::kernels_cuda::elemwise::skeleton::{Cache, Store};
use dtype::Dtype;
pub use poem_loop::anchor::{
    Anchored, CacheDtype, CachePlane, Contraction, Input, Layout, Paged, Pointwise, Quant, Window,
};

/// Where a paged epilogue's cache rows live, past each result's own plane
/// (a cache's, `outs[k]`): which of the fire's rows are live (`valid`, a
/// byte a row, or 0: every one), a page's rows, and the bytes from one
/// page's rows to the next page's in the key plane and in the value plane
/// (0: the pages lie one right after another).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Paging {
    pub valid: u64,
    pub page_size: u32,
    pub page_stride: [u64; 2],
}

impl Paging {
    /// The elements of `paged`'s plane between two pages' rows.
    fn stride_of(&self, paged: &Paged) -> u32 {
        let bytes = self.page_stride[usize::from(paged.plane == CachePlane::Values)];
        let element = match paged.dtype {
            CacheDtype::E4m3 { .. } => 1,
            CacheDtype::Bf16 => 2,
        };
        u32::try_from(bytes / element).unwrap_or(0)
    }
}
use poem_loop::{Binary, Literal, Op, Region, Shape};

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Kernel, Root, refuse};
use crate::kernels_cuda::synth::Body;
use crate::kernels_cuda::tuning::Tuning;

const OP: &str = "linear.skeleton";

/// The struct every epilogue body defines, in the namespace its unit puts
/// it in.
const BODY: &str = "::pie::linear::hooked::Body";

/// The most inputs and results an epilogue's planes carry.
pub(crate) const MAX_INS: usize = 8;
pub(crate) const MAX_OUTS: usize = 4;

/// `pie::linear::EpiIn`, field for field: an input's element `(row, col)`
/// at `base[row * row_stride + (col % period) * col_stride]` (`period` 0:
/// the column as it is), bf16 (`dtype` 0) or i32 (1).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct In {
    base: u64,
    row_stride: i64,
    col_stride: i64,
    dtype: i64,
    period: i64,
}

impl In {
    const fn of(base: u64, row_stride: i64, col_stride: i64) -> In {
        In {
            base,
            row_stride,
            col_stride,
            dtype: 0,
            period: 0,
        }
    }

    /// A tile of the product's extent, its rows `ld` apart (a residual).
    #[must_use]
    pub const fn tile(base: u64, ld: u32) -> In {
        In::of(base, ld as i64, 1)
    }

    /// A vector one a column, every row reading it (a bias).
    #[must_use]
    pub const fn column(base: u64) -> In {
        In::of(base, 0, 1)
    }

    /// A vector of a head `size` columns wide, every head reading it (a
    /// head's norm weight).
    #[must_use]
    pub const fn head(base: u64, size: u32) -> In {
        In {
            period: size as i64,
            ..In::of(base, 0, 1)
        }
    }

    /// A vector one a row (a row's scale).
    #[must_use]
    pub const fn row(base: u64) -> In {
        In::of(base, 1, 0)
    }

    /// One element a row at column `axis` of a `stride`-wide row
    /// (`base[row * stride + axis]`, e.g. an M-RoPE position axis).
    #[must_use]
    pub const fn row_axis(base: u64, stride: u32, axis: u32, elem_bytes: u64) -> In {
        In::of(base + axis as u64 * elem_bytes, stride as i64, 0)
    }

    /// One value for the whole tile (a layer's scale).
    #[must_use]
    pub const fn one(base: u64) -> In {
        In::of(base, 0, 0)
    }

    /// The same input stored as i32 (a row's position).
    #[must_use]
    pub const fn i32(self) -> In {
        In { dtype: 1, ..self }
    }

    /// How its elements are stored.
    #[must_use]
    pub const fn dtype(self) -> Dtype {
        if self.dtype == 1 {
            Dtype::I32
        } else {
            Dtype::Bf16
        }
    }

    /// The same input read from tile row `row` on: a run of the tile's rows
    /// served apart.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub(crate) const fn at_row(self, row: usize) -> In {
        let size = if self.dtype == 1 { 4 } else { 2 };
        In {
            base: self.base + (row as i64 * self.row_stride * size) as u64,
            ..self
        }
    }

    /// Its first element's address.
    #[cfg(feature = "cuda")]
    pub(crate) const fn base(self) -> u64 {
        self.base
    }

    /// The input kind its strides read.
    const fn kind(self) -> Input {
        match (self.row_stride, self.col_stride) {
            (0, 0) => Input::One,
            (0, _) if self.period > 0 => Input::Head(self.period as u32),
            (0, _) => Input::Column,
            (_, 0) => Input::Row,
            _ => Input::Tile,
        }
    }

    /// Whether this plane matches `expected` (`RowAxis` checks `row_stride`).
    const fn matches_kind(self, expected: Input) -> bool {
        match expected {
            Input::RowAxis { stride, .. } => {
                self.col_stride == 0 && self.row_stride == stride as i64
            }
            other => {
                matches!(
                    (self.kind(), other),
                    (Input::One, Input::One)
                        | (Input::Column, Input::Column)
                        | (Input::Row, Input::Row)
                        | (Input::Tile, Input::Tile)
                ) || matches!((self.kind(), other), (Input::Head(a), Input::Head(b)) if a == b)
            }
        }
    }
}

/// An anchored region's epilogue printed for the skeletons' hook: the body,
/// what its planes are, and whether each product rounds to bf16 before the
/// body reads it.
#[derive(Clone, Debug)]
pub struct Epilogue {
    /// The epilogue's region (the plain store's where it has none).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    region: Region,
    body: Body,
    root: Root,
    parts: u32,
    inputs: Vec<Input>,
    results: usize,
    round: bool,
    /// The plain store: no epilogue.
    plain: bool,
    /// The cuBLASLt epilogue that lands what this one does, where one does.
    lt: Option<LtEpilogue>,
    /// The window of the tile each result lands, or none: every column.
    windows: Vec<Window>,
    /// The columns of each group the body combines within (a head), 1
    /// where it is pointwise ([`Pointwise::span`]).
    span: u32,
    /// The tile's columns, where the body is of them alone (it combines
    /// columns, reads a column's index or lands windows): a fire of any
    /// other `n` is no fire of it.
    fixed: Option<u32>,
    /// How each input is stored: bf16, or i32 (a row's position).
    stored: Vec<Dtype>,
    /// Each result's cache, where it lands in one ([`Paged`]).
    paged: Vec<Option<Paged>>,
    /// Tier 2 `SpecScalar` raw 32-bit words passed by value in `struct Body`.
    spec_bits: Vec<u32>,
    /// What [`PartialEq`] compares, hashed once: the key the row leg's
    /// table finds this epilogue's leg by ([`RowLeg::of`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    key: u64,
}

/// What cuBLASLt's own epilogues land over one dense bank's products: a
/// bias a column, a ReLU, or a bias then a ReLU, each summed in f32 and
/// stored once to bf16. Its GELU is none of these: its GELU after a bias
/// lands up to 6 bf16 ulps from the tanh GELU at a prefill's rows (a
/// 14336-column bank over 5120), past the 3 an epilogue of one product is
/// held to, and erf's has no cuBLASLt form. An anchored region whose
/// epilogue is one of these over its products as they are summed (its
/// contraction declares no rounding of them) lands exactly what cuBLASLt
/// does, and may run as a cuBLASLt product with it: one more fused
/// candidate the GEMM tuner times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LtEpilogue {
    Bias,
    Relu,
    ReluBias,
}

impl LtEpilogue {
    const ALL: [LtEpilogue; 3] = [LtEpilogue::Bias, LtEpilogue::Relu, LtEpilogue::ReluBias];

    /// Whether it reads a bias, its one input.
    #[must_use]
    pub const fn biased(self) -> bool {
        matches!(self, LtEpilogue::Bias | LtEpilogue::ReluBias)
    }

    /// What it lands of the product `y` (and the bias `b`), in f32.
    fn of(self, y: f32, b: f32) -> f32 {
        let x = if self.biased() { y + b } else { y };
        match self {
            LtEpilogue::Bias => x,
            LtEpilogue::Relu | LtEpilogue::ReluBias => x.max(0.0),
        }
    }

    /// The one of these `region` lands over one f32 product (and a bias
    /// where `inputs` is a vector a column), probed by the interpreter over
    /// products off the bf16 grid: each result the bits cuBLASLt's sum and
    /// one store land.
    fn matching(region: &Region, inputs: &[Input]) -> Option<LtEpilogue> {
        let biased = match inputs {
            [] => false,
            [Input::Column] => true,
            _ => return None,
        };
        if region.results.len() != 1 || region.params.len() != 1 + usize::from(biased) {
            return None;
        }
        const WIDTH: usize = 64;
        let probe = Region {
            width: WIDTH as u32,
            ..region.clone()
        };
        let bf16 = poem_loop::skeleton::round_bf16;
        #[allow(clippy::cast_precision_loss)]
        let y: Vec<f32> = (0..WIDTH).map(|i| (i as f32 - 31.5) * 0.190_137).collect();
        #[allow(clippy::cast_precision_loss)]
        let b: Vec<f32> = (0..WIDTH)
            .map(|i| bf16(((i * 37) % 11) as f32 * 0.21 - 1.0))
            .collect();
        let mut args = vec![poem_loop::interp::Arg::Row(y.clone())];
        if biased {
            args.push(poem_loop::interp::Arg::Row(b.clone()));
        }
        let landed = poem_loop::interp::eval(&probe, &args).ok()?;
        let landed = landed.first()?;
        LtEpilogue::ALL
            .into_iter()
            .filter(|lt| lt.biased() == biased)
            .find(|lt| (0..WIDTH).all(|i| landed[i].to_bits() == bf16(lt.of(y[i], b[i])).to_bits()))
    }
}

impl PartialEq for Epilogue {
    fn eq(&self, other: &Epilogue) -> bool {
        self.body == other.body
            && self.parts == other.parts
            && self.inputs == other.inputs
            && self.results == other.results
            && self.round == other.round
            && self.windows == other.windows
            && self.fixed == other.fixed
            && self.stored == other.stored
            && self.paged == other.paged
    }
}

impl Eq for Epilogue {}

impl Epilogue {
    /// `anchored`'s epilogue printed for the skeletons' hook, or why no skeleton
    /// takes it: a skeleton reads bf16 operands as they are stored (a prologue
    /// runs as a region of its own before the product), rounds a product to
    /// bf16 or not at all, and lands bf16 planes; its inputs bf16.
    pub fn of(anchored: &Anchored) -> Result<Epilogue, Error> {
        let inputs = anchored.epilogue.as_ref().map_or(0, |e| e.inputs.len());
        Epilogue::of_stored(anchored, &vec![Dtype::Bf16; inputs])
    }

    /// [`Epilogue::of`] with its inputs stored as `stored` says: bf16, or
    /// i32 where an input is one element a row or one value (a position).
    pub fn of_stored(anchored: &Anchored, stored: &[Dtype]) -> Result<Epilogue, Error> {
        anchored
            .verify()
            .map_err(|why| refuse(OP, format!("not an anchored region: {why}")))?;
        let c = &anchored.contraction;
        if anchored.prologue.is_some() {
            return Err(refuse(
                OP,
                "a prologue: the skeletons read the operand as it is stored, and one runs as its \
                 own region before the product",
            ));
        }
        if c.quant != Quant::Plain(Dtype::Bf16) {
            return Err(refuse(
                OP,
                format!(
                    "the operands are stored {:?}, and the skeletons read bf16",
                    c.quant
                ),
            ));
        }
        let round = match c.acc {
            None => false,
            Some(Dtype::Bf16) => true,
            Some(other) => {
                return Err(refuse(
                    OP,
                    format!("the products round to {other:?}, and the skeletons round to bf16"),
                ));
            }
        };
        let parts = c.layout.parts();
        let (region, inputs) = match &anchored.epilogue {
            Some(Pointwise { region, inputs }) => (region.clone(), inputs.clone()),
            None => (store(c.n, parts), Vec::new()),
        };
        if inputs.len() > MAX_INS || region.results.len() > MAX_OUTS {
            return Err(refuse(
                OP,
                format!(
                    "an epilogue of {} input(s) and {} result(s), past the skeletons' {MAX_INS} and \
                     {MAX_OUTS}",
                    inputs.len(),
                    region.results.len()
                ),
            ));
        }
        if region
            .rounds
            .iter()
            .any(|(v, dtype)| region.results.contains(v) && *dtype != Dtype::Bf16)
        {
            return Err(refuse(OP, "a result stored other than bf16"));
        }
        if stored.len() != inputs.len() {
            return Err(refuse(OP, "the inputs' dtypes are not one an input"));
        }
        for (input, dtype) in inputs.iter().zip(stored) {
            let held = match dtype {
                Dtype::Bf16 => true,
                Dtype::I32 => matches!(input, Input::Row | Input::RowAxis { .. } | Input::One),
                _ => false,
            };
            if !held {
                return Err(refuse(
                    OP,
                    format!(
                        "an input {input:?} stored {dtype:?}: the skeletons read bf16, and i32 one \
                         element a row or one value"
                    ),
                ));
            }
        }
        let body = Body::of(&region).map_err(|why| refuse(OP, why.to_string()))?;
        let plain = anchored.epilogue.is_none();
        let root = unit(&body)?;
        let windows = anchored.windows.clone();
        let eights = |w: &Window| {
            w.from.is_multiple_of(8)
                && w.width.is_multiple_of(8)
                && w.head.is_multiple_of(8)
                && w.stride.is_multiple_of(8)
        };
        let strided_paged = windows
            .iter()
            .zip(&anchored.paged)
            .any(|(w, p)| !w.whole() && p.is_some());
        if strided_paged {
            return Err(refuse(OP, "a paged result lands a whole window of its row"));
        }
        if !windows.iter().all(eights) {
            return Err(refuse(
                OP,
                "a result's window is no whole run of eight columns, and the skeletons store \
                 whole runs",
            ));
        }
        let span = anchored.epilogue.as_ref().map_or(1, |e| e.span(c.n));
        let columned = region.ops.iter().any(|op| matches!(op, Op::Column));
        let fixed = (span > 1 || columned || !windows.is_empty()).then_some(c.n);
        let lt = if parts == 1 && !round && !plain && fixed.is_none() {
            LtEpilogue::matching(&region, &inputs)
        } else {
            None
        };
        let results = region.results.len();
        let stored = stored.to_vec();
        let paged = anchored.paged.clone();
        let spec_bits: Vec<u32> = body.specs.iter().map(|s| s.to_bits()).collect();
        let key = poem_loop::fnv1a64(
            format!(
                "{:016x}{parts}{inputs:?}{results}{round}{windows:?}{fixed:?}{stored:?}{paged:?}{spec_bits:?}",
                body.hash
            )
            .as_bytes(),
        );
        Ok(Epilogue {
            lt,
            results,
            region,
            body,
            root,
            parts,
            inputs,
            round,
            plain,
            windows,
            span,
            fixed,
            stored,
            paged,
            spec_bits,
            key,
        })
    }

    /// `anchored`'s epilogue ([`Epilogue::of`]), one for the life of the
    /// process: the same reference for every call with the same region.
    pub fn interned(anchored: &Anchored) -> Result<&'static Epilogue, Error> {
        let inputs = anchored.epilogue.as_ref().map_or(0, |e| e.inputs.len());
        Epilogue::interned_stored(anchored, &vec![Dtype::Bf16; inputs])
    }

    /// [`Epilogue::of_stored`], one for the life of the process.
    pub fn interned_stored(
        anchored: &Anchored,
        stored: &[Dtype],
    ) -> Result<&'static Epilogue, Error> {
        static EPILOGUES: OnceLock<Mutex<HashMap<u64, &'static Epilogue>>> = OnceLock::new();
        let key =
            anchored.key() ^ poem_loop::fnv1a64(format!("{stored:?}").as_bytes()).rotate_left(29);
        let table = EPILOGUES.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(found) = table
            .lock()
            .expect("epilogue table lock poisoned")
            .get(&key)
        {
            return Ok(found);
        }
        let made: &'static Epilogue = Box::leak(Box::new(Epilogue::of_stored(anchored, stored)?));
        Ok(*table
            .lock()
            .expect("epilogue table lock poisoned")
            .entry(key)
            .or_insert(made))
    }

    /// The plain store over one dense bank: each product rounded to bf16, as
    /// the unfused product stores it.
    #[must_use]
    pub fn store() -> &'static Epilogue {
        static STORE: OnceLock<&'static Epilogue> = OnceLock::new();
        STORE.get_or_init(|| {
            Epilogue::interned(&Anchored::plain(rule(Layout::Dense)))
                .expect("the plain store is an epilogue the skeletons take")
        })
    }

    /// The products each `(m, n)` has, one a packed part.
    #[must_use]
    pub const fn parts(&self) -> u32 {
        self.parts
    }

    /// What its inputs are, in order.
    #[must_use]
    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    /// The tiles it lands.
    #[must_use]
    pub const fn results(&self) -> usize {
        self.results
    }

    /// The cuBLASLt epilogue that lands what it does, where one does.
    #[must_use]
    pub const fn lt(&self) -> Option<LtEpilogue> {
        self.lt
    }

    /// Whether each product rounds to bf16 before the body reads it.
    #[must_use]
    pub const fn rounds(&self) -> bool {
        self.round
    }

    /// The bytes of one product as the unfused leg lands it: bf16 where
    /// it rounds, its f32 sum where it does not.
    #[must_use]
    pub const fn product_bytes(&self) -> usize {
        if self.round { 2 } else { 4 }
    }

    /// Whether it is the plain store, no epilogue at all.
    #[must_use]
    pub const fn plain(&self) -> bool {
        self.plain
    }

    /// The columns of each group its body combines within: 1 where it is
    /// pointwise.
    #[must_use]
    pub const fn span(&self) -> u32 {
        self.span
    }

    /// The window of the tile result `k` lands at `n` columns.
    #[must_use]
    pub fn window(&self, k: usize, n: u32) -> Window {
        self.windows.get(k).copied().unwrap_or(Window::of(0, n))
    }

    /// Whether it serves a tile of `n` columns: any, or the one its body is
    /// of alone.
    #[must_use]
    pub fn fits(&self, n: u32) -> bool {
        self.fixed.is_none_or(|fixed| fixed == n)
    }

    /// The printed body's hash: its part of a kernel's key.
    #[must_use]
    pub const fn hash(&self) -> u64 {
        self.body.hash
    }

    /// Result `k`'s cache, where it lands in one.
    #[must_use]
    pub fn paged(&self, k: usize) -> Option<Paged> {
        self.paged.get(k).copied().flatten()
    }

    /// Whether any result lands in a cache.
    #[must_use]
    pub fn pages(&self) -> bool {
        self.paged.iter().any(Option::is_some)
    }

    /// The floats its body tables what a column alone computes in.
    #[must_use]
    pub const fn table(&self) -> u32 {
        self.body.table
    }

    /// The `struct Body` by-value kernel launch argument: either the empty
    /// 1-byte C++ struct placeholder or the packed Tier 2 `SpecScalar` words.
    #[must_use]
    pub(crate) fn body_arg(&self) -> crate::kernels_cuda::jit::ArgValue<'_> {
        static NO_FIELDS: u8 = 0;
        if self.spec_bits.is_empty() {
            crate::kernels_cuda::jit::ArgValue::of(&NO_FIELDS)
        } else {
            crate::kernels_cuda::jit::ArgValue::of_slice(&self.spec_bits)
        }
    }

    /// The kernel of skeleton template `template` (`::pie::linear::<template>`)
    /// at its shape class `class` with this body filled in.
    pub(crate) fn kernel(&self, template: &str, class: &str) -> &'static Kernel {
        crate::kernels_cuda::jit::generated(
            self.root,
            &format!(
                "::pie::linear::{template}<{BODY}, {class}, {}, {}, {}, {}>",
                self.parts,
                self.inputs.len(),
                self.results,
                self.round
            ),
        )
    }

    /// The `pie::linear::Epi<IN, OUT>` a fire passes: `ins` (one a region
    /// input, each of its kind) and `outs` (one a result, each `m` rows of
    /// its window of the `n`-column tile, as wide a row).
    pub(crate) fn planes(
        &self,
        ins: &[In],
        outs: &[u64],
        n: u32,
        paging: Option<Paging>,
    ) -> Result<Vec<u64>, Error> {
        if self.pages() && paging.is_none() {
            return Err(refuse(OP, "a paged result fired with no paging"));
        }
        if ins.len() != self.inputs.len() || outs.len() != self.results {
            return Err(refuse(
                OP,
                format!(
                    "the epilogue takes {} input and {} result planes and the fire passes {} and \
                     {}",
                    self.inputs.len(),
                    self.results,
                    ins.len(),
                    outs.len()
                ),
            ));
        }
        for (k, ((input, kind), dtype)) in
            ins.iter().zip(&self.inputs).zip(&self.stored).enumerate()
        {
            if input.base == 0 || !input.matches_kind(*kind) || input.dtype() != *dtype {
                return Err(refuse(
                    OP,
                    format!("input {k} is not a {kind:?} plane stored {dtype:?}"),
                ));
            }
        }
        if outs.contains(&0) {
            return Err(refuse(OP, "a result's plane is null"));
        }
        // The inputs and one unread past them, the results, then each
        // result's row and its window's columns.
        let mut words: Vec<u64> = ins
            .iter()
            .chain([&In::one(0)])
            .flat_map(|p| {
                [
                    p.base,
                    p.row_stride.cast_unsigned(),
                    p.col_stride.cast_unsigned(),
                    p.dtype.cast_unsigned(),
                    p.period.cast_unsigned(),
                ]
            })
            .collect();
        words.extend(outs);
        let windows: Vec<Window> = (0..outs.len()).map(|k| self.window(k, n)).collect();
        words.extend(windows.iter().map(|w| u64::from(w.width)));
        // Each result's store: its window, and a paged one's cache row.
        for (k, w) in windows.iter().enumerate() {
            let cache = self.paged(k).zip(paging).map(|(p, paging)| Cache {
                base: 0,
                width: 0,
                page: ins[p.page as usize].base,
                slot: ins[p.slot as usize].base,
                valid: paging.valid,
                page_size: paging.page_size,
                e4m3: if let CacheDtype::E4m3 { scale } = p.dtype {
                    Some(scale)
                } else {
                    None
                },
                page_stride: paging.stride_of(&p),
            });
            words.extend(Store::of(*w, cache.as_ref()).words());
        }
        Ok(words)
    }

    /// Compiles every kernel a fire of this body at `n x k` may take (each
    /// skeleton at each count of rows it covers, and the unfused leg's row
    /// kernel) or reads it from the disk cache, and loads it on the current
    /// device: an anchored region a load forms is loaded with the model.
    pub fn load_every(&self, n: u32, k: u32, tuning: &Tuning) -> Result<(), Error> {
        let (ni, ki) = (count_of(n)?, count_of(k)?);
        let mut skeletons = Vec::new();
        for skeleton in Skeleton::ALL {
            let rows: Vec<u32> = match skeleton {
                Skeleton::Gemv => (1..=GEMV_M).collect(),
                Skeleton::Rows => ((GEMV_M + 1)..=ROWS_M).collect(),
                // one kernel at every count of rows
                Skeleton::Skinny => vec![1],
            };
            for m in rows {
                if skeleton.covers(self, count_of(m)?, ni, ki, tuning) {
                    skeletons.push((skeleton, m));
                }
            }
        }
        self.load(&skeletons, n, k, tuning)?;
        #[cfg(feature = "cuda")]
        if self.leg(n).is_some() && !RowLeg::loaded(self, n) {
            return Err(refuse(
                OP,
                format!("the unfused leg's row kernel over {n} columns did not load"),
            ));
        }
        Ok(())
    }

    /// Compiles the unfused leg's row kernels of this body over `n` columns
    /// (or reads them from the disk cache) and loads them on the current
    /// device: an epilogue over a product landed apart runs on them alone.
    pub fn load_leg(&self, n: u32) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        if !RowLeg::loaded(self, n) {
            return Err(refuse(
                OP,
                format!("the unfused leg's row kernel over {n} columns did not load"),
            ));
        }
        let _ = n;
        Ok(())
    }

    /// The row skeleton's pieces of a row for this body's unfused leg over
    /// `n` columns, or `None` where the row skeleton does not carry it: a row
    /// in no whole runs of eight, a tile its body is not of, or a region it
    /// refuses. A row wider than the skeleton holds is cut into slices of
    /// equal width (whole groups of its span), each its own launch over every
    /// row; an epilogue of windows is cut into them, each landing its
    /// result. A piece from column `from` reads every input as it does
    /// whole (a vector a column from the piece's column on) and computes
    /// what the whole row does there: each column it reads and gathers at
    /// shifted by `from` ([`shifted`]).
    fn leg(&self, n: u32) -> Option<LegShape> {
        use crate::kernels_cuda::synth::{In as Form, MAX_WIDTH, Out};
        if self.plain || n == 0 || !n.is_multiple_of(8) || !self.fits(n) {
            return None;
        }
        let bf16 = Dtype::Bf16;
        let product = if self.round { bf16 } else { Dtype::F32 };
        let ins: Vec<Form> = (0..self.parts)
            .map(|_| Form::Rows(product))
            .chain(
                self.inputs
                    .iter()
                    .zip(&self.stored)
                    .map(|(input, &dtype)| match input {
                        Input::Tile => Form::Rows(bf16),
                        Input::Column | Input::Head(_) => Form::Shared(bf16),
                        Input::Row | Input::RowAxis { .. } => Form::Each(dtype),
                        Input::One => Form::One(dtype),
                    }),
            )
            .collect();
        // The row cut into slices of equal width the row skeleton holds,
        // whole groups of the span; each slice computes every result and
        // lands the part of each result's window it holds.
        let span = self.span.max(1);
        // a slice whole groups of the span, and whole strides of every
        // head-major window (each slice lands whole heads of it)
        let strides = (0..self.results)
            .map(|k| self.window(k, n))
            .filter(|w| !w.whole())
            .fold(span, |all, w| lcm(all, w.stride));
        let slices = (n.div_ceil(MAX_WIDTH)..=n / 8).find(|c| {
            n.is_multiple_of(*c) && (n / c).is_multiple_of(8) && (n / c).is_multiple_of(strides)
        })?;
        let width = n / slices;
        // Every slice the first's, one launch of `slices` rows a row: the
        // region repeating every slice, each result the whole tile, no
        // input a column's own (a slice's columns past the first) and no
        // result paged.
        let uniform = slices > 1
            && (Pointwise {
                region: self.region.clone(),
                inputs: self.inputs.clone(),
            })
            .repeats(n, width)
            && (0..self.results).all(|k| {
                let w = self.window(k, n);
                w.whole() && w.from == 0 && w.width == n && self.paged(k).is_none()
            })
            && self.inputs.iter().all(|input| match input {
                Input::Column => false,
                Input::Head(head) => width.is_multiple_of(*head),
                _ => true,
            });
        let slices_of = if uniform { 1 } else { slices };
        let mut shaped = Vec::with_capacity(slices_of as usize);
        for piece in 0..slices_of {
            let from = piece * width;
            let outs: Vec<Land> = (0..self.results)
                .filter_map(|k| {
                    let w = self.window(k, n);
                    if !w.whole() {
                        // the heads of a head-major window the piece holds
                        // whole: from the first starting in it
                        let heads = w.width / w.head;
                        let first = (0..heads).find(|h| w.from + h * w.stride >= from)?;
                        let last = (first..heads)
                            .take_while(|h| w.from + h * w.stride + w.head <= from + width)
                            .last()?;
                        let start = w.from + first * w.stride;
                        return Some(Land {
                            k,
                            from: start - from,
                            to: w.from + last * w.stride + w.head - from,
                            at: first * w.head,
                            ld: w.width,
                            head: w.head,
                            stride: w.stride,
                        });
                    }
                    let (lo, hi) = (w.from.max(from), (w.from + w.width).min(from + width));
                    // (built only where the piece holds some of the window)
                    (lo < hi).then(|| Land {
                        k,
                        from: lo - from,
                        to: hi - from,
                        at: lo - w.from,
                        ld: w.width,
                        head: 0,
                        stride: 0,
                    })
                })
                .collect();
            // no head of a head-major window straddles the piece's edges
            if (0..self.results).any(|k| {
                let w = self.window(k, n);
                !w.whole()
                    && (0..w.width / w.head).any(|h| {
                        let start = w.from + h * w.stride;
                        start < from + width && start + w.head > from + width
                    })
            }) {
                return None;
            }
            if outs.is_empty() {
                continue;
            }
            let results: Vec<u32> = outs.iter().map(|o| self.region.results[o.k]).collect();
            let region = shifted(&self.region, from, width, results);
            let landed = vec![Out::Rows(bf16); outs.len()];
            crate::kernels_cuda::synth::supports(&region, &ins, &landed).ok()?;
            shaped.push(PieceShape {
                region,
                from,
                width,
                outs,
            });
        }
        Some(LegShape {
            ins,
            pieces: shaped,
            slices: if uniform { slices } else { 1 },
        })
    }

    /// Collects every contraction-skeleton kernel handle `load_every` needs
    /// for `n x k` into `out` without compiling yet, so callers can compile
    /// all families across a trace in a single parallel [`crate::kernels_cuda::jit::load_batch`].
    pub fn collect_every(
        &self,
        n: u32,
        k: u32,
        tuning: &Tuning,
        out: &mut Vec<&'static Kernel>,
    ) -> Result<(), Error> {
        let (ni, ki) = (count_of(n)?, count_of(k)?);
        for skeleton in Skeleton::ALL {
            let rows: Vec<u32> = match skeleton {
                Skeleton::Gemv => (1..=GEMV_M).collect(),
                Skeleton::Rows => ((GEMV_M + 1)..=ROWS_M).collect(),
                // one kernel at every count of rows
                Skeleton::Skinny => vec![1],
            };
            for m in rows {
                if skeleton.covers(self, count_of(m)?, ni, ki, tuning) {
                    out.push(skeleton.kernel(self, m, n, k, tuning)?);
                }
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(leg) = RowLeg::prepare(self, n) {
            for piece in leg.pieces {
                piece.kernel.push_kernels(out);
            }
        }
        Ok(())
    }

    /// Collects the unfused row-leg kernel handles over `n` columns into `out`
    /// without compiling yet.
    pub fn collect_leg(&self, n: u32, out: &mut Vec<&'static Kernel>) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        {
            let Some(leg) = RowLeg::prepare(self, n) else {
                return Err(refuse(
                    OP,
                    format!("the unfused leg's row kernel over {n} columns did not load"),
                ));
            };
            for piece in leg.pieces {
                piece.kernel.push_kernels(out);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (n, out);
        Ok(())
    }

    /// Compiles every kernel `skeletons` fires of this body at `n x k` in a
    /// single batched NVRTC invocation (`N -> 1`) and loads them on the
    /// current device.
    pub fn load(
        &self,
        skeletons: &[(Skeleton, u32)],
        n: u32,
        k: u32,
        tuning: &Tuning,
    ) -> Result<(), Error> {
        let mut kernels = Vec::with_capacity(skeletons.len());
        for &(skeleton, m) in skeletons {
            kernels.push(skeleton.kernel(self, m, n, k, tuning)?);
        }
        crate::kernels_cuda::jit::load_batch(&kernels)
    }
}

/// Whether the contraction skeletons serve `anchored` at every count of rows
/// a fire may hand it, its inputs stored as `ins` and its results as
/// `outs`, or why not: an epilogue the skeletons take (bf16 planes in and out)
/// whose unfused leg the row skeleton carries, so that a shape no skeleton covers
/// lands all the same ([`crate::kernels_cuda::linear::gemm::anchored`]). What a compiler
/// asks before it forms one.
pub fn serves(anchored: &Anchored, ins: &[Dtype], outs: &[Dtype]) -> Result<(), Error> {
    if let Some(dtype) = outs.iter().find(|d| **d != Dtype::Bf16) {
        return Err(refuse(
            OP,
            format!("a result stored {dtype:?}, and the skeletons land bf16"),
        ));
    }
    let epi = Epilogue::interned_stored(anchored, ins)?;
    // a paged result's plane is its cache's, no value of the op's
    let planed = (0..epi.results).filter(|k| epi.paged(*k).is_none()).count();
    let inputs = anchored.epilogue.as_ref().map_or(0, |e| e.inputs.len());
    if ins.len() != inputs || outs.len() != planed {
        return Err(refuse(
            OP,
            "the planes given are not the epilogue's inputs and results",
        ));
    }
    let n = anchored.contraction.n;
    if epi.leg(n).is_none() {
        return Err(refuse(
            OP,
            format!(
                "the row skeleton carries no unfused leg of this epilogue over {n} columns, so a \
                 shape no skeleton covers would land nothing"
            ),
        ));
    }
    Ok(())
}

const fn lcm(a: u32, b: u32) -> u32 {
    const fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    a / gcd(a, b) * b
}

/// An epilogue's unfused leg as the row skeleton takes it: its parameters'
/// forms and its pieces.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct LegShape {
    ins: Vec<crate::kernels_cuda::synth::In>,
    pieces: Vec<PieceShape>,
    /// The slices one launch's rows cut each row into, where every slice
    /// computes what the first does (its one piece): 1 where each piece is
    /// its own launch.
    slices: u32,
}

/// One piece of a leg: the region over the tile's columns `from..from +
/// width`, landing each result of `outs`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct PieceShape {
    region: Region,
    from: u32,
    width: u32,
    outs: Vec<Land>,
}

/// What a leg's piece lands of result `k`: the piece's columns `from..to`,
/// at its plane's column `at` (the window's own), its plane's rows `ld`
/// wide (the window's width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct Land {
    k: usize,
    from: u32,
    to: u32,
    at: u32,
    ld: u32,
    /// A head-major window's head and stride (0: whole).
    head: u32,
    stride: u32,
}

/// `region` over the `width` columns from `from` on, as a row of its own,
/// landing `results`: each column it reads (`Op::Column`) and each one it
/// gathers at (`Op::Peer`) shifted by `from`, so that it computes what the
/// whole row computes there.
fn shifted(region: &Region, from: u32, width: u32, results: Vec<u32>) -> Region {
    let reads = region
        .ops
        .iter()
        .any(|op| matches!(op, Op::Column | Op::Peer(..)));
    if from == 0 || !reads {
        let kept: Vec<u32> = results.clone();
        return Region {
            width,
            results: kept,
            ..region.clone()
        };
    }
    let params = u32::try_from(region.params.len()).unwrap_or(u32::MAX);
    let mut ops: Vec<Op> = Vec::with_capacity(region.ops.len() + 8);
    let mut of: Vec<u32> = (0..params).collect();
    let push = |ops: &mut Vec<Op>, op: Op| {
        ops.push(op);
        params + u32::try_from(ops.len() - 1).unwrap_or(u32::MAX)
    };
    for op in &region.ops {
        let m = |v: u32| of[v as usize];
        let id = match *op {
            Op::Column => {
                let c = push(&mut ops, Op::Column);
                let k = push(&mut ops, Op::Const(Literal::U32(from)));
                push(&mut ops, Op::Binary(Binary::Add, c, k))
            }
            Op::Peer(src, at) => {
                let k = push(&mut ops, Op::Const(Literal::U32(from)));
                let local = push(&mut ops, Op::Binary(Binary::Sub, m(at), k));
                push(&mut ops, Op::Peer(m(src), local))
            }
            Op::Const(l) => push(&mut ops, Op::Const(l)),
            Op::Spec(s, e) => push(&mut ops, Op::Spec(s, e)),
            Op::Unary(u, a) => push(&mut ops, Op::Unary(u, m(a))),
            Op::Binary(b, x, y) => push(&mut ops, Op::Binary(b, m(x), m(y))),
            Op::Select(c, x, y) => push(&mut ops, Op::Select(m(c), m(x), m(y))),
            Op::Cast(a, e) => push(&mut ops, Op::Cast(m(a), e)),
            Op::Broadcast(a) => push(&mut ops, Op::Broadcast(m(a))),
            Op::Reduce(r, a) => push(&mut ops, Op::Reduce(r, m(a))),
            Op::ReduceHeads(r, a, size) => push(&mut ops, Op::ReduceHeads(r, m(a), size)),
            Op::Fma(x, y, z) => push(&mut ops, Op::Fma(m(x), m(y), m(z))),
            Op::BitUnpack {
                word,
                lane,
                bits,
                signed,
            } => push(
                &mut ops,
                Op::BitUnpack {
                    word: m(word),
                    lane: m(lane),
                    bits,
                    signed,
                },
            ),
            Op::CodebookLut { table, index } => {
                let k = push(&mut ops, Op::Const(Literal::U32(from)));
                let local = push(&mut ops, Op::Binary(Binary::Sub, m(index), k));
                push(
                    &mut ops,
                    Op::CodebookLut {
                        table: m(table),
                        index: local,
                    },
                )
            }
            Op::MinifloatCast { value, fmt, to_f32 } => push(
                &mut ops,
                Op::MinifloatCast {
                    value: m(value),
                    fmt,
                    to_f32,
                },
            ),
        };
        of.push(id);
    }
    Region {
        width,
        params: region.params.clone(),
        ops,
        results: results.into_iter().map(|r| of[r as usize]).collect(),
        rounds: region
            .rounds
            .iter()
            .map(|&(v, dtype)| (of[v as usize], dtype))
            .collect(),
    }
}

fn count_of(x: u32) -> Result<i32, Error> {
    i32::try_from(x).map_err(|_| refuse(OP, format!("an extent of {x} is past an i32")))
}

/// The width the plain store's region is stated at: a pointwise region's
/// body is the same at every width.
const RULE_WIDTH: u32 = 8;

/// The plain store's contraction: bf16 operands, each product rounded to
/// bf16 as the unfused product stores it.
const fn rule(layout: Layout) -> Contraction {
    Contraction {
        n: RULE_WIDTH,
        k: RULE_WIDTH,
        layout,
        quant: Quant::Plain(Dtype::Bf16),
        acc: Some(Dtype::Bf16),
    }
}

/// The plain store's region: each part's product, as it is.
fn store(width: u32, parts: u32) -> Region {
    Region {
        width,
        params: vec![Shape::Row; parts as usize],
        ops: Vec::new(),
        results: (0..parts).collect(),
        rounds: Vec::new(),
    }
}

/// The generated unit of `body`: one a body hash, for the life of the
/// process.
fn unit(body: &Body) -> Result<Root, Error> {
    static UNITS: OnceLock<Mutex<HashMap<u64, Root>>> = OnceLock::new();
    let text = format!(
        "// A contraction skeleton's epilogue: region body {:016x}.\n\
         #include \"linear/contract.cuh\"\n\n\
         namespace pie::linear::hooked {{\n\n{}\n}}\n",
        body.hash, body.source
    );
    let mut units = UNITS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("epilogue unit table lock poisoned");
    if let Some(root) = units.get(&body.hash) {
        return if root.text == text {
            Ok(*root)
        } else {
            Err(refuse(
                OP,
                format!(
                    "two bodies of different source share the hash {:016x}",
                    body.hash
                ),
            ))
        };
    }
    let file: &'static str =
        Box::leak(format!("linear/hooked/{:016x}.cu", body.hash).into_boxed_str());
    let root = Root::generated(file, Box::leak(text.into_boxed_str()));
    units.insert(body.hash, root);
    Ok(root)
}

/// A contraction skeleton.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Skeleton {
    /// 1 to `GEMV_M` rows, a warp (or a block split over K) a column; supports
    /// multi-part (`P >= 1`) fused epilogues.
    Gemv,
    /// 1 to 16 rows, a block's eight warps streaming weight rows; one dense
    /// bank.
    Rows,
    /// 1 to 64 rows on mma.sync, `kernel.gemm.skinny_rows` at most.
    Skinny,
}

impl Skeleton {
    pub const ALL: [Skeleton; 3] = [Skeleton::Gemv, Skeleton::Rows, Skeleton::Skinny];

    /// Whether the skeleton serves `m x n x k` with `epi` filled in under
    /// `tuning`.
    #[must_use]
    pub fn covers(self, epi: &Epilogue, m: i32, n: i32, k: i32, tuning: &Tuning) -> bool {
        if m <= 0 || n <= 0 || k <= 0 || k % 8 != 0 || !epi.fits(n.unsigned_abs()) {
            return false;
        }
        // A body that combines a head's columns needs the head's lanes side
        // by side: the skinny skeleton's tile alone holds whole heads.
        match self {
            Skeleton::Gemv => (1..=GEMV_M as i32).contains(&m) && epi.span == 1,
            Skeleton::Rows => epi.parts == 1 && m <= ROWS_M as i32 && epi.span == 1,
            // a sum across the whole row is the row skeleton's alone (the
            // unfused leg's): a tile hook offers no row reduction
            Skeleton::Skinny if epi.region.ops.iter().any(|op| matches!(op, Op::Reduce(..))) => {
                false
            }
            Skeleton::Skinny => crate::kernels_cuda::linear::skinny::covers_span(
                m,
                n,
                k,
                epi.parts,
                tuning.gemm_skinny_rows(),
                epi.span,
            ),
        }
    }

    /// The kernel this skeleton fires at `m x n x k` with `epi` filled in.
    pub(crate) fn kernel(
        self,
        epi: &Epilogue,
        m: u32,
        n: u32,
        k: u32,
        tuning: &Tuning,
    ) -> Result<&'static Kernel, Error> {
        #[cfg(feature = "cuda")]
        {
            let (m, n, k) = (count_of(m)?, count_of(n)?, count_of(k)?);
            match self {
                Skeleton::Gemv => {
                    Ok(crate::kernels_cuda::linear::gemv::gemv_kernel(epi, m, n, tuning).0)
                }
                Skeleton::Rows => {
                    Ok(crate::kernels_cuda::linear::gemv::rows_kernel(epi, m, n, k).0)
                }
                Skeleton::Skinny => Ok(crate::kernels_cuda::linear::skinny::kernel(epi)),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (epi, m, n, k, tuning);
            Err(crate::kernels_cuda::jit::runtimeless(OP))
        }
    }

    /// `outs = epilogue(act . w^T)` over `m` rows on this skeleton: `w` the
    /// weight (`parts · n x k`), `act` the activation (`m x k`), `ins` the
    /// epilogue's inputs and `outs` its results, each `m x n`.
    #[allow(clippy::too_many_arguments)]
    pub fn fire(
        self,
        ctx: &crate::kernels_cuda::jit::Ctx,
        epi: &Epilogue,
        w: u64,
        act: u64,
        ins: &[In],
        outs: &[u64],
        paging: Option<Paging>,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), Error> {
        #[cfg(feature = "cuda")]
        {
            match self {
                Skeleton::Gemv => crate::kernels_cuda::linear::gemv::gemv(
                    ctx, epi, w, act, ins, outs, paging, m, n, k,
                ),
                Skeleton::Rows => crate::kernels_cuda::linear::gemv::gemm_rows(
                    ctx,
                    epi,
                    w,
                    act,
                    ins,
                    outs,
                    paging,
                    m,
                    n,
                    k,
                    ctx.tuning().pdl(),
                ),
                Skeleton::Skinny => crate::kernels_cuda::linear::skinny::skinny(
                    ctx, epi, w, act, ins, outs, paging, m, n, k,
                ),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (ctx, epi, w, act, ins, outs, paging, m, n, k);
            Err(crate::kernels_cuda::jit::runtimeless(OP))
        }
    }
}

/// An epilogue unfused: the products landed by the plain contraction in a
/// plane of their own, then the epilogue's region over them on the row
/// skeleton (`crate::kernels_cuda::synth`), a row of the product tile a row of the skeleton
/// (or, for a row wider than the skeleton holds or one of windows, a piece
/// of one a launch). The candidate a fused skeleton is measured against.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowLeg {
    pieces: &'static [Piece],
    /// The slices its one piece's launch cuts each row into (1: each piece
    /// its own launch).
    slices: u32,
    parts: u32,
    /// The products' dtype: bf16, or f32 where the epilogue reads them as
    /// they are summed.
    product: Dtype,
}

/// One launch of a leg: the kernel over the tile's columns `from..from +
/// width`, landing each result of `outs` ([`Land`]).
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
struct Piece {
    kernel: crate::kernels_cuda::synth::Synthesized,
    from: u32,
    width: u32,
    outs: Vec<Land>,
}

#[cfg(feature = "cuda")]
impl RowLeg {
    /// Whether `epi`'s leg over `n` columns is cut and its kernels are loaded
    /// on the current device. A leg cut for an earlier device is loaded here
    /// too: a model loads on each device before any fire of it, where a
    /// module load cannot wait behind a peer's collective.
    pub(crate) fn loaded(epi: &Epilogue, n: u32) -> bool {
        let Some(leg) = RowLeg::prepare(epi, n) else {
            return false;
        };
        let mut kernels = Vec::with_capacity(leg.pieces.len() * 2);
        for piece in leg.pieces {
            piece.kernel.push_kernels(&mut kernels);
        }
        crate::kernels_cuda::jit::load_batch(&kernels).is_ok()
    }

    /// Cuts and interns the row skeleton's pieces for `epi` over `n` columns
    /// without loading their cubins yet (used by batched compilation).
    pub(crate) fn prepare(epi: &Epilogue, n: u32) -> Option<RowLeg> {
        type Legs = HashMap<(u64, u32), Option<RowLeg>>;
        static LEGS: OnceLock<Mutex<Legs>> = OnceLock::new();
        let mut legs = LEGS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("row leg table lock poisoned");
        *legs.entry((epi.key, n)).or_insert_with(|| {
            let shape = epi.leg(n)?;
            let mut pieces = Vec::with_capacity(shape.pieces.len());
            for piece in shape.pieces {
                let kernel =
                    crate::kernels_cuda::synth::synth(&piece.region, &shape.ins, piece.outs.len())
                        .ok()?;
                pieces.push(Piece {
                    kernel,
                    from: piece.from,
                    width: piece.width,
                    outs: piece.outs,
                });
            }
            Some(RowLeg {
                pieces: Box::leak(pieces.into_boxed_slice()),
                slices: shape.slices,
                parts: epi.parts,
                product: if epi.round { Dtype::Bf16 } else { Dtype::F32 },
            })
        })
    }

    /// The row skeleton's kernels for `epi` over `n` columns, loaded on the
    /// current device, or `None` where the row skeleton does not carry it
    /// ([`Epilogue::leg`]).
    pub(crate) fn of(epi: &Epilogue, n: u32) -> Option<RowLeg> {
        let leg = RowLeg::prepare(epi, n)?;
        let mut kernels = Vec::with_capacity(leg.pieces.len() * 2);
        for piece in leg.pieces {
            piece.kernel.push_kernels(&mut kernels);
        }
        crate::kernels_cuda::jit::load_batch(&kernels).ok()?;
        Some(leg)
    }

    /// The epilogue over `products` (`m x parts · n`, the plain product of
    /// the packed bank), `ins` its inputs and `outs` its results (a paged
    /// one's its cache's plane, `paging` where its rows live).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fire(
        self,
        epi: &Epilogue,
        ctx: &crate::kernels_cuda::jit::Ctx,
        products: u64,
        ins: &[In],
        outs: &[u64],
        paging: Option<Paging>,
        m: u32,
        n: u32,
    ) -> Result<(), Error> {
        use crate::kernels_cuda::synth::Plane;
        use crate::kernels_cuda::tensor::Tensor;
        let rows = |base: u64, stride: u32| Plane::rows(&Tensor::new(base, m, stride, Dtype::Bf16));
        let products_of =
            |base: u64, stride: u32| Plane::rows(&Tensor::new(base, m, stride, self.product));
        let size = self.product.bits() / 8;
        // The leg covers every row its product landed, as the product and
        // the skeletons do: a staged window's live count would leave rows past
        // it unwritten.
        let crate::kernels_cuda::jit::ArgValue::Ptr(stage) = ctx.stage() else {
            unreachable!("a stage window is an address");
        };
        ctx.disarm_stage();
        let mut fired = Ok(());
        for piece in self.pieces {
            // The piece's first column, in bytes of bf16.
            let at = u64::from(piece.from) * 2;
            let mut planes: Vec<Plane> = (0..self.parts)
                .map(|p| {
                    let from = u64::from(p * n + piece.from) * size;
                    products_of(products + from, self.parts * n)
                })
                .collect();
            for input in ins {
                let dtype = input.dtype();
                planes.push(match input.kind() {
                    Input::Tile => {
                        let ld = u32::try_from(input.row_stride).unwrap_or(0);
                        rows(input.base + at, ld)
                    }
                    Input::Column => {
                        Plane::shared(&Tensor::new(input.base + at, 1, piece.width, Dtype::Bf16))
                    }
                    Input::Head(head) => {
                        Plane::shared(&Tensor::new(input.base, 1, head, Dtype::Bf16))
                    }
                    Input::Row | Input::RowAxis { .. } => {
                        let stride = u32::try_from(input.row_stride).unwrap_or(1).max(1);
                        Plane::each(&Tensor::new(input.base, m, stride, dtype))
                    }
                    Input::One => Plane::shared(&Tensor::new(input.base, 1, piece.width, dtype)),
                });
            }
            let mut results: Vec<Plane> = Vec::with_capacity(piece.outs.len());
            for land in &piece.outs {
                let width = land.to - land.from;
                results.push(match epi.paged(land.k) {
                    None if land.head > 0 => {
                        let heads = (land.to - land.from - land.head) / land.stride + 1;
                        Plane::window_strided(
                            &Tensor::new(
                                outs[land.k] + u64::from(land.at) * 2,
                                m,
                                land.ld,
                                Dtype::Bf16,
                            ),
                            land.from,
                            heads * land.head,
                            land.head,
                            land.stride,
                        )
                    }
                    None => Plane::window(
                        &Tensor::new(
                            outs[land.k] + u64::from(land.at) * 2,
                            m,
                            land.ld,
                            Dtype::Bf16,
                        ),
                        land.from,
                        width,
                    ),
                    Some(paged) => {
                        let Some(paging) = paging else {
                            return Err(refuse(OP, "a paged result fired with no paging"));
                        };
                        let (e4m3, bytes) = match paged.dtype {
                            CacheDtype::Bf16 => (None, 2),
                            CacheDtype::E4m3 { scale } => (Some(scale), 1),
                        };
                        Plane::paged(
                            crate::kernels_cuda::elemwise::skeleton::Cache {
                                base: outs[land.k] + u64::from(land.at) * bytes,
                                width: land.ld,
                                page: ins[paged.page as usize].base(),
                                slot: ins[paged.slot as usize].base(),
                                valid: paging.valid,
                                page_size: paging.page_size,
                                e4m3,
                                page_stride: paging.stride_of(&paged),
                            },
                            land.from,
                            width,
                        )
                    }
                });
            }
            fired = piece
                .kernel
                .fire_parts(ctx, &planes, &results, m, self.slices);
            if fired.is_err() {
                break;
            }
        }
        if stage != 0 {
            ctx.arm_stage(stage);
        }
        fired
    }
}

/// The most rows the multi-row gemv skeleton holds (1..=8, covering
/// speculative verify windows and small-batch decode with full multi-part
/// epilogue fusion).
pub const GEMV_M: u32 = 8;

/// The most rows the few-rows skeleton holds.
pub const ROWS_M: u32 = 16;

#[cfg(test)]
mod tests {
    use super::*;

    use poem_loop::{Binary, Op};

    fn ruled(layout: Layout, region: Region, inputs: Vec<Input>) -> &'static Epilogue {
        Epilogue::interned(&Anchored {
            epilogue: Some(Pointwise { region, inputs }),
            ..Anchored::plain(rule(layout))
        })
        .expect("a hand rule's epilogue is one the skeletons take")
    }

    #[test]
    fn the_plain_store_is_an_epilogue_the_skeletons_take() {
        let store = Epilogue::store();
        assert_eq!(
            (store.parts(), store.inputs(), store.results()),
            (1, &[][..], 1)
        );
        assert!(std::ptr::eq(
            Epilogue::interned(&Anchored::plain(rule(Layout::Dense))).expect("the store"),
            store
        ));
        // The plain store copies each product through its store.
        assert!(
            store.body.source.contains("f.st(0, e, f.ld(0, e))"),
            "{}",
            store.body.source
        );
    }

    #[test]
    fn a_prologue_or_another_dtype_is_refused_by_name() {
        let mut anchored = Anchored::plain(rule(Layout::Dense));
        anchored.contraction.acc = Some(Dtype::F16);
        let why = Epilogue::of(&anchored).expect_err("refused").to_string();
        assert!(why.contains("round to F16"), "{why}");
        let mut anchored = Anchored::plain(rule(Layout::Dense));
        anchored.contraction.quant = Quant::Plain(Dtype::F32);
        let why = Epilogue::of(&anchored).expect_err("refused").to_string();
        assert!(why.contains("stored Plain(F32)"), "{why}");
    }

    #[test]
    fn planes_not_of_the_epilogues_kinds_are_refused() {
        let bias = ruled(
            Layout::Dense,
            Region {
                width: RULE_WIDTH,
                params: vec![Shape::Row, Shape::Row],
                ops: vec![Op::Binary(Binary::Add, 0, 1)],
                results: vec![2],
                rounds: vec![(2, Dtype::Bf16)],
            },
            vec![Input::Column],
        );
        assert!(bias.planes(&[In::row(64)], &[128], 8, None).is_err());
        assert!(bias.planes(&[], &[128], 8, None).is_err());
        let words = bias
            .planes(&[In::column(64)], &[128], 8, None)
            .expect("a bias");
        // One input (its base, strides, dtype and period), one unread, one
        // result, its row's stride, then its store: no cache row, its
        // window's columns 0..8, a unit scale.
        assert_eq!(
            words,
            vec![
                64,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                128,
                8,
                0,
                0,
                0,
                8 << 32,
                0,
                0x3f80_0000,
                0
            ]
        );
        // A head's weight and a row's i32 position, each of its kind.
        assert_eq!(In::head(64, 32).kind(), Input::Head(32));
        assert_eq!(In::row(64).i32().dtype(), Dtype::I32);
        assert!(
            bias.planes(&[In::column(64).i32()], &[128], 8, None)
                .is_err()
        );
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn multi_row_gemv_matches_reference_for_store_and_multipart_swiglu() {
        use poem_loop::Unary;

        if !crate::device::ctx::present() {
            return;
        }
        let dev = crate::device::ctx::Context::bind(0, None).expect("bind cuda device");
        let tuning = dev.ctx().tuning();

        // Two-part SwiGLU epilogue (P = 2): silu(part0) * part1.
        let swiglu = ruled(
            Layout::Packed(2),
            Region {
                width: RULE_WIDTH,
                params: vec![Shape::Row, Shape::Row],
                ops: vec![
                    Op::Unary(Unary::Neg, 0),    // 2: -p0
                    Op::Unary(Unary::Exp, 2),    // 3: exp(-p0)
                    Op::Const(poem_loop::Literal::F32(1.0)), // 4: 1.0
                    Op::Binary(Binary::Add, 3, 4), // 5: 1 + exp(-p0)
                    Op::Unary(Unary::Recip, 5),  // 6: sigmoid(p0)
                    Op::Binary(Binary::Mul, 0, 6), // 7: silu(p0)
                    Op::Binary(Binary::Mul, 7, 1), // 8: silu(p0) * p1
                ],
                results: vec![8],
                rounds: vec![(8, Dtype::Bf16)],
            },
            vec![],
        );
        assert_eq!(swiglu.parts(), 2);
        let store = Epilogue::store();

        assert!(Skeleton::Gemv.covers(swiglu, 2, 256, 128, &tuning));
        assert!(Skeleton::Gemv.covers(swiglu, GEMV_M as i32, 256, 128, &tuning));
        assert!(!Skeleton::Gemv.covers(swiglu, GEMV_M as i32 + 1, 256, 128, &tuning));

        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
        };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
        let bf16_bytes = |v: &[u16]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let bytes_to_bf16 = |b: &[u8]| -> Vec<u16> {
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        let k: usize = 256;
        // Test both narrow (split-K) and wide (non-split-K) column counts.
        let splitk_n = (tuning.gemv_splitk_max_n() as usize).min(64).max(8);
        let wide_n = tuning.gemv_splitk_max_n() as usize + 128;

        for &n in &[splitk_n, wide_n] {
            for &m in &[2usize, 3, 4, 5, 8] {
                let mut act_bf16 = vec![0u16; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = (((r * 131 + c * 17 + 7) % 97) as f32 - 48.0) * 0.02;
                        act_bf16[r * k + c] = f32_to_bf16(v);
                    }
                }
                let mut w_bf16 = vec![0u16; 2 * n * k];
                for p in 0..2 {
                    for row in 0..n {
                        for c in 0..k {
                            let v = (((p * 313 + row * 29 + c * 11 + 3) % 89) as f32 - 44.0) * 0.02;
                            w_bf16[(p * n + row) * k + c] = f32_to_bf16(v);
                        }
                    }
                }

                let mut act_buf = crate::device::alloc::Buffer::zeroed(act_bf16.len() * 2).unwrap();
                let mut w_buf = crate::device::alloc::Buffer::zeroed(w_bf16.len() * 2).unwrap();
                let out_buf = crate::device::alloc::Buffer::zeroed(m * n * 2).unwrap();
                act_buf.write(0, &bf16_bytes(&act_bf16)).unwrap();
                w_buf.write(0, &bf16_bytes(&w_bf16)).unwrap();

                // 1) Plain store (P = 1)
                Skeleton::Gemv
                    .fire(
                        dev.ctx(),
                        store,
                        w_buf.ptr(),
                        act_buf.ptr(),
                        &[],
                        &[out_buf.ptr()],
                        None,
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                    .expect("multi-row gemv store");
                crate::device::ctx::sync(dev.stream()).unwrap();
                let mut got_bytes = vec![0u8; m * n * 2];
                out_buf.read(0, &mut got_bytes).unwrap();
                let got = bytes_to_bf16(&got_bytes);
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f32;
                        for c in 0..k {
                            acc += bf16_to_f32(w_bf16[col * k + c])
                                * bf16_to_f32(act_bf16[r * k + c]);
                        }
                        let g = bf16_to_f32(got[r * n + col]);
                        let diff = (g - acc).abs();
                        assert!(
                            diff <= acc.abs() * 0.01 + 1e-2,
                            "store mismatch m={m} n={n} r={r} col={col}: got={g} exp={acc}"
                        );
                    }
                }

                // 2) Multi-part SwiGLU (P = 2)
                Skeleton::Gemv
                    .fire(
                        dev.ctx(),
                        swiglu,
                        w_buf.ptr(),
                        act_buf.ptr(),
                        &[],
                        &[out_buf.ptr()],
                        None,
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                    .expect("multi-row gemv swiglu");
                crate::device::ctx::sync(dev.stream()).unwrap();
                out_buf.read(0, &mut got_bytes).unwrap();
                let got = bytes_to_bf16(&got_bytes);
                for r in 0..m {
                    for col in 0..n {
                        let mut p0 = 0.0f32;
                        let mut p1 = 0.0f32;
                        for c in 0..k {
                            let x = bf16_to_f32(act_bf16[r * k + c]);
                            p0 += bf16_to_f32(w_bf16[col * k + c]) * x;
                            p1 += bf16_to_f32(w_bf16[(n + col) * k + c]) * x;
                        }
                        let p0_r = bf16_to_f32(f32_to_bf16(p0));
                        let p1_r = bf16_to_f32(f32_to_bf16(p1));
                        let exp = (p0_r / (1.0 + (-p0_r).exp())) * p1_r;
                        let g = bf16_to_f32(got[r * n + col]);
                        let diff = (g - exp).abs();
                        assert!(
                            diff <= exp.abs() * 0.015 + 1.5e-2,
                            "swiglu mismatch m={m} n={n} r={r} col={col}: got={g} exp={exp}"
                        );
                    }
                }

                // 3) verify bit-exact per-row parity against m=1 gemv_skeleton / gemv_splitk_skeleton
                //    for both P=1 Store and P=2 SwiGLU across narrow (split-K) and wide N.
                for (tag, epi) in [("store", store), ("swiglu", swiglu)] {
                    Skeleton::Gemv
                        .fire(
                            dev.ctx(),
                            epi,
                            w_buf.ptr(),
                            act_buf.ptr(),
                            &[],
                            &[out_buf.ptr()],
                            None,
                            m as i32,
                            n as i32,
                            k as i32,
                        )
                        .expect("multi-row gemv bit-exact check");
                    crate::device::ctx::sync(dev.stream()).unwrap();
                    out_buf.read(0, &mut got_bytes).unwrap();
                    let got_multi = bytes_to_bf16(&got_bytes);

                    let row_out_buf = crate::device::alloc::Buffer::zeroed(n * 2).unwrap();
                    let mut row_bytes = vec![0u8; n * 2];
                    for r in 0..m {
                        let row_act_ptr = act_buf.ptr() + (r * k * 2) as u64;
                        Skeleton::Gemv
                            .fire(
                                dev.ctx(),
                                epi,
                                w_buf.ptr(),
                                row_act_ptr,
                                &[],
                                &[row_out_buf.ptr()],
                                None,
                                1,
                                n as i32,
                                k as i32,
                            )
                            .expect("m=1 gemv reference");
                        crate::device::ctx::sync(dev.stream()).unwrap();
                        row_out_buf.read(0, &mut row_bytes).unwrap();
                        let got_single = bytes_to_bf16(&row_bytes);
                        for col in 0..n {
                            assert_eq!(
                                got_multi[r * n + col],
                                got_single[col],
                                "gemv_multi not bit-exact with m=1 gemv ({tag} m={m} n={n} r={r} col={col}): \
                                 multi=0x{:04x} ({}) vs single=0x{:04x} ({})",
                                got_multi[r * n + col],
                                bf16_to_f32(got_multi[r * n + col]),
                                got_single[col],
                                bf16_to_f32(got_single[col]),
                            );
                        }
                    }
                }
            }
        }
    }
}
