pub mod format;
mod int4;
pub mod lay;
pub mod layout;

use layout::{Plane, Scheme};

use crate::{Dtype, Platform, Split, Weight};
use checkpoint::contract::{
    BiasBy, Expr, ModelContract, ScaleFactor, Scales, TensorContract, TensorType, UnaryOp,
};
use checkpoint::types::{
    Axis, DType, Encoding, QuantGranularity, QuantScheme, QuantSpec, RepackLayout, ScaleForm,
    TILED_BAND,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Missing(String),

    /// An artifact holds no plane the program reads of it under that name.
    Unimported(String),

    /// A weight's file states no scale for the activations it is read
    /// against (that plane named), and the deployment quantizes them.
    Unscaled(String),

    /// What an importer refuses a release with, in its own words.
    Said(String),

    Illegible {
        name: String,
        detail: String,
    },

    Incompatible {
        name: String,
        stored: Encoding,
        want: Encoding,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(name) => write!(
                f,
                "this model reads a plane called `{name}` and the checkpoint \
                 holds no tensor under that name"
            ),
            Self::Unimported(name) => write!(
                f,
                "this artifact holds no plane `{name}`, which this program reads: import \
                 its release again"
            ),
            Self::Unscaled(name) => write!(
                f,
                "this file holds no `{name}`, the scale of the activations its weight is \
                 read against, and this deployment quantizes those activations: import it \
                 at a `--precision` whose activations the model reads unquantized (one its \
                 `acts` does not list), or from a release that states their scales"
            ),
            Self::Illegible { name, detail } => write!(
                f,
                "`{name}`: this checkpoint is stated in terms no reader here \
                 can name ({detail})"
            ),
            Self::Said(why) => write!(f, "{why}"),
            Self::Incompatible { name, stored, want } => write!(
                f,
                "`{name}` is stored {stored:?} and this model wants {want:?}; \
                 one quantization is not decoded into another on the way in"
            ),
        }
    }
}

impl std::error::Error for Error {}

thread_local! {
    static RECORDING: std::cell::RefCell<Option<Vec<String>>> =
        const { std::cell::RefCell::new(None) };
    /// The source tensors the import on this thread read the values of to
    /// decide how it reads others, which no plane carries.
    static CONSULTED: std::cell::RefCell<std::collections::BTreeSet<String>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

/// Notes that the import read the values of the source tensor `name` to
/// decide how it reads others.
pub(crate) fn consult(name: &str) {
    CONSULTED.with(|c| c.borrow_mut().insert(name.to_string()));
}

/// Lets go the tensors an import consulted: a release is read afresh.
pub(crate) fn forget_consulted() {
    CONSULTED.with(|c| c.borrow_mut().clear());
}

/// The source tensors the last import on this thread read the values of to
/// decide how it read others, which no plane carries: GPTQ's `g_idx`, whose
/// order it checks, and the static input scales of legs joined into one
/// weight, which it compares. Taken: the next import starts with none.
pub fn consulted() -> std::collections::BTreeSet<String> {
    CONSULTED.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// What `f` asks of the builders it reads through, each read stated rather
/// than performed: two imports that ask the same of every builder build the
/// same contract of any checkpoint.
pub fn recording<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    RECORDING.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let out = f();
    let log = RECORDING
        .with(|r| r.borrow_mut().take())
        .unwrap_or_default();
    (out, log)
}

fn recorded(what: impl FnOnce() -> String) -> bool {
    RECORDING.with(|r| match r.borrow_mut().as_mut() {
        Some(log) => {
            log.push(what());
            true
        }
        None => false,
    })
}

/// `expr` with each tensor it reads that its source keeps permuted
/// (`ztensor::vocab::LAID`: a torch file's transposed view, its bytes in its
/// storage's order under its own shape) laid back: read as the stored
/// tensor its bytes are and permuted to its own shape's order, so a read of
/// it is always in that order.
fn laid_back(expr: Expr, src: &ztensor::Source) -> Result<Expr, Error> {
    let mut refused = None;
    let expr = expr
        .map_children(|child| {
            Ok(laid_back(child, src).unwrap_or_else(|why| {
                refused.get_or_insert(why);
                Expr::src("")
            }))
        })
        .expect("laying a read back refuses through `refused`");
    if let Some(why) = refused {
        return Err(why);
    }
    let Expr::Src(name) = &expr else {
        return Ok(expr);
    };
    let name = name.clone();
    let Some(tensor) = src.get(&name) else {
        return Ok(expr);
    };
    let shape: Vec<i64> = tensor.shape().iter().map(|&d| d as i64).collect();
    let stated = ztensor::vocab::laid_in(tensor.attributes(), shape.len()).map_err(|why| {
        Error::Illegible {
            name: name.clone(),
            detail: format!("`{name}`, a tensor of dims {shape:?}: {why}"),
        }
    })?;
    let (Some(order), Ok(encoding)) = (stated, checkpoint::file::encoding_of(&tensor)) else {
        return Ok(expr);
    };
    // its bytes are the stored tensor, its dims in `order`; laid back by
    // the permutation that puts each dim where its shape names it
    let stored: Vec<i64> = order.iter().map(|&d| shape[d]).collect();
    let axes: Vec<u32> = (0..shape.len())
        .map(|d| order.iter().position(|&o| o == d).unwrap_or(d) as u32)
        .collect();
    let read = if stored == shape {
        expr
    } else {
        expr.transmute(TensorType::new(stored.clone(), encoding.clone()))
    };
    permuted(&read, stored, axes, &encoding, &[]).map_err(|why| Error::Illegible {
        name: name.clone(),
        detail: format!("laid back from its storage order {order:?}: {why}"),
    })
}

/// The values of a `shape` tensor `x` of `encoding` with its axes put in the
/// order `axes` (`y[i0, i1, ..] = x[.., i_k at axes[k], ..]`), the output
/// axes in `flip` run backwards: a large dense matrix transpose a repack,
/// any other one gather over the whole tensor.
pub(crate) fn permuted(
    x: &Expr,
    shape: Vec<i64>,
    axes: Vec<u32>,
    encoding: &Encoding,
    flip: &[u32],
) -> anyhow::Result<Expr> {
    let rank = shape.len();
    let mut seen = vec![false; rank];
    for &a in &axes {
        let a = a as usize;
        anyhow::ensure!(
            axes.len() == rank && a < rank && !std::mem::replace(&mut seen[a], true),
            "{axes:?} is not an order of {rank} axes"
        );
    }
    let mut strides = vec![1i64; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    let out: Vec<i64> = axes.iter().map(|&a| shape[a as usize]).collect();
    // Fast O(1)-AST path for memory-order-preserving axis shuffles (e.g.
    // `[C, 3, 3, 1]` -> `[C, 1, 3, 3]`): only size-1 axes move, no flip.
    if flip.is_empty() {
        let non_unit_order = axes.iter().map(|&a| a as usize).filter(|&a| shape[a] > 1);
        let is_identity = non_unit_order
            .clone()
            .zip(non_unit_order.skip(1))
            .all(|(a, b)| a < b);
        if is_identity {
            if out == shape {
                return Ok(x.clone());
            }
            return Ok(x.clone().transmute(TensorType::new(out, encoding.clone())));
        }
    }
    let total: i64 = shape.iter().product();
    // Fast O(1)-AST path for a large transpose of two runs of axes (the
    // size-1 ones anywhere: `[R, C] -> [C, R]`, `[1, R, C] -> [1, C, R]`,
    // `[A, B, C] -> [B, C, A]`) on dense raw encodings: one
    // `RepackLayout::Transposed` of the `[rows, cols]` the two runs make,
    // not a `R * C` element-index gather table. Small ones stay a byte-run
    // `Gather`, so raw HF checkpoints boot directly without an offline
    // `.zt` repack.
    if flip.is_empty() && matches!(encoding, Encoding::Raw(_)) && total > 1_048_576 {
        let moved: Vec<usize> = (axes.iter().map(|&a| a as usize))
            .filter(|&a| shape[a] > 1)
            .collect();
        if let Some((rows, cols)) = two_runs(&shape, &moved) {
            let as_shape = |e: Expr, from: &[i64], to: Vec<i64>| {
                if from == to.as_slice() {
                    e
                } else {
                    e.transmute(TensorType::new(to, encoding.clone()))
                }
            };
            let matrix = as_shape(x.clone(), &shape, vec![rows, cols]).repack(
                RepackLayout::Transposed,
                TensorType::new(vec![cols, rows], encoding.clone()),
            );
            return Ok(as_shape(matrix, &[cols, rows], out));
        }
    }
    let mut indices = Vec::with_capacity(usize::try_from(total)?);
    let mut at = vec![0i64; rank];
    for _ in 0..total {
        indices.push(
            at.iter()
                .zip(&axes)
                .enumerate()
                .map(|(k, (&i, &a))| {
                    let i = if flip.contains(&(k as u32)) {
                        out[k] - 1 - i
                    } else {
                        i
                    };
                    i * strides[a as usize]
                })
                .sum(),
        );
        for k in (0..rank).rev() {
            at[k] += 1;
            if at[k] < out[k] {
                break;
            }
            at[k] = 0;
        }
    }
    let flat = x
        .clone()
        .transmute(TensorType::new(vec![total], encoding.clone()));
    Ok(flat
        .gather(0, indices)
        .transmute(TensorType::new(out, encoding.clone())))
}

/// Where the non-unit axes `moved` (in their output order) are the input's
/// non-unit axes as two runs swapped (`[k.., ..k]` of them, both runs
/// non-empty): the `[rows, cols]` the input's runs make.
fn two_runs(shape: &[i64], moved: &[usize]) -> Option<(i64, i64)> {
    let mut held: Vec<usize> = moved.to_vec();
    held.sort_unstable();
    let k = moved.iter().position(|&a| a == held[0])?;
    if k == 0 || moved[k..].iter().chain(&moved[..k]).ne(held.iter()) {
        return None;
    }
    let rows: i64 = moved[k..].iter().map(|&a| shape[a]).product();
    let cols: i64 = moved[..k].iter().map(|&a| shape[a]).product();
    Some((rows, cols))
}

pub struct Builder<'a> {
    src: &'a ztensor::Source,
    tp: u32,
    /// The platform whose storage it lays each weight out for; none for a
    /// canonical import, which stores each weight as the program declares
    /// it.
    platform: Option<Platform>,
    tensors: Vec<TensorContract>,
    /// The weights the compiler lays out tiled (an affine projection a
    /// package states row-major).
    tiled: std::collections::BTreeSet<String>,
}

impl<'a> Builder<'a> {
    #[must_use]
    pub fn new(src: &'a ztensor::Source, tp: u32, platform: Platform) -> Builder<'a> {
        Builder {
            src,
            tp,
            platform: Some(platform),
            tensors: Vec::new(),
            tiled: std::collections::BTreeSet::new(),
        }
    }

    /// The builder of a canonical import: one rank, each weight stored as
    /// the program declares it, placed for no platform and tiled nowhere.
    #[must_use]
    pub fn canonical(src: &'a ztensor::Source) -> Builder<'a> {
        Builder {
            src,
            tp: 1,
            platform: None,
            tensors: Vec::new(),
            tiled: std::collections::BTreeSet::new(),
        }
    }

    /// The builder storing the weights `tiled` names in the tiled order; a
    /// canonical builder tiles none.
    #[must_use]
    pub fn tiling(mut self, tiled: &[String]) -> Builder<'a> {
        if self.platform.is_some() {
            self.tiled = tiled.iter().cloned().collect();
        }
        self
    }

    /// `w` as this platform stores it, tiled where the compiler lays it so;
    /// as declared, for a canonical import.
    fn laid(&self, w: &Weight) -> Weight {
        let Some(platform) = self.platform else {
            return w.clone();
        };
        let mut w = w.placed(platform);
        if w.dtype == Dtype::U4g64 && self.tiled.contains(&w.name) {
            w.dtype = platform.placement(Dtype::U4g64tiled);
        }
        w
    }

    pub fn read(&mut self, w: &Weight, from: impl Into<String>) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read {w:?} {from:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = planes(self.src, w, from)?;
        self.tensors.extend(read);
        Ok(())
    }

    pub fn read_concat(
        &mut self,
        w: &Weight,
        parts: impl IntoIterator<Item = String>,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let parts: Vec<String> = parts.into_iter().collect();
        if recorded(|| format!("read_concat {w:?} {parts:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = planes_fused(self.src, w, parts)?;
        self.tensors.extend(read);
        Ok(())
    }

    /// `w` lands `parts` joined along the first axis, decoded to bf16, with
    /// zero rows after them up to `w`'s own: rows a release leaves off the
    /// end of a table the model pads, and that no lookup reaches.
    pub fn read_concat_padded(
        &mut self,
        w: &Weight,
        parts: impl IntoIterator<Item = String>,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let parts: Vec<String> = parts.into_iter().collect();
        if recorded(|| format!("read_concat_padded {w:?} {parts:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = padded_concat(self.src, w, &parts)?;
        self.tensors.extend(read);
        Ok(())
    }

    pub fn read_stack(
        &mut self,
        w: &Weight,
        rows: impl IntoIterator<Item = Vec<String>>,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let rows: Vec<Vec<String>> = rows.into_iter().collect();
        if recorded(|| format!("read_stack {w:?} {rows:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = affine_stacked(self.src, w, rows)?;
        self.tensors.extend(read);
        Ok(())
    }

    pub fn read_over(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        over: impl FnOnce(Expr) -> Expr,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        let over = over(Expr::src(from.clone()));
        if recorded(|| format!("read_over {w:?} {from:?} {over:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = if placed_road_covers(w) {
            placed_from_encode(w, |canon| read_over(self.src, canon, &from, over))?
        } else {
            read_over(self.src, w, &from, over)?
        };
        self.tensors.extend(read);
        Ok(())
    }

    pub fn read_expr(&mut self, w: &Weight, expr: Expr) -> Result<(), Error> {
        let w = &self.laid(w);
        if recorded(|| format!("read_expr {w:?} {expr:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        let read = computed(self.src, w, expr)?;
        self.tensors.extend(read);
        Ok(())
    }

    /// `w` lands columns `start .. start + len` of the checkpoint's tensor
    /// `from`, its last axis. A raw tensor is sliced; MLX affine codes are
    /// read by naming their planes, each sliced over the same columns: the
    /// words, the scales and the biases, a range that keeps whole groups, of
    /// a row `row` columns wide.
    pub fn read_columns(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        start: i64,
        len: i64,
        row: Option<i64>,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read_columns {w:?} {from:?} {start} {len} {row:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        if !stored_mlx_codes(self.src, &from)? {
            let axis = column_axis(self.src, &from)?;
            let read = computed(self.src, w, Expr::src(from).slice(axis, start, len))?;
            self.tensors.extend(read);
            return Ok(());
        }
        let read = affine_columns(self.src, w, &from, start, len, row)?;
        self.tensors.extend(read);
        Ok(())
    }

    /// `w` lands rows `start .. start + len` of the checkpoint's tensor
    /// `from`, its first axis. A raw tensor is sliced; MLX affine codes are
    /// read by naming their planes, each sliced over the same rows: the
    /// words, the scales and the biases, which a row keeps whole.
    pub fn read_rows(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        start: i64,
        len: i64,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read_rows {w:?} {from:?} {start} {len}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        if !stored_mlx_codes(self.src, &from)? {
            let read = computed(self.src, w, Expr::src(from).slice(0, start, len))?;
            self.tensors.extend(read);
            return Ok(());
        }
        let read = affine_rows(self.src, w, &from, &Rows::Run(start, len))?;
        self.tensors.extend(read);
        Ok(())
    }

    /// `w` lands the rows `rows` (the first axis, in that order) of the
    /// checkpoint's tensor `from`. A raw tensor is gathered; MLX affine
    /// codes are read by naming their planes, each gathered over the same
    /// rows: the words, the scales and the biases, which a row keeps whole.
    pub fn read_gathered(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        rows: Vec<i64>,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read_gathered {w:?} {from:?} {rows:?}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        if !stored_mlx_codes(self.src, &from)? {
            let read = computed(self.src, w, Expr::src(from).gather(0, rows))?;
            self.tensors.extend(read);
            return Ok(());
        }
        let read = affine_rows(self.src, w, &from, &Rows::Listed(rows))?;
        self.tensors.extend(read);
        Ok(())
    }

    /// `w` lands the checkpoint's tensor `from` times `factor`. A raw
    /// tensor is scaled; MLX affine codes are read as [`Builder::read`]
    /// reads them, their scales and biases each times `factor` (an affine
    /// value `q s + b` so scaled is `q (f s) + f b`), the codes as stored.
    pub fn read_scaled(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        factor: f32,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read_scaled {w:?} {from:?} {factor}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        if !stored_mlx_codes(self.src, &from)? {
            let read = computed(self.src, w, Expr::src(from).scale(factor))?;
            self.tensors.extend(read);
            return Ok(());
        }
        let mut folded = Vec::new();
        let mut renamed = std::collections::BTreeMap::new();
        for stored in [
            beside(w, &from, Plane::Scales)?,
            beside(w, &from, Plane::Biases)?,
        ] {
            let name = format!(
                "{}.folded.{}",
                w.name,
                stored.rsplit('.').next().unwrap_or("f")
            );
            let expr = Expr::src(stored.clone()).scale(factor);
            let encoding = agreed(self.src, &name, &Expr::src(stored.clone()))?;
            let shape = self
                .src
                .get(&stored)
                .ok_or_else(|| Error::Missing(stored.clone()))?
                .shape()
                .iter()
                .map(|&n| i64::try_from(n).expect("an extent inside i64"))
                .collect();
            folded.push(TensorContract::new(name.clone(), expr, shape, encoding).internal());
            renamed.insert(stored, name);
        }
        let read = planes(self.src, w, from.clone())?;
        let mut touched = 0;
        let read: Vec<TensorContract> = read
            .into_iter()
            .map(|mut t| {
                let (expr, n) = sourced_from_outputs(t.expr, &renamed);
                t.expr = expr;
                touched += n;
                t
            })
            .collect();
        if touched != renamed.len() {
            return Err(Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{from}` is read as {:?} without naming its scales and biases once \
                     each, so they are not what a factor folds into",
                    w.dtype
                ),
            });
        }
        self.tensors.extend(folded);
        self.tensors.extend(read);
        Ok(())
    }

    pub fn read_own(&mut self, w: &Weight) -> Result<(), Error> {
        self.read_held(w, None)
    }

    /// `w` as an artifact of its program holds it: under its own name, or as
    /// the rows `within` says of the weight it is stored joined in.
    pub(crate) fn read_held(&mut self, w: &Weight, within: Option<&Within>) -> Result<(), Error> {
        let w = &self.laid(w);
        if recorded(|| format!("read_own {w:?} {within:?}")) {
            return Ok(());
        }
        let resolve = |src: &ztensor::Source, claim: Claim| match within {
            Some(within) => within.resolve(src, claim, &w.name),
            None => resolve(src, claim),
        };
        if matches!(
            w.dtype,
            Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::Mxfp8 | Dtype::E4m3tile128 | Dtype::E4m3g128
        ) {
            // Block-fp8's codes and exponents (or f32 factors) are raw planes
            // of their own, each claimed whole as the artifact holds it (as
            // the release's own reading states them: a rank's band is cut at
            // load).
            for plane in w.planes() {
                let claim = Claim {
                    name: format!("{}{}", w.name, plane.suffix),
                    shape: plane.shape.iter().map(|&d| d as i64).collect(),
                    bands: None,
                    encoding: encoding(plane.dtype),
                    scales: None,
                    acted: w.act.is_some(),
                };
                let read = resolve(self.src, claim)?;
                self.tensors.extend(read);
            }
            return Ok(());
        }
        if placed_road_covers(w) {
            // The artifact holds the weight as its canonical dtype stores it,
            // row-major and unpadded: the load lands it in the placed order,
            // its rows padded to whole bands.
            let read = placed_from_encode(w, |canon| {
                let stored = Claim {
                    name: w.name.clone(),
                    ..claim(canon, self.tp)
                };
                Ok(resolve(self.src, stored)?
                    .into_iter()
                    .map(|t| renamed(t, &w.name, &canon.name))
                    .collect())
            })?;
            self.tensors.extend(read);
            return Ok(());
        }
        let read = resolve(self.src, claim(w, self.tp))?;
        self.tensors.extend(read);
        Ok(())
    }

    pub fn push(&mut self, tensor: TensorContract) -> Result<(), Error> {
        if recorded(|| format!("push {tensor:?}")) {
            return Ok(());
        }
        self.untiled(&tensor)?;
        self.tensors.push(tensor);
        Ok(())
    }

    pub fn extend(
        &mut self,
        tensors: impl IntoIterator<Item = TensorContract>,
    ) -> Result<(), Error> {
        let tensors: Vec<TensorContract> = tensors.into_iter().collect();
        if recorded(|| format!("extend {tensors:?}")) {
            return Ok(());
        }
        for t in &tensors {
            self.untiled(t)?;
        }
        self.tensors.extend(tensors);
        Ok(())
    }

    /// A stated tensor the compiler lays tiled must state the tiled repack.
    fn untiled(&self, t: &TensorContract) -> Result<(), Error> {
        if self.tiled.contains(&t.name)
            && t.visibility == checkpoint::types::Visibility::Public
            && !matches!(
                t.expr,
                Expr::Repack {
                    layout: RepackLayout::TiledAffineU4Weight,
                    ..
                }
            )
        {
            return Err(Error::Illegible {
                name: t.name.clone(),
                detail: "the compiler lays it tiled and this read states it row-major; \
                         read it with a verb that takes the weight"
                    .to_string(),
            });
        }
        Ok(())
    }

    /// # Errors
    ///
    /// A tensor read whose checkpoint states a storage order that is no
    /// order of its dims, refused by name.
    pub fn build(self) -> Result<ModelContract, Error> {
        // The factors each release FP8 plane a cast reads is scaled by, as
        // its format states them.
        let read: std::collections::BTreeSet<&str> =
            self.tensors.iter().flat_map(|t| t.expr.sources()).collect();
        let factors = layout::stated_factors()
            .into_iter()
            .filter(|(codes, _)| read.contains(codes.as_str()))
            .collect();
        let src = self.src;
        // Two weights may read one leg (keys and values of one projection),
        // each stating what it is widened through: stated alike, it is one.
        let mut internal: std::collections::HashMap<String, TensorContract> =
            std::collections::HashMap::new();
        let tensors = (self.tensors.into_iter())
            .filter(|t| {
                t.visibility.is_public()
                    || match internal.entry(t.name.clone()) {
                        std::collections::hash_map::Entry::Occupied(held) => held.get() != t,
                        std::collections::hash_map::Entry::Vacant(free) => {
                            free.insert(t.clone());
                            true
                        }
                    }
            })
            .map(|mut t| {
                t.expr = laid_back(t.expr, src)?;
                Ok(t)
            })
            .collect::<Result<_, Error>>()?;
        Ok(ModelContract {
            alignment: ALIGNMENT,
            tensors,
            factors,
        })
    }

    fn whole_checkpoint(&self, w: &Weight) -> Result<(), Error> {
        if self.tp != 1 {
            return Err(Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "an import states the WHOLE checkpoint and this contract is \
                     built for {} ranks; nothing has banded the file it is \
                     reading, so there is no rank {}'s share of `{}` in it to \
                     land",
                    self.tp,
                    self.tp - 1,
                    w.name,
                ),
            });
        }
        Ok(())
    }
}

pub fn own_contract(
    src: &ztensor::Source,
    params: &[crate::Param],
    tp: u32,
    platform: Platform,
) -> Result<ModelContract, Error> {
    let companions: std::collections::BTreeSet<String> = params
        .iter()
        .filter(|param| matches!(claim_kind(param.dtype), Kind::Packed))
        .flat_map(|param| {
            [
                crate::scales_name(&param.name),
                crate::biases_name(&param.name),
                crate::global_scales_name(&param.name),
                crate::input_scales_name(&param.name),
            ]
        })
        .collect();
    let mut b = Builder::new(src, tp, platform);
    for param in params {
        if companions.contains(&param.name) {
            continue;
        }
        let before = b.tensors.len();
        b.read_own(&Weight::of_plane(param))?;
        if let Some(cut) = param.experts {
            for tensor in &mut b.tensors[before..] {
                let expr = std::mem::replace(&mut tensor.expr, Expr::src(""));
                tensor.expr = slotted(src, expr, cut).map_err(|why| Error::Illegible {
                    name: param.name.clone(),
                    detail: format!("{why}"),
                })?;
            }
        }
    }
    let mut contract = b.build()?;
    offset_zero_points(src, &mut contract);
    Ok(contract)
}

/// Of `joins`, those the artifact `src` stores: each one it holds whole; and
/// where it holds one's legs only in part (legs of unlike formats are not
/// stored as one), the runs of the others it holds joined, told by the name
/// such a run goes by ([`crate::Join::name_of`]).
#[must_use]
pub fn joins_in(joins: &[crate::Join], src: &ztensor::Source) -> Vec<crate::Join> {
    let mut held = Vec::new();
    for join in joins {
        if src.get(&join.name).is_some() {
            held.push(join.clone());
            continue;
        }
        let lacked: Vec<&str> = (join.legs.iter().map(String::as_str))
            .filter(|leg| src.get(leg).is_none())
            .collect();
        let mut at = 0;
        while at + 1 < lacked.len() {
            let run = (at + 2..=lacked.len()).rev().find_map(|end| {
                let legs = &lacked[at..end];
                let name = (names_of(legs).into_iter()).find(|name| src.get(name).is_some())?;
                Some((name, end))
            });
            let Some((name, end)) = run else {
                at += 1;
                continue;
            };
            held.push(crate::Join {
                name,
                legs: lacked[at..end].iter().map(|leg| leg.to_string()).collect(),
                axis: join.axis,
            });
            at = end;
        }
    }
    held
}

/// The names `legs` may go by joined: their own, or, of biases each named
/// for its weight (`q_bias`, `k_bias`), their weights' and what follows
/// (`qk_bias`).
fn names_of(legs: &[&str]) -> Vec<String> {
    let mut names = vec![crate::Join::name_of(legs)];
    for (at, _) in legs[0].match_indices(['_', '.']) {
        let suffix = &legs[0][at..];
        let bare: Option<Vec<&str>> = legs.iter().map(|leg| leg.strip_suffix(suffix)).collect();
        if let Some(bare) = bare.filter(|bare| bare.iter().all(|leg| !leg.is_empty())) {
            names.push(format!("{}{suffix}", crate::Join::name_of(&bare)));
        }
    }
    names
}

/// Each joined `[gate | up]` weight `interleaved` names stored with its
/// halves' rows interleaved in its block (`poem_ir::ParamLayout::GateUpBlocks`):
/// its plane gathered by rows, stored row `r` the logical row
/// `poem_ir::gate_up_row` lays there.
pub fn interleave_rows(
    contract: &mut ModelContract,
    interleaved: &[(String, u32)],
) -> Result<(), String> {
    for (name, block) in interleaved {
        let tensor = contract
            .tensors
            .iter_mut()
            .find(|t| &t.name == name)
            .ok_or_else(|| {
                format!("`{name}` is laid interleaved and the import states no plane of it")
            })?;
        let rows = match tensor.shape.as_deref() {
            Some([rows, _]) => u64::try_from(*rows)
                .map_err(|_| format!("`{name}` is laid interleaved and has {rows} rows"))?,
            _ => {
                return Err(format!(
                    "`{name}` is laid interleaved and is not a two-axis plane"
                ));
            }
        };
        let block = u64::from(*block);
        if block == 0 || rows % (2 * block) != 0 {
            return Err(format!(
                "`{name}`'s {rows} rows are not whole blocks of {block} a half"
            ));
        }
        let mut indices = vec![0i64; rows as usize];
        for row in 0..rows {
            indices[poem_ir::gate_up_row(row, rows, block) as usize] = row as i64;
        }
        let expr = std::mem::replace(&mut tensor.expr, Expr::Src(String::new()));
        // A re-encoding moves no row: the rows are gathered as the checkpoint
        // stores them, a copy of byte runs, and re-encoded after.
        tensor.expr = match uncast(expr) {
            Ok((to, rows)) => Expr::Cast {
                src: Box::new(rows.gather(0, indices)),
                to,
                chunks: 0,
            },
            Err(expr) => expr.gather(0, indices),
        };
    }
    Ok(())
}

/// `expr` as one re-encoding (`Expr::Cast`, one grid over every row) of the
/// rows it re-encodes, where it is one: a cast, or a row join of casts to
/// one encoding.
fn uncast(expr: Expr) -> Result<(Encoding, Expr), Expr> {
    match expr {
        Expr::Cast { src, to, chunks: 0 } => Ok((to, *src)),
        Expr::Concat { axis, parts } if axis.0 == 0 && !parts.is_empty() => {
            let same = parts.iter().all(|part| {
                matches!(
                    (part, &parts[0]),
                    (Expr::Cast { to: a, chunks: 0, .. }, Expr::Cast { to: b, chunks: 0, .. })
                        if a == b
                )
            });
            if !same {
                return Err(Expr::Concat { axis, parts });
            }
            let mut to = None;
            let parts = parts
                .into_iter()
                .map(|part| match part {
                    Expr::Cast { src, to: enc, .. } => {
                        to = Some(enc);
                        *src
                    }
                    other => other,
                })
                .collect();
            Ok((to.expect("a part"), Expr::Concat { axis, parts }))
        }
        other => Err(other),
    }
}

/// Each weight `contract` lands from quantized blocks of `src` at values other
/// than theirs, by name: the blocks' scheme, and the dtype it lands at. Blocks
/// whose codes land as they are hold their values, but for their factors'
/// rounding to the landing's own dtype.
pub fn requantized(
    contract: &ModelContract,
    src: &ztensor::Source,
) -> Result<Vec<(String, QuantScheme, Dtype)>, Error> {
    let exprs: std::collections::BTreeMap<&str, &Expr> = (contract.tensors.iter())
        .map(|t| (t.name.as_str(), &t.expr))
        .collect();
    let mut told = Vec::new();
    for tensor in contract.tensors.iter().filter(|t| t.visibility.is_public()) {
        let mut under = vec![&tensor.expr];
        let mut from = None;
        while let Some(expr) = under.pop() {
            under.extend(
                expr.outputs()
                    .into_iter()
                    .filter_map(|o| exprs.get(o).copied()),
            );
            for name in expr.sources() {
                if let Encoding::Quant(spec) = stored_encoding(src, name)?
                    && spec.scheme.is_self_contained()
                {
                    from = Some(spec);
                }
            }
        }
        let kept = |from: &QuantSpec| match &tensor.encoding {
            Encoding::Quant(to) => {
                from.scheme == to.scheme
                    || from.splits_to(to)
                    || from.scheme.transcodes_to(to.scheme)
            }
            Encoding::Raw(_) => false,
        };
        if let Some(from) = from.filter(|from| !kept(from)) {
            let same = |d: &Dtype| match (encoding(*d), &tensor.encoding) {
                (Encoding::Quant(a), Encoding::Quant(b)) => {
                    (a.scheme, a.normalized_bits(), a.normalized_group_size())
                        == (b.scheme, b.normalized_bits(), b.normalized_group_size())
                }
                (a, b) => a == *b,
            };
            let landed = (Dtype::ALL.into_iter())
                .filter(|d| names_a_plane(*d) && !d.placed())
                .find(same)
                .ok_or_else(|| Error::Illegible {
                    name: tensor.name.clone(),
                    detail: format!("it lands {:?}, which no dtype is", tensor.encoding),
                })?;
            told.push((tensor.name.clone(), from.scheme, landed));
        }
    }
    Ok(told)
}

/// `contract` without the weights `read` (the params a trace reads, by
/// name) holds none of: a public tensor neither a param nor a plane of one,
/// and the internal ones only those read.
pub fn prune(contract: &mut ModelContract, read: &[String]) {
    let read: std::collections::BTreeSet<&str> = read.iter().map(String::as_str).collect();
    let held = |name: &str| {
        read.contains(name)
            || name
                .rsplit_once('.')
                .is_some_and(|(stem, _)| read.contains(stem))
    };
    let mut keep: Vec<bool> = contract
        .tensors
        .iter()
        .map(|t| t.visibility != checkpoint::types::Visibility::Public || held(&t.name))
        .collect();
    // An internal tensor stays only where a kept one reads it.
    let at: std::collections::BTreeMap<&str, usize> = contract
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    let mut needed = vec![false; contract.tensors.len()];
    for i in (0..contract.tensors.len()).rev() {
        let public = contract.tensors[i].visibility == checkpoint::types::Visibility::Public;
        if !(keep[i] && (public || needed[i])) {
            continue;
        }
        let mut outs = Vec::new();
        outs_of(&contract.tensors[i].expr, &mut outs);
        for name in outs {
            if let Some(&j) = at.get(name.as_str()) {
                needed[j] = true;
            }
        }
    }
    for (i, t) in contract.tensors.iter().enumerate() {
        if t.visibility != checkpoint::types::Visibility::Public {
            keep[i] = needed[i];
        }
    }
    let mut i = 0;
    contract.tensors.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

fn outs_of(expr: &Expr, into: &mut Vec<String>) {
    if let Expr::Out(name) = expr {
        into.push(name.clone());
        return;
    }
    let _ = expr.clone().map_children(|child| {
        outs_of(&child, into);
        Ok(child)
    });
}

/// One static input scale for legs joined into `of`, each stating its own
/// (`names`, one f32 each): the first leg's where they agree, else the
/// largest, under which no leg's activations overflow (as vLLM fuses them).
fn input_scale(src: &ztensor::Source, names: &[String], of: &str) -> Result<Expr, Error> {
    // Each leg's scale is consulted, whichever the contract then reads.
    for name in names {
        consult(name);
    }
    let value = |name: &str| -> Result<f32, Error> {
        let bytes = src
            .tensor(name)
            .ok()
            .and_then(|t| t.bytes().ok().map(|b| b.into_owned()))
            .ok_or_else(|| Error::Missing(name.to_string()))?;
        let word: [u8; 4] = bytes.as_slice().try_into().map_err(|_| Error::Illegible {
            name: of.to_string(),
            detail: format!("`{name}` is not one f32"),
        })?;
        Ok(f32::from_le_bytes(word))
    };
    // A checkpoint of headers alone (a plan's dry run) holds no values: its
    // legs' first scale stands, as an import that cannot compare them reads.
    let Ok(values) = names
        .iter()
        .map(|n| value(n))
        .collect::<Result<Vec<_>, _>>()
    else {
        return Ok(Expr::src(names[0].clone()));
    };
    if values.iter().all(|v| v.to_bits() == values[0].to_bits()) {
        return Ok(Expr::src(names[0].clone()));
    }
    let largest = values.iter().copied().fold(f32::MIN, f32::max);
    constant(of, &[largest], Vec::new(), checkpoint::types::DType::F32)
}

/// The static input scale of legs whose own are the reciprocals of `names`,
/// one f32 each: the largest where they differ, as [`input_scale`]'s, read
/// here and stated as a constant. (No release known states two: each gives the
/// legs of one product one scale.) A checkpoint of headers alone holds none to
/// read, and its contract is never run: a unit scale stands.
fn reciprocal_input_scale(
    src: &ztensor::Source,
    names: &[String],
    of: &str,
) -> Result<Expr, Error> {
    let value = |name: &String| -> Option<f32> {
        consult(name);
        let bytes = src.tensor(name).ok()?.bytes().ok()?.into_owned();
        Some(f32::from_le_bytes(bytes.as_slice().try_into().ok()?))
    };
    let values = names.iter().map(value).collect::<Option<Vec<f32>>>();
    let least = values.map_or(1.0, |v| v.into_iter().fold(f32::MAX, f32::min));
    if least <= 0.0 {
        return Err(Error::Illegible {
            name: of.to_string(),
            detail: format!("`{}` holds {least}, which no scale divides by", names[0]),
        });
    }
    constant(
        of,
        &[least.recip()],
        Vec::new(),
        checkpoint::types::DType::F32,
    )
}

/// `contract` with the legs of `join` (each read as its own weight, its
/// planes beside it) joined along their rows under the joined name, plane by
/// plane, the legs kept as the internal reads it is made of; nothing where the
/// codec's rows read them joined already.
pub fn join_read(
    src: &ztensor::Source,
    contract: &mut ModelContract,
    join: &crate::Join,
) -> Result<(), String> {
    let at = |name: &str| contract.tensors.iter().position(|t| t.name == name);
    if at(&join.name).is_some() {
        return Ok(());
    }
    let mut planes: Vec<Vec<usize>> = Vec::new();
    for leg in &join.legs {
        let main = at(leg).ok_or_else(|| {
            format!(
                "`{leg}` is joined into `{}` and no read lands it",
                join.name
            )
        })?;
        let mut mine = vec![main];
        mine.extend(contract.tensors.iter().enumerate().filter_map(|(i, t)| {
            let suffix = t.name.strip_prefix(leg.as_str())?.strip_prefix('.')?;
            (!suffix.contains('.') || suffix.starts_with("leg")).then_some(i)
        }));
        planes.push(mine);
    }
    let suffix = |i: usize, leg: &str| contract.tensors[i].name[leg.len()..].to_string();
    let first: Vec<String> = planes[0]
        .iter()
        .map(|&i| suffix(i, &join.legs[0]))
        .collect();
    for (leg, mine) in join.legs.iter().zip(&planes) {
        let theirs: Vec<String> = mine.iter().map(|&i| suffix(i, leg)).collect();
        if theirs != first {
            return Err(format!(
                "`{leg}` lands planes {theirs:?} and `{}` lands {first:?}, so no joined `{}` \
                 holds both",
                join.legs[0], join.name
            ));
        }
    }
    let rename = |name: &str| -> String {
        join.legs
            .iter()
            .find_map(|leg| {
                let rest = name.strip_prefix(leg.as_str())?;
                (rest.is_empty() || rest.starts_with('.')).then(|| format!("{}{rest}", join.name))
            })
            .unwrap_or_else(|| name.to_string())
    };
    let mut made: Vec<TensorContract> = Vec::new();
    let mut inlined: Vec<String> = Vec::new();
    for (p, plane) in first.iter().enumerate() {
        // A plane the joined weight is decoded from is joined with it.
        let name = format!("{}{plane}", join.name);
        if made.iter().any(|t| t.name == name) {
            continue;
        }
        let legs: Vec<&TensorContract> = planes
            .iter()
            .map(|mine| &contract.tensors[mine[p]])
            .collect();
        let lead = legs[0];
        if legs.iter().any(|t| t.encoding != lead.encoding) {
            return Err(format!(
                "the legs of `{}` land `{plane}` at two encodings",
                join.name
            ));
        }
        // A plane of no axis (a static input scale) is one for the product, the
        // largest of its legs'. Legs stating none are each given one constant
        // ([`interned`]), as those whose release states its reciprocal are.
        let constants: Option<Vec<f32>> = legs
            .iter()
            .map(|t| match &t.expr {
                Expr::Const { bytes, .. } => {
                    Some(f32::from_le_bytes(bytes.as_slice().try_into().ok()?))
                }
                _ => None,
            })
            .collect();
        if lead.shape.as_deref() == Some(&[])
            && let Some(constants) = constants
        {
            let largest = (constants.iter().enumerate())
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(at, _)| at);
            made.push(TensorContract {
                name,
                ..legs[largest].clone()
            });
            continue;
        }
        if lead.shape.as_deref() == Some(&[]) {
            let names: Vec<String> = legs
                .iter()
                .map(|t| match &t.expr {
                    Expr::Src(name) => Ok(name.clone()),
                    other => Err(format!(
                        "`{}` reads {other:?}, not one stored scale",
                        t.name
                    )),
                })
                .collect::<Result<_, _>>()?;
            let expr = input_scale(src, &names, &join.name).map_err(|why| format!("{why}"))?;
            made.push(TensorContract {
                name: format!("{}{plane}", join.name),
                expr,
                ..lead.clone()
            });
            continue;
        }
        // A plane of no axis to join along (a routed bank's input scale, one
        // an expert) is the first leg's, as a scalar one is: the legs read
        // one activation.
        if lead
            .shape
            .as_ref()
            .is_some_and(|shape| shape.len() <= join.axis as usize)
        {
            made.push(TensorContract {
                name: format!("{}{plane}", join.name),
                ..lead.clone()
            });
            continue;
        }
        let shape = legs
            .iter()
            .map(|t| t.shape.clone())
            .collect::<Option<Vec<_>>>()
            .and_then(|shapes| {
                let at = join.axis as usize;
                let mut whole = shapes.first()?.clone();
                *whole.get_mut(at)? = shapes
                    .iter()
                    .map(|s| s.get(at).copied())
                    .sum::<Option<i64>>()?;
                Some(whole)
            });
        // Legs read straight from the checkpoint are joined as their reads,
        // the extents landing in the joined plane as a stated pack's do: a
        // serving load lands no leg apart to move it after. A leg the load
        // computes is joined as what it lands, which only an import moves.
        // Legs decoded from codes into banks, whose rows run along the
        // second axis, are joined as the codes: a load moves no part of what
        // it computed.
        let read = legs.iter().all(|t| t.expr.is_affine());
        let axis = u8::try_from(join.axis).unwrap_or(0);
        if plane.is_empty()
            && axis > 0
            && shape.as_ref().is_some_and(|s| s.len() > axis as usize + 1)
        {
            let exprs: Vec<&Expr> = legs.iter().map(|t| &t.expr).collect();
            let mut under = Vec::new();
            if let Some(expr) = decoded_join(src, &contract.tensors, join, &exprs, &mut under)
                && !under.is_empty()
            {
                inlined.extend(legs.iter().map(|t| t.name.clone()));
                for t in &under {
                    let rest = &t.name[join.name.len()..];
                    inlined.extend(join.legs.iter().map(|leg| format!("{leg}{rest}")));
                }
                made.extend(under);
                made.push(TensorContract {
                    name: join.name.clone(),
                    expr,
                    shape,
                    ..lead.clone()
                });
                continue;
            }
        }
        // Quantized legs are joined before quantizing, so the joined weight's scales are the
        // loader's; a plane of factors cast as it is read, before the cast. Legs stored in
        // codes of two kinds, which no plane holds, are joined as what each lands.
        fn quantized(t: &TensorContract) -> Option<(&Expr, &checkpoint::types::Encoding)> {
            match &t.expr {
                Expr::Cast { src, to, chunks: 0 } if t.scales.is_none() || src.is_affine() => {
                    Some((&**src, to))
                }
                _ => None,
            }
        }
        let stored = |leg: &Expr| {
            let of = leg.sources().first().copied()?;
            stored_encoding(src, of).ok()
        };
        let cast = legs
            .iter()
            .map(|t| quantized(t))
            .collect::<Option<Vec<(&Expr, &checkpoint::types::Encoding)>>>()
            .filter(|casts| {
                (plane.is_empty() || casts.iter().all(|(src, _)| src.is_affine()))
                    && casts.iter().all(|(_, to)| *to == casts[0].1)
                    && casts
                        .iter()
                        .all(|(leg, _)| stored(leg) == stored(casts[0].0))
            });
        let expr = if let Some(casts) = cast {
            inlined.extend(legs.iter().map(|t| t.name.clone()));
            let to = casts[0].1.clone();
            let parts = casts.into_iter().map(|(src, _)| src.clone()).collect();
            Expr::Cast {
                src: Box::new(Expr::concat(axis, parts)),
                to,
                chunks: 0,
            }
        } else {
            let parts = legs
                .iter()
                .map(|t| {
                    if read {
                        t.expr.clone()
                    } else {
                        Expr::out(t.name.clone())
                    }
                })
                .collect();
            if read {
                inlined.extend(legs.iter().map(|t| t.name.clone()));
            }
            Expr::concat(axis, parts)
        };
        made.push(TensorContract {
            name: format!("{}{plane}", join.name),
            expr,
            shape,
            encoding: lead.encoding.clone(),
            scales: lead.scales.clone().map(|mut s| {
                s.of = rename(&s.of);
                s
            }),
            zero_points: lead.zero_points.as_deref().map(rename),
            visibility: lead.visibility,
        });
    }
    let last = planes.iter().flatten().copied().max().unwrap_or(0);
    for i in planes.iter().flatten() {
        contract.tensors[*i].visibility = checkpoint::types::Visibility::Internal;
    }
    let tail = contract.tensors.split_off(last + 1);
    contract.tensors.extend(made);
    contract.tensors.extend(tail);
    // A leg joined as its reads lands nothing of its own, unless something
    // else reads what it lands; nor, then, does what only it read.
    loop {
        let read: std::collections::BTreeSet<String> = contract
            .tensors
            .iter()
            .flat_map(|t| t.expr.outputs())
            .map(str::to_string)
            .collect();
        let before = contract.tensors.len();
        contract
            .tensors
            .retain(|t| !inlined.contains(&t.name) || read.contains(&t.name));
        if contract.tensors.len() == before {
            break;
        }
    }
    Ok(())
}

/// `exprs`, one a leg of `join`, as one over the legs joined: where each
/// scales, biases or casts planes of its leg's own, the same of those planes
/// joined, each left in `made` under the joined name before what reads it.
/// None where the legs are computed another way.
fn decoded_join(
    src: &ztensor::Source,
    tensors: &[TensorContract],
    join: &crate::Join,
    exprs: &[&Expr],
    made: &mut Vec<TensorContract>,
) -> Option<Expr> {
    let lead = *exprs.first()?;
    if exprs
        .iter()
        .all(|e| e.is_affine() && e.outputs().is_empty())
    {
        let axis = u8::try_from(join.axis).ok()?;
        return Some(Expr::concat(
            axis,
            exprs.iter().map(|&e| e.clone()).collect(),
        ));
    }
    let mut of = |pick: &dyn Fn(&Expr) -> Option<&Expr>| -> Option<Box<Expr>> {
        let under = exprs.iter().map(|&e| pick(e)).collect::<Option<Vec<_>>>()?;
        decoded_join(src, tensors, join, &under, made).map(Box::new)
    };
    match lead {
        Expr::Out(name) => {
            let rest = name.strip_prefix(join.legs.first()?.as_str())?;
            let joined = format!("{}{rest}", join.name);
            let planes = join
                .legs
                .iter()
                .zip(exprs)
                .map(|(leg, e)| {
                    let name = format!("{leg}{rest}");
                    matches!(e, Expr::Out(out) if *out == name)
                        .then(|| tensors.iter().find(|t| t.name == name))?
                })
                .collect::<Option<Vec<_>>>()?;
            let first = *planes.first()?;
            if !rest.starts_with('.') || planes.iter().any(|t| t.encoding != first.encoding) {
                return None;
            }
            if made.iter().all(|t| t.name != joined) {
                let exprs: Vec<&Expr> = planes.iter().map(|t| &t.expr).collect();
                let expr = decoded_join(src, tensors, join, &exprs, made)?;
                let at = join.axis as usize;
                let shape = match &first.shape {
                    Some(shape) => {
                        let mut whole = shape.clone();
                        *whole.get_mut(at)? = planes
                            .iter()
                            .map(|t| t.shape.as_ref()?.get(at).copied())
                            .sum::<Option<i64>>()?;
                        Some(whole)
                    }
                    None => None,
                };
                made.push(TensorContract {
                    name: joined.clone(),
                    expr,
                    shape,
                    ..first.clone()
                });
            }
            Some(Expr::out(joined))
        }
        // Block-scaled codes read in a cast are scaled over their own rows.
        Expr::Cast { to, chunks: 0, .. }
            if exprs.iter().flat_map(|e| e.sources()).all(|name| {
                stored_encoding(src, name).is_ok_and(|held| matches!(held, Encoding::Raw(_)))
            }) =>
        {
            Some(Expr::Cast {
                src: of(&|e| match e {
                    Expr::Cast {
                        src,
                        to: too,
                        chunks: 0,
                    } if too == to => Some(src),
                    _ => None,
                })?,
                to: to.clone(),
                chunks: 0,
            })
        }
        Expr::Scale {
            factor: ScaleFactor::PerBlock { .. },
            ..
        } => Some(Expr::Scale {
            src: of(&|e| match e {
                Expr::Scale { src, .. } => Some(src),
                _ => None,
            })?,
            factor: ScaleFactor::PerBlock {
                by: of(&|e| match e {
                    Expr::Scale {
                        factor: ScaleFactor::PerBlock { by },
                        ..
                    } => Some(by),
                    _ => None,
                })?,
            },
        }),
        Expr::Bias {
            by: BiasBy::PerBlock { .. },
            ..
        } => Some(Expr::Bias {
            src: of(&|e| match e {
                Expr::Bias { src, .. } => Some(src),
                _ => None,
            })?,
            by: BiasBy::PerBlock {
                by: of(&|e| match e {
                    Expr::Bias {
                        by: BiasBy::PerBlock { by },
                        ..
                    } => Some(by),
                    _ => None,
                })?,
            },
        }),
        _ => None,
    }
}

/// `expr` reading an expert-parallel rank's slots of each bank it reads
/// whole: a source whose leading axis is the bank's experts (its codes and
/// the planes beside them, one row an expert), not one scale for them all.
fn slotted(
    src: &ztensor::Source,
    expr: Expr,
    cut: poem_ir::ExpertSlots,
) -> Result<Expr, checkpoint::error::Error> {
    let experts = i64::from(cut.experts);
    match expr {
        Expr::Src(name) => {
            let leading = stored_shape(src, &name).and_then(|shape| shape.first().copied());
            Ok(if leading == Some(experts) {
                Expr::src(name).experts(experts, i64::from(cut.slots))
            } else {
                Expr::Src(name)
            })
        }
        expr => expr.map_children(|child| slotted(src, child, cut)),
    }
}

enum Kind {
    Packed,
    Plain,
}

fn claim_kind(dtype: Dtype) -> Kind {
    match dtype {
        Dtype::Mxfp4
        | Dtype::Nvfp4
        | Dtype::E4m3tensor
        | Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::I4g32
        | Dtype::I8g32
        | Dtype::U4g64tiled
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => Kind::Packed,
        _ => Kind::Plain,
    }
}

fn group_of(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::Mxfp4 => 32,
        Dtype::Nvfp4 => 16,
        Dtype::E4m3tensor => 1,
        Dtype::U4g64 | Dtype::U8g64 | Dtype::U2g64 | Dtype::U4g64tiled => 64,
        Dtype::U8g32 | Dtype::U4g32 | Dtype::U2g32 | Dtype::I4g32 | Dtype::I8g32 => 32,
        Dtype::U2g128 | Dtype::E4m3tile128 | Dtype::E4m3g128 => 128,
        other => panic!("`{other:?}` blocks no axis; only a packed bank has groups"),
    }
}

fn word_codes(dtype: Dtype) -> i64 {
    let bits = i64::try_from(dtype.bits()).expect("a code width inside i64");
    assert!(
        bits > 0 && 32 % bits == 0,
        "`{dtype:?}` is {bits} bits wide, which does not divide a 32-bit word"
    );
    32 / bits
}

const ALIGNMENT: u32 = 256;

/// The axis a weight is cut along, and each segment's whole extent with how
/// many ranks in a row read the same share of it.
type Bands = (u32, Vec<(i64, u32)>);

struct Claim {
    pub name: String,
    pub shape: Vec<i64>,
    pub bands: Option<Bands>,
    pub encoding: Encoding,
    pub scales: Option<Scales>,
    /// Whether its product quantizes the activations it reads.
    pub acted: bool,
}

/// Where a weight lies in the one an artifact stores it joined in: `rows` of
/// the `of` rows of `joined` along `axis`, from `start`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Within {
    pub joined: String,
    pub axis: u32,
    pub start: u64,
    pub rows: u64,
    pub of: u64,
}

impl Within {
    /// [`resolve`] of `claim`, a plane of the weight `leg`, read out of the
    /// joined weight's plane and cut for a rank as one stored apart is.
    fn resolve(
        &self,
        src: &ztensor::Source,
        claim: Claim,
        leg: &str,
    ) -> Result<Vec<TensorContract>, Error> {
        let named = claim.name.clone();
        let joined = format!("{}{}", self.joined, named.strip_prefix(leg).unwrap_or(""));
        let read = resolve(
            src,
            Claim {
                name: joined.clone(),
                ..claim
            },
        )?;
        read.into_iter()
            .map(|t| {
                let expr = self.rows_of(src, t.expr.clone())?;
                Ok(renamed(TensorContract { expr, ..t }, &joined, &named))
            })
            .collect()
    }

    /// `expr` with each plane it reads narrowed to the leg's rows; one of no
    /// such axis (a scale the legs share) is read whole.
    fn rows_of(&self, src: &ztensor::Source, expr: Expr) -> Result<Expr, Error> {
        if let Expr::Src(name) = &expr {
            let held = stored_shape(src, name).and_then(|s| s.get(self.axis as usize).copied());
            let Some(held) = held else {
                return Ok(expr);
            };
            let illegible = || Error::Illegible {
                name: name.clone(),
                detail: format!("its {held} rows do not divide as the weights joined in it do"),
            };
            let count = |rows: u64| {
                let all = u64::try_from(held).ok()?.checked_mul(rows)?;
                (all % self.of == 0).then(|| i64::try_from(all / self.of).ok())?
            };
            let (start, len) = (count(self.start), count(self.rows));
            let (start, len) = start.zip(len).ok_or_else(illegible)?;
            let axis = as_axis(self.axis, name);
            return Ok(expr.slice(axis, start, len));
        }
        let mut refused = None;
        let expr = expr
            .map_children(|child| {
                Ok(self.rows_of(src, child).unwrap_or_else(|why| {
                    refused.get_or_insert(why);
                    Expr::src("")
                }))
            })
            .expect("narrowing a read refuses through `refused`");
        refused.map_or(Ok(expr), Err)
    }
}

#[must_use]
fn claim(w: &Weight, tp: u32) -> Claim {
    let (encoding, scales) = match w.dtype {
        Dtype::Mxfp4
        | Dtype::Nvfp4
        | Dtype::E4m3tensor
        | Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::I4g32
        | Dtype::I8g32
        | Dtype::U4g64tiled
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => (grouped(w), Some(scaling(w))),
        Dtype::Bf16
        | Dtype::F16
        | Dtype::F32
        | Dtype::I32
        | Dtype::U32
        | Dtype::U8
        | Dtype::I8
        | Dtype::E4m3
        | Dtype::E8m0
        | Dtype::E5m2
        | Dtype::I64
        | Dtype::I16
        | Dtype::U64
        | Dtype::U16
        | Dtype::Bool => (encoding(w.dtype), None),
        // Self-contained blocks (K-quants and PTQ1_0): one inline plane, no
        // separate scales/biases — the block carries its own scale.
        Dtype::U2g16k
        | Dtype::I3g16k
        | Dtype::U4g32k
        | Dtype::U5g32k
        | Dtype::I6g16k
        | Dtype::Ptq1_0 => (encoding(w.dtype), None),
        Dtype::E2m1 | Dtype::KvU4 => panic!(
            "this dtype names a kv-page quantization scheme, not a stored \
             weight plane; no load contract declares one"
        ),
        Dtype::E4m3row | Dtype::E4m3tile128 | Dtype::E4m3g128 => panic!(
            "a {:?} weight is served but no load contract declares one",
            w.dtype
        ),
        Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::Mxfp8 => panic!(
            "`{}`: a block-fp8 weight is claimed plane by plane, its raw codes and \
             exponents each their own",
            w.name
        ),
    };
    Claim {
        name: w.name.clone(),
        shape: banded_rows(w, whole(w, tp)),
        bands: banding(w, tp),
        encoding,
        scales,
        acted: w.act.is_some(),
    }
}

fn banded_rows(w: &Weight, shape: Vec<i64>) -> Vec<i64> {
    if w.dtype != Dtype::U4g64tiled {
        return shape;
    }
    let mut shape = shape;
    let band = i64::from(TILED_BAND);
    let rows = shape.first_mut().unwrap_or_else(|| {
        panic!(
            "`{}` is a tiled affine weight declared with no rows",
            w.name
        )
    });
    *rows = (*rows + band - 1) / band * band;
    shape
}

fn resolve(src: &ztensor::Source, claim: Claim) -> Result<Vec<TensorContract>, Error> {
    let mut tensors = Vec::new();
    let Claim {
        name,
        shape,
        bands,
        encoding,
        scales,
        acted,
    } = claim;
    let stored = stored_encoding(src, &name)?;
    let read = padded(
        &name,
        bands.as_ref(),
        &shape,
        stored_shape(src, &name).as_deref(),
        &stored,
    );
    if offset_binary(&stored, &encoding) {
        let codes = TensorType {
            shape: shape.clone(),
            encoding: encoding.clone(),
        };
        tensors.push(TensorContract::inferred(
            name.clone(),
            read.transmute(codes),
            encoding.clone(),
        ));
        let pairing = scales.expect("an affine bank pairs its codes with factors");
        // Its gains are the scales, in bf16; its zero points are read off
        // those once they are laid (`offset_zero_points`).
        let gains = Scales {
            form: ScaleForm::F16Gains,
            ..pairing.clone()
        };
        let bf16 = Encoding::Raw(DType::Bf16);
        let read = interned(src, &name, &shape, bands, gains, acted)?.into_iter();
        tensors.extend(read.map(|gains| {
            let scales = gains.expr.cast(bf16.clone());
            let extents = gains.shape.expect("a gains plane states its shape");
            TensorContract::new(gains.name, scales, extents, bf16.clone()).scaling(pairing.clone())
        }));
        return Ok(tensors);
    }
    if let Some(gains) = apart(&name, &stored, &shape, &encoding) {
        return widened(src, name, shape, bands, encoding, gains);
    }
    let expr = ladder(&name, read, &stored, &encoding)?;
    tensors.push(match &encoding {
        Encoding::Raw(_) => {
            TensorContract::new(name.clone(), expr, shape.clone(), encoding.clone())
        }
        Encoding::Quant(_) => TensorContract::inferred(name.clone(), expr, encoding.clone()),
    });
    match (&stored, scales) {
        (Encoding::Quant(_), Some(pairing)) => {
            tensors.extend(interned(src, &name, &shape, bands, pairing, acted)?);
        }
        // An NVFP4 encode writes the codes and both weight scales; the input
        // scales are its activations' calibration, not of the weight, so they
        // are carried as the source holds them (one f32 a bank's expert).
        (Encoding::Raw(_), Some(_)) => {
            let input = crate::input_scales_name(&name);
            if let Encoding::Quant(spec) = &encoding
                && spec.scheme == QuantScheme::Nvfp4E2M1E4M3
                && src.get(&input).is_some()
            {
                let lead = &shape[..shape.len().saturating_sub(2)];
                let expr = match &bands {
                    Some((axis, _)) if (*axis as usize) < lead.len() => {
                        banded(&input, bands.as_ref())
                    }
                    _ => Expr::src(input.clone()),
                };
                tensors.push(TensorContract::new(
                    input,
                    expr,
                    lead.to_vec(),
                    Encoding::Raw(DType::F32),
                ));
            }
        }
        (Encoding::Quant(_), None) | (Encoding::Raw(_), None) => {}
    }
    Ok(tensors)
}
/// How the codes `name` is stored as pair with the gains beside them, where
/// it is read at the float `want`: offset-binary ones (i4g32, i8g32), e4m3
/// ones under one f32 scale, MXFP4's or NVFP4's, or affine ones.
fn apart(name: &str, stored: &Encoding, shape: &[i64], want: &Encoding) -> Option<Scales> {
    let Encoding::Quant(spec) = stored else {
        return None;
    };
    let form = match spec.scheme {
        QuantScheme::Int4B8 | QuantScheme::Int8B128 => ScaleForm::F16Gains,
        QuantScheme::Fp8E4M3Tensor => ScaleForm::F32Tensor,
        QuantScheme::Nvfp4E2M1E4M3 => ScaleForm::E4m3TensorScaled,
        QuantScheme::Mxfp4E2M1E8M0 => ScaleForm::RawE8M0,
        QuantScheme::MlxAffineU4 => ScaleForm::Bf16AffineFactors,
        _ => return None,
    };
    (matches!(want, Encoding::Raw(_)) && !shape.is_empty()).then(|| Scales {
        of: name.to_string(),
        granularity: QuantGranularity::PerGroup,
        group_size: spec.normalized_group_size(),
        channel_axis: shape.len() as u32 - 1,
        form,
    })
}

/// The codes `name` ([`apart`]) read at the float `want`: each under its
/// group's gain, or the tensor's, and past its zero point where it has one.
fn widened(
    src: &ztensor::Source,
    name: String,
    shape: Vec<i64>,
    bands: Option<Bands>,
    want: Encoding,
    gains: Scales,
) -> Result<Vec<TensorContract>, Error> {
    let mut stored = stored_encoding(src, &name)?;
    let held = stored_shape(src, &name);
    let codes = padded(&name, bands.as_ref(), &shape, held.as_deref(), &stored);
    let codes_at = format!("{name}.codes");
    // An affine code's value is of two factors, summed in f32 and rounded
    // once.
    let affine = gains.form == ScaleForm::Bf16AffineFactors;
    let (codes, between) = match &mut stored {
        Encoding::Quant(spec) if affine => {
            spec.logical_dtype = DType::F32;
            let summed = TensorType::new(shape.clone(), stored.clone());
            (codes.transmute(summed), DType::F32)
        }
        _ => (codes, DType::Bf16),
    };
    let mut out = vec![TensorContract::inferred(codes_at.clone(), codes, stored).internal()];
    let mut values = Expr::out(codes_at);
    for (at, plane) in gain_planes(src, &name, &shape, bands, gains)?
        .into_iter()
        .enumerate()
    {
        let landed = format!("{name}.gains.{at}");
        // One the whole tensor or a row shares counts one block of the axes
        // it stops short of.
        let short = plane.shape.clone().unwrap_or_default();
        let read = Expr::out(landed.clone());
        let read = if short.len() < shape.len() {
            let mut blocks = short;
            blocks.resize(shape.len(), 1);
            read.transmute(TensorType::new(blocks, plane.encoding.clone()))
        } else {
            read
        };
        out.push(TensorContract {
            name: landed,
            scales: None,
            zero_points: None,
            visibility: checkpoint::types::Visibility::Internal,
            ..plane
        });
        // An NVFP4 code under its block's e4m3 scale is exact in bf16, so
        // its row's scale is the one that rounds.
        if at > 0 {
            let under = format!("{name}.scaled");
            let held = Encoding::Raw(between);
            out.push(TensorContract::new(under.clone(), values, shape.clone(), held).internal());
            values = Expr::out(under);
        }
        values = if affine && at > 0 {
            values.bias_per_block(read)
        } else {
            values.scale_per_block(read)
        };
    }
    let held = Encoding::Raw(between);
    if want == held {
        out.push(TensorContract::new(name, values, shape, held));
        return Ok(out);
    }
    let landed = format!("{name}.values");
    out.push(TensorContract::new(landed.clone(), values, shape.clone(), held).internal());
    out.push(TensorContract::new(
        name,
        Expr::out(landed).cast(want.clone()),
        shape,
        want,
    ));
    Ok(out)
}

/// The planes the codes `name` are read under, the finest first: their gains,
/// and an NVFP4 bank's row scales after.
fn gain_planes(
    src: &ztensor::Source,
    name: &str,
    shape: &[i64],
    bands: Option<Bands>,
    gains: Scales,
) -> Result<Vec<TensorContract>, Error> {
    if gains.form != ScaleForm::E4m3TensorScaled {
        return interned(src, name, shape, bands, gains, false);
    }
    // Its input scales are its activations', and it may hold none.
    let blocks = divided(shape, gains.channel_axis, gains.group_size, name)?;
    let read = |name: String, shape: &[i64], dtype: Dtype| {
        let expr = match &bands {
            Some((axis, _)) if (*axis as usize) >= shape.len() => Expr::src(name.clone()),
            bands => banded(&name, bands.as_ref()),
        };
        let f32s = encoding(Dtype::F32);
        let expr = match dtype {
            Dtype::F32 => expr,
            _ => expr.cast(f32s.clone()),
        };
        TensorContract::new(name, expr, shape.to_vec(), f32s)
    };
    Ok(vec![
        read(crate::scales_name(name), &blocks, Dtype::E4m3),
        read(
            crate::global_scales_name(name),
            &shape[..shape.len() - 1],
            Dtype::F32,
        ),
    ])
}

/// Whether `stored` is offset-binary codes (i4g32, `s·(c − 8)`, or i8g32,
/// `s·(c − 128)`) read as the affine codes `want` (u4g32, u8g32): the same
/// codes in the same order.
fn offset_binary(stored: &Encoding, want: &Encoding) -> bool {
    matches!((stored, want), (Encoding::Quant(from), Encoding::Quant(to))
        if matches!(from.scheme, QuantScheme::Int4B8 | QuantScheme::Int8B128)
            && to.scheme == QuantScheme::MlxAffineU4
            && to.normalized_bits() == from.normalized_bits()
            && from.normalized_group_size() == to.normalized_group_size())
}

/// The zero points of each affine bank of `contract` read from offset-binary
/// codes of `src` ([`offset_binary`]), which hold none: `−8` of each scale,
/// `−128` under 8-bit codes. Added once the banks are joined and their rows
/// laid, so they follow the scales. Any other bank without zero points keeps
/// none, for its load to refuse.
pub fn offset_zero_points(src: &ztensor::Source, contract: &mut ModelContract) {
    let held: std::collections::BTreeSet<String> = (contract.tensors.iter())
        .filter_map(|t| t.zero_points.clone())
        .collect();
    let mut zeros = Vec::new();
    for scales in &contract.tensors {
        let Some(bank) = (scales.scales.as_ref())
            .filter(|pairing| pairing.form == ScaleForm::Bf16AffineFactors)
            .map(|pairing| pairing.of.clone())
            .filter(|bank| !held.contains(bank))
        else {
            continue;
        };
        let stored = stored_as(src, contract, &bank);
        let of = |scheme: QuantScheme| {
            let of = |stored: &Encoding| matches!(stored, Encoding::Quant(s) if s.scheme == scheme);
            !stored.is_empty() && stored.iter().all(of)
        };
        let zero = match () {
            () if of(QuantScheme::Int4B8) => -8.0,
            () if of(QuantScheme::Int8B128) => -128.0,
            () => continue,
        };
        zeros.push(TensorContract {
            name: crate::biases_name(&bank),
            expr: Expr::out(scales.name.clone()).scale(zero),
            scales: None,
            zero_points: Some(bank),
            ..scales.clone()
        });
    }
    contract.tensors.extend(zeros);
}

/// Refuses the checkpoint `path` where an expert table
/// ([`poem_ir::Trace::expert_tables`]) names an expert the model `trace` is of
/// does not have. A table is read as a load reads it, by `contract`; one that
/// cannot be is left to the load, which says why.
pub fn expert_tables_name_experts(
    path: &std::path::Path,
    contract: &ModelContract,
    trace: &poem_ir::Trace,
) -> Result<(), Error> {
    let tables: Vec<(&crate::Param, u32)> = (trace.expert_tables().into_iter())
        .filter_map(|(param, experts)| Some((trace.params.get(param as usize)?, experts)))
        .collect();
    if tables.is_empty() {
        return Ok(());
    }
    let mut read = contract.clone();
    let names: Vec<String> = tables.iter().map(|(p, _)| p.name.clone()).collect();
    prune(&mut read, &names);
    let Some((plan, held)) = checkpoint::file::zt::parse(path)
        .and_then(|metadata| {
            checkpoint::plan::compile(&metadata, &read, checkpoint::plan::StorageTarget::default())
        })
        .and_then(|plan| {
            let dir = path.parent().unwrap_or(std::path::Path::new("."));
            let held = checkpoint::executor::Execution::new(&plan, dir).run()?;
            Ok((plan, held))
        })
        .ok()
    else {
        return Ok(());
    };
    for (param, experts) in tables {
        let landed = plan.tensors.iter().find(|decl| decl.name == param.name);
        let (Some(landed), Some(bytes)) = (landed, held.tensors.get(&param.name)) else {
            continue;
        };
        let ids: Vec<i64> = match landed.encoding {
            Encoding::Raw(DType::I64) => (bytes.as_chunks::<8>().0.iter())
                .map(|id| i64::from_le_bytes(*id))
                .collect(),
            Encoding::Raw(DType::I32) => (bytes.as_chunks::<4>().0.iter())
                .map(|id| i64::from(i32::from_le_bytes(*id)))
                .collect(),
            _ => continue,
        };
        let picks = param.shape.last().copied().unwrap_or(1).max(1) as usize;
        let past = |id: &i64| !(0..i64::from(experts)).contains(id);
        if let Some(at) = ids.iter().position(past) {
            return Err(Error::Said(format!(
                "`{}` routes token {} to expert {}, and this model has {experts} there (0 to \
                 {}): import its release again at this model's own size",
                param.name,
                at / picks,
                ids[at],
                experts.saturating_sub(1),
            )));
        }
    }
    Ok(())
}

/// What `src` stores each tensor as that `name` of `contract` is read from,
/// through the tensors it is made of.
fn stored_as(src: &ztensor::Source, contract: &ModelContract, name: &str) -> Vec<Encoding> {
    let (mut stored, mut names) = (Vec::new(), vec![name]);
    while let Some(name) = names.pop() {
        if let Some(read) = contract.tensors.iter().find(|t| t.name == name) {
            names.extend(read.expr.outputs());
            let sources = read.expr.sources().into_iter();
            stored.extend(sources.filter_map(|source| stored_encoding(src, source).ok()));
        }
    }
    stored
}

/// The encoding `w` is declared at, which names one stored plane: a weight
/// whose codes and scales are planes of their own (scaled fp8) is read from
/// a checkpoint storing them, and is refused by name where it would be
/// encoded here, as no encoder writes one.
fn declared(w: &Weight) -> Result<Encoding, Error> {
    if !names_a_plane(w.dtype) {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "a {:?} weight is its codes and its scales, each a plane read from a \
                 checkpoint storing them, and no encoder writes one",
                w.dtype
            ),
        });
    }
    Ok(encoding(w.dtype))
}

fn declare(src: &ztensor::Source, w: &Weight, expr: Expr) -> Result<TensorContract, Error> {
    let want = match declared(w)? {
        // A self-contained block (K-quants, PTQ1_0) already carries its grouping
        // in the payload; it takes no channel axis. Leaving it ungrouped lets its
        // `want` compare EQUAL to the stored spec so `ladder` copies it through
        // unchanged (no decode, no re-encode) instead of forcing a conversion.
        Encoding::Quant(spec) if spec.scheme.is_self_contained() => Encoding::Quant(spec),
        Encoding::Quant(_) => grouped(w),
        raw => raw,
    };
    placed_wants_its_own_order(w, "an expression")?;
    let stored = agreed(src, &w.name, &expr)?;
    if matches!(stored, Encoding::Quant(_)) {
        holds_the_declared_count(src, w, &expr)?;
    }
    let expr = ladder(&w.name, expr, &stored, &want)?;
    Ok(match &stored {
        Encoding::Raw(_) => TensorContract::new(w.name.clone(), expr, extents(w), want),
        Encoding::Quant(_) => TensorContract::inferred(w.name.clone(), expr, want),
    })
}

fn read_over(
    src: &ztensor::Source,
    w: &Weight,
    from: &str,
    over: Expr,
) -> Result<Vec<TensorContract>, Error> {
    let want = declared(w)?;
    let stored = stored_encoding(src, from)?;
    let applied = format!("{}.read", w.name);
    let adapted = ladder(from, Expr::out(applied.clone()), &stored, &want)?;
    Ok(vec![
        TensorContract::new(applied, over, extents(w), stored).internal(),
        TensorContract::new(w.name.clone(), adapted, extents(w), want),
    ])
}

fn holds_the_declared_count(src: &ztensor::Source, w: &Weight, expr: &Expr) -> Result<(), Error> {
    let mut stored: i128 = 0;
    for source in expr.sources() {
        let Some(tensor) = src.get(source) else {
            return Err(Error::Missing(source.to_string()));
        };
        stored += tensor
            .shape()
            .iter()
            .map(|&n| i128::from(n))
            .product::<i128>();
    }
    let asked: i128 = extents(w).iter().map(|&n| i128::from(n)).product();
    if stored > 1 && asked > 0 && stored != asked {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "the checkpoint holds {stored} values under this name and this \
                 model reads it as {:?} ({asked} values)",
                extents(w)
            ),
        });
    }
    Ok(())
}

fn copy(
    src: &ztensor::Source,
    w: &Weight,
    from: impl Into<String>,
) -> Result<TensorContract, Error> {
    declare(src, w, Expr::src(from))
}

fn fused(
    src: &ztensor::Source,
    w: &Weight,
    parts: impl IntoIterator<Item = String>,
) -> Result<TensorContract, Error> {
    let parts: Vec<String> = parts.into_iter().collect();
    let legs = parts.iter().cloned().map(Expr::src).collect();
    declare(src, w, Expr::concat(pack_axis(w), legs))
}

fn decoded_legs(
    src: &ztensor::Source,
    w: &Weight,
    parts: &[String],
) -> Option<Result<Vec<TensorContract>, Error>> {
    let want = encoding(w.dtype);
    if !matches!(want, Encoding::Raw(_)) {
        return None;
    }
    let mut tensors = Vec::with_capacity(parts.len() + 1);
    let mut legs = Vec::with_capacity(parts.len());
    for (at, part) in parts.iter().enumerate() {
        let stored = match stored_encoding(src, part) {
            Ok(stored) => stored,
            Err(why) => return Some(Err(why)),
        };
        let decoded = format!("{}.leg{at}", w.name);
        let expr = match ladder(part, Expr::src(part.clone()), &stored, &want) {
            Ok(expr) => expr,
            Err(why) => return Some(Err(why)),
        };
        tensors.push(TensorContract::inferred(decoded.clone(), expr, want.clone()).internal());
        legs.push(Expr::out(decoded));
    }
    tensors.push(TensorContract::new(
        w.name.clone(),
        Expr::concat(pack_axis(w), legs),
        extents(w),
        want,
    ));
    Some(Ok(tensors))
}

/// MLX's codes `part`, `columns` wide, decoded to a bf16 tensor of its own
/// that `w` reads as its leg `at`: what makes it, the tensor, and its shape.
fn affine_leg(
    src: &ztensor::Source,
    w: &Weight,
    part: &str,
    at: usize,
    columns: u64,
) -> Result<(Vec<TensorContract>, Expr, Vec<i64>), Error> {
    let Some(tensor) = src.get(part) else {
        return Err(Error::Missing(part.to_string()));
    };
    let mut shape = tensor.shape().to_vec();
    if let Some(last) = shape.last_mut() {
        *last = columns;
    }
    let leg = Weight {
        name: format!("{}.leg{at}", w.name),
        shape,
        dtype: Dtype::Bf16,
        shard: Split::Replicated,
        ..w.clone()
    };
    let mut read = affine_decoded(src, &leg, part.to_string())?;
    if let Some(landed) = read.pop() {
        read.push(landed.internal());
    }
    let shape = extents(&leg);
    Ok((read, Expr::out(leg.name), shape))
}

fn affine_legs(
    src: &ztensor::Source,
    w: &Weight,
    parts: &[String],
) -> Result<Vec<TensorContract>, Error> {
    let Some(&columns) = w.shape.last() else {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!("`{}` is a scalar and a bank has a contracted axis", w.name),
        });
    };
    let mut tensors = Vec::new();
    let mut legs = Vec::with_capacity(parts.len());
    for (at, part) in parts.iter().enumerate() {
        let (read, leg, _) = affine_leg(src, w, part, at, columns)?;
        tensors.extend(read);
        legs.push(leg);
    }
    let joined = Expr::concat(pack_axis(w), legs);
    tensors.push(match encoding(w.dtype) {
        Encoding::Quant(_) => {
            TensorContract::inferred(w.name.clone(), joined.cast(grouped(w)), grouped(w))
        }
        want @ Encoding::Raw(_) => TensorContract::new(w.name.clone(), joined, extents(w), want),
    });
    Ok(tensors)
}

/// The plane `plane` beside the release leg `part` of `w`, as its format
/// states it.
fn beside(w: &Weight, part: &str, plane: Plane) -> Result<String, Error> {
    layout::plane(&w.name, part, plane)
}

fn stored_raw(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    Ok(matches!(
        stored_encoding(src, name)?,
        Encoding::Raw(DType::Bf16 | DType::F16 | DType::F32)
    ))
}

/// The block factors (or exponents) of the e4m3 codes `name` a cast
/// straight from it reads them through: those its object's type states,
/// for a typed object's (a `.zt` group's); those its format states, for a
/// release's (its layout's `factors`, or a cast's); none for any other.
fn fp8_factors(src: &ztensor::Source, name: &str) -> Result<Option<String>, Error> {
    if let Some(stated) = checkpoint::file::typed_factors(src, name) {
        return Ok(stated);
    }
    Ok(layout::fp8_factors(name))
}

/// Whether `name` holds e4m3 codes beside the block factors a cast straight
/// from it reads them through.
fn stored_fp8_scaled(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    Ok(fp8_factors(src, name)?.is_some())
}

/// `w`, a quantized weight read from block-scaled fp8 legs `parts`: each leg
/// cast straight from the checkpoint to bf16 (the cast reads its block
/// exponents), in a tensor of its own, the legs joined along their rows and
/// encoded once to `w`'s grouping.
fn fp8_widened_encoded(w: &Weight, parts: &[String]) -> Result<Vec<TensorContract>, Error> {
    let bf16 = encoding(Dtype::Bf16);
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    let mut tensors = Vec::with_capacity(parts.len() + 1);
    let mut legs = Vec::with_capacity(parts.len());
    for (at, part) in parts.iter().enumerate() {
        let leg = format!("{}.bf16.{at}", w.name);
        tensors.push(
            TensorContract::inferred(
                leg.clone(),
                Expr::src(part.clone()).cast(bf16.clone()),
                bf16.clone(),
            )
            .internal(),
        );
        legs.push(Expr::out(leg));
    }
    let values = if legs.len() == 1 {
        legs.pop().expect("one leg")
    } else {
        Expr::concat(axis, legs)
    };
    tensors.push(TensorContract::inferred(
        w.name.clone(),
        values.cast(grouped(w)),
        grouped(w),
    ));
    Ok(tensors)
}

fn stored_block(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    Ok(match stored_encoding(src, name)? {
        Encoding::Quant(spec) => spec.scheme.is_self_contained(),
        Encoding::Raw(_) => false,
    })
}

/// `w` encoded from `values`, an expression over self-contained blocks: each
/// block is decoded to bf16 first, so `values` computes over plain elements
/// (a gather may cut a block's groups) and its result is encoded once.
fn reencoded_from_block(
    src: &ztensor::Source,
    w: &Weight,
    values: Expr,
) -> Result<Vec<TensorContract>, Error> {
    let bf16 = encoding(Dtype::Bf16);
    let want = grouped(w);
    // Where some of the blocks are `w`'s own codes, the others would have it
    // quantized again: one bank of two formats is refused by name.
    for part in values.sources() {
        if let (Encoding::Quant(from), Encoding::Quant(to)) = (stored_encoding(src, part)?, &want)
            && from.splits_to(to)
        {
            agreed(src, &w.name, &values)?;
        }
    }
    let mut tensors = Vec::new();
    let values = match over_decoded(src, w, values, &mut tensors)? {
        Expr::Out(decoded) => decoded,
        values => {
            let joined = format!("{}.values", w.name);
            tensors.push(TensorContract::new(joined.clone(), values, extents(w), bf16).internal());
            joined
        }
    };
    tensors.push(TensorContract::new(
        w.name.clone(),
        Expr::out(values).cast(want.clone()),
        extents(w),
        want,
    ));
    Ok(tensors)
}

/// `w` landing what `expr` computes. Over self-contained blocks of another
/// scheme it computes over their decoded values, as a plain read of them does
/// (`planes`); a gather may then cut their groups.
fn computed(src: &ztensor::Source, w: &Weight, expr: Expr) -> Result<Vec<TensorContract>, Error> {
    if placed_road_covers(w) {
        return placed_from_encode(w, |canon| computed(src, canon, expr));
    }
    let want = encoding(w.dtype);
    let blocks = expr.sources().into_iter().try_fold(true, |all, part| {
        Ok::<bool, Error>(all && stored_block(src, part)? && stored_encoding(src, part)? != want)
    })?;
    // Blocks that hold `w`'s weights in another layout (TQ1_0 for PTQ1_0) are
    // moved whole, rows and all, and transcoded as the cast `declare` adds.
    let transcoded = match &want {
        Encoding::Quant(to) => expr.sources().into_iter().try_fold(true, |all, part| {
            Ok::<bool, Error>(
                all && matches!(
                    stored_encoding(src, part)?,
                    Encoding::Quant(from) if from.scheme.transcodes_to(to.scheme)
                ),
            )
        })?,
        Encoding::Raw(_) => false,
    };
    // Blocks that are `w`'s codes and factors interleaved (GGUF's Q4_0 for
    // i4g32, its Q4_1 for u4g32) are moved whole and split as they land, every
    // code kept.
    let split = match &want {
        Encoding::Quant(to) => expr.sources().into_iter().try_fold(true, |all, part| {
            Ok::<bool, Error>(
                all && matches!(
                    stored_encoding(src, part)?,
                    Encoding::Quant(from) if from.splits_to(to)
                ),
            )
        })?,
        Encoding::Raw(_) => false,
    };
    if split && let Some((rows, order)) = column_order(w, &expr) {
        return groups_ordered(src, w, rows, &order);
    }
    if transcoded || split || !blocks || !matches!(want, Encoding::Quant(_)) {
        let mut out = Vec::new();
        let mut contract = declare(src, w, expr)?;
        contract.expr = hoist_repacks(w, &contract.encoding, contract.expr, &mut out);
        out.push(contract);
        return Ok(out);
    }
    reencoded_from_block(src, w, expr)
}

/// What `expr` gathers the columns of, and their order, where that is all it
/// does to them: a bank's contracted axis read in an order of its own.
fn column_order(w: &Weight, expr: &Expr) -> Option<(Expr, Vec<i64>)> {
    match expr {
        Expr::Gather { src, axis, indices } if usize::from(axis.0) + 1 == w.shape.len() => {
            Some((src.as_ref().clone(), indices.clone()))
        }
        _ => None,
    }
}

/// `w` landing the columns `order` of `rows`, blocks whose codes and factors
/// land apart as they are: whole groups of codes move, each with its factors.
/// An order that cuts a group is refused by name.
fn groups_ordered(
    src: &ztensor::Source,
    w: &Weight,
    rows: Expr,
    order: &[i64],
) -> Result<Vec<TensorContract>, Error> {
    let pairing = scaling(w);
    let group = pairing.group_size as usize;
    // The codes a u32 holds.
    let word = 32 / w.dtype.bits() as usize;
    let whole = |run: &[i64]| {
        run.len() == group
            && run[0] % group as i64 == 0
            && run.iter().zip(run[0]..).all(|(at, next)| *at == next)
    };
    if !order.chunks(group).all(whole) {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "its columns are read in an order that cuts its {group}-code groups, and each \
                 group's codes stand under one scale"
            ),
        });
    }
    let stored = Weight {
        name: format!("{}.ordered", w.name),
        ..w.clone()
    };
    let mut out: Vec<TensorContract> = (computed(src, &stored, rows)?.into_iter())
        .map(TensorContract::internal)
        .collect();
    let axis = u8::try_from(w.shape.len() - 1).expect("a weight of few axes");
    let every = |step: usize| -> Vec<i64> {
        (order.iter().step_by(step))
            .map(|at| at / step as i64)
            .collect()
    };
    let shape = extents(w);
    let mut words = shape.clone();
    let mut groups = shape.clone();
    *words.last_mut().expect("a contracted axis") /= word as i64;
    *groups.last_mut().expect("a contracted axis") /= group as i64;
    // A plane is read at another width only whole, so the words are one.
    let turned = format!("{}.words", stored.name);
    let u32s = Encoding::Raw(DType::U32);
    let read = Expr::out(stored.name.clone())
        .transmute(TensorType::new(words.clone(), u32s.clone()))
        .gather(axis, every(word));
    out.push(TensorContract::new(turned.clone(), read, words, u32s).internal());
    let codes = Expr::out(turned).transmute(TensorType::new(shape, grouped(w)));
    out.push(TensorContract::inferred(w.name.clone(), codes, grouped(w)));
    let factors = |name: fn(&str) -> String, dtype: Dtype| {
        let read = Expr::out(name(&stored.name)).gather(axis, every(group));
        TensorContract::new(name(&w.name), read, groups.clone(), encoding(dtype))
    };
    match pairing.form {
        ScaleForm::F16Gains => {
            out.push(factors(crate::scales_name, Dtype::F16).scaling(pairing));
        }
        _ => {
            out.push(factors(crate::scales_name, Dtype::Bf16).scaling(pairing));
            out.push(factors(crate::biases_name, Dtype::Bf16).offsetting(w.name.clone()));
        }
    }
    Ok(out)
}

/// Hoists `Expr::Repack` nodes into internal tensors whenever they are not
/// already the outermost expression of `contract`: `checkpoint::plan` executes
/// `Repack` as a kernel step and cannot lower a nested `Repack` inside
/// `Concat`, `Transmute`, `Slice`, or `Cast`.
fn hoist_repacks(
    w: &Weight,
    want: &Encoding,
    expr: Expr,
    tensors: &mut Vec<TensorContract>,
) -> Expr {
    if matches!(&expr, Expr::Repack { to, .. } if &to.encoding == want) {
        return expr;
    }
    let mut repacked = 0usize;
    rebuilt(expr, &mut |node| match node {
        repack @ Expr::Repack { .. } => {
            let Expr::Repack { ref to, .. } = repack else {
                unreachable!()
            };
            let name = format!("{}.repack{repacked}", w.name);
            repacked += 1;
            let enc = to.encoding.clone();
            tensors.push(TensorContract::inferred(name.clone(), repack, enc).internal());
            Expr::out(name)
        }
        other => other,
    })
}

/// `expr` with each checkpoint tensor it reads replaced by that tensor
/// decoded to bf16, one internal tensor per source however often it is read.
/// A gather over a decoded tensor lands as its own tensor too: a plan moves
/// only whole computed buffers into another.
fn over_decoded(
    src: &ztensor::Source,
    w: &Weight,
    expr: Expr,
    tensors: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    let bf16 = encoding(Dtype::Bf16);
    let mut parts: Vec<String> = Vec::new();
    for part in expr.sources() {
        if !parts.iter().any(|p| p == part) {
            parts.push(part.to_string());
        }
    }
    for (at, part) in parts.iter().enumerate() {
        let stored = stored_encoding(src, part)?;
        let decoded = ladder(part, Expr::src(part.clone()), &stored, &bf16)?;
        tensors.push(
            TensorContract::inferred(format!("{}.block{at}", w.name), decoded, bf16.clone())
                .internal(),
        );
    }
    let mut gathered = 0;
    Ok(rebuilt(expr, &mut |expr| match expr {
        Expr::Src(part) => {
            let at = parts
                .iter()
                .position(|p| *p == part)
                .expect("every source was decoded");
            Expr::out(format!("{}.block{at}", w.name))
        }
        gather @ Expr::Gather { .. } => {
            let name = format!("{}.gathered{gathered}", w.name);
            gathered += 1;
            tensors.push(TensorContract::inferred(name.clone(), gather, bf16.clone()).internal());
            Expr::out(name)
        }
        expr => expr,
    }))
}

/// `expr` rebuilt bottom-up through `node`.
fn rebuilt(expr: Expr, node: &mut impl FnMut(Expr) -> Expr) -> Expr {
    let expr = expr
        .map_children(|child| Ok(rebuilt(child, node)))
        .expect("rebuilding an expression cannot fail");
    node(expr)
}

fn placed_from_encode(
    w: &Weight,
    canonical: impl FnOnce(&Weight) -> Result<Vec<TensorContract>, Error>,
) -> Result<Vec<TensorContract>, Error> {
    let canon_name = format!("{}.canon", w.name);
    let canon = Weight {
        name: canon_name.clone(),
        dtype: w.dtype.canonical(),
        ..w.clone()
    };
    let mut out: Vec<TensorContract> = canonical(&canon)?
        .into_iter()
        .map(TensorContract::internal)
        .collect();
    let pairing = scaling(w);
    let landed = banded_rows(w, extents(w));
    let counted = divided(&landed, pairing.channel_axis, pairing.group_size, &w.name)?;
    let factor_target = |shape: Vec<i64>| TensorType::new(shape, encoding(Dtype::Bf16));
    let relabel = |name: String, from: String| {
        TensorContract::new(
            name,
            Expr::out(from).repack(
                RepackLayout::TiledAffineFactor,
                factor_target(counted.clone()),
            ),
            counted.clone(),
            encoding(Dtype::Bf16),
        )
    };
    out.push(TensorContract::inferred(
        w.name.clone(),
        Expr::out(canon_name.clone()).repack(
            RepackLayout::TiledAffineU4Weight,
            TensorType::new(landed, grouped(w)),
        ),
        grouped(w),
    ));
    out.push(
        relabel(crate::scales_name(&w.name), crate::scales_name(&canon_name)).scaling(pairing),
    );
    out.push(
        relabel(crate::biases_name(&w.name), crate::biases_name(&canon_name))
            .offsetting(w.name.clone()),
    );
    Ok(out)
}

/// `t`, read under `from` and its planes beside it, named as `to`'s.
fn renamed(mut t: TensorContract, from: &str, to: &str) -> TensorContract {
    fn rename(name: &str, from: &str, to: &str) -> String {
        name.strip_prefix(from)
            .map_or_else(|| name.to_string(), |rest| format!("{to}{rest}"))
    }
    t.name = rename(&t.name, from, to);
    t.zero_points = t.zero_points.map(|of| rename(&of, from, to));
    t
}

fn placed_road_covers(w: &Weight) -> bool {
    w.dtype == Dtype::U4g64tiled
}

fn placed_wants_its_own_order(w: &Weight, road: &str) -> Result<(), Error> {
    if !w.dtype.placed() {
        return Ok(());
    }
    Err(Error::Illegible {
        name: w.name.clone(),
        detail: format!(
            "it is declared {:?}, which names a byte order and not just a width, and \
             this checkpoint states it as {road} -- a road that encodes, and an encode \
             publishes the canonical order. Import the row that declares {:?} instead, \
             or state this weight as MLX affine codes (`.weight` beside `.scales` and \
             `.biases`), which is the one source shape that lands the placed order.",
            w.dtype,
            w.dtype.canonical()
        ),
    })
}

fn planes(
    src: &ztensor::Source,
    w: &Weight,
    from: impl Into<String>,
) -> Result<Vec<TensorContract>, Error> {
    let from = from.into();
    if matches!(
        w.dtype,
        Dtype::E4m3row | Dtype::E4m3tile128 | Dtype::E4m3g128
    ) && stored_mlx_codes(src, &from)?
    {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "`{from}` holds MLX affine codes, which no {:?} plane is read from",
                w.dtype
            ),
        });
    }
    if int4::stored_int4(src, &from) {
        return int4::int4_planes(src, w, &[from]);
    }
    if w.dtype.fp8_blocks().is_some() || exponents_beside(w, std::slice::from_ref(&from)) {
        return fp8_block_planes(src, w, vec![from]);
    }
    if stored_raw(src, &from)? {
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| Ok(vec![copy(src, canon, from)?]));
        }
        placed_wants_its_own_order(w, "a raw plane")?;
        return Ok(vec![copy(src, w, from)?]);
    }
    if matches!(
        w.dtype,
        Dtype::E4m3row | Dtype::E4m3tile128 | Dtype::E4m3g128
    ) {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "it is held as {:?}, and `{from}` is read with no scale of its codes: its \
                 importer reads it by the codec's `read_weight`",
                w.dtype
            ),
        });
    }
    if stored_block(src, &from)? && matches!(encoding(w.dtype), Encoding::Quant(_)) {
        // Native pass-through: the file already holds this exact self-contained
        // scheme (e.g. a PTQ1_0 ternary block served as-is). Keep the raw block
        // bytes — no decode to fp, no re-encode. `ladder` copies the source expr
        // through unchanged because stored == want.
        if stored_encoding(src, &from)? == encoding(w.dtype) {
            return Ok(vec![copy(src, w, from)?]);
        }
        // The same weights in another block layout (TQ1_0 for PTQ1_0): `ladder`
        // transcodes the block bytes, no decode to fp and no re-encode.
        if let (Encoding::Quant(stored), Encoding::Quant(want)) =
            (stored_encoding(src, &from)?, encoding(w.dtype))
            && (stored.scheme.transcodes_to(want.scheme) || stored.splits_to(&want))
        {
            return Ok(vec![copy(src, w, from)?]);
        }
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| {
                reencoded_from_block(src, canon, Expr::src(from))
            });
        }
        placed_wants_its_own_order(w, "a self-contained block")?;
        return reencoded_from_block(src, w, Expr::src(from));
    }
    if matches!(encoding(w.dtype), Encoding::Raw(_)) && stored_mlx_codes(src, &from)? {
        return affine_decoded(src, w, from);
    }
    if stored_fp8_scaled(src, &from)? && matches!(encoding(w.dtype), Encoding::Quant(_)) {
        let from = std::slice::from_ref(&from);
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| fp8_widened_encoded(canon, from));
        }
        placed_wants_its_own_order(w, "block-scaled fp8 codes")?;
        return fp8_widened_encoded(w, from);
    }
    match w.dtype {
        Dtype::U4g64tiled => tiled_planes(src, w, vec![from]),
        Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => affine_planes(src, w, vec![from]),
        Dtype::Mxfp4 => mx_planes(src, w, vec![from]),
        Dtype::Nvfp4 => nv_planes(src, w, vec![from]),
        _ => Ok(vec![copy(src, w, from)?]),
    }
}

fn planes_fused(
    src: &ztensor::Source,
    w: &Weight,
    parts: impl IntoIterator<Item = String>,
) -> Result<Vec<TensorContract>, Error> {
    let parts: Vec<String> = parts.into_iter().collect();
    if parts.iter().all(|part| int4::stored_int4(src, part)) {
        return int4::int4_planes(src, w, &parts);
    }
    if w.dtype.fp8_blocks().is_some() || exponents_beside(w, &parts) {
        return fp8_block_planes(src, w, parts);
    }
    if parts.iter().try_fold(true, |all, part| {
        Ok::<bool, Error>(all && stored_raw(src, part)?)
    })? {
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| Ok(vec![fused(src, canon, parts)?]));
        }
        placed_wants_its_own_order(w, "raw planes to fuse")?;
        return Ok(vec![fused(src, w, parts)?]);
    }
    if parts.iter().try_fold(true, |all, part| {
        Ok::<bool, Error>(all && stored_block(src, part)?)
    })? && matches!(encoding(w.dtype), Encoding::Quant(_))
    {
        // Native pass-through of fused self-contained blocks: when every leg is
        // already stored as exactly the declared scheme (e.g. PTQ1_0), concatenate
        // the raw block bytes along the row axis — no decode, no re-encode.
        // Blocks of its codes and factors interleaved are split as they land.
        let want = encoding(w.dtype);
        if parts.iter().try_fold(true, |all, part| {
            let stored = stored_encoding(src, part)?;
            let splits = matches!((&stored, &want), (Encoding::Quant(from), Encoding::Quant(to))
                if from.splits_to(to));
            Ok::<bool, Error>(all && (stored == want || splits))
        })? {
            return Ok(vec![fused(src, w, parts)?]);
        }
        let legs =
            |w: &Weight| joined(pack_axis(w), parts.iter().cloned().map(Expr::src).collect());
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| reencoded_from_block(src, canon, legs(canon)));
        }
        placed_wants_its_own_order(w, "self-contained blocks to fuse")?;
        return reencoded_from_block(src, w, legs(w));
    }
    if parts.iter().try_fold(true, |all, part| {
        Ok::<bool, Error>(all && stored_fp8_scaled(src, part)?)
    })? && matches!(encoding(w.dtype), Encoding::Quant(_))
    {
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| fp8_widened_encoded(canon, &parts));
        }
        placed_wants_its_own_order(w, "block-scaled fp8 codes to fuse")?;
        return fp8_widened_encoded(w, &parts);
    }
    if matches!(encoding(w.dtype), Encoding::Raw(_))
        && parts.iter().try_fold(true, |all, part| {
            Ok::<bool, Error>(all && stored_mlx_codes(src, part)?)
        })?
    {
        return affine_legs(src, w, &parts);
    }
    match w.dtype {
        Dtype::U4g64tiled => tiled_planes(src, w, parts),
        Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => affine_planes(src, w, parts),
        Dtype::Mxfp4 => mx_planes(src, w, parts),
        Dtype::Nvfp4 => nv_planes(src, w, parts),
        _ => match fused(src, w, parts.clone()) {
            Ok(contract) => Ok(vec![contract]),
            Err(disagreement) => decoded_legs(src, w, &parts).unwrap_or(Err(disagreement)),
        },
    }
}

fn affine_planes(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
) -> Result<Vec<TensorContract>, Error> {
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    let held = parts.iter().try_fold(true, |all, part| {
        Ok::<bool, Error>(all && holds_codes(src, w, part, axis)?)
    })?;
    if !held
        && parts.len() == 1
        && let Some((bits, group)) = mlx_unnamed(src, w, &parts[0])?
    {
        return unnamed_decoded(src, w, &parts[0], bits, group);
    }
    if !held
        && parts.len() > 1
        && parts.iter().try_fold(false, |any, part| {
            Ok::<bool, Error>(any || mlx_unnamed(src, w, part)?.is_some())
        })?
    {
        return affine_legs(src, w, &parts);
    }
    if !held {
        let stored = stored_affine(src, w, &parts[0], axis)?;
        if stored != w.dtype {
            return affine_reencoded(src, w, parts, axis, stored);
        }
    }
    let mut made = Vec::new();
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut legs = Vec::new();
    for (at, part) in parts.iter().enumerate() {
        let (leg, unpacked) = affine_codes(src, w, part, at, 0, &mut made)?;
        legs.push(unpacked);
        codes.push(leg);
        scales.push(beside(w, part, Plane::Scales)?);
        biases.push(beside(w, part, Plane::Biases)?);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let pairing = scaling(w);
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    made.extend([
        TensorContract::inferred(w.name.clone(), joined(axis, codes), grouped(w)),
        factors(
            src,
            crate::scales_name(&w.name),
            &scales,
            counted.clone(),
            axis,
        )?
        .scaling(pairing),
        factors(src, crate::biases_name(&w.name), &biases, counted, axis)?
            .offsetting(w.name.clone()),
    ]);
    factors_twice(src, w, &parts, made)
}

fn column_axis(src: &ztensor::Source, name: &str) -> Result<u8, Error> {
    let Some(tensor) = src.get(name) else {
        return Err(Error::Missing(name.to_string()));
    };
    Ok(u8::try_from(tensor.shape().len().saturating_sub(1)).expect("a rank inside u8"))
}

/// Columns `start .. start + len` of the MLX affine bank `from`, read as
/// `w`'s planes: its words, scales and biases each sliced over the columns.
/// The bits and the grouping its row is packed at are told by `row`, the
/// columns it holds: words and scales alone fit several, so a reader that
/// states none is refused.
fn affine_columns(
    src: &ztensor::Source,
    w: &Weight,
    from: &str,
    start: i64,
    len: i64,
    row: Option<i64>,
) -> Result<Vec<TensorContract>, Error> {
    let refuse = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let (scales, biases) = (
        beside(w, from, Plane::Scales)?,
        beside(w, from, Plane::Biases)?,
    );
    let groups = src
        .get(&scales)
        .and_then(|t| t.shape().last().copied())
        .map(|n| i64::try_from(n).expect("an extent inside i64"));
    let Some(row) = row.filter(|row| *row > 0) else {
        return Err(refuse(format!(
            "`{from}` holds packed codes, and the importer reads columns of it without \
             stating how many a row has (`b.read_columns(..., row = ...)`)"
        )));
    };
    let stored = mlx_stored(src, w, from, row)?;
    let stored_w = Weight {
        dtype: stored,
        ..w.clone()
    };
    let per_word = word_codes(stored);
    let group = i64::from(group_of(stored));
    let codes = unpacked_extents(src, &stored_w, from)?;
    let columns = *codes.last().expect("a bank has a contracted axis");
    if groups.map(|g| g * group) != Some(columns) {
        return Err(refuse(format!(
            "`{from}` holds {columns} columns of codes against {groups:?} groups in \
             `{scales}`, which is not one group of {group} per scale: it is stored \
             at another width or grouping than {stored:?}"
        )));
    }
    if start % group != 0 || len % group != 0 || start + len > columns {
        return Err(refuse(format!(
            "columns {start}..{} of `{from}` ({columns} wide) do not keep whole groups \
             of {group}, so they are not a slice of its codes and its scales",
            start + len
        )));
    }
    let axis = u8::try_from(codes.len() - 1).expect("a rank inside u8");
    let mut shape = codes.clone();
    *shape.last_mut().expect("a contracted axis") = len;
    if shape != extents(w) {
        return Err(refuse(format!(
            "columns {start}..{} of `{from}` are {shape:?} and this text declares {:?}",
            start + len,
            extents(w)
        )));
    }
    let pairing = scaling(&stored_w);
    let counted = divided(&shape, pairing.channel_axis, pairing.group_size, &w.name)?;
    let factor = |name: String, of: &str| -> Result<TensorContract, Error> {
        let expr = Expr::src(of.to_string()).slice(axis, start / group, len / group);
        let stored = agreed(src, &name, &expr)?;
        let want = encoding(Dtype::Bf16);
        Ok(TensorContract::new(
            name.clone(),
            ladder(&name, expr, &stored, &want)?,
            counted.clone(),
            want,
        ))
    };
    // A transmute renames a whole tensor: the sliced words are published
    // first, and their name is what reads as codes.
    let mut words = shape.clone();
    *words.last_mut().expect("a contracted axis") = len / per_word;
    let sliced = format!("{}.words", w.name);
    let cut = TensorContract::new(
        sliced.clone(),
        Expr::src(from.to_string()).slice(axis, start / per_word, len / per_word),
        words,
        Encoding::Raw(DType::U32),
    )
    .internal();
    let grouped = grouped(&stored_w);
    let codes = Expr::out(sliced).transmute(TensorType::new(shape, grouped.clone()));
    if stored == w.dtype {
        return Ok(vec![
            cut,
            TensorContract::inferred(w.name.clone(), codes, grouped),
            factor(crate::scales_name(&w.name), &scales)?.scaling(pairing),
            factor(crate::biases_name(&w.name), &biases)?.offsetting(w.name.clone()),
        ]);
    }
    let name = format!("{}.stored", w.name);
    let mut read = vec![
        cut,
        TensorContract::inferred(name.clone(), codes, grouped).internal(),
        factor(format!("{name}.scales"), &scales)?.internal(),
        factor(format!("{name}.biases"), &biases)?.internal(),
    ];
    read.extend(decoded(w, &name)?);
    Ok(read)
}

/// The rows of a bank a read keeps: a run of them, or a list in order.
enum Rows {
    Run(i64, i64),
    Listed(Vec<i64>),
}

impl Rows {
    fn count(&self) -> i64 {
        match self {
            Rows::Run(_, len) => *len,
            Rows::Listed(rows) => i64::try_from(rows.len()).expect("a count inside i64"),
        }
    }

    /// Whether every row kept is one of `held`.
    fn within(&self, held: i64) -> bool {
        match self {
            Rows::Run(start, len) => *start >= 0 && *len > 0 && start + len <= held,
            Rows::Listed(rows) => !rows.is_empty() && rows.iter().all(|&r| r >= 0 && r < held),
        }
    }

    fn of(&self, expr: Expr) -> Expr {
        match self {
            Rows::Run(start, len) => expr.slice(0, *start, *len),
            Rows::Listed(rows) => expr.gather(0, rows.clone()),
        }
    }
}

impl std::fmt::Display for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Rows::Run(start, len) => write!(f, "rows {start}..{}", start + len),
            Rows::Listed(rows) => write!(f, "rows {rows:?}"),
        }
    }
}

fn affine_rows(
    src: &ztensor::Source,
    w: &Weight,
    from: &str,
    rows: &Rows,
) -> Result<Vec<TensorContract>, Error> {
    let refuse = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let (scales, biases) = (
        beside(w, from, Plane::Scales)?,
        beside(w, from, Plane::Biases)?,
    );
    // The rows keep the stored codes' width and grouping.
    let declared_columns = *extents(w).last().expect("a bank has a contracted axis");
    let stored = mlx_stored(src, w, from, declared_columns)?;
    let stored_w = Weight {
        dtype: stored,
        ..w.clone()
    };
    let group = i64::from(group_of(stored));
    let codes = unpacked_extents(src, &stored_w, from)?;
    let groups = src
        .get(&scales)
        .and_then(|t| t.shape().last().copied())
        .map(|n| i64::try_from(n).expect("an extent inside i64"));
    let columns = *codes.last().expect("a bank has a contracted axis");
    if codes.len() != 2 || groups.map(|g| g * group) != Some(columns) {
        return Err(refuse(format!(
            "`{from}` holds codes {codes:?} against {groups:?} groups in `{scales}`, \
             which is not one matrix of one group of {group} per scale"
        )));
    }
    if !rows.within(codes[0]) {
        return Err(refuse(format!(
            "{rows} of `{from}` fall outside its {} rows",
            codes[0]
        )));
    }
    let shape = vec![rows.count(), columns];
    if shape != extents(w) {
        return Err(refuse(format!(
            "{rows} of `{from}` are {shape:?} and this text declares {:?}",
            extents(w)
        )));
    }
    let pairing = scaling(&stored_w);
    let counted = divided(&shape, pairing.channel_axis, pairing.group_size, &w.name)?;
    let factor = |name: String, of: &str| -> Result<TensorContract, Error> {
        let expr = rows.of(Expr::src(of.to_string()));
        let stored = agreed(src, &name, &expr)?;
        let want = encoding(Dtype::Bf16);
        Ok(TensorContract::new(
            name.clone(),
            ladder(&name, expr, &stored, &want)?,
            counted.clone(),
            want,
        ))
    };
    let whole = vec![codes[0], columns];
    let codes_of = || {
        rows.of(Expr::src(from.to_string())
            .transmute(TensorType::new(whole.clone(), grouped(&stored_w))))
    };
    if stored == w.dtype {
        return Ok(vec![
            TensorContract::inferred(w.name.clone(), codes_of(), grouped(w)),
            factor(crate::scales_name(&w.name), &scales)?.scaling(pairing),
            factor(crate::biases_name(&w.name), &biases)?.offsetting(w.name.clone()),
        ]);
    }
    // Stored at another width than declared: the rows are decoded to bf16
    // and brought to `w`'s dtype from there.
    let name = format!("{}.stored", w.name);
    let mut read = vec![
        TensorContract::inferred(name.clone(), codes_of(), grouped(&stored_w)).internal(),
        factor(format!("{name}.scales"), &scales)?.internal(),
        factor(format!("{name}.biases"), &biases)?.internal(),
    ];
    read.extend(decoded(w, &name)?);
    Ok(read)
}

/// `w` at its own dtype from the affine codes `stored`, their factors at
/// `{stored}.scales` and `{stored}.biases`, decoded to bf16 first.
fn decoded(w: &Weight, stored: &str) -> Result<Vec<TensorContract>, Error> {
    let scaled = format!("{stored}.scaled");
    let values = format!("{stored}.values");
    let bf16 = encoding(Dtype::Bf16);
    let want = encoding(w.dtype);
    let landed = match want {
        Encoding::Quant(_) => TensorContract::inferred(
            w.name.clone(),
            Expr::out(values.clone()).cast(grouped(w)),
            grouped(w),
        ),
        Encoding::Raw(_) => TensorContract::new(
            w.name.clone(),
            ladder(&w.name, Expr::out(values.clone()), &bf16, &want)?,
            extents(w),
            want,
        ),
    };
    Ok(vec![
        TensorContract::new(
            scaled.clone(),
            Expr::out(stored).scale_per_block(Expr::out(format!("{stored}.scales"))),
            extents(w),
            bf16.clone(),
        )
        .internal(),
        TensorContract::new(
            values,
            Expr::out(scaled).bias_per_block(Expr::out(format!("{stored}.biases"))),
            extents(w),
            bf16,
        )
        .internal(),
        landed,
    ])
}

/// The affine dtype MLX stored `part` at, from its words and its scales
/// over `columns` declared columns: the bits a word packs, the columns a
/// scale covers.
fn mlx_stored(src: &ztensor::Source, w: &Weight, part: &str, columns: i64) -> Result<Dtype, Error> {
    let last = |name: &str| -> Result<i64, Error> {
        let Some(tensor) = src.get(name) else {
            return Err(Error::Missing(name.to_string()));
        };
        Ok(tensor
            .shape()
            .last()
            .map(|&n| i64::try_from(n).expect("an extent inside i64"))
            .unwrap_or(0))
    };
    let (words, groups) = (last(part)?, last(&beside(w, part, Plane::Scales)?)?);
    let refuse = || {
        let packed = if words > 0
            && groups > 0
            && 32 * words % columns == 0
            && columns % groups == 0
        {
            format!(
                "`{part}` is stored at {} bits in groups of {}, MLX affine codes no read here \
                 takes",
                32 * words / columns,
                columns / groups
            )
        } else {
            format!(
                "`{part}` packs {words} words and {groups} scales a row over {columns} columns, \
                 which is no MLX affine width and grouping"
            )
        };
        Error::Illegible {
            name: w.name.clone(),
            detail: packed,
        }
    };
    if words <= 0 || groups <= 0 || (32 * words) % columns != 0 || columns % groups != 0 {
        return Err(refuse());
    }
    match (32 * words / columns, columns / groups) {
        (8, 64) => Ok(Dtype::U8g64),
        (4, 64) => Ok(Dtype::U4g64),
        (4, 32) => Ok(Dtype::U4g32),
        (2, 32) => Ok(Dtype::U2g32),
        (2, 64) => Ok(Dtype::U2g64),
        (2, 128) => Ok(Dtype::U2g128),
        _ => Err(refuse()),
    }
}

/// [`padded_concat`] without decoding: MLX affine parts at `w`'s width,
/// grouped by a multiple of `w`'s grouping, joined as they are stored, each
/// scale and bias read again over the groups it covers; the padding rows
/// zero codes under zero scales. `None` where the parts are not such codes.
fn padded_codes(
    src: &ztensor::Source,
    w: &Weight,
    parts: &[String],
) -> Result<Option<Vec<TensorContract>>, Error> {
    if !matches!(
        w.dtype,
        Dtype::U4g64 | Dtype::U8g64 | Dtype::U4g32 | Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128
    ) {
        return Ok(None);
    }
    let declared = extents(w);
    let columns = *declared.last().expect("a table has columns");
    let group = i64::from(group_of(w.dtype));
    let per_word = word_codes(w.dtype);
    if declared.len() != 2 || columns % group != 0 {
        return Ok(None);
    }
    let groups = columns / group;
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut held: Option<Encoding> = None;
    let mut spreads = Vec::new();
    let mut rows = 0i64;
    for part in parts {
        if !stored_mlx_codes(src, part)? {
            return Ok(None);
        }
        let stored = mlx_stored(src, w, part, columns)?;
        let ratio = i64::from(group_of(stored)) / group;
        if stored.bits() != w.dtype.bits() || ratio < 1 || i64::from(group_of(stored)) % group != 0
        {
            return Ok(None);
        }
        let Some(tensor) = src.get(part) else {
            return Err(Error::Missing(part.clone()));
        };
        let n = i64::try_from(tensor.shape()[0]).expect("an extent inside i64");
        rows += n;
        codes
            .push(Expr::src(part.clone()).transmute(TensorType::new(vec![n, columns], grouped(w))));
        let (s_name, b_name) = (
            beside(w, part, Plane::Scales)?,
            beside(w, part, Plane::Biases)?,
        );
        let enc = held.get_or_insert(stored_encoding(src, &s_name)?).clone();
        let leg = scales.len();
        // A gather lowers only over a whole tensor: each part's factors are
        // spread over `w`'s groups as their own tensor first.
        let mut spread = |name: String, kind: &str| -> Expr {
            if ratio == 1 {
                return Expr::src(name);
            }
            let out = format!("{}.leg{leg}.{kind}", w.name);
            spreads.push(
                TensorContract::new(
                    out.clone(),
                    Expr::src(name).gather(1, (0..groups).map(|k| k / ratio).collect()),
                    vec![n, groups],
                    enc.clone(),
                )
                .internal(),
            );
            Expr::out(out)
        };
        let (s_leg, b_leg) = (spread(s_name, "scales"), spread(b_name, "biases"));
        scales.push(s_leg);
        biases.push(b_leg);
    }
    let pad = declared[0] - rows;
    if pad < 0 {
        return Ok(None);
    }
    let held = held.expect("a table has parts");
    let mut published = spreads;
    if pad > 0 {
        // A transmute renames a whole tensor: the zero words are published
        // first, and their name is what reads as codes.
        let words = format!("{}.pad", w.name);
        published.push(
            TensorContract::new(
                words.clone(),
                Expr::fill(
                    0.0,
                    TensorType::new(vec![pad, columns / per_word], Encoding::Raw(DType::U32)),
                ),
                vec![pad, columns / per_word],
                Encoding::Raw(DType::U32),
            )
            .internal(),
        );
        codes.push(Expr::out(words).transmute(TensorType::new(vec![pad, columns], grouped(w))));
        scales.push(Expr::fill(
            0.0,
            TensorType::new(vec![pad, groups], held.clone()),
        ));
        biases.push(Expr::fill(
            0.0,
            TensorType::new(vec![pad, groups], held.clone()),
        ));
    }
    let pairing = scaling(w);
    let counted = divided(&declared, pairing.channel_axis, pairing.group_size, &w.name)?;
    let bf16 = encoding(Dtype::Bf16);
    let factor = |name: String, legs: Vec<Expr>| -> Result<TensorContract, Error> {
        let expr = ladder(&name, Expr::concat(0, legs), &held, &bf16)?;
        Ok(TensorContract::new(
            name,
            expr,
            counted.clone(),
            bf16.clone(),
        ))
    };
    published.extend([
        TensorContract::inferred(w.name.clone(), Expr::concat(0, codes), grouped(w)),
        factor(crate::scales_name(&w.name), scales)?.scaling(pairing),
        factor(crate::biases_name(&w.name), biases)?.offsetting(w.name.clone()),
    ]);
    Ok(Some(published))
}

fn padded_concat(
    src: &ztensor::Source,
    w: &Weight,
    parts: &[String],
) -> Result<Vec<TensorContract>, Error> {
    if let Some(read) = padded_codes(src, w, parts)? {
        return Ok(read);
    }
    let declared = extents(w);
    let bf16 = encoding(Dtype::Bf16);
    let mut out = Vec::new();
    let mut legs = Vec::new();
    let mut rows = 0i64;
    for (i, part) in parts.iter().enumerate() {
        let leg = format!("{}.leg{i}", w.name);
        let shape = if stored_mlx_codes(src, part)? {
            let columns = *declared.last().expect("a table has columns");
            let stored = mlx_stored(src, w, part, columns)?;
            let stored_w = Weight {
                dtype: stored,
                ..w.clone()
            };
            let shape = unpacked_extents(src, &stored_w, part)?;
            let pairing = scaling(&stored_w);
            let counted = divided(&shape, pairing.channel_axis, pairing.group_size, &leg)?;
            let (codes, scales, biases) = (
                format!("{leg}.codes"),
                format!("{leg}.scales"),
                format!("{leg}.biases"),
            );
            let scaled = format!("{leg}.scaled");
            out.push(
                TensorContract::inferred(
                    codes.clone(),
                    Expr::src(part.clone())
                        .transmute(TensorType::new(shape.clone(), grouped(&stored_w))),
                    grouped(&stored_w),
                )
                .internal(),
            );
            out.push(
                factors(
                    src,
                    scales.clone(),
                    &[beside(w, part, Plane::Scales)?],
                    counted.clone(),
                    0,
                )?
                .internal(),
            );
            out.push(
                factors(
                    src,
                    biases.clone(),
                    &[beside(w, part, Plane::Biases)?],
                    counted,
                    0,
                )?
                .internal(),
            );
            out.push(
                TensorContract::new(
                    scaled.clone(),
                    Expr::out(codes).scale_per_block(Expr::out(scales)),
                    shape.clone(),
                    bf16.clone(),
                )
                .internal(),
            );
            out.push(
                TensorContract::new(
                    leg.clone(),
                    Expr::out(scaled).bias_per_block(Expr::out(biases)),
                    shape.clone(),
                    bf16.clone(),
                )
                .internal(),
            );
            shape
        } else {
            let Some(tensor) = src.get(part) else {
                return Err(Error::Missing(part.clone()));
            };
            let shape: Vec<i64> = tensor
                .shape()
                .iter()
                .map(|&n| i64::try_from(n).expect("an extent inside i64"))
                .collect();
            let stored = stored_encoding(src, part)?;
            out.push(
                TensorContract::new(
                    leg.clone(),
                    ladder(part, Expr::src(part.clone()), &stored, &bf16)?,
                    shape.clone(),
                    bf16.clone(),
                )
                .internal(),
            );
            shape
        };
        if shape.len() != declared.len() || shape[1..] != declared[1..] {
            return Err(Error::Illegible {
                name: w.name.clone(),
                detail: format!("`{part}` is {shape:?}, which is no run of rows of {declared:?}"),
            });
        }
        rows += shape[0];
        legs.push(Expr::out(leg));
    }
    let pad = declared[0] - rows;
    if pad < 0 {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "{} parts hold {rows} rows and this text declares {declared:?}",
                parts.len()
            ),
        });
    }
    if pad > 0 {
        let mut tail = declared.clone();
        tail[0] = pad;
        legs.push(Expr::fill(0.0, TensorType::new(tail, bf16.clone())));
    }
    let values = format!("{}.values", w.name);
    out.push(
        TensorContract::new(
            values.clone(),
            Expr::concat(0, legs),
            declared.clone(),
            bf16.clone(),
        )
        .internal(),
    );
    let want = encoding(w.dtype);
    out.push(match want {
        Encoding::Quant(_) => TensorContract::inferred(
            w.name.clone(),
            Expr::out(values).cast(grouped(w)),
            grouped(w),
        ),
        Encoding::Raw(_) => TensorContract::new(
            w.name.clone(),
            ladder(&w.name, Expr::out(values), &bf16, &want)?,
            declared,
            want,
        ),
    });
    Ok(out)
}

fn stored_affine(src: &ztensor::Source, w: &Weight, part: &str, axis: u8) -> Result<Dtype, Error> {
    let declared = extents(w);
    let Some(&k) = declared.last() else {
        return Ok(w.dtype);
    };
    if declared.len() > 1 && usize::from(axis) == declared.len() - 1 {
        return Ok(w.dtype);
    }
    let Some(tensor) = src.get(part) else {
        return Err(Error::Missing(part.to_string()));
    };
    let Some(&words) = tensor.shape().last() else {
        return Ok(w.dtype);
    };
    let words = i64::try_from(words).expect("an extent no i64 holds");
    if words <= 0 || k % words != 0 || 32 % (k / words) != 0 {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "`{part}` packs {words} words a row over a declared width of {k}; \
                 MLX affine codes fill a 32-bit word at 2, 4 or 8 bits"
            ),
        });
    }
    let bits = 32 / (k / words);
    let mut group = match encoding(w.dtype) {
        Encoding::Quant(spec) => spec.normalized_group_size(),
        Encoding::Raw(_) => return Ok(w.dtype),
    };
    if let Some(&groups) = layout::of(part)
        .and_then(|l| l.planes.get(&Plane::Scales).cloned())
        .and_then(|scales| src.get(&scales))
        .and_then(|scales| scales.shape().last())
    {
        let groups = i64::try_from(groups).expect("an extent no i64 holds");
        if groups > 0 && k % groups == 0 {
            group = u32::try_from(k / groups).expect("a group inside u32");
        }
    }
    match (bits, group) {
        (8, 64) => Ok(Dtype::U8g64),
        (4, 64) => Ok(Dtype::U4g64),
        (4, 32) => Ok(Dtype::U4g32),
        (2, 32) => Ok(Dtype::U2g32),
        (2, 64) => Ok(Dtype::U2g64),
        (2, 128) => Ok(Dtype::U2g128),
        _ => Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "`{part}` is stored at {bits} bits in groups of {group}, a width \
                 no affine row here names"
            ),
        }),
    }
}

fn affine_reencoded(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
    axis: u8,
    stored: Dtype,
) -> Result<Vec<TensorContract>, Error> {
    let stored_w = Weight {
        dtype: stored,
        ..w.clone()
    };
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        let unpacked = unpacked_extents(src, &stored_w, part)?;
        legs.push(unpacked.clone());
        codes
            .push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(&stored_w))));
        scales.push(beside(w, part, Plane::Scales)?);
        biases.push(beside(w, part, Plane::Biases)?);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let pairing = scaling(&stored_w);
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    let stored_name = format!("{}.stored", w.name);
    let stored_scales = format!("{stored_name}.scales");
    let stored_biases = format!("{stored_name}.biases");
    let scaled = format!("{stored_name}.scaled");
    let values = format!("{stored_name}.values");
    let bf16 = encoding(Dtype::Bf16);
    Ok(vec![
        TensorContract::inferred(stored_name.clone(), joined(axis, codes), grouped(&stored_w))
            .internal(),
        factors(src, stored_scales.clone(), &scales, counted.clone(), axis)?.internal(),
        factors(src, stored_biases.clone(), &biases, counted, axis)?.internal(),
        TensorContract::new(
            scaled.clone(),
            Expr::out(stored_name).scale_per_block(Expr::out(stored_scales)),
            extents(w),
            bf16.clone(),
        )
        .internal(),
        TensorContract::new(
            values.clone(),
            Expr::out(scaled).bias_per_block(Expr::out(stored_biases)),
            extents(w),
            bf16,
        )
        .internal(),
        TensorContract::inferred(
            w.name.clone(),
            Expr::out(values).cast(grouped(w)),
            grouped(w),
        ),
    ])
}

/// The width and grouping of `part`, where MLX stored it at a width and
/// grouping no affine row here names (six bits in a mixed recipe's
/// embedding, eight in groups of 128): no deployment serves such codes as
/// they lie, so they are read widened ([`mlx_widens`]) or decoded.
fn mlx_unnamed(src: &ztensor::Source, w: &Weight, part: &str) -> Result<Option<(u8, u32)>, Error> {
    let Some(scales) = layout::of(part).and_then(|l| l.planes.get(&Plane::Scales).cloned()) else {
        return Ok(None);
    };
    let (Some(codes), Some(scales)) = (src.get(part), src.get(&scales)) else {
        return Ok(None);
    };
    let (Some(&words), Some(&groups)) = (codes.shape().last(), scales.shape().last()) else {
        return Ok(None);
    };
    let Some(&columns) = extents(w).last() else {
        return Ok(None);
    };
    let (words, groups) = (
        i64::try_from(words).expect("an extent inside i64"),
        i64::try_from(groups).expect("an extent inside i64"),
    );
    if columns <= 0 || groups <= 0 || (words * 32) % columns != 0 || columns % groups != 0 {
        return Ok(None);
    }
    let (bits, group) = (words * 32 / columns, columns / groups);
    if !matches!(bits, 2..=6 | 8)
        || matches!(
            (bits, group),
            (8, 64) | (4, 64) | (4, 32) | (2, 32) | (2, 64) | (2, 128)
        )
    {
        return Ok(None);
    }
    Ok(Some((
        u8::try_from(bits).expect("a width inside u8"),
        u32::try_from(group).expect("a group inside u32"),
    )))
}

/// The width of `part`'s codes, where MLX stored them at one no dtype here
/// names and `w`'s holds each as it is, in more bits under the same scale and
/// bias a group.
fn mlx_widens(src: &ztensor::Source, w: &Weight, part: &str) -> Result<Option<u8>, Error> {
    let Encoding::Quant(to) = encoding(w.dtype) else {
        return Ok(None);
    };
    Ok(mlx_unnamed(src, w, part)?.and_then(|(bits, group)| {
        let from = QuantSpec {
            bits_per_element: bits,
            group_size: group,
            ..to.clone()
        };
        from.widens_to(&to).then_some(bits)
    }))
}

/// Whether `w` holds `part`'s MLX codes as they are: at its own bits and
/// grouping, narrower ([`mlx_widens`]), or in groups of two of its own.
fn holds_codes(src: &ztensor::Source, w: &Weight, part: &str, axis: u8) -> Result<bool, Error> {
    Ok(mlx_widens(src, w, part)?.is_some()
        || mlx_twice(src, w, part)?
        || mlx_unnamed(src, w, part)?.is_none() && stored_affine(src, w, part, axis)? == w.dtype)
}

/// Whether MLX stored `part` in eight bits a bf16 scale and bias to 128
/// columns, and `w` holds eight bits in groups of 64.
fn mlx_twice(src: &ztensor::Source, w: &Weight, part: &str) -> Result<bool, Error> {
    let bf16 = encoding(Dtype::Bf16);
    Ok(w.dtype == Dtype::U8g64
        && mlx_unnamed(src, w, part)? == Some((8, 128))
        && stored_encoding(src, &beside(w, part, Plane::Scales)?)? == bf16
        && stored_encoding(src, &beside(w, part, Plane::Biases)?)? == bf16)
}

/// `read`, what `w` reads of `parts`, where a scale and a bias of a part cover
/// two of its groups ([`mlx_twice`]): each read twice, no value changed.
fn factors_twice(
    src: &ztensor::Source,
    w: &Weight,
    parts: &[String],
    read: Vec<TensorContract>,
) -> Result<Vec<TensorContract>, Error> {
    let (mut out, mut twice) = (Vec::new(), std::collections::BTreeMap::new());
    for part in parts {
        if !mlx_twice(src, w, part)? {
            continue;
        }
        for plane in [Plane::Scales, Plane::Biases] {
            let stored = beside(w, part, plane)?;
            let held = (src.get(&stored)).ok_or_else(|| Error::Missing(stored.clone()))?;
            let mut shape: Vec<i64> = held.shape().iter().map(|&n| n as i64).collect();
            let last = shape.len() - 1;
            shape[last] *= 2;
            let expr = Expr::src(stored.clone()).gather(
                last as u8,
                (0..shape[last]).map(|group| group / 2).collect(),
            );
            // (named apart from the planes a join takes beside a weight)
            let name = format!("{}.twice.{}", w.name, out.len());
            let bf16 = encoding(Dtype::Bf16);
            out.push(TensorContract::new(name.clone(), expr, shape, bf16).internal());
            twice.insert(stored, name);
        }
    }
    out.extend(read.into_iter().map(|mut tensor| {
        tensor.expr = sourced_from_outputs(tensor.expr, &twice).0;
        tensor
    }));
    Ok(out)
}

/// The MLX codes `part` as `w`'s leg `at`, under `lead` axes of one, and its
/// extents: read as they lie, or, stored narrower ([`mlx_widens`]), each in
/// `w`'s bits, a tensor of its own `made` for it.
fn affine_codes(
    src: &ztensor::Source,
    w: &Weight,
    part: &str,
    at: usize,
    lead: usize,
    made: &mut Vec<TensorContract>,
) -> Result<(Expr, Vec<i64>), Error> {
    let lifted = |leg: Vec<i64>| [vec![1; lead], leg].concat();
    let Some(bits) = mlx_widens(src, w, part)? else {
        let leg = lifted(unpacked_extents(src, w, part)?);
        let codes = Expr::src(part.to_string());
        return Ok((
            codes.transmute(TensorType::new(leg.clone(), grouped(w))),
            leg,
        ));
    };
    let tensor = (src.get(part)).ok_or_else(|| Error::Missing(part.to_string()))?;
    let mut leg: Vec<i64> = (tensor.shape().iter())
        .map(|&extent| i64::try_from(extent).expect("an extent no i64 holds"))
        .collect();
    if let (Some(last), Some(columns)) = (leg.last_mut(), extents(w).pop()) {
        *last = columns;
    }
    let leg = lifted(leg);
    let stored = match grouped(w) {
        Encoding::Quant(spec) => Encoding::Quant(QuantSpec {
            bits_per_element: bits,
            ..spec
        }),
        raw @ Encoding::Raw(_) => raw,
    };
    let name = format!("{}.leg{at}.codes", w.name);
    let codes = Expr::src(part.to_string())
        .transmute(TensorType::new(leg.clone(), stored))
        .cast(grouped(w));
    made.push(TensorContract::inferred(name.clone(), codes, grouped(w)).internal());
    Ok((Expr::out(name), leg))
}

/// `part`'s MLX codes at `bits` decoded to bf16, then brought to `w`'s dtype.
fn unnamed_decoded(
    src: &ztensor::Source,
    w: &Weight,
    part: &str,
    bits: u8,
    group: u32,
) -> Result<Vec<TensorContract>, Error> {
    let shape = extents(w);
    let codes = Encoding::Quant(QuantSpec {
        scheme: QuantScheme::MlxAffineU4,
        logical_dtype: DType::Bf16,
        bits_per_element: bits,
        group_size: group,
        channel_axis: Some(Axis(channel_axis(w))),
    });
    let bf16 = encoding(Dtype::Bf16);
    let want = encoding(w.dtype);
    let experts = if shape.len() == 3 { shape[0] } else { 1 };
    let mut one = shape.clone();
    if experts > 1 {
        one[0] = 1;
    }
    let counted = divided(&one, u32::from(channel_axis(w)), group, &w.name)?;
    let mut out = Vec::new();
    let mut decoded = Vec::new();
    for e in 0..experts {
        let stored = if experts > 1 {
            format!("{}.e{e}.stored", w.name)
        } else {
            format!("{}.mlx.stored", w.name)
        };
        let (scales, biases) = (format!("{stored}.scales"), format!("{stored}.biases"));
        let (scaled, values) = (format!("{stored}.scaled"), format!("{stored}.values"));
        let of = |name: String| -> Expr {
            if experts > 1 {
                Expr::src(name).slice(0, e, 1)
            } else {
                Expr::src(name)
            }
        };
        let factor = |name: &str, expr: Expr| -> Result<TensorContract, Error> {
            let stored = agreed(src, name, &expr)?;
            Ok(TensorContract::new(
                name.to_string(),
                ladder(name, expr, &stored, &bf16)?,
                counted.clone(),
                bf16.clone(),
            )
            .internal())
        };
        let words = if experts > 1 {
            Expr::src(part.to_string())
                .transmute(TensorType::new(shape.clone(), codes.clone()))
                .slice(0, e, 1)
        } else {
            Expr::src(part.to_string()).transmute(TensorType::new(one.clone(), codes.clone()))
        };
        out.push(TensorContract::inferred(stored.clone(), words, codes.clone()).internal());
        out.push(factor(&scales, of(beside(w, part, Plane::Scales)?))?);
        out.push(factor(&biases, of(beside(w, part, Plane::Biases)?))?);
        out.push(
            TensorContract::new(
                scaled.clone(),
                Expr::out(stored).scale_per_block(Expr::out(scales)),
                one.clone(),
                bf16.clone(),
            )
            .internal(),
        );
        out.push(
            TensorContract::new(
                values.clone(),
                Expr::out(scaled).bias_per_block(Expr::out(biases)),
                one.clone(),
                bf16.clone(),
            )
            .internal(),
        );
        decoded.push(Expr::out(values));
    }
    let values = joined(0, decoded);
    out.push(match want {
        Encoding::Quant(_) => {
            TensorContract::inferred(w.name.clone(), values.cast(grouped(w)), grouped(w))
        }
        Encoding::Raw(_) => TensorContract::new(
            w.name.clone(),
            ladder(&w.name, values, &bf16, &want)?,
            shape,
            want,
        ),
    });
    Ok(out)
}

/// Whether `name` holds MLX's u32 words, its format stating it affine codes
/// (or MXFP4 codes, the same words beside exponents).
fn stored_mlx_codes(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    Ok(
        layout::of(name).is_some_and(|l| matches!(l.scheme, Scheme::Affine | Scheme::Mxfp4))
            && matches!(stored_encoding(src, name)?, Encoding::Raw(DType::U32)),
    )
}

fn affine_decoded(
    src: &ztensor::Source,
    w: &Weight,
    from: String,
) -> Result<Vec<TensorContract>, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    if let Some((bits, group)) = mlx_unnamed(src, w, &from)? {
        return unnamed_decoded(src, w, &from, bits, group);
    }
    let (scales, biases) = (
        beside(w, &from, Plane::Scales)?,
        beside(w, &from, Plane::Biases)?,
    );
    let last = |name: &str| -> Result<i64, Error> {
        let tensor = src
            .get(name)
            .ok_or_else(|| Error::Missing(name.to_string()))?;
        let extent = *tensor.shape().last().ok_or_else(|| {
            illegible(format!(
                "`{name}` is a scalar and a bank has a contracted axis"
            ))
        })?;
        Ok(i64::try_from(extent).expect("an extent no i64 holds"))
    };
    let k = *extents(w).last().ok_or_else(|| {
        illegible(format!(
            "`{}` is a scalar and a bank has a contracted axis",
            w.name
        ))
    })?;
    let words = last(&from)?;
    let scale_groups = last(&scales)?;
    if words <= 0
        || k % words != 0
        || 32 % (k / words) != 0
        || scale_groups <= 0
        || k % scale_groups != 0
    {
        return Err(illegible(format!(
            "`{from}` packs {words} words and {scale_groups} scale groups a row over a \
             declared width of {k}; MLX affine codes fill a 32-bit word at 2, 4 or 8 bits"
        )));
    }
    let bits = 32 / (k / words);
    let group = k / scale_groups;
    let stored = match (bits, group) {
        (8, 64) => Dtype::U8g64,
        (4, 64) => Dtype::U4g64,
        (4, 32) => Dtype::U4g32,
        (2, 32) => Dtype::U2g32,
        (2, 64) => Dtype::U2g64,
        (2, 128) => Dtype::U2g128,
        _ => {
            return Err(illegible(format!(
                "`{from}` is stored at {bits} bits in groups of {group}, a width \
                 no affine row here names"
            )));
        }
    };
    let stored_w = Weight {
        dtype: stored,
        ..w.clone()
    };
    let unpacked = unpacked_extents(src, &stored_w, &from)?;
    holds_the_declared_rectangle(w, 0, std::slice::from_ref(&unpacked))?;
    let codes = Expr::src(from.clone()).transmute(TensorType::new(unpacked, grouped(&stored_w)));
    let pairing = scaling(&stored_w);
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    let stored_name = format!("{}.stored", w.name);
    let stored_scales = format!("{stored_name}.scales");
    let stored_biases = format!("{stored_name}.biases");
    let scaled = format!("{stored_name}.scaled");
    let values = format!("{stored_name}.values");
    let bf16 = encoding(Dtype::Bf16);
    let want = encoding(w.dtype);
    let mut out = vec![
        TensorContract::inferred(stored_name.clone(), codes, grouped(&stored_w)).internal(),
        factors(src, stored_scales.clone(), &[scales], counted.clone(), 0)?.internal(),
        factors(src, stored_biases.clone(), &[biases], counted, 0)?.internal(),
        TensorContract::new(
            scaled.clone(),
            Expr::out(stored_name).scale_per_block(Expr::out(stored_scales)),
            extents(w),
            bf16.clone(),
        )
        .internal(),
    ];
    if want == bf16 {
        out.push(TensorContract::new(
            w.name.clone(),
            Expr::out(scaled).bias_per_block(Expr::out(stored_biases)),
            extents(w),
            bf16,
        ));
    } else {
        out.push(
            TensorContract::new(
                values.clone(),
                Expr::out(scaled).bias_per_block(Expr::out(stored_biases)),
                extents(w),
                bf16,
            )
            .internal(),
        );
        out.push(TensorContract::new(
            w.name.clone(),
            Expr::out(values).cast(want.clone()),
            extents(w),
            want,
        ));
    }
    Ok(out)
}

/// The bank `w` of `rows` whose MLX codes are not at `w`'s dtype (a mixed
/// recipe's rows in groups it has none of, or a bank read at bf16): each row's parts decoded
/// to bf16 and joined along their rows, the rows stacked and brought to it.
fn affine_stacked_decoded(
    src: &ztensor::Source,
    w: &Weight,
    rows: &[Vec<String>],
) -> Result<Vec<TensorContract>, Error> {
    let columns = *w.shape.last().expect("a bank has a contracted axis");
    let bf16 = encoding(Dtype::Bf16);
    let mut tensors = Vec::new();
    let mut stacked = Vec::with_capacity(rows.len());
    let mut at = 0;
    for parts in rows {
        let mut legs = Vec::with_capacity(parts.len());
        let mut held: Vec<Vec<i64>> = Vec::with_capacity(parts.len());
        for part in parts {
            let (read, leg, shape) = affine_leg(src, w, part, at, columns)?;
            tensors.extend(read);
            legs.push(leg);
            held.push(shape);
            at += 1;
        }
        let mut row = Weight {
            shape: w.shape[1..].to_vec(),
            ..w.clone()
        };
        holds_the_declared_rectangle(&row, 0, &held)?;
        row.shape.insert(0, 1);
        stacked.push(joined(0, legs).transmute(TensorType::new(extents(&row), bf16.clone())));
    }
    let values = joined(0, stacked);
    tensors.push(match encoding(w.dtype) {
        Encoding::Quant(_) => {
            TensorContract::inferred(w.name.clone(), values.cast(grouped(w)), grouped(w))
        }
        want @ Encoding::Raw(_) => TensorContract::new(
            w.name.clone(),
            ladder(&w.name, values, &bf16, &want)?,
            extents(w),
            want,
        ),
    });
    Ok(tensors)
}

fn affine_stacked(
    src: &ztensor::Source,
    w: &Weight,
    rows: Vec<Vec<String>>,
) -> Result<Vec<TensorContract>, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let affine = matches!(
        encoding(w.dtype),
        Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            ..
        })
    );
    let as_stored = affine
        && rows.iter().flatten().try_fold(true, |all, part| {
            Ok::<bool, Error>(all && holds_codes(src, w, part, 0)?)
        })?;
    if !as_stored {
        return affine_stacked_decoded(src, w, &rows);
    }
    let declared = extents(w);
    let pairing = scaling(w);
    let counted = divided(&declared, pairing.channel_axis, pairing.group_size, &w.name)?;
    let group = i64::from(pairing.group_size);
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut factor_stored: Option<Encoding> = None;
    let mut row_shape: Option<Vec<i64>> = None;
    let mut made = Vec::new();
    let mut at_leg = 0;
    for parts in &rows {
        let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
        let mut row_codes = Vec::new();
        let mut row_scales = Vec::new();
        let mut row_biases = Vec::new();
        let mut shape: Option<Vec<i64>> = None;
        for part in parts {
            let (leg_codes, leg) = affine_codes(src, w, part, at_leg, 1, &mut made)?;
            at_leg += 1;
            let mut factor_shape = leg.clone();
            let last = factor_shape.len() - 1;
            if factor_shape[last] % group != 0 {
                return Err(illegible(format!(
                    "`{part}` contracts over {}, which is not a whole number of {group}-code blocks",
                    factor_shape[last]
                )));
            }
            factor_shape[last] /= group;
            match &mut shape {
                None => shape = Some(leg.clone()),
                Some(joined) => {
                    if joined.len() != leg.len() {
                        return Err(illegible(format!(
                            "its stored parts are rank {} and rank {}, and parts that join \
                             into one row have one rank",
                            joined.len(),
                            leg.len()
                        )));
                    }
                    let at = usize::from(axis);
                    for (i, (into, part_extent)) in joined.iter_mut().zip(&leg).enumerate() {
                        if i == at {
                            *into += *part_extent;
                        } else if *into != *part_extent {
                            return Err(illegible(format!(
                                "`{part}` differs at axis {i} ({into} against {part_extent}) \
                                 from the part it joins on axis {at}"
                            )));
                        }
                    }
                }
            }
            row_codes.push(leg_codes);
            for (name, into) in [
                (beside(w, part, Plane::Scales)?, &mut row_scales),
                (beside(w, part, Plane::Biases)?, &mut row_biases),
            ] {
                let stored = stored_encoding(src, &name)?;
                match &factor_stored {
                    None => factor_stored = Some(stored.clone()),
                    Some(first) if *first != stored => {
                        return Err(illegible(format!(
                            "`{name}` is stored {stored:?} and an earlier factor plane {first:?}; \
                             one bank's factors share one representation"
                        )));
                    }
                    Some(_) => {}
                }
                into.push(Expr::src(name).transmute(TensorType::new(factor_shape.clone(), stored)));
            }
        }
        let shape =
            shape.ok_or_else(|| illegible("a row is built from no checkpoint tensor".into()))?;
        match &row_shape {
            None => row_shape = Some(shape),
            Some(first) if *first != shape => {
                return Err(illegible(format!(
                    "its rows are stored {first:?} and {shape:?}; the rows of one bank share one shape"
                )));
            }
            Some(_) => {}
        }
        codes.push(joined(axis, row_codes));
        scales.push(joined(axis, row_scales));
        biases.push(joined(axis, row_biases));
    }
    let mut shape = row_shape.ok_or_else(|| illegible("it is built from no rows at all".into()))?;
    shape[0] = i64::try_from(rows.len()).expect("a row count inside i64");
    if shape != declared {
        return Err(illegible(format!(
            "the file stores it {shape:?} and this text declares it {declared:?}; a text reads \
             the widths it states, so this row is not the one that reads this checkpoint"
        )));
    }
    let stored = factor_stored.expect("a row names its factors");
    let want = encoding(Dtype::Bf16);
    let scales_name = crate::scales_name(&w.name);
    let biases_name = crate::biases_name(&w.name);
    let scales = ladder(&scales_name, joined(0, scales), &stored, &want)?;
    let biases = ladder(&biases_name, joined(0, biases), &stored, &want)?;
    made.extend([
        TensorContract::inferred(w.name.clone(), joined(0, codes), grouped(w)),
        TensorContract::new(scales_name, scales, counted.clone(), want.clone()).scaling(pairing),
        TensorContract::new(biases_name, biases, counted, want).offsetting(w.name.clone()),
    ]);
    let parts: Vec<String> = rows.into_iter().flatten().collect();
    factors_twice(src, w, &parts, made)
}

fn mx_planes(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
) -> Result<Vec<TensorContract>, Error> {
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    let pairing = scaling(w);
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        // The same codes, two a byte or eight a word.
        let unpacked = match (stored_encoding(src, part)?, src.get(part)) {
            (Encoding::Raw(DType::U8), Some(held)) => {
                let mut dims: Vec<i64> = held.shape().iter().map(|&n| n as i64).collect();
                if let Some(bytes) = dims.last_mut() {
                    *bytes *= 2;
                }
                dims
            }
            _ => unpacked_extents(src, w, part)?,
        };
        let scale = beside(w, part, Plane::Exponents)?;
        let stored = stored_encoding(src, &scale)?;
        if stored != Encoding::Raw(DType::U8) {
            return Err(Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{scale}` is stored {stored:?}, and MLX mxfp4 exponents are \
                     read as one raw u8 (e8m0) per 32-code block"
                ),
            });
        }
        let counted = divided(&unpacked, pairing.channel_axis, pairing.group_size, &w.name)?;
        legs.push(unpacked.clone());
        codes.push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(w))));
        scales.push(Expr::src(scale).transmute(TensorType::new(counted, encoding(Dtype::E8m0))));
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    Ok(vec![
        TensorContract::inferred(w.name.clone(), joined(axis, codes), grouped(w)),
        TensorContract::new(
            crate::scales_name(&w.name),
            joined(axis, scales),
            counted,
            encoding(Dtype::E8m0),
        )
        .scaling(pairing),
    ])
}

/// Whether `w` is read at the block-FP8 of f32 factors (`e4m3tile128`) from
/// e4m3 codes its format states beside e8m0 block exponents.
fn exponents_beside(w: &Weight, parts: &[String]) -> bool {
    w.dtype == Dtype::E4m3tile128
        && parts.iter().all(|part| {
            layout::of(part).is_some_and(|l| {
                l.scheme == Scheme::Fp8 && l.planes.contains_key(&Plane::Exponents)
            })
        })
}

/// An fp8b128 weight stored as raw e4m3 codes beside the e8m0 `exponents`
/// its format states (one a 128x128 block), landed as stored; legs
/// join along their rows, each a whole number of blocks. Read at
/// `e4m3tile128`, each exponent lands as its f32 factor (`2^(e - 127)`,
/// exact).
fn fp8_block_planes(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
) -> Result<Vec<TensorContract>, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let factors = w.dtype == Dtype::E4m3tile128;
    let (br, bc) = if factors {
        (128, 128)
    } else {
        w.dtype
            .fp8_blocks()
            .expect("only a block-fp8 weight reads its exponent planes")
    };
    let (br, bc) = (i64::from(br), i64::from(bc));
    if w.shape.len() != 2 {
        return Err(illegible(format!(
            "it is declared {:?}; a block-fp8 weight is one projection",
            w.shape
        )));
    }
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    if axis != 0 {
        return Err(illegible(
            "its legs join along the contracted axis, and its blocks are read whole".into(),
        ));
    }
    let shape_of = |name: &str| -> Vec<i64> {
        src.get(name)
            .map(|tensor| tensor.shape().iter().map(|&n| n as i64).collect())
            .unwrap_or_default()
    };
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut legs = Vec::new();
    for (at, part) in parts.iter().enumerate() {
        let held = shape_of(part);
        let stored = stored_encoding(src, part)?;
        let [rows, cols] = held[..] else {
            return Err(illegible(format!(
                "`{part}` is stored {held:?}, not a matrix"
            )));
        };
        if stored != Encoding::Raw(DType::E4m3) || (at + 1 < parts.len() && rows % br != 0) {
            return Err(illegible(format!(
                "`{part}` is stored {stored:?} {held:?}; a block-fp8 leg is e4m3, a whole \
                 number of {br}-row blocks but the last"
            )));
        }
        let scale = beside(w, part, Plane::Exponents)?;
        let blocks = vec![(rows + br - 1) / br, (cols + bc - 1) / bc];
        let stored = stored_encoding(src, &scale)?;
        if stored != Encoding::Raw(DType::E8m0) || shape_of(&scale) != blocks {
            return Err(illegible(format!(
                "`{scale}` is stored {stored:?} {:?}; block-fp8 exponents are one e8m0 a \
                 {br}x{bc} block, {blocks:?}",
                shape_of(&scale)
            )));
        }
        codes.push(Expr::src(part.clone()));
        scales.push(Expr::src(scale));
        legs.push(held);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let [n, k] = extents(w)[..] else {
        unreachable!("a two-dimensional weight has two extents")
    };
    Ok(vec![
        TensorContract::new(
            w.name.clone(),
            joined(axis, codes),
            vec![n, k],
            encoding(Dtype::E4m3),
        ),
        if factors {
            TensorContract::new(
                crate::scales_name(&w.name),
                joined(axis, scales).cast(encoding(Dtype::F32)),
                vec![(n + br - 1) / br, (k + bc - 1) / bc],
                encoding(Dtype::F32),
            )
        } else {
            TensorContract::new(
                crate::scales_name(&w.name),
                joined(axis, scales),
                vec![(n + br - 1) / br, (k + bc - 1) / bc],
                encoding(Dtype::E8m0),
            )
        },
    ])
}

/// An NVFP4 weight from its stored planes, as its format states them: the
/// codes (two e2m1 a byte), their `scales` (e4m3 per 16), `global_scale`
/// (f32 tensor scale) and `input_scale` (static activation scale). Legs joined along rows keep
/// their own tensor scale (it lands per row) but read one activation, so the
/// first leg's input scale is the weight's.
fn nv_planes(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
) -> Result<Vec<TensorContract>, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    if w.shape.len() != 2 {
        return Err(illegible(format!(
            "it is declared {:?}; an NVFP4 bank of more than one slab is read leg by \
             leg in its format's own terms",
            w.shape
        )));
    }
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    if axis != 0 {
        return Err(illegible(
            "its legs join along the contracted axis, and a row holds one tensor scale".into(),
        ));
    }
    let pairing = scaling(w);
    let f32_raw = encoding(Dtype::F32);
    let stated =
        |part: &str, plane| layout::of(part).is_some_and(|l| l.planes.contains_key(&plane));
    let mut made = Vec::new();
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut tensors = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        let stored = stored_encoding(src, part)?;
        let held: Vec<i64> = src
            .get(part)
            .map(|tensor| tensor.shape().iter().map(|&n| n as i64).collect())
            .unwrap_or_default();
        let [rows, bytes] = held[..] else {
            return Err(illegible(format!(
                "`{part}` is stored {held:?}; a leg of NVFP4 codes is [rows, cols / 2] bytes"
            )));
        };
        if stored != Encoding::Raw(DType::U8) {
            return Err(illegible(format!(
                "`{part}` is stored {stored:?}, and NVFP4 codes are packed two to a u8"
            )));
        }
        let unpacked = vec![rows, 2 * bytes];
        let scale = beside(w, part, Plane::Scales)?;
        let stored = stored_encoding(src, &scale)?;
        let counted = divided(&unpacked, pairing.channel_axis, pairing.group_size, &w.name)?;
        let held: Vec<i64> = src
            .get(&scale)
            .map(|tensor| tensor.shape().iter().map(|&n| n as i64).collect())
            .unwrap_or_default();
        if stored != Encoding::Raw(DType::E4m3) || held != counted {
            return Err(illegible(format!(
                "`{scale}` is stored {stored:?} {held:?}, and NVFP4 scales are one e4m3 \
                 per 16-code group, {counted:?}"
            )));
        }
        // A tensor scale, or what it is the reciprocal of.
        let divides = stated(part, Plane::GlobalDivisor);
        let tensor = beside(
            w,
            part,
            if divides {
                Plane::GlobalDivisor
            } else {
                Plane::Global
            },
        )?;
        one_f32(src, &tensor, &w.name)?;
        let rows = usize::try_from(unpacked[0]).expect("a row count inside usize");
        codes
            .push(Expr::src(part.clone()).transmute(TensorType::new(unpacked.clone(), grouped(w))));
        scales.push(Expr::src(scale));
        // One f32, stored as a scalar or as `[1]` (a weight-only export's).
        let one = if src.get(&tensor).is_some_and(|t| t.shape() == [1]) {
            Expr::src(tensor.clone())
        } else {
            Expr::src(tensor.clone()).transmute(TensorType::new(vec![1], f32_raw.clone()))
        };
        let one = if divides {
            let turned = format!("{tensor}.recip");
            made.push(
                TensorContract::new(
                    turned.clone(),
                    one.unary(UnaryOp::Recip),
                    vec![1],
                    f32_raw.clone(),
                )
                .internal(),
            );
            Expr::out(turned)
        } else {
            one
        };
        tensors.push(if rows > 1 {
            one.gather(0, vec![0; rows])
        } else {
            one
        });
        legs.push(unpacked);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    // One product quantizes its activations under one static scale. A
    // weight-only (W4A16) export calibrates none: a product that leaves its
    // activations unquantized reads a unit scale it never applies.
    let input_expr = if w.act.is_none()
        && parts
            .iter()
            .all(|part| !stated(part, Plane::Input) && !stated(part, Plane::InputDivisor))
    {
        constant(&w.name, &[1.0], Vec::new(), checkpoint::types::DType::F32)?
    } else if stated(&parts[0], Plane::InputDivisor) {
        let names = parts
            .iter()
            .map(|part| beside(w, part, Plane::InputDivisor))
            .collect::<Result<Vec<_>, _>>()?;
        for name in &names {
            one_f32(src, name, &w.name)?;
        }
        reciprocal_input_scale(src, &names, &w.name)?
    } else {
        let inputs: Vec<String> = parts
            .iter()
            .map(|part| beside(w, part, Plane::Input))
            .collect::<Result<_, _>>()?;
        one_f32(src, &inputs[0], &w.name)?;
        input_scale(src, &inputs, &w.name)?
    };
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    let rows = extents(w)[..1].to_vec();
    made.extend([
        TensorContract::inferred(w.name.clone(), joined(axis, codes), grouped(w)),
        TensorContract::new(
            crate::scales_name(&w.name),
            joined(axis, scales),
            counted,
            encoding(Dtype::E4m3),
        )
        .scaling(pairing),
        TensorContract::new(
            crate::global_scales_name(&w.name),
            joined(axis, tensors),
            rows,
            f32_raw.clone(),
        )
        .offsetting(w.name.clone()),
        TensorContract::new(
            crate::input_scales_name(&w.name),
            input_expr,
            Vec::new(),
            f32_raw,
        ),
    ]);
    Ok(made)
}

/// That `name` is one stored f32.
fn one_f32(src: &ztensor::Source, name: &str, of: &str) -> Result<(), Error> {
    let stored = stored_encoding(src, name)?;
    let count: u64 = src
        .get(name)
        .map_or(0, |tensor| tensor.shape().iter().product());
    if stored != Encoding::Raw(DType::F32) || count != 1 {
        return Err(Error::Illegible {
            name: of.to_string(),
            detail: format!("`{name}` is stored {stored:?} ({count} values), and it is one f32"),
        });
    }
    Ok(())
}

fn tiled_planes(
    src: &ztensor::Source,
    w: &Weight,
    parts: Vec<String>,
) -> Result<Vec<TensorContract>, Error> {
    if w.dtype != Dtype::U4g64tiled {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "it is declared {:?} and this verb states a repack; a relabelled plane \
                 is declared `U4g64tiled`, because the declaration is what says which \
                 order the artifact holds",
                w.dtype
            ),
        });
    }
    let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        let unpacked = unpacked_extents(src, w, part)?;
        legs.push(unpacked.clone());
        codes.push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(w))));
        scales.push(beside(w, part, Plane::Scales)?);
        biases.push(beside(w, part, Plane::Biases)?);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let pairing = scaling(w);
    let flat = extents(w);
    let landed = banded_rows(w, flat.clone());
    let counted = divided(&landed, pairing.channel_axis, pairing.group_size, &w.name)?;
    let factor_target = |shape: Vec<i64>| TensorType::new(shape, encoding(Dtype::Bf16));
    Ok(vec![
        TensorContract::inferred(
            w.name.clone(),
            joined(axis, codes).repack(
                RepackLayout::TiledAffineU4Weight,
                TensorType::new(landed, grouped(w)),
            ),
            grouped(w),
        ),
        relaid(
            src,
            crate::scales_name(&w.name),
            &scales,
            counted.clone(),
            axis,
            factor_target(counted.clone()),
        )?
        .scaling(pairing),
        relaid(
            src,
            crate::biases_name(&w.name),
            &biases,
            counted.clone(),
            axis,
            factor_target(counted),
        )?
        .offsetting(w.name.clone()),
    ])
}

fn relaid(
    src: &ztensor::Source,
    name: String,
    legs: &[String],
    shape: Vec<i64>,
    axis: u8,
    to: TensorType,
) -> Result<TensorContract, Error> {
    let plane = factors(src, name.clone(), legs, shape.clone(), axis)?;
    Ok(TensorContract::new(
        name,
        plane.expr.repack(RepackLayout::TiledAffineFactor, to),
        shape,
        encoding(Dtype::Bf16),
    ))
}

fn factors(
    src: &ztensor::Source,
    name: String,
    legs: &[String],
    shape: Vec<i64>,
    axis: u8,
) -> Result<TensorContract, Error> {
    let expr = joined(axis, legs.iter().cloned().map(Expr::src).collect());
    let stored = agreed(src, &name, &expr)?;
    let want = encoding(Dtype::Bf16);
    let expr = ladder(&name, expr, &stored, &want)?;
    Ok(TensorContract::new(name, expr, shape, want))
}

/// `expr` with each checkpoint tensor `renamed` names read from the
/// published tensor it maps to instead, and how many reads were renamed.
fn sourced_from_outputs(
    expr: Expr,
    renamed: &std::collections::BTreeMap<String, String>,
) -> (Expr, usize) {
    if let Expr::Src(name) = &expr {
        return match renamed.get(name) {
            Some(out) => (Expr::out(out.clone()), 1),
            None => (expr, 0),
        };
    }
    let mut count = 0;
    let expr = expr
        .map_children(|child| {
            let (child, n) = sourced_from_outputs(child, renamed);
            count += n;
            Ok(child)
        })
        .expect("renaming a source does not fail");
    (expr, count)
}

fn joined(axis: u8, mut legs: Vec<Expr>) -> Expr {
    if legs.len() == 1 {
        legs.pop().expect("one leg")
    } else {
        Expr::concat(axis, legs)
    }
}

fn unpacked_extents(src: &ztensor::Source, w: &Weight, name: &str) -> Result<Vec<i64>, Error> {
    let Some(tensor) = src.get(name) else {
        return Err(Error::Missing(name.to_string()));
    };
    let stored = stored_encoding(src, name)?;
    if stored != Encoding::Raw(DType::U32) {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!(
                "`{name}` is stored {stored:?}, and MLX affine codes are read \
                 as raw u32 words of {} codes each",
                word_codes(w.dtype),
            ),
        });
    }
    let mut dims: Vec<i64> = tensor
        .shape()
        .iter()
        .map(|extent| i64::try_from(*extent).expect("an extent no i64 holds"))
        .collect();
    let Some(words) = dims.last_mut() else {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: format!("`{name}` is a scalar and a bank has a contracted axis"),
        });
    };
    *words *= word_codes(w.dtype);
    Ok(dims)
}

fn holds_the_declared_rectangle(w: &Weight, axis: u8, legs: &[Vec<i64>]) -> Result<(), Error> {
    let declared = extents(w);
    let refuse = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let Some(first) = legs.first() else {
        return Ok(());
    };
    let mut joined = first.clone();
    let at = axis as usize;
    for leg in &legs[1..] {
        if leg.len() != joined.len() {
            return Err(refuse(format!(
                "its stored parts are rank {} and rank {}, and parts that join \
                 into one bank have one rank",
                joined.len(),
                leg.len(),
            )));
        }
        for (i, (into, part)) in joined.iter_mut().zip(leg).enumerate() {
            if i == at {
                *into += *part;
            } else if *into != *part {
                return Err(refuse(format!(
                    "its stored parts differ at axis {i} ({into} against \
                     {part}), which is not the axis {at} they join on, so they \
                     are not two halves of one rectangle"
                )));
            }
        }
    }
    if joined != declared {
        return Err(refuse(format!(
            "the file stores it {joined:?} and this text declares it \
             {declared:?}; a text reads the widths it states, so this row is \
             not the one that reads this checkpoint"
        )));
    }
    Ok(())
}

fn interned(
    src: &ztensor::Source,
    of: &str,
    shape: &[i64],
    bands: Option<Bands>,
    pairing: Scales,
    acted: bool,
) -> Result<Vec<TensorContract>, Error> {
    seams_clear_the_blocked_axis(of, bands.as_ref(), pairing.channel_axis, pairing.group_size);
    if pairing.form == ScaleForm::F32Tensor {
        // One scale for the whole tensor, which every rank holds whole.
        let name = crate::scales_name(of);
        return Ok(vec![
            TensorContract::new(
                name.clone(),
                Expr::src(name),
                Vec::new(),
                encoding(Dtype::F32),
            )
            .scaling(pairing),
        ]);
    }
    let declared = divided(shape, pairing.channel_axis, pairing.group_size, of)?;
    // A scale plane is stored beside its codes, a block of them each.
    let stored = stored_shape(src, of).filter(|codes| {
        codes
            .get(pairing.channel_axis as usize)
            .is_some_and(|extent| extent % i64::from(pairing.group_size) == 0)
    });
    let stored = stored
        .map(|codes| divided(&codes, pairing.channel_axis, pairing.group_size, of))
        .transpose()?;
    let plane = |name: String, dtype: Dtype, shape: Vec<i64>| {
        let expr = padded(
            &name,
            bands.as_ref(),
            &shape,
            stored.as_deref(),
            &encoding(dtype),
        );
        TensorContract::new(name, expr, shape, encoding(dtype))
    };
    Ok(match pairing.form {
        ScaleForm::RawE8M0 => {
            vec![plane(crate::scales_name(of), Dtype::E8m0, declared).scaling(pairing)]
        }
        ScaleForm::F16Gains => {
            vec![plane(crate::scales_name(of), Dtype::F16, declared).scaling(pairing)]
        }
        ScaleForm::Bf16AffineFactors => vec![
            plane(crate::scales_name(of), Dtype::Bf16, declared.clone()).scaling(pairing),
            plane(crate::biases_name(of), Dtype::Bf16, declared).offsetting(of),
        ],
        ScaleForm::E4m3TensorScaled => {
            // The tensor and input scales stop short of the contracted axis,
            // so a cut there holds them whole; a cut before it bands them.
            let lead = &shape[..shape.len() - 1];
            let short = |name: String, shape: &[i64], read: Expr| {
                let expr = match &bands {
                    Some((axis, _)) if (*axis as usize) < shape.len() => {
                        banded_of(read, of, bands.as_ref())
                    }
                    _ => read,
                };
                TensorContract::new(name, expr, shape.to_vec(), encoding(Dtype::F32))
            };
            let global = crate::global_scales_name(of);
            // A file quantized from plain weights states no scale for the
            // activations: a product that leaves them unquantized is given a
            // unit one it never applies.
            let input = crate::input_scales_name(of);
            let slabs = &lead[..lead.len().saturating_sub(1)];
            let scale = if src.get(&input).is_some() {
                Expr::src(input.clone())
            } else if acted {
                return Err(Error::Unscaled(input));
            } else {
                let units = vec![1.0; slabs.iter().product::<i64>() as usize];
                constant(&input, &units, slabs.to_vec(), DType::F32)?
            };
            vec![
                plane(crate::scales_name(of), Dtype::E4m3, declared).scaling(pairing),
                short(global.clone(), lead, Expr::src(global)).offsetting(of),
                short(input, slabs, scale),
            ]
        }
        other => panic!(
            "`{of}` pairs its codes with {other:?} scales, and no family here \
             declares a bank in those terms"
        ),
    })
}

fn agreed(src: &ztensor::Source, name: &str, expr: &Expr) -> Result<Encoding, Error> {
    let mut read: Vec<(&str, Encoding)> = Vec::new();
    for source in expr.sources() {
        let stored = stored_encoding(src, source)?;
        read.push((source, stored));
    }
    let Some((whose, first)) = read.first() else {
        // A table a package spells out itself (sign diagonals decoded from
        // GGUF metadata) is stored as its own constant says.
        if let Expr::Const { ty, .. } = expr {
            return Ok(ty.encoding.clone());
        }
        return Err(Error::Illegible {
            name: name.to_string(),
            detail: "it is built from no checkpoint tensor at all".to_string(),
        });
    };
    for (source, seen) in &read {
        if seen != first {
            return Err(Error::Illegible {
                name: name.to_string(),
                detail: format!(
                    "`{whose}` is stored {first:?} and `{source}` is stored \
                     {seen:?}; one weight is not read out of two representations"
                ),
            });
        }
    }
    Ok(first.clone())
}

/// The dtype the leg `name` is held at served as its checkpoint stores it,
/// by what its stored type states alone: an artifact's encoding, or a plain
/// float's own dtype. A leg whose codes are quantized by scales a release
/// keeps beside them states no dtype of its own: its reader states the dtype
/// it yields (`b.reads_leaf(w, names, yields = ...)`), and one that does not
/// is refused.
pub(crate) fn stored_type(src: &ztensor::Source, name: &str) -> Result<Dtype, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: name.to_string(),
        detail,
    };
    match stored_encoding(src, name)? {
        Encoding::Quant(spec) => {
            // GGUF's wider K-quants land in affine codes, which every backend
            // multiplies, gathers and routes: Q4_K's as they are, Q5_K's and
            // Q6_K's quantized again in 8 bits (`requantized` tells of it).
            match spec.scheme {
                QuantScheme::GgufQ4K => return Ok(Dtype::U4g32),
                QuantScheme::GgufQ5K | QuantScheme::GgufQ6K => return Ok(Dtype::U8g64),
                _ => {}
            }
            let stored = Encoding::Quant(spec.clone());
            // A dtype stored in its own encoding, else the dtype whose format
            // a container's block spelling is (a GGUF's MXFP4 blocks are
            // MXFP4's codes and exponents interleaved).
            Dtype::ALL
                .into_iter()
                .filter(|d| names_a_plane(*d))
                .find(|d| encoding(*d) == stored)
                .or_else(|| {
                    spec.term()
                        .and_then(|f| Dtype::of_fmt(&f))
                        .filter(|d| names_a_plane(*d))
                })
                // Blocks of a dtype's codes and their factors interleaved (Q4_1's,
                // u4g32's) are held at it, split on read.
                .or_else(|| {
                    Dtype::ALL
                        .into_iter()
                        .filter(|d| names_a_plane(*d) && !d.placed())
                        .find(|d| matches!(encoding(*d), Encoding::Quant(q) if spec.splits_to(&q)))
                })
                // Blocks holding a dtype's weights in another layout (TQ1_0's
                // halves are PTQ1_0 blocks) are held at it, transcoded on read.
                .or_else(|| {
                    Dtype::ALL
                        .into_iter()
                        .filter(|d| names_a_plane(*d))
                        .find(|d| {
                            matches!(encoding(*d), Encoding::Quant(q)
                            if spec.scheme.transcodes_to(q.scheme))
                        })
                })
                .ok_or_else(|| {
                    illegible(format!("`{name}` is stored {stored:?}, which no dtype is"))
                })
        }
        Encoding::Raw(plain @ (DType::Bf16 | DType::F16 | DType::F32)) => Ok(plain),
        // Codes are no weight's values: the scales beside them are the
        // release's, and only its reader names the dtype they make.
        Encoding::Raw(codes) => Err(illegible(format!(
            "`{name}` holds {codes:?} codes, and its reader states no dtype its read yields \
             (`b.reads_leaf(w, names, yields = ...)`)"
        ))),
    }
}

pub(crate) fn stored_encoding(src: &ztensor::Source, name: &str) -> Result<Encoding, Error> {
    match checkpoint::file::plane_in(src, name) {
        None => Err(Error::Missing(name.to_string())),
        Some(Ok((encoding, _))) => Ok(encoding),
        Some(Err(why)) => Err(Error::Illegible {
            name: name.to_string(),
            detail: why.to_string(),
        }),
    }
}

fn ladder(name: &str, expr: Expr, stored: &Encoding, want: &Encoding) -> Result<Expr, Error> {
    match (stored, want) {
        (s, w) if s == w => Ok(expr),
        (Encoding::Raw(_), Encoding::Raw(_)) => Ok(expr.cast(want.clone())),
        (Encoding::Raw(DType::U32), Encoding::Quant(_)) => Err(Error::Illegible {
            name: name.to_string(),
            detail: "it is stored as raw u32 words and this model wants it \
                     quantized; a checkpoint that already ships packed codes is \
                     read by naming its planes, not by encoding its words"
                .to_string(),
        }),
        (Encoding::Raw(_), Encoding::Quant(_)) => Ok(expr.cast(want.clone())),
        (Encoding::Quant(_), Encoding::Raw(_)) => Ok(expr.cast(want.clone())),
        // A block stored in another layout of the same weights (TQ1_0's halves
        // are PTQ1_0 blocks) is transcoded: its numbers land as they are.
        (Encoding::Quant(s), Encoding::Quant(w)) if s.scheme.transcodes_to(w.scheme) => {
            Ok(expr.cast(want.clone()))
        }
        // A block of codes and their factors interleaved (Q4_0 for i4g32) is
        // split: its numbers land as they are, in planes of their own.
        (Encoding::Quant(s), Encoding::Quant(w)) if s.splits_to(w) => Ok(expr.cast(want.clone())),
        (Encoding::Quant(_), Encoding::Quant(_)) => Err(Error::Incompatible {
            name: name.to_string(),
            stored: stored.clone(),
            want: want.clone(),
        }),
    }
}

/// Each segment of `w`'s cut as the checkpoint holds it whole, and how many
/// ranks in a row read the same share of it. A cut into one part is no cut:
/// every rank holds the weight whole, and reads its plane as stored.
fn banding(w: &Weight, tp: u32) -> Option<Bands> {
    match &w.shard {
        // A weight whose cut was left to the compiler and reaches the
        // import without one is read whole, as one stated whole is.
        Split::Replicated | Split::Inferred => None,
        Split::Cut {
            axis,
            segments,
            heads,
        } => {
            let parts: Vec<u32> = (0..segments.len())
                .map(|i| cut_parts(w, heads.get(i).copied(), tp))
                .collect();
            if parts.iter().all(|parts| *parts == 1) {
                return None;
            }
            let legs = segments
                .iter()
                .zip(parts)
                .map(|(segment, parts)| (leg_extent(*segment, parts, &w.name), tp / parts));
            Some((*axis, legs.collect()))
        }
    }
}

/// `w`, stated whole, as one rank of `tp` holds it: each segment of its cut
/// that rank's share, which is what [`Builder::read_own`] reads.
pub(crate) fn share_of(mut w: Weight, tp: u32) -> Result<Weight, String> {
    let Split::Cut {
        axis,
        segments,
        heads,
    } = &mut w.shard
    else {
        return Ok(w);
    };
    for (i, segment) in segments.iter_mut().enumerate() {
        let parts = Split::parts(heads.get(i).copied(), u64::from(tp))
            .map_err(|why| format!("`{}`: {why}", w.name))?;
        if *segment % parts != 0 {
            return Err(format!(
                "`{}`: {parts} ranks do not split its {segment} rows evenly",
                w.name
            ));
        }
        *segment /= parts;
    }
    w.shape[*axis as usize] = segments.iter().sum();
    Ok(w)
}

/// The ways `tp` ranks cut a segment of `heads` heads.
fn cut_parts(w: &Weight, heads: Option<u64>, tp: u32) -> u32 {
    let parts =
        Split::parts(heads, u64::from(tp)).unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
    u32::try_from(parts).expect("no more parts than ranks")
}

fn banded(name: &str, bands: Option<&Bands>) -> Expr {
    banded_of(Expr::src(name), name, bands)
}

/// `read`, a plane of `name`, cut as [`banded`] cuts one.
fn banded_of(read: Expr, name: &str, bands: Option<&Bands>) -> Expr {
    let Some((axis, extents)) = bands else {
        return read;
    };
    let at = as_axis(*axis, name);
    match extents.as_slice() {
        [] => panic!("`{name}` is cut at no seam at all"),
        [(_, replicas)] => read.shard_among(at, *replicas),
        many => {
            let mut start = 0;
            let legs = many
                .iter()
                .map(|(extent, replicas)| {
                    let leg = read
                        .clone()
                        .slice(at, start, *extent)
                        .shard_among(at, *replicas);
                    start += *extent;
                    leg
                })
                .collect();
            Expr::concat(at, legs)
        }
    }
}

/// [`banded`], each segment zero-padded at its end when the file stores
/// `name` (as `stored`, encoded `held`) narrower along the cut than the plan
/// holds it `whole`: a width whose blocks the ranks cannot split, which the
/// model pads with rows and columns that contract to nothing, read out of an
/// artifact imported whole.
fn padded(
    name: &str,
    bands: Option<&Bands>,
    whole: &[i64],
    stored: Option<&[i64]>,
    held: &Encoding,
) -> Expr {
    let read = banded(name, bands);
    let (Some((axis, extents)), Some(stored)) = (bands, stored) else {
        return read;
    };
    let at = *axis as usize;
    let narrower = stored.len() == whole.len()
        && at < whole.len()
        && stored[at] < whole[at]
        && (0..whole.len()).all(|i| i == at || stored[i] == whole[i]);
    if !narrower {
        return read;
    }
    let legs = extents.len() as i64;
    let short = whole[at] - stored[at];
    let pad = short / legs;
    // A cut of one segment is the whole axis, in the units this plane counts
    // it in; the seams of many clear any blocked axis.
    let seg = |extent: i64| if legs == 1 { whole[at] } else { extent };
    // Each segment padded alike, by less than it stores; any other shortfall
    // is a plane this plan does not read, for the load to refuse.
    if short % legs != 0 || extents.iter().any(|(extent, _)| seg(*extent) <= 2 * pad) {
        return read;
    }
    let mut zeros = whole.to_vec();
    zeros[at] = pad;
    // A zero MXFP4 code is zero under any scale, and the scales beside it
    // are zeroed as bytes.
    let zeros = match held {
        Encoding::Raw(DType::E8m0) => Expr::fill(
            0.0,
            TensorType::new(zeros.clone(), Encoding::Raw(DType::U8)),
        )
        .transmute(TensorType::new(zeros, held.clone())),
        held => Expr::fill(0.0, TensorType::new(zeros, held.clone())),
    };
    let cut = as_axis(*axis, name);
    let mut start = 0;
    let mut parts = Vec::with_capacity(extents.len());
    for (extent, replicas) in extents {
        let kept = seg(*extent) - pad;
        let leg = match legs {
            1 => Expr::src(name),
            _ => Expr::src(name).slice(cut, start, kept),
        };
        start += kept;
        parts.push(Expr::concat(cut, vec![leg, zeros.clone()]).shard_among(cut, *replicas));
    }
    match legs {
        1 => parts.remove(0),
        _ => Expr::concat(cut, parts),
    }
}

/// The shape the file stores `name` in, if it holds it.
fn stored_shape(src: &ztensor::Source, name: &str) -> Option<Vec<i64>> {
    let (_, shape) = checkpoint::file::plane_in(src, name)?.ok()?;
    Some(shape)
}

pub fn extents(w: &Weight) -> Vec<i64> {
    w.shape
        .iter()
        .map(|extent| i64::try_from(*extent).expect("an extent no i64 holds"))
        .collect()
}

/// `w`'s shape as the checkpoint holds it whole.
fn whole(w: &Weight, tp: u32) -> Vec<i64> {
    let mut dims = extents(w);
    if let Some((axis, bands)) = banding(w, tp) {
        let at = axis as usize;
        let seams: u64 = match &w.shard {
            Split::Cut { segments, .. } => segments.iter().sum(),
            Split::Replicated | Split::Inferred => unreachable!("a band is a cut's"),
        };
        let dim = dims
            .get_mut(at)
            .unwrap_or_else(|| panic!("`{}` is {:?} and its cut names axis {at}", w.name, w.shape));
        assert_eq!(
            u64::try_from(*dim).expect("an extent no u64 holds"),
            seams,
            "`{}`: its segments sum to {seams} and its axis {at} is {dim}",
            w.name,
        );
        *dim = bands.iter().map(|(extent, _)| extent).sum();
    }
    dims
}

/// `shape` with its `axis` counted in blocks of `group` codes: the extents
/// of the scales a block-scaled weight `name` is stored with. A release
/// whose extent along that axis is not a whole number of blocks is refused,
/// naming the weight and its extents.
pub fn divided(shape: &[i64], axis: u32, group: u32, name: &str) -> Result<Vec<i64>, Error> {
    let mut dims = shape.to_vec();
    let at = axis as usize;
    let Some(&extent) = dims.get(at) else {
        return Err(Error::Illegible {
            name: name.to_string(),
            detail: format!(
                "it is {shape:?}, which has no axis {at} for its {group}-code blocks to count along"
            ),
        });
    };
    let width = i64::from(group);
    if width == 0 || extent % width != 0 {
        return Err(Error::Illegible {
            name: name.to_string(),
            detail: format!(
                "it is {shape:?} and contracts over {extent} along axis {at}, which is not \
                 a whole number of {group}-code blocks"
            ),
        });
    }
    dims[at] = extent / width;
    Ok(dims)
}

fn seams_clear_the_blocked_axis(name: &str, bands: Option<&Bands>, channel: u32, group: u32) {
    let Some((axis, extents)) = bands else {
        return;
    };
    assert!(
        extents.len() < 2 || *axis != channel,
        "`{name}` is cut at {} seams along axis {axis}, which is the axis its \
         scales count in {group}-code blocks",
        extents.len(),
    );
}

/// How a weight stored at `dtype` pairs with the planes beside its codes;
/// `None` where it is one plane.
#[must_use]
pub fn paired(dtype: Dtype) -> Option<ScaleForm> {
    Some(match dtype {
        Dtype::Mxfp4 => ScaleForm::RawE8M0,
        Dtype::Nvfp4 => ScaleForm::E4m3TensorScaled,
        Dtype::E4m3tensor => ScaleForm::F32Tensor,
        // A block-FP8 release's f32 factors, one a 128x128 block.
        Dtype::E4m3tile128 | Dtype::E4m3g128 => ScaleForm::F32Factors,
        Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::U4g64tiled
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => ScaleForm::Bf16AffineFactors,
        Dtype::I4g32 | Dtype::I8g32 => ScaleForm::F16Gains,
        _ => return None,
    })
}

pub fn scaling(w: &Weight) -> Scales {
    let form = paired(w.dtype).unwrap_or_else(|| {
        panic!(
            "`{}` is {:?}, which pairs with nothing; only a packed bank \
             has scales",
            w.name, w.dtype
        )
    });
    Scales {
        of: w.name.clone(),
        granularity: QuantGranularity::PerGroup,
        group_size: group_of(w.dtype),
        channel_axis: u32::from(channel_axis(w)),
        form,
    }
}

pub fn grouped(w: &Weight) -> Encoding {
    match encoding(w.dtype) {
        Encoding::Quant(spec) => Encoding::Quant(QuantSpec {
            channel_axis: Some(Axis(channel_axis(w))),
            ..spec
        }),
        Encoding::Raw(dtype) => panic!(
            "`{}` is {dtype:?}, which groups nothing; only a quantized bank \
             has a blocked axis",
            w.name
        ),
    }
}

fn channel_axis(w: &Weight) -> u8 {
    let last = w
        .shape
        .len()
        .checked_sub(1)
        .unwrap_or_else(|| panic!("`{}` is a bank and has no contracted axis", w.name));
    u8::try_from(last).expect("an axis inside a shape")
}

/// The axis a weight's legs join along: a cut weight's cut (its legs are
/// the bands its ranks hold), and a replicated one's first axis, as
/// `read_concat` states it lands its parts (a checkpoint's row shards). A
/// replicated weight panicked here, so every load of a package that reads a
/// whole table from row shards (an n-gram embedding table, from any layout
/// but NVFP4) was refused at import.
fn pack_axis(w: &Weight) -> u8 {
    match &w.shard {
        Split::Replicated | Split::Inferred => 0,
        Split::Cut { axis, .. } => as_axis(*axis, &w.name),
    }
}

fn leg_extent(segment: u64, parts: u32, name: &str) -> i64 {
    let whole = segment.checked_mul(u64::from(parts)).unwrap_or_else(|| {
        panic!("`{name}`: a segment of {segment} is not {parts} times anything")
    });
    i64::try_from(whole).expect("an extent no i64 holds")
}

fn as_axis(axis: u32, name: &str) -> u8 {
    u8::try_from(axis)
        .unwrap_or_else(|_| panic!("`{name}` is cut on axis {axis}, which is no axis"))
}

/// Whether [`encoding`] names `dtype` as one stored plane: not a kv-page
/// scheme, nor an fp8 weight whose scales a load contract declares as
/// planes of their own.
fn names_a_plane(dtype: Dtype) -> bool {
    !matches!(
        dtype,
        Dtype::E2m1
            | Dtype::KvU4
            | Dtype::E4m3row
            | Dtype::E4m3tile128
            | Dtype::E4m3g128
            | Dtype::Fp8b128
            | Dtype::Fp8b32
            | Dtype::Mxfp8
    )
}

/// Whether an import writes a weight at `dtype` from a wide one: a
/// quantized dtype naming one plane, of a scheme the encoder writes. u8g32
/// is what Metal reads i8g32 as, and no artifact holds it.
#[must_use]
pub fn encoded_on_import(dtype: Dtype) -> bool {
    !dtype.placed()
        && dtype != Dtype::U8g32
        && crate::compute_dtype(dtype).is_some_and(|wide| wide != dtype)
        && names_a_plane(dtype)
        && matches!(encoding(dtype), Encoding::Quant(spec) if spec.scheme.encodes())
}

pub fn encoding(dtype: Dtype) -> Encoding {
    match dtype {
        Dtype::Bf16 => Encoding::Raw(DType::Bf16),
        Dtype::F16 => Encoding::Raw(DType::F16),
        Dtype::F32 => Encoding::Raw(DType::F32),
        Dtype::I32 => Encoding::Raw(DType::I32),
        Dtype::U32 => Encoding::Raw(DType::U32),
        Dtype::U8 => Encoding::Raw(DType::U8),
        Dtype::I8 => Encoding::Raw(DType::I8),
        Dtype::E4m3 => Encoding::Raw(DType::E4m3),
        Dtype::E8m0 => Encoding::Raw(DType::E8m0),
        Dtype::E5m2 => Encoding::Raw(DType::E5m2),
        Dtype::I64 => Encoding::Raw(DType::I64),
        Dtype::I16 => Encoding::Raw(DType::I16),
        Dtype::U64 => Encoding::Raw(DType::U64),
        Dtype::U16 => Encoding::Raw(DType::U16),
        Dtype::Bool => Encoding::Raw(DType::Bool),
        Dtype::Mxfp4 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Mxfp4E2M1E8M0,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::U4g64 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 64,
            channel_axis: None,
        }),
        Dtype::U8g64 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 8,
            group_size: 64,
            channel_axis: None,
        }),
        Dtype::U8g32 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 8,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::U4g32 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::U4g64tiled => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 64,
            channel_axis: None,
        }),
        Dtype::U2g32 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 2,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::U2g64 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 2,
            group_size: 64,
            channel_axis: None,
        }),
        Dtype::U2g128 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 2,
            group_size: 128,
            channel_axis: None,
        }),
        Dtype::I4g32 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Int4B8,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::I8g32 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Int8B128,
            logical_dtype: DType::Bf16,
            bits_per_element: 8,
            group_size: 32,
            channel_axis: None,
        }),
        Dtype::E2m1 | Dtype::KvU4 => panic!(
            "this dtype names a kv-page quantization scheme, not a stored \
             weight plane; no load contract declares one"
        ),
        Dtype::Nvfp4 => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Nvfp4E2M1E4M3,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 16,
            channel_axis: None,
        }),
        Dtype::E4m3tensor => Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Fp8E4M3Tensor,
            logical_dtype: DType::Bf16,
            bits_per_element: 8,
            group_size: 1,
            channel_axis: None,
        }),
        Dtype::E4m3row | Dtype::E4m3tile128 | Dtype::E4m3g128 => panic!(
            "a {:?} weight is served but no load contract declares one",
            dtype
        ),
        Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::Mxfp8 => panic!(
            "a block-fp8 weight is encoded plane by plane, its raw codes and exponents \
             each their own"
        ),
        // PTQ1_0 joins the self-contained block family: its `g128_t3_f16_n` term
        // resolves to `QuantScheme::Ptq1_0` (ternary, one inline fp16 scale).
        Dtype::U2g16k
        | Dtype::I3g16k
        | Dtype::U4g32k
        | Dtype::U5g32k
        | Dtype::I6g16k
        | Dtype::Ptq1_0 => {
            Encoding::Quant(checkpoint::spec_of_term(dtype.repr()).unwrap_or_else(|| {
                panic!(
                    "`{dtype}` is not the arithmetic of any self-contained scheme this \
                     checkpoint vocabulary knows; a term whose factors live in \
                     companion planes is declared by the variant that names them"
                )
            }))
        }
    }
}

/// The tensor the layout states `w` holds: its values at the dtype it
/// computes in, cast to the encoding it is stored in.
pub fn stated(w: &Weight) -> Result<TensorContract, Error> {
    let values = w.values.as_deref().unwrap_or_default();
    let Encoding::Raw(raw) = encoding(w.compute_dtype()) else {
        return Err(Error::Illegible {
            name: w.name.clone(),
            detail: "a stated weight computes in no raw dtype".to_string(),
        });
    };
    let shape: Vec<i64> = w.shape.iter().map(|&n| n as i64).collect();
    let mut expr = constant(&w.name, values, shape.clone(), raw)?;
    let want = encoding(w.dtype);
    if want != Encoding::Raw(raw) {
        expr = expr.cast_chunked(want.clone(), 0);
    }
    Ok(TensorContract::new(w.name.clone(), expr, shape, want))
}

/// The tensor of `values` in `shape`, stored as raw `dtype`: a table a model
/// states rather than reads, carried by the contract itself. Each value is
/// rounded to `dtype` as the plan's own float transforms round theirs.
pub fn constant(
    name: &str,
    values: &[f32],
    shape: Vec<i64>,
    dtype: checkpoint::types::DType,
) -> Result<Expr, Error> {
    let wide: Vec<f64> = values.iter().map(|v| f64::from(*v)).collect();
    let bytes =
        checkpoint::codec::cast::encode_values(&wide, dtype).map_err(|why| Error::Illegible {
            name: name.to_string(),
            detail: format!("a constant stated as {dtype:?}: {why}"),
        })?;
    Ok(Expr::constant(TensorType::raw(shape, dtype), bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Weight;
    use checkpoint::types::Visibility;

    /// A plane laid interleaved is the checkpoint's gathered by rows: stored
    /// row `poem_ir::gate_up_row(r)` is logical row `r`, each gate block
    /// before its up block.
    #[test]
    fn an_interleaved_plane_gathers_its_gate_and_up_blocks() {
        let tensor = |name: &str, rows: i64| checkpoint::contract::TensorContract {
            name: name.to_string(),
            expr: Expr::Src(name.to_string()),
            shape: Some(vec![rows, 8]),
            encoding: checkpoint::types::Encoding::Raw(checkpoint::types::DType::Bf16),
            scales: None,
            zero_points: None,
            visibility: checkpoint::types::Visibility::Public,
        };
        let mut contract = ModelContract {
            alignment: 64,
            tensors: vec![tensor("mlp.gate_up", 8), tensor("mlp.down", 8)],
            factors: Default::default(),
        };
        super::interleave_rows(&mut contract, &[("mlp.gate_up".to_string(), 2)])
            .expect("whole blocks");
        let Expr::Gather { src, axis, indices } = &contract.tensors[0].expr else {
            panic!("{:?}", contract.tensors[0].expr)
        };
        assert_eq!(**src, Expr::Src("mlp.gate_up".to_string()));
        assert_eq!(axis.0, 0);
        // gate 0 1 | up 4 5 | gate 2 3 | up 6 7
        assert_eq!(indices, &[0, 1, 4, 5, 2, 3, 6, 7]);
        assert_eq!(contract.tensors[1].expr, Expr::Src("mlp.down".to_string()));
        let mut odd = ModelContract {
            alignment: 64,
            tensors: vec![tensor("mlp.gate_up", 6)],
            factors: Default::default(),
        };
        assert!(super::interleave_rows(&mut odd, &[("mlp.gate_up".to_string(), 2)]).is_err());
    }

    const ROWS: u64 = 32;

    #[test]
    fn lib_every_case() {
        nvfp4_legs_land_their_codes_scales_and_a_tensor_scale_a_row();
        an_nvfp4_artifact_stating_no_input_scales_is_read_where_none_is_applied();
        fp8_legs_land_their_codes_and_block_exponents_as_stored();
        a_gather_over_k_quants_computes_over_their_decoded_values();
        an_expert_rank_loads_its_slots_of_a_bank();
        a_tensor_rank_loads_its_block_of_a_bank_cut_by_its_experts();
        a_weight_of_no_whole_blocks_is_refused_by_name_and_extents();
        a_scaled_fp8_weight_over_raw_values_is_refused_by_name();
        every_joined_leg_s_input_scale_is_consulted();
        offset_binary_codes_are_read_as_affine_ones_or_widened();
        a_bank_of_two_block_formats_is_refused_by_name();
        a_bank_s_columns_are_read_in_an_order_of_whole_groups();
        a_k_quant_lands_affine_and_what_it_rounds_is_told();
        columns_of_packed_codes_are_their_values_at_a_float();
    }

    /// Columns 64 to 128 of MLX's four-bit codes, 256 wide, read as they lie
    /// or at bf16: there, the values the codes make.
    fn columns_of_packed_codes_are_their_values_at_a_float() {
        use checkpoint::executor::{Execution, sink::MemorySink};
        use layout::{Plane, Scheme};
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("t.zt");
        let mut writer = ztensor::Writer::create(&path).expect("a container");
        let words: Vec<u8> = (0..128u8).map(|at| at.wrapping_mul(37)).collect();
        let bf16 = |of: [f32; 4]| of.map(|v| (v.to_bits() >> 16) as u16);
        let (scales, biases) = (bf16([1.0, 2.0, 4.0, 8.0]), bf16([0.0, -1.0, -2.0, -4.0]));
        let bytes = |of: [u16; 4]| of.map(u16::to_le_bytes).concat();
        for (name, shape, leaf, bytes) in [
            ("t.biases", [1u64, 4], ztensor::Leaf::BF16, &bytes(biases)),
            ("t.scales", [1, 4], ztensor::Leaf::BF16, &bytes(scales)),
            ("t.weight", [1, 32], ztensor::Leaf::U32, &words),
        ] {
            writer.add(name, shape.to_vec(), leaf, bytes).expect(name);
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it opens");
        let metadata = checkpoint::file::read::parse_metadata(&path).expect("its metadata reads");
        let planes = [
            (Plane::Scales, "t.scales".to_string()),
            (Plane::Biases, "t.biases".to_string()),
        ];
        let affine = layout::Layout {
            scheme: Scheme::Affine,
            dtype: Dtype::U4g64,
            planes: planes.into(),
        };
        let landed = |dtype: Dtype| {
            let w = Weight::sym("w", [1, 64], dtype);
            let layouts = [("t.weight".to_string(), affine.clone())].into();
            let tensors = layout::stating(layouts, || {
                affine_columns(&src, &w, "t.weight", 64, 64, Some(256))
            });
            let contract = ModelContract {
                alignment: 64,
                tensors: tensors.expect("the columns are read"),
                factors: Default::default(),
            };
            let target = checkpoint::plan::StorageTarget {
                tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
                ..Default::default()
            };
            let plan = checkpoint::plan::compile(&metadata, &contract, target).expect("a plan");
            let mut sink = MemorySink::default();
            (Execution::new(&plan, dir.path()).sink(&mut sink).run()).expect("it executes");
            sink.tensors["w"].clone()
        };
        let own = &words[32..64];
        assert_eq!(landed(Dtype::U4g64), own);
        let values: Vec<u8> = (own.iter().flat_map(|b| [b & 15, b >> 4]))
            .flat_map(|code| {
                let value = f32::from(code) * 2.0 - 1.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        assert_eq!(landed(Dtype::Bf16), values);
        let w = Weight::sym("w", [1, 64], Dtype::U4g64);
        let layouts = [("t.weight".to_string(), affine)].into();
        let unstated = layout::stating(layouts, || {
            affine_columns(&src, &w, "t.weight", 64, 64, None)
        });
        let why = unstated.expect_err("no width stated").to_string();
        assert!(why.contains("how many a row has"), "{why}");
    }

    /// Where u4g32 is asked of i4g32 codes, or u8g32 of i8g32 ones, they land
    /// as they are, their gains in bf16 and −8 (−128) of each the zero point; where bf16 is asked of i8g32
    /// codes, each lands under its gain, and of e4m3 ones under their one f32 scale.
    fn offset_binary_codes_are_read_as_affine_ones_or_widened() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let gains = [0.5f32, -0.25, 1.0, 2.0];
        let stored: Vec<u8> = [0x3800u16, 0xB400, 0x3C00, 0x4000] // f16
            .iter()
            .flat_map(|g| g.to_le_bytes())
            .collect();
        let nibbles: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(73)).collect();
        let bytes: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(37)).collect();
        for (name, term, codes) in [
            ("b", "g32_i8_f16_n", &bytes),
            ("w", "g32_i4_f16_n", &nibbles),
            ("wide", "g32_i8_f16_n", &bytes),
        ] {
            let term = ztensor::Term::parse(term).expect("a type");
            let bank = [&codes[..], &stored[..]];
            writer
                .object(name, |o| o.shape([2, 64]).term(term).planes(bank))
                .expect("the bank lands");
        }
        let term = ztensor::Term::parse(Dtype::E4m3tensor.term()).expect("a type");
        let table: Vec<u8> = (0..128u8).filter(|c| c % 128 != 127).chain([0]).collect();
        let bank = [&table[..], &0.5f32.to_le_bytes()[..]];
        writer
            .object("x", |o| o.shape([2, 64]).term(term).planes(bank))
            .expect("the table lands");
        // Eight blocks of 16, each under an e4m3 scale, each row under its own.
        let term = ztensor::Term::parse(Dtype::Nvfp4.term()).expect("a type");
        let (blocks, rows) = (
            [0x38u8, 0x40, 0x31, 0x45, 0x28, 0x3c, 0x48, 0x33],
            [0.7f32, -1.3],
        );
        let rows_at: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
        let bank = [&nibbles[..], &blocks[..], &rows_at[..]];
        writer
            .object("y", |o| o.shape([2, 64]).term(term).planes(bank))
            .expect("the bank lands");
        // Its codes under an exponent a 32.
        let term = ztensor::Term::parse(Dtype::Mxfp4.term()).expect("a type");
        let powers = [127u8, 125, 130, 120];
        writer
            .object("z", |o| {
                (o.shape([2, 64]).term(term)).planes([&nibbles[..], &powers[..]])
            })
            .expect("the bank lands");
        // Its 2-bit codes, 64 a row, each row under a scale and a zero point.
        let term = ztensor::Term::parse(Dtype::U2g64.term()).expect("a type");
        let factors = [0x3f9fu16, 0x3d4d, 0xc011, 0x3e93]; // bf16: scales, then zeros
        let at: Vec<u8> = factors.iter().flat_map(|f| f.to_le_bytes()).collect();
        writer
            .object("zeroed", |o| {
                (o.shape([2, 64]).term(term)).planes([&nibbles[..32], &at[..4], &at[4..]])
            })
            .expect("the bank lands");
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let param = |name: &str, dtype| crate::Param {
            name: name.into(),
            shape: vec![2, 64],
            shard: crate::Split::Replicated,
            dtype,
            layout: poem_ir::ParamLayout::Natural,
            placement: poem_ir::ParamPlacement::Device,
            experts: None,
            format: None,
        };
        let params = [
            param("w", Dtype::U4g32),
            param("b", Dtype::U8g32),
            param("wide", Dtype::Bf16),
            param("x", Dtype::Bf16),
            param("y", Dtype::Bf16),
            param("z", Dtype::Bf16),
            param("zeroed", Dtype::Bf16),
        ];
        let contract = own_contract(&src, &params, 1, Platform::Metal).expect("a contract");
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        let target = StorageTarget::for_backend(checkpoint::types::BackendKind::Metal, 0, 1);
        let plan = compile(&metadata, &contract, target).expect("a Metal load compiles it");
        let mut sink = MemorySink::default();
        (Execution::new(&plan, dir.path()).sink(&mut sink).run()).expect("the plan executes");
        let floats = |name: &str| -> Vec<f32> {
            (sink.tensors[name].as_chunks::<2>().0.iter())
                .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
                .collect()
        };
        assert_eq!(sink.tensors["w"], nibbles);
        assert_eq!(sink.tensors["b"], bytes);
        for (name, zero) in [("w", -8.0), ("b", -128.0)] {
            assert_eq!(floats(&format!("{name}.scales")), gains);
            assert_eq!(floats(&format!("{name}.biases")), gains.map(|g| zero * g));
        }
        let want: Vec<f32> = (bytes.iter().enumerate())
            .map(|(i, &c)| gains[i / 32] * (f32::from(c) - 128.0))
            .collect();
        assert_eq!(floats("wide"), want);
        let want: Vec<f32> = (table.iter())
            .map(|&c| 0.5 * checkpoint::codec::fp8::fp8_e4m3_to_f32(c))
            .collect();
        assert_eq!(floats("x"), want);
        let e2m1 = |at: usize| {
            let code = nibbles[at / 2] >> (4 * (at % 2)) & 0xf;
            let size = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
            if code & 8 == 0 { size } else { -size }
        };
        for (at, got) in floats("y").into_iter().enumerate() {
            let scale = checkpoint::codec::fp8::fp8_e4m3_to_f32(blocks[at / 16]);
            let want = e2m1(at) * scale * rows[at / 64];
            assert!(
                (got - want).abs() <= want.abs() / 256.0,
                "{at}: {got}, {want}"
            );
        }
        let want: Vec<f32> = (0..128)
            .map(|at| e2m1(at) * f32::exp2(f32::from(powers[at / 32]) - 127.0))
            .collect();
        assert_eq!(floats("z"), want);
        let factor = |at: usize| f32::from_bits(u32::from(factors[at]) << 16);
        for (at, got) in floats("zeroed").into_iter().enumerate() {
            let code = nibbles[at / 4] >> (2 * (at % 4)) & 3;
            let want = f32::from(code) * factor(at / 64) + factor(2 + at / 64);
            // The nearest bf16 to it: half a step, of eight bits.
            assert!(
                (got - want).abs() <= want.abs() / 256.0,
                "{at}: {got}, {want}"
            );
        }
    }

    /// Q4_K or Q8_0 columns read 128 at a time in another order (a GGUF's tiled
    /// GDN heads) land each group with its own factors; an order cutting a
    /// group is refused.
    fn a_bank_s_columns_are_read_in_an_order_of_whole_groups() {
        ordered_by_groups(QuantScheme::GgufQ4K, Dtype::U4g32, 3);
        ordered_by_groups(QuantScheme::GgufQ8_0, Dtype::I8g32, 2);
    }

    /// The same of `scheme`'s blocks landing at `dtype`, in `planes` planes.
    fn ordered_by_groups(scheme: QuantScheme, dtype: Dtype, planes: usize) {
        use checkpoint::executor::{Execution, sink::MemorySink};
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = blocks(dir.path(), &[("q", [ROWS as i64, 256], scheme)]);
        let metadata = checkpoint::file::read::parse_metadata(&dir.path().join("blocks.zt"))
            .expect("the container's metadata reads");
        let w = Weight::sym("w", [ROWS, 256], dtype);
        let landed = |expr: Expr| {
            let contract = ModelContract {
                alignment: 64,
                tensors: computed(&src, &w, expr)?,
                factors: Default::default(),
            };
            let target = checkpoint::plan::StorageTarget {
                tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
                ..Default::default()
            };
            let plan = checkpoint::plan::compile(&metadata, &contract, target).expect("a plan");
            let mut sink = MemorySink::default();
            (Execution::new(&plan, dir.path()).sink(&mut sink).run()).expect("it executes");
            Ok::<_, Error>(sink.tensors)
        };
        let whole = landed(Expr::src("q")).expect("the bank as it is");
        let halves: Vec<i64> = (128..256).chain(0..128).collect();
        let turned = landed(Expr::src("q").gather(1, halves)).expect("whole groups");
        for name in &["w", "w.scales", "w.biases"][..planes] {
            let row = whole[*name].len() / ROWS as usize;
            let want: Vec<u8> = (whole[*name].chunks(row))
                .flat_map(|r| [&r[row / 2..], &r[..row / 2]].concat())
                .collect();
            assert_eq!(turned[*name], want, "{name}");
        }
        assert_ne!(whole["w"], turned["w"]);
        let cut: Vec<i64> = (16..256).chain(0..16).collect();
        let why = landed(Expr::src("q").gather(1, cut)).expect_err("a group is cut");
        assert!(why.to_string().contains("32-code groups"), "{why}");
    }

    fn a_k_quant_lands_affine_and_what_it_rounds_is_told() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let shape = [ROWS as i64, 256];
        let src = blocks(
            dir.path(),
            &[
                ("q4", shape, QuantScheme::GgufQ4K),
                ("q6", shape, QuantScheme::GgufQ6K),
            ],
        );
        let held = ["q4", "q6"].map(|name| stored_type(&src, name).expect("a dtype"));
        assert_eq!(held, [Dtype::U4g32, Dtype::U8g64]);
        let read = |(name, dtype)| planes(&src, &Weight::sym(name, [ROWS, 256], dtype), name);
        let contract = ModelContract {
            alignment: 64,
            tensors: [("q4", held[0]), ("q6", held[1])]
                .into_iter()
                .flat_map(|w| read(w).expect("a read"))
                .collect(),
            factors: Default::default(),
        };
        let told = requantized(&contract, &src).expect("told");
        assert_eq!(told, [("q6".into(), QuantScheme::GgufQ6K, Dtype::U8g64)]);
        // A bank of its own zero points that lost them is given none.
        let mut bare = contract;
        bare.tensors.retain(|t| t.zero_points.is_none());
        let left = bare.tensors.len();
        offset_zero_points(&src, &mut bare);
        assert_eq!(bare.tensors.len(), left);
    }

    fn a_bank_of_two_block_formats_is_refused_by_name() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let shape = [ROWS as i64, 256];
        let src = blocks(
            dir.path(),
            &[
                ("expert.0", shape, QuantScheme::GgufQ4_1),
                ("expert.1", shape, QuantScheme::GgufQ4_0),
            ],
        );
        let bank = Expr::concat(0, vec![Expr::src("expert.0"), Expr::src("expert.1")]);
        let w = Weight::sym("bank", [2 * ROWS, 256], Dtype::U4g32);
        let why = computed(&src, &w, bank).expect_err("one bank, two formats");
        for named in ["`expert.0`", "`expert.1`"] {
            assert!(why.to_string().contains(named), "{why}");
        }
    }

    /// Each leg's static input scale an import compares is consulted,
    /// whether they agree (the first read), differ (the largest stated) or
    /// give no values (headers alone: the first read), and a second import
    /// starts with none.
    fn every_joined_leg_s_input_scale_is_consulted() {
        let names = ["mlp.gate_proj.input_scale", "mlp.up_proj.input_scale"].map(String::from);
        let written = |dir: &std::path::Path, values: [f32; 2]| {
            let mut writer =
                ztensor::Writer::create(dir.join("model.zt")).expect("the container opens");
            for (name, value) in names.iter().zip(values) {
                writer
                    .add(
                        name.clone(),
                        vec![],
                        ztensor::Leaf::F32,
                        &value.to_le_bytes(),
                    )
                    .expect("a scalar lands");
            }
            writer.finish().expect("the container closes");
            ztensor::Source::open(dir.join("model.zt")).expect("it reads back")
        };
        let consulted = || {
            let got = super::consulted();
            assert_eq!(got, names.iter().cloned().collect(), "{got:?}");
            assert!(
                super::consulted().is_empty(),
                "taken, the next starts empty"
            );
        };

        let dir = tempfile::tempdir().expect("a scratch directory");
        let agree = written(dir.path(), [0.5, 0.5]);
        let expr = super::input_scale(&agree, &names, "mlp.gate_up").expect("they agree");
        assert_eq!(expr, Expr::src(names[0].clone()));
        consulted();

        let dir = tempfile::tempdir().expect("a scratch directory");
        let differ = written(dir.path(), [0.5, 0.75]);
        let expr = super::input_scale(&differ, &names, "mlp.gate_up").expect("they differ");
        assert!(expr.sources().is_empty(), "the largest is stated: {expr:?}");
        consulted();

        // No values to read (a checkpoint of headers alone gives none): the
        // first leg's scale stands, and each is still consulted.
        let dir = tempfile::tempdir().expect("a scratch directory");
        let headers = planes_of(
            dir.path(),
            &[("mlp.gate_proj.weight", &[8], ztensor::Leaf::F32, 4)],
        );
        let expr = super::input_scale(&headers, &names, "mlp.gate_up").expect("no values");
        assert_eq!(expr, Expr::src(names[0].clone()));
        consulted();
    }

    /// A weight declared at a scaled fp8 (its codes and its scales each a
    /// plane of its own) over a checkpoint holding its raw values is refused,
    /// naming the weight and its dtype, where it panicked before: no encoder
    /// writes one.
    fn a_scaled_fp8_weight_over_raw_values_is_refused_by_name() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = planes_of(dir.path(), &[("q", &[128, 128], ztensor::Leaf::F32, 4)]);
        for dtype in [Dtype::E4m3row, Dtype::E4m3tile128, Dtype::E4m3g128] {
            let w = Weight::sym("attn.q.w", [128, 128], dtype);
            let why = planes(&src, &w, "q").expect_err("no encoder writes a scaled fp8 weight");
            let said = why.to_string();
            for named in ["`attn.q.w`", &format!("{dtype:?}"), "no encoder writes one"] {
                assert!(said.contains(named), "`{named}` is not in: {said}");
            }
        }
    }

    /// A weight encoded at load whose contracted extent is no whole number
    /// of its blocks (48 columns of 32-code MXFP4 blocks) is refused,
    /// naming the weight and its extents, where its scales were counted by a
    /// panic before; a whole number of blocks is read.
    fn a_weight_of_no_whole_blocks_is_refused_by_name_and_extents() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = planes_of(
            dir.path(),
            &[
                ("odd", &[8, 48], ztensor::Leaf::BF16, 2),
                ("even", &[8, 64], ztensor::Leaf::BF16, 2),
            ],
        );
        let read = |name: &str, columns: u64| {
            let w = Weight::sym(name, [8, columns], Dtype::Mxfp4);
            placed_from_encode(&w, |canon| Ok(vec![copy(&src, canon, name)?]))
        };
        read("even", 64).expect("whole blocks are read");
        let why = read("odd", 48).expect_err("no whole number of blocks is read");
        let said = why.to_string();
        for named in ["`odd`", "[8, 48]", "48 along axis 1", "32-code blocks"] {
            assert!(said.contains(named), "`{named}` is not in: {said}");
        }
        let why = divided(&[8], 1, 32, "flat").expect_err("an absent axis is refused");
        assert!(why.to_string().contains("`flat`"), "{why}");
    }

    /// A release's safetensors file of `planes` (name, shape, element,
    /// bytes an element), each zeros, under `dir`.
    fn planes_of(
        dir: &std::path::Path,
        planes: &[(&str, &[u64], ztensor::Leaf, u64)],
    ) -> ztensor::Source {
        use ztensor::Leaf;
        let path = dir.join("model.safetensors");
        let mut at = 0;
        let mut entries = Vec::new();
        for (name, shape, leaf, width) in planes {
            let dtype = match *leaf {
                Leaf::BF16 => "BF16",
                Leaf::F32 => "F32",
                Leaf::E4M3 => "F8_E4M3",
                Leaf::E8M0 => "F8_E8M0",
                Leaf::I8 => "I8",
                Leaf::U8 => "U8",
                Leaf::U32 => "U32",
                other => panic!("{name}: no safetensors dtype holds {other:?}"),
            };
            let end = at + shape.iter().product::<u64>() * width;
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{end}]}}"#
            ));
            at = end;
        }
        let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.resize(file.len() + usize::try_from(at).expect("a size"), 0);
        std::fs::write(&path, file).expect("the release is written");
        checkpoint::file::snapshot::open(dir).expect("it reads back")
    }

    /// A bank of four experts cut along its experts over two tensor ranks:
    /// each rank's plane is its even block of whole experts, rank 0 experts
    /// 0 and 1, rank 1 experts 2 and 3, bytes as stored. One rank's cut is
    /// none: its bank is the stored plane.
    fn a_tensor_rank_loads_its_block_of_a_bank_cut_by_its_experts() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        let dir = tempfile::tempdir().expect("a scratch directory");
        let mut writer =
            ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
        // Expert `e`'s four bf16 values are each `e + 1` in their low byte.
        let bytes: Vec<u8> = (0..4u8).flat_map(|e| [e + 1, 0].repeat(4)).collect();
        writer
            .add("bank", vec![4, 2, 2], ztensor::Leaf::BF16, &bytes)
            .expect("the bank lands");
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(dir.path().join("model.zt")).expect("it reads back");
        // A rank's param, as the shard pass leaves it: its share of the
        // experts, cut along axis 0.
        let param = |experts: u64| crate::Param {
            name: "bank".into(),
            shape: vec![experts, 2, 2],
            shard: crate::Split::Cut {
                axis: 0,
                segments: vec![experts],
                heads: Vec::new(),
            },
            dtype: Dtype::Bf16,
            layout: poem_ir::ParamLayout::Natural,
            placement: poem_ir::ParamPlacement::Device,
            experts: None,
            format: None,
        };
        let read = |experts: u64, ranks: u32| {
            own_contract(&src, &[param(experts)], ranks, Platform::Metal)
                .expect("the bank's contract")
        };
        let contract = read(2, 2);
        assert_eq!(contract.stored_plane("bank"), None);
        assert_eq!(read(4, 1).stored_plane("bank"), Some("bank"));
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        for (rank, held) in [(0u32, [1u8, 2]), (1, [3, 4])] {
            let target = StorageTarget {
                tp_rank: rank,
                tp_size: 2,
                ..StorageTarget::default()
            };
            let plan = compile(&metadata, &contract, target).expect("it compiles");
            let mut sink = MemorySink::default();
            Execution::new(&plan, dir.path())
                .sink(&mut sink)
                .run()
                .expect("the plan executes");
            let want: Vec<u8> = held.iter().flat_map(|e| [*e, 0].repeat(4)).collect();
            assert_eq!(sink.tensors["bank"], want, "rank {rank}");
        }
    }

    /// An artifact's NVFP4 weight, dense, a bank, and a bank its ranks share,
    /// with its activations' scales stored and without: stored ones land as
    /// they are, missing ones land one, and a product that applies them is
    /// refused.
    fn an_nvfp4_artifact_stating_no_input_scales_is_read_where_none_is_applied() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};
        use checkpoint::types::{TensorDecl, TensorId};

        let artifact = |dir: &std::path::Path, shape: &[u64], stated: Option<&[f32]>| {
            let path = dir.join("model.zt");
            let mut writer = checkpoint::file::write::Writer::create(&path, &Default::default())
                .expect("the container opens");
            writer
                .group("w", ["w", "w.scales", "w.global_scales"].map(String::from))
                .expect("the weight's planes are one object");
            let (width, lead) = shape.split_last().expect("a weight has rows");
            let rows: u64 = lead.iter().product();
            let mut add = |name: &str, shape: &[u64], encoding: Encoding, bytes: &[u8]| {
                let decl = TensorDecl {
                    id: TensorId(0),
                    name: name.to_string(),
                    shape: shape.iter().map(|&d| d as i64).collect(),
                    encoding,
                    alignment: 1,
                    visibility: Default::default(),
                };
                writer.add_tensor(&decl, bytes).expect("a plane lands");
            };
            let f32s = |values: &[f32]| -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let whole = Weight::sym("w", shape.iter().copied(), Dtype::Nvfp4);
            let codes = vec![0x21; (rows * width / 2) as usize];
            add("w", shape, super::grouped(&whole), &codes);
            let blocks = [lead, &[width / 16]].concat();
            let scales = vec![0x38; (rows * width / 16) as usize];
            add("w.scales", &blocks, super::encoding(Dtype::E4m3), &scales);
            let f32_raw = super::encoding(Dtype::F32);
            let gains = f32s(&vec![0.5; rows as usize]);
            add("w.global_scales", lead, f32_raw.clone(), &gains);
            if let Some(stated) = stated {
                add(
                    "w.input_scales",
                    &lead[..lead.len() - 1],
                    f32_raw,
                    &f32s(stated),
                );
            }
            writer.finish().expect("the container closes");
            ztensor::Source::open(&path).expect("it reads back")
        };
        // A rank's plane of `stored`, an experts' axis cut among `tp` of them.
        let landed = |stored: &[u64], stated: Option<&[f32]>, act, tp: u32| {
            let dir = tempfile::tempdir().expect("a scratch directory");
            let src = artifact(dir.path(), stored, stated);
            let mut shape = stored.to_vec();
            shape[0] /= u64::from(tp);
            let shard = match tp {
                1 => crate::Split::Replicated,
                _ => crate::Split::Cut {
                    axis: 0,
                    segments: vec![shape[0]],
                    heads: Vec::new(),
                },
            };
            let weight = Weight {
                act,
                ..Weight::of_plane(&crate::Param {
                    name: "w".into(),
                    shape,
                    shard,
                    dtype: Dtype::Nvfp4,
                    layout: poem_ir::ParamLayout::Natural,
                    placement: poem_ir::ParamPlacement::Device,
                    experts: None,
                    format: None,
                })
            };
            let mut own = super::Builder::new(&src, tp, Platform::Cuda);
            own.read_own(&weight).map_err(|why| why.to_string())?;
            let contract = own.build().expect("a contract");
            let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
            let ranks = (0..tp).map(|tp_rank| {
                let target = StorageTarget {
                    tp_rank,
                    tp_size: tp,
                    ..StorageTarget::default()
                };
                let plan = compile(&metadata, &contract, target).expect("it compiles");
                let mut sink = MemorySink::default();
                Execution::new(&plan, dir.path())
                    .sink(&mut sink)
                    .run()
                    .expect("the plan executes");
                let (scales, _) = sink.tensors["w.input_scales"].as_chunks::<4>();
                scales
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect::<Vec<_>>()
            });
            Ok::<_, String>(ranks.collect::<Vec<_>>().concat())
        };
        let acted = Some(poem_ir::ActQuant::Nvfp4);
        let (dense, bank) = ([4, 64], [4, 4, 64]);
        let experts = [0.25f32, 0.5, 0.75, 1.25];
        let cases = [
            (&dense[..], 1, &[0.75][..]),
            (&bank, 1, &experts),
            (&bank, 2, &experts),
        ];
        for (shape, tp, stated) in cases {
            for act in [None, acted] {
                let read = landed(shape, Some(stated), act, tp);
                assert_eq!(read, Ok(stated.to_vec()), "{shape:?} over {tp}, {act:?}");
            }
            let units = Ok(vec![1.0; stated.len()]);
            assert_eq!(landed(shape, None, None, tp), units, "{shape:?} over {tp}");
            let why = landed(shape, None, acted, tp).expect_err("its activations have no scale");
            assert!(why.contains("`w.input_scales`"), "{why}");
        }

        // Legs joined into one weight, neither stating a scale: the joined
        // one's is their one. A leg stating its own is no match for it.
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = artifact(dir.path(), &dense, None);
        let codes = super::grouped(&Weight::sym("w", dense, Dtype::Nvfp4));
        let unit = constant("w", &[1.0], Vec::new(), DType::F32).expect("a constant");
        let joined = |second: Expr| {
            let leg = |name: &str, scale: Expr| {
                let f32_raw = super::encoding(Dtype::F32);
                [
                    TensorContract::new(name, Expr::src(name), vec![4, 64], codes.clone()),
                    TensorContract::new(format!("{name}.input_scales"), scale, vec![], f32_raw),
                ]
            };
            let mut contract = checkpoint::contract::ModelContract {
                alignment: 1,
                tensors: [leg("q", unit.clone()), leg("k", second)].concat(),
                factors: Default::default(),
            };
            let join = crate::Join {
                name: "qk".into(),
                legs: vec!["q".into(), "k".into()],
                axis: 0,
            };
            super::join_read(&src, &mut contract, &join)?;
            let mut tensors = contract.tensors.into_iter();
            let scale = tensors.find(|t| t.name == "qk.input_scales");
            Ok::<_, String>(scale.expect("the joined weight has a scale").expr)
        };
        assert_eq!(joined(unit.clone()), Ok(unit.clone()));
        joined(Expr::src("k.input_scales")).expect_err("one leg states a scale, one none");
    }

    /// Legs a load joins, stored in codes of two kinds and each widened (a GGUF
    /// at Q2_K keeps its value projections in Q3_K), land at their own values.
    #[test]
    fn legs_in_codes_of_two_kinds_are_joined_at_their_values() {
        use checkpoint::executor::{Execution, walk::decode_gguf_block_into};
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let (mut held, mut tensors) = (Vec::new(), Vec::new());
        let kinds = [QuantScheme::GgufQ2K, QuantScheme::GgufQ3K];
        for (leg, kind, scheme) in [("q", "q2_k", kinds[0]), ("v", "q3_k", kinds[1])] {
            let row = ztensor::vocab::gguf::row_of(kind).expect("a block");
            let mut block = vec![0x55; row.block_bytes as usize - 4];
            block.extend([0, 0x38, 0, 0x3c]);
            let mut values = [0.0; 256];
            decode_gguf_block_into(scheme, &block, &mut values);
            let bf16 = checkpoint::types::DType::Bf16;
            let values = checkpoint::codec::cast::encode_values(&values.map(f64::from), bf16);
            held.push(values.expect("bf16 values"));
            let sizes = [("elems_per_block", 256), ("block_bytes", row.block_bytes)];
            let object = writer.object(leg, |o| {
                (o.shape(vec![1, 256]).layout(row.layout_id()))
                    .attributes(ztensor::format::cbor::map(sizes))
                    .term(row.term().expect("its type"))
                    .bytes(&block)
            });
            object.expect("a block lands");
            let bf16 = encoding(Dtype::Bf16);
            let read = Expr::src(leg).cast(bf16.clone());
            tensors.push(TensorContract::new(leg, read, vec![1, 256], bf16));
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let (alignment, factors) = (1, Default::default());
        let mut contract = ModelContract {
            alignment,
            tensors,
            factors,
        };
        let join = crate::Join {
            name: "qv".into(),
            legs: vec!["q".into(), "v".into()],
            axis: 0,
        };
        join_read(&src, &mut contract, &join).expect("they join");
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        let plan = checkpoint::plan::compile(&metadata, &contract, Default::default());
        let plan = plan.expect("the join has a plan");
        let landed = Execution::new(&plan, dir.path()).run().expect("it lands");
        assert_eq!(landed.tensors["qv"], held.concat());
    }

    /// A bank of four experts over two ranks of three slots: rank 1 holds
    /// experts 3, 0 and 1 (the placement wraps), bytes as stored.
    fn an_expert_rank_loads_its_slots_of_a_bank() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        let dir = tempfile::tempdir().expect("a scratch directory");
        let mut writer =
            ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
        // Expert `e`'s four bf16 values are each `e + 1` in their low byte.
        let bytes: Vec<u8> = (0..4u8).flat_map(|e| [e + 1, 0].repeat(4)).collect();
        writer
            .add("bank", vec![4, 2, 2], ztensor::Leaf::BF16, &bytes)
            .expect("the bank lands");
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(dir.path().join("model.zt")).expect("it reads back");
        let param = crate::Param {
            name: "bank".into(),
            shape: vec![3, 2, 2],
            shard: crate::Split::Replicated,
            dtype: Dtype::Bf16,
            layout: poem_ir::ParamLayout::Natural,
            placement: poem_ir::ParamPlacement::Device,
            experts: Some(poem_ir::ExpertSlots {
                layer: 0,
                ep: 2,
                experts: 4,
                slots: 3,
            }),
            format: None,
        };
        let contract =
            own_contract(&src, &[param], 1, Platform::Cuda).expect("the bank's contract");
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        for (rank, held) in [(0u32, [1u8, 2, 3]), (1, [4, 1, 2])] {
            let target = StorageTarget {
                ep_rank: rank,
                ..StorageTarget::default()
            };
            let plan = compile(&metadata, &contract, target).expect("it compiles");
            let mut sink = MemorySink::default();
            Execution::new(&plan, dir.path())
                .sink(&mut sink)
                .run()
                .expect("the plan executes");
            let want: Vec<u8> = held.iter().flat_map(|e| [*e, 0].repeat(4)).collect();
            assert_eq!(sink.tensors["bank"], want, "rank {rank}");
        }
    }

    fn fp8_legs_land_their_codes_and_block_exponents_as_stored() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        const LEG: u64 = 128;
        const WIDTH: u64 = 256;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let mut writer =
            ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
        for (leg, fill) in [("w1", 1u8), ("w3", 2)] {
            writer
                .add(
                    format!("ffn.{leg}.scale"),
                    vec![1, 2],
                    ztensor::Leaf::E8M0,
                    &[120 + fill, 124 + fill],
                )
                .expect("exponents land");
            writer
                .add(
                    format!("ffn.{leg}.weight"),
                    vec![LEG, WIDTH],
                    ztensor::Leaf::E4M3,
                    &vec![fill; (LEG * WIDTH) as usize],
                )
                .expect("codes land");
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(dir.path().join("model.zt")).expect("it reads back");

        let w = Weight::sym("gate_up", [2 * LEG, WIDTH], Dtype::Fp8b128).packed([LEG, LEG]);
        let parts = ["ffn.w1.weight", "ffn.w3.weight"].map(String::from);
        let read = layout::as_released(
            &["ffn.w1.weight", "ffn.w3.weight"],
            Scheme::Fp8,
            false,
            || planes_fused(&src, &w, parts),
        )
        .expect("the legs read as one fp8b128 weight");
        let names: Vec<&str> = read.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["gate_up", "gate_up.scales"]);
        let contract = ModelContract {
            alignment: ALIGNMENT,
            tensors: read,
            factors: Default::default(),
        };
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        let plan = compile(&metadata, &contract, StorageTarget::default()).expect("it compiles");
        let mut sink = MemorySink::default();
        Execution::new(&plan, dir.path())
            .sink(&mut sink)
            .run()
            .expect("the plan executes");
        let codes = &sink.tensors["gate_up"];
        let half = (LEG * WIDTH) as usize;
        assert_eq!(codes.len(), 2 * half);
        assert!(codes[..half].iter().all(|b| *b == 1) && codes[half..].iter().all(|b| *b == 2));
        assert_eq!(sink.tensors["gate_up.scales"], [121, 125, 122, 126]);

        let short = Weight::sym("gate_up", [2 * LEG, 2 * WIDTH], Dtype::Fp8b128).packed([LEG, LEG]);
        let parts = ["ffn.w1.weight", "ffn.w3.weight"].map(String::from);
        let why = layout::as_released(
            &["ffn.w1.weight", "ffn.w3.weight"],
            Scheme::Fp8,
            false,
            || planes_fused(&src, &short, parts),
        )
        .expect_err("legs narrower than the declared weight are refused");
        assert!(!why.to_string().contains("states no layout"), "{why}");
    }

    fn nvfp4_legs_land_their_codes_scales_and_a_tensor_scale_a_row() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        const LEG: u64 = 4;
        const WIDTH: u64 = 64;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let mut writer =
            ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
        let legs = [("gate", 0.5f32, 0.25f32, 1u8), ("up", 2.0, 0.75, 2)];
        for (leg, tensor, input, fill) in legs {
            let at = |plane: &str| format!("mlp.{leg}_proj.{plane}");
            writer
                .add(
                    at("input_scale"),
                    vec![],
                    ztensor::Leaf::F32,
                    &input.to_le_bytes(),
                )
                .expect("a scalar lands");
            writer
                .add(
                    at("weight"),
                    vec![LEG, WIDTH / 2],
                    ztensor::Leaf::U8,
                    &vec![fill; (LEG * WIDTH / 2) as usize],
                )
                .expect("codes land");
            writer
                .add(
                    at("weight_scale"),
                    vec![LEG, WIDTH / 16],
                    ztensor::Leaf::E4M3,
                    &vec![0x38 + fill; (LEG * WIDTH / 16) as usize],
                )
                .expect("scales land");
            writer
                .add(
                    at("weight_scale_2"),
                    vec![],
                    ztensor::Leaf::F32,
                    &tensor.to_le_bytes(),
                )
                .expect("a scalar lands");
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(dir.path().join("model.zt")).expect("it reads back");

        let w = Weight::sym("proj", [2 * LEG, WIDTH], Dtype::Nvfp4).packed([LEG, LEG]);
        let parts = ["mlp.gate_proj.weight", "mlp.up_proj.weight"].map(String::from);
        let read = layout::as_released(
            &["mlp.gate_proj.weight", "mlp.up_proj.weight"],
            Scheme::Nvfp4,
            false,
            || planes_fused(&src, &w, parts),
        )
        .expect("the legs read as one nvfp4 weight");
        let names: Vec<&str> = read.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "proj",
                "proj.scales",
                "proj.global_scales",
                "proj.input_scales"
            ]
        );
        assert_eq!(
            read[1].scales.as_ref().map(|s| s.form),
            Some(ScaleForm::E4m3TensorScaled)
        );
        assert_eq!(read[2].zero_points.as_deref(), Some("proj"));

        let contract = ModelContract {
            alignment: ALIGNMENT,
            tensors: read,
            factors: Default::default(),
        };
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        let plan = compile(&metadata, &contract, StorageTarget::default()).expect("it compiles");
        let attached = &plan.attachments[0];
        assert_eq!(attached.scale_form, ScaleForm::E4m3TensorScaled);
        assert!(
            attached.zero_point_tensor.is_some(),
            "the tensor scales ride as the codes' second companion"
        );
        let mut sink = MemorySink::default();
        Execution::new(&plan, dir.path())
            .sink(&mut sink)
            .run()
            .expect("the plan executes");
        let f32s = |name: &str| -> Vec<f32> {
            sink.tensors[name]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let rows = |value: f32| vec![value; LEG as usize];
        assert_eq!(f32s("proj.global_scales"), [rows(0.5), rows(2.0)].concat());
        assert_eq!(
            f32s("proj.input_scales"),
            [0.75],
            "the larger of the legs' input scales"
        );
        let codes = &sink.tensors["proj"];
        let half = (LEG * WIDTH / 2) as usize;
        assert!(codes[..half].iter().all(|b| *b == 1) && codes[half..].iter().all(|b| *b == 2));
        let scales = &sink.tensors["proj.scales"];
        assert_eq!(scales.len(), (2 * LEG * WIDTH / 16) as usize);
        assert_eq!((scales[0], scales[scales.len() - 1]), (0x39, 0x3a));
    }

    /// A container of GGUF blocks, `(name, [rows, cols], scheme)`.
    fn blocks(dir: &std::path::Path, tensors: &[(&str, [i64; 2], QuantScheme)]) -> ztensor::Source {
        use checkpoint::types::{TensorDecl, TensorId};
        let path = dir.join("blocks.zt");
        let mut writer = checkpoint::file::write::Writer::create(&path, &Default::default())
            .expect("the container opens");
        for (name, shape, scheme) in tensors {
            let decl = TensorDecl {
                id: TensorId(0),
                name: name.to_string(),
                shape: shape.to_vec(),
                encoding: Encoding::Quant(QuantSpec {
                    scheme: *scheme,
                    logical_dtype: DType::Bf16,
                    bits_per_element: 0,
                    group_size: 0,
                    channel_axis: None,
                }),
                alignment: 64,
                visibility: Visibility::default(),
            };
            let block = match scheme {
                QuantScheme::GgufQ4K | QuantScheme::GgufQ4_0 => 144,
                QuantScheme::GgufQ4_1 => 160,
                QuantScheme::GgufQ8_0 => 272,
                _ => 210,
            };
            let bytes: Vec<u8> = (0..(shape[0] * shape[1] / 256) as usize * block)
                .map(|i| (i * 89 % 251) as u8)
                .collect();
            writer.add_tensor(&decl, &bytes).expect("the blocks land");
        }
        writer.finish().expect("the container closes");
        ztensor::Source::open(&path).expect("it reads back")
    }

    /// A GGUF may tile the GDN v-heads; un-tiling `out_proj`
    /// gathers 128-wide column spans, which cut a K-quant's 256-wide blocks,
    /// and its legs are of two schemes.
    fn a_gather_over_k_quants_computes_over_their_decoded_values() {
        const COLS: u64 = 256;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let shape = [ROWS as i64, COLS as i64];
        let src = blocks(
            dir.path(),
            &[
                ("q4", shape, QuantScheme::GgufQ4K),
                ("q6", shape, QuantScheme::GgufQ6K),
            ],
        );
        let halves: Vec<i64> = (128..256).chain(0..128).collect();
        let expr = Expr::concat(
            0,
            vec![
                Expr::src("q6").gather(1, halves.clone()),
                Expr::src("q4").gather(1, halves),
            ],
        );
        let w = Weight::sym("out_proj", [2 * ROWS, COLS], Dtype::U4g64);
        let landed = computed(&src, &w, expr.clone()).expect("the blocks are read as values");
        let names: Vec<&str> = landed.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "out_proj.block0",
                "out_proj.block1",
                "out_proj.gathered0",
                "out_proj.gathered1",
                "out_proj.values",
                "out_proj"
            ],
            "each leg decodes once and is gathered as its own tensor"
        );
        assert!(
            matches!(&landed[5].expr, Expr::Cast { src, .. } if **src == Expr::out("out_proj.values")),
            "the values are encoded once: {:?}",
            landed[5].expr
        );
        let metadata = checkpoint::file::read::parse_metadata(&dir.path().join("blocks.zt"))
            .expect("the container's metadata reads");
        let contract = ModelContract {
            alignment: 64,
            tensors: landed,
            factors: Default::default(),
        };
        let target = checkpoint::plan::StorageTarget {
            tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
            ..Default::default()
        };
        let plan = checkpoint::plan::compile(&metadata, &contract, target)
            .expect("a gather over a decoded leg lands");
        assert!(
            plan.instrs.iter().any(|i| matches!(
                i,
                checkpoint::plan::StorageInstr::TileMap {
                    kind: checkpoint::plan::TileMapKind::Gather,
                    ..
                }
            )),
            "the column gather runs over the decoded buffer"
        );
        assert!(
            declare(&src, &w, expr).is_err(),
            "read as stored, two schemes are not one weight's representation"
        );
    }

    /// Eight-bit MLX codes under a scale and a bias a 128 columns are held as
    /// they lie, each factor over two groups of 64: every code, under factors
    /// of a release's own, decodes to the bytes it does of the release's groups.
    #[test]
    fn eight_bit_codes_in_groups_of_128_are_held_in_two_of_64() {
        use checkpoint::executor::{Execution, sink::MemorySink};
        let bytes = |of: &[u16]| of.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        // Every code under each pair of Qwen3-0.6B-MLX-8bit's first factors.
        let codes: Vec<u8> = (0..4u32).flat_map(|_| 0..=255u8).collect();
        let scales = [
            0xba32u16, 0x3a37, 0x3a32, 0x39d0, 0xb9d2, 0xba31, 0xba2a, 0xb9fa,
        ];
        let biases = [
            0x3dd3u16, 0xbdc4, 0xbdea, 0xbd56, 0x3d8d, 0x3dbd, 0x3ddc, 0x3d84,
        ];
        let landed = |group: u64, scales: &[u16], biases: &[u16], w: Weight| {
            let dir = tempfile::tempdir().expect("a scratch directory");
            let path = dir.path().join("model.zt");
            let mut writer = ztensor::Writer::create(&path).expect("the container opens");
            for (plane, last, leaf, held) in [
                ("biases", 512 / group, ztensor::Leaf::BF16, bytes(biases)),
                ("scales", 512 / group, ztensor::Leaf::BF16, bytes(scales)),
                ("weight", 128, ztensor::Leaf::U32, codes.clone()),
            ] {
                (writer.add(format!("t.{plane}").as_str(), vec![2, last], leaf, &held))
                    .expect(plane);
            }
            writer.finish().expect("the container closes");
            let src = ztensor::Source::open(&path).expect("it opens");
            let layout = layout::Layout {
                scheme: Scheme::Affine,
                dtype: w.dtype,
                planes: [Plane::Scales, Plane::Biases]
                    .into_iter()
                    .zip(["t.scales".to_string(), "t.biases".to_string()])
                    .collect(),
            };
            let layouts = [("t.weight".to_string(), layout)].into();
            let tensors = layout::stating(layouts, || planes(&src, &w, "t.weight".to_string()));
            let contract = ModelContract {
                alignment: 64,
                tensors: tensors.expect("it is read"),
                factors: Default::default(),
            };
            let target = checkpoint::plan::StorageTarget {
                tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
                ..Default::default()
            };
            let metadata = checkpoint::file::read::parse_metadata(&path).expect("it parses");
            let plan = checkpoint::plan::compile(&metadata, &contract, target).expect("a plan");
            let mut sink = MemorySink::default();
            (Execution::new(&plan, dir.path()).sink(&mut sink).run()).expect("it executes");
            sink.tensors
        };
        let held = landed(
            128,
            &scales,
            &biases,
            Weight::sym("w", [2, 512], Dtype::U8g64),
        );
        let twice = |of: [u16; 8]| of.iter().flat_map(|v| [*v, *v]).collect::<Vec<u16>>();
        assert_eq!(held["w"], codes);
        assert_eq!(held["w.scales"], bytes(&twice(scales)));
        assert_eq!(held["w.biases"], bytes(&twice(biases)));
        let bf16 = || Weight::sym("w", [2, 512], Dtype::Bf16);
        assert_eq!(
            landed(64, &twice(scales), &twice(biases), bf16())["w"],
            landed(128, &scales, &biases, bf16())["w"]
        );
    }

    /// MLX's five-bit codes land at `u8g64` as they are, a byte each beside
    /// the scales and biases they are stored with: an expert a tensor, or a
    /// projection of its own.
    #[test]
    fn five_bit_mlx_codes_land_a_byte_each_as_they_are() {
        use checkpoint::executor::{Execution, sink::MemorySink};
        let code = |leg: usize, at: usize| ((at * 7 + leg * 11) % 32) as u8;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let mut layouts = std::collections::BTreeMap::new();
        for leg in 0..2 {
            // Two rows of 64 codes, ten words each, low bits first.
            let mut words = vec![0u8; 2 * 40];
            for at in 0..128 {
                let bit = at * 5;
                let held = u16::from(code(leg, at)) << (bit % 8);
                words[bit / 8] |= held as u8;
                if bit / 8 + 1 < words.len() {
                    words[bit / 8 + 1] |= (held >> 8) as u8;
                }
            }
            let [scales, biases] = [0x3c00u16, 0xbf80].map(|v| {
                let rows = [v, v + leg as u16 + 1];
                rows.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
            });
            let stem = format!("e{leg}");
            for (plane, shape, leaf, bytes) in [
                ("biases", [2u64, 1], ztensor::Leaf::BF16, &biases),
                ("scales", [2, 1], ztensor::Leaf::BF16, &scales),
                ("weight", [2, 10], ztensor::Leaf::U32, &words),
            ] {
                let name = format!("{stem}.{plane}");
                let shape = shape.to_vec();
                writer.add(name.as_str(), shape, leaf, bytes).expect(plane);
            }
            layouts.insert(
                format!("{stem}.weight"),
                layout::Layout {
                    scheme: Scheme::Affine,
                    dtype: Dtype::U8g64,
                    planes: [
                        (Plane::Scales, format!("{stem}.scales")),
                        (Plane::Biases, format!("{stem}.biases")),
                    ]
                    .into(),
                },
            );
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it opens");
        let metadata = checkpoint::file::read::parse_metadata(&path).expect("its metadata reads");
        let part = |leg: usize| format!("e{leg}.weight");
        let bank = Weight::sym("bank", [2, 2, 64], Dtype::U8g64);
        let one = Weight::sym("one", [2, 64], Dtype::U8g64);
        let tensors = layout::stating(layouts, || {
            let mut read = affine_stacked(&src, &bank, vec![vec![part(0)], vec![part(1)]])?;
            read.extend(affine_planes(&src, &one, vec![part(1)])?);
            Ok::<_, Error>(read)
        })
        .expect("both are read");
        let contract = ModelContract {
            alignment: 64,
            tensors,
            factors: Default::default(),
        };
        let target = checkpoint::plan::StorageTarget {
            tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
            ..Default::default()
        };
        let plan = checkpoint::plan::compile(&metadata, &contract, target).expect("a plan");
        let mut sink = MemorySink::default();
        (Execution::new(&plan, dir.path()).sink(&mut sink).run()).expect("it executes");
        let codes = |leg: usize| (0..128).map(move |at| code(leg, at));
        assert_eq!(
            sink.tensors["bank"],
            codes(0).chain(codes(1)).collect::<Vec<u8>>()
        );
        assert_eq!(sink.tensors["one"], codes(1).collect::<Vec<u8>>());
        let rows = |v: u16| [v, v + 1, v, v + 2].map(u16::to_le_bytes).concat();
        assert_eq!(sink.tensors["bank.scales"], rows(0x3c00));
        assert_eq!(sink.tensors["bank.biases"], rows(0xbf80));
    }
}
