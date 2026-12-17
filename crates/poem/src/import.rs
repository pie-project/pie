pub mod format;
mod int4;

use crate::{Dtype, Platform, Split, Weight};
use checkpoint::contract::{
    BiasBy, Expr, ModelContract, ScaleFactor, Scales, TensorContract, TensorType,
};
use checkpoint::types::{
    Axis, DType, Encoding, QuantGranularity, QuantScheme, QuantSpec, RepackLayout, ScaleForm,
    TILED_BAND,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Missing(String),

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
            Self::Illegible { name, detail } => write!(
                f,
                "`{name}`: this checkpoint is stated in terms no reader here \
                 can name ({detail})"
            ),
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
    /// words, the scales and the biases, a range that keeps whole groups.
    pub fn read_columns(
        &mut self,
        w: &Weight,
        from: impl Into<String>,
        start: i64,
        len: i64,
    ) -> Result<(), Error> {
        let w = &self.laid(w);
        let from = from.into();
        if recorded(|| format!("read_columns {w:?} {from:?} {start} {len}")) {
            return Ok(());
        }
        self.whole_checkpoint(w)?;
        if !stored_mlx_codes(self.src, &from)? || matches!(encoding(w.dtype), Encoding::Raw(_)) {
            let axis = column_axis(self.src, &from)?;
            let read = computed(self.src, w, Expr::src(from).slice(axis, start, len))?;
            self.tensors.extend(read);
            return Ok(());
        }
        let read = affine_columns(self.src, w, &from, start, len)?;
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
        let stem = from
            .strip_suffix(".weight")
            .expect("MLX codes are named `.weight`");
        let mut folded = Vec::new();
        let mut renamed = std::collections::BTreeMap::new();
        for stored in [crate::scales_name(stem), crate::biases_name(stem)] {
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
        let w = &self.laid(w);
        if recorded(|| format!("read_own {w:?}")) {
            return Ok(());
        }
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

    #[must_use]
    pub fn build(self) -> ModelContract {
        ModelContract {
            alignment: ALIGNMENT,
            tensors: self.tensors,
            groups: Vec::new(),
        }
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

/// Returns `true` when `src` holds a pre-plane-rename counterpart for `missing`
/// (e.g. `layers.0.attn_norm` instead of `layers.0.attn_norm.w`), indicating
/// an artifact imported with an older package layout.
#[must_use]
pub fn is_older_layout_plane(src: &ztensor::Source, missing: &str) -> bool {
    if let Some((stem, leaf)) = missing.rsplit_once('.')
        && matches!(leaf, "w" | "b")
        && src.get(stem).is_some()
    {
        return true;
    }
    const OLD_PLANES: &[&str] = &[
        "layers.0.attn_norm",
        "layers.0.mixer_norm",
        "layers.0.ffn_norm",
        "layers.0.mlp_norm",
        "final_norm",
        "norm",
    ];
    OLD_PLANES.iter().any(|old| src.get(old).is_some())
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
    Ok(b.build())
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
        // A plane of no axis (a static input scale) is one for the product:
        // the first leg's, the others the same value.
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
        // Quantized legs are joined before quantizing, so the joined weight's scales are the loader's.
        fn quantized(t: &TensorContract) -> Option<(&Expr, &checkpoint::types::Encoding)> {
            match &t.expr {
                Expr::Cast { src, to, chunks: 0 } if t.scales.is_none() => Some((&**src, to)),
                _ => None,
            }
        }
        let cast = legs
            .iter()
            .map(|t| quantized(t))
            .collect::<Option<Vec<(&Expr, &checkpoint::types::Encoding)>>>()
            .filter(|casts| plane.is_empty() && casts.iter().all(|(_, to)| *to == casts[0].1));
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
            composite_axis: None,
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
        | Dtype::U4g32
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
        Dtype::U4g32 | Dtype::U2g32 => 32,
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
}

#[must_use]
fn claim(w: &Weight, tp: u32) -> Claim {
    let (encoding, scales) = match w.dtype {
        Dtype::Mxfp4
        | Dtype::Nvfp4
        | Dtype::E4m3tensor
        | Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U4g32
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
    } = claim;
    let stored = stored_encoding(src, &name)?;
    let read = padded(
        &name,
        bands.as_ref(),
        &shape,
        stored_shape(src, &name).as_deref(),
        &stored,
    );
    let expr = ladder(&name, read, &stored, &encoding)?;
    tensors.push(match &encoding {
        Encoding::Raw(_) => {
            TensorContract::new(name.clone(), expr, shape.clone(), encoding.clone())
        }
        Encoding::Quant(_) => TensorContract::inferred(name.clone(), expr, encoding.clone()),
    });
    match (&stored, scales) {
        (Encoding::Quant(_), Some(pairing)) => {
            tensors.extend(interned(src, &name, &shape, bands, pairing)?);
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
fn declare(src: &ztensor::Source, w: &Weight, expr: Expr) -> Result<TensorContract, Error> {
    let want = match encoding(w.dtype) {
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
    let want = encoding(w.dtype);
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
        let Some(tensor) = src.get(part) else {
            return Err(Error::Missing(part.clone()));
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
        let mut read = affine_decoded(src, &leg, part.clone())?;
        if let Some(landed) = read.pop() {
            read.push(landed.internal());
        }
        tensors.extend(read);
        legs.push(Expr::out(leg.name));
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

fn stored_raw(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    Ok(matches!(
        stored_encoding(src, name)?,
        Encoding::Raw(DType::Bf16 | DType::F16 | DType::F32)
    ))
}

/// Whether `name` holds e4m3 codes beside the block exponents (or factors)
/// a cast straight from it reads them through: DeepSeek's `{stem}.scale`
/// (e8m0), a `{name}_scale_inv` beside, or compressed-tensors' block factors
/// at `{stem}.weight_scale`.
fn stored_fp8_scaled(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    if stored_encoding(src, name)? != Encoding::Raw(DType::E4m3) {
        return Ok(false);
    }
    let inv = src.get(&format!("{name}_scale_inv")).is_some_and(|_| {
        stored_encoding(src, &format!("{name}_scale_inv")).ok() != Some(Encoding::Raw(DType::U8))
    });
    let scale = name.strip_suffix(".weight").is_some_and(|stem| {
        stored_encoding(src, &format!("{stem}.scale")).ok() == Some(Encoding::Raw(DType::E8m0))
            || holds_block_factors(src, name, &format!("{stem}.weight_scale"))
    });
    Ok(inv || scale)
}

/// Whether `scale` holds one plain factor a 128x128 block of the codes
/// `name` (compressed-tensors' block FP8), more than the one of a tensor
/// scaled whole.
fn holds_block_factors(src: &ztensor::Source, name: &str, scale: &str) -> bool {
    let (Some(codes), Some(held)) = (stored_shape(src, name), stored_shape(src, scale)) else {
        return false;
    };
    let plain = matches!(
        stored_encoding(src, scale),
        Ok(Encoding::Raw(DType::Bf16 | DType::F32))
    );
    let blocks: Vec<i64> = codes.iter().map(|n| (n + 127) / 128).collect();
    plain && codes.len() == 2 && held == blocks && held.iter().product::<i64>() > 1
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
    if !blocks || !matches!(want, Encoding::Quant(_)) {
        let mut out = Vec::new();
        let mut contract = declare(src, w, expr)?;
        contract.expr = hoist_repacks(w, &contract.encoding, contract.expr, &mut out);
        out.push(contract);
        return Ok(out);
    }
    reencoded_from_block(src, w, expr)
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
    if w.dtype.fp8_blocks().is_some() || exponents_beside(src, w, std::slice::from_ref(&from)) {
        return fp8_block_planes(src, w, vec![from]);
    }
    if stored_raw(src, &from)? {
        if placed_road_covers(w) {
            return placed_from_encode(w, |canon| Ok(vec![copy(src, canon, from)?]));
        }
        placed_wants_its_own_order(w, "a raw plane")?;
        return Ok(vec![copy(src, w, from)?]);
    }
    if stored_block(src, &from)? && matches!(encoding(w.dtype), Encoding::Quant(_)) {
        // Native pass-through: the file already holds this exact self-contained
        // scheme (e.g. a PTQ1_0 ternary block served as-is). Keep the raw block
        // bytes — no decode to fp, no re-encode. `ladder` copies the source expr
        // through unchanged because stored == want.
        if stored_encoding(src, &from)? == encoding(w.dtype) {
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
    if w.dtype.fp8_blocks().is_some() || exponents_beside(src, w, &parts) {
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
        let want = encoding(w.dtype);
        if parts.iter().try_fold(true, |all, part| {
            Ok::<bool, Error>(all && stored_encoding(src, part)? == want)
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
    if parts.len() == 1
        && let Some((bits, group)) = mlx_unnamed(src, w, &parts[0])?
    {
        return unnamed_decoded(src, w, &parts[0], bits, group);
    }
    if parts.len() > 1
        && parts.iter().try_fold(false, |any, part| {
            Ok::<bool, Error>(any || mlx_unnamed(src, w, part)?.is_some())
        })?
    {
        return affine_legs(src, w, &parts);
    }
    let stored = stored_affine(src, w, &parts[0], axis)?;
    if stored != w.dtype {
        return affine_reencoded(src, w, parts, axis, stored);
    }
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        let stem = part
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{part}` holds MLX affine codes, whose scales and biases \
                     are named beside a `.weight`, and it does not end in one"
                ),
            })?;
        let unpacked = unpacked_extents(src, w, part)?;
        legs.push(unpacked.clone());
        codes.push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(w))));
        scales.push(crate::scales_name(stem));
        biases.push(crate::biases_name(stem));
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let pairing = scaling(w);
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    Ok(vec![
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
    ])
}

fn column_axis(src: &ztensor::Source, name: &str) -> Result<u8, Error> {
    let Some(tensor) = src.get(name) else {
        return Err(Error::Missing(name.to_string()));
    };
    Ok(u8::try_from(tensor.shape().len().saturating_sub(1)).expect("a rank inside u8"))
}

/// Columns `start .. start + len` of the MLX affine bank `from`, read as
/// `w`'s planes: its words, scales and biases each sliced over the columns.
fn affine_columns(
    src: &ztensor::Source,
    w: &Weight,
    from: &str,
    start: i64,
    len: i64,
) -> Result<Vec<TensorContract>, Error> {
    let refuse = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    if !matches!(
        w.dtype,
        Dtype::U4g64 | Dtype::U8g64 | Dtype::U4g32 | Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128
    ) {
        return Err(refuse(format!(
            "`{from}` holds MLX affine codes and this model reads its columns as {:?}, \
             which is not an affine bank",
            w.dtype
        )));
    }
    let stem = from
        .strip_suffix(".weight")
        .expect("MLX codes are named `.weight`");
    let (scales, biases) = (crate::scales_name(stem), crate::biases_name(stem));
    let per_word = word_codes(w.dtype);
    let group = i64::from(group_of(w.dtype));
    let codes = unpacked_extents(src, w, from)?;
    let groups = src
        .get(&scales)
        .and_then(|t| t.shape().last().copied())
        .map(|n| i64::try_from(n).expect("an extent inside i64"));
    let columns = *codes.last().expect("a bank has a contracted axis");
    if groups.map(|g| g * group) != Some(columns) {
        return Err(refuse(format!(
            "`{from}` holds {columns} columns of codes against {groups:?} groups in \
             `{scales}`, which is not one group of {group} per scale: it is stored \
             at another width or grouping than {:?}",
            w.dtype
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
    let pairing = scaling(w);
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
    Ok(vec![
        TensorContract::new(
            sliced.clone(),
            Expr::src(from.to_string()).slice(axis, start / per_word, len / per_word),
            words,
            Encoding::Raw(DType::U32),
        )
        .internal(),
        TensorContract::inferred(
            w.name.clone(),
            Expr::out(sliced).transmute(TensorType::new(shape.clone(), grouped(w))),
            grouped(w),
        ),
        factor(crate::scales_name(&w.name), &scales)?.scaling(pairing),
        factor(crate::biases_name(&w.name), &biases)?.offsetting(w.name.clone()),
    ])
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
    let stem = from
        .strip_suffix(".weight")
        .expect("MLX codes are named `.weight`");
    let (scales, biases) = (crate::scales_name(stem), crate::biases_name(stem));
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
    let stored_name = format!("{}.stored", w.name);
    let stored_scales = format!("{stored_name}.scales");
    let stored_biases = format!("{stored_name}.biases");
    let scaled = format!("{stored_name}.scaled");
    let values = format!("{stored_name}.values");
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
        TensorContract::inferred(stored_name.clone(), codes_of(), grouped(&stored_w)).internal(),
        factor(stored_scales.clone(), &scales)?.internal(),
        factor(stored_biases.clone(), &biases)?.internal(),
        TensorContract::new(
            scaled.clone(),
            Expr::out(stored_name).scale_per_block(Expr::out(stored_scales)),
            extents(w),
            bf16.clone(),
        )
        .internal(),
        TensorContract::new(
            values,
            Expr::out(scaled).bias_per_block(Expr::out(stored_biases)),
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
    let stem = part
        .strip_suffix(".weight")
        .expect("MLX codes are named `.weight`");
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
    let (words, groups) = (last(part)?, last(&crate::scales_name(stem))?);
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
        let stem = part
            .strip_suffix(".weight")
            .expect("MLX codes are named `.weight`");
        let (s_name, b_name) = (crate::scales_name(stem), crate::biases_name(stem));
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
            let stem = part
                .strip_suffix(".weight")
                .expect("MLX codes are named `.weight`");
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
                    &[crate::scales_name(stem)],
                    counted.clone(),
                    0,
                )?
                .internal(),
            );
            out.push(
                factors(src, biases.clone(), &[crate::biases_name(stem)], counted, 0)?.internal(),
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
    if let Some(&groups) = part
        .strip_suffix(".weight")
        .and_then(|stem| src.get(&crate::scales_name(stem)))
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
        let stem = part
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{part}` holds MLX affine codes, whose scales and biases \
                     are named beside a `.weight`, and it does not end in one"
                ),
            })?;
        let unpacked = unpacked_extents(src, &stored_w, part)?;
        legs.push(unpacked.clone());
        codes
            .push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(&stored_w))));
        scales.push(crate::scales_name(stem));
        biases.push(crate::biases_name(stem));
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
/// embedding, eight in groups of 128): no deployment serves such codes, so
/// they are read only decoded.
fn mlx_unnamed(src: &ztensor::Source, w: &Weight, part: &str) -> Result<Option<(u8, u32)>, Error> {
    let Some(stem) = part.strip_suffix(".weight") else {
        return Ok(None);
    };
    let (Some(codes), Some(scales)) = (src.get(part), src.get(&crate::scales_name(stem))) else {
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

/// `part`'s MLX codes at `bits` decoded to bf16, then brought to `w`'s dtype.
fn unnamed_decoded(
    src: &ztensor::Source,
    w: &Weight,
    part: &str,
    bits: u8,
    group: u32,
) -> Result<Vec<TensorContract>, Error> {
    let stem = part
        .strip_suffix(".weight")
        .expect("MLX codes are named `.weight`");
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
        out.push(factor(&scales, of(crate::scales_name(stem)))?);
        out.push(factor(&biases, of(crate::biases_name(stem)))?);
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

fn stored_mlx_codes(src: &ztensor::Source, name: &str) -> Result<bool, Error> {
    let Some(stem) = name.strip_suffix(".weight") else {
        return Ok(false);
    };
    Ok(
        matches!(stored_encoding(src, name)?, Encoding::Raw(DType::U32))
            && src.get(&crate::scales_name(stem)).is_some(),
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
    let stem = from
        .strip_suffix(".weight")
        .ok_or_else(|| {
            illegible(format!(
                "`{from}` holds MLX affine codes, whose scales and biases \
                 are named beside a `.weight`, and it does not end in one"
            ))
        })?
        .to_string();
    if let Some((bits, group)) = mlx_unnamed(src, w, &from)? {
        return unnamed_decoded(src, w, &from, bits, group);
    }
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
    let scale_groups = last(&crate::scales_name(&stem))?;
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
    let stem = stem.as_str();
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
        factors(
            src,
            stored_scales.clone(),
            &[crate::scales_name(stem)],
            counted.clone(),
            0,
        )?
        .internal(),
        factors(
            src,
            stored_biases.clone(),
            &[crate::biases_name(stem)],
            counted,
            0,
        )?
        .internal(),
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

fn affine_stacked(
    src: &ztensor::Source,
    w: &Weight,
    rows: Vec<Vec<String>>,
) -> Result<Vec<TensorContract>, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let Encoding::Quant(QuantSpec {
        scheme: QuantScheme::MlxAffineU4,
        ..
    }) = encoding(w.dtype)
    else {
        return Err(illegible(format!(
            "it is {:?}, and only an MLX affine bank stacks from `.weight/.scales/.biases` rows",
            w.dtype
        )));
    };
    let declared = extents(w);
    let pairing = scaling(w);
    let counted = divided(&declared, pairing.channel_axis, pairing.group_size, &w.name)?;
    let group = i64::from(pairing.group_size);
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut factor_stored: Option<Encoding> = None;
    let mut row_shape: Option<Vec<i64>> = None;
    for parts in &rows {
        let axis = if parts.len() > 1 { pack_axis(w) } else { 0 };
        let mut row_codes = Vec::new();
        let mut row_scales = Vec::new();
        let mut row_biases = Vec::new();
        let mut shape: Option<Vec<i64>> = None;
        for part in parts {
            let stem = part.strip_suffix(".weight").ok_or_else(|| {
                illegible(format!(
                    "`{part}` holds MLX affine codes, whose scales and biases \
                     are named beside a `.weight`, and it does not end in one"
                ))
            })?;
            let mut leg = unpacked_extents(src, w, part)?;
            leg.insert(0, 1);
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
            row_codes.push(Expr::src(part.clone()).transmute(TensorType::new(leg, grouped(w))));
            for (name, into) in [
                (crate::scales_name(stem), &mut row_scales),
                (crate::biases_name(stem), &mut row_biases),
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
    Ok(vec![
        TensorContract::inferred(w.name.clone(), joined(0, codes), grouped(w)),
        TensorContract::new(scales_name, scales, counted.clone(), want.clone()).scaling(pairing),
        TensorContract::new(biases_name, biases, counted, want).offsetting(w.name.clone()),
    ])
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
        let stem = part
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{part}` holds MLX mxfp4 codes, whose exponents are named \
                     beside a `.weight`, and it does not end in one"
                ),
            })?;
        let unpacked = unpacked_extents(src, w, part)?;
        let scale = crate::scales_name(stem);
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
/// DeepSeek's planes: e4m3 codes beside `.scale` e8m0 exponents.
fn exponents_beside(src: &ztensor::Source, w: &Weight, parts: &[String]) -> bool {
    w.dtype == Dtype::E4m3tile128
        && parts.iter().all(|part| {
            part.strip_suffix(".weight")
                .is_some_and(|stem| src.get(&format!("{stem}.scale")).is_some())
        })
}

/// An fp8b128 weight as DeepSeek releases it: raw e4m3 `{stem}.weight` beside
/// `{stem}.scale` (one e8m0 exponent a 128x128 block), landed as stored; legs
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
        let stem = part.strip_suffix(".weight").ok_or_else(|| {
            illegible(format!(
                "`{part}` holds fp8 codes, whose exponents are named beside a `.weight`, \
                 and it does not end in one"
            ))
        })?;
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
        let scale = format!("{stem}.scale");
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

/// An NVFP4 weight from modelopt's planes: `{stem}.weight` (two e2m1 codes a
/// byte), `.weight_scale` (e4m3 per 16), `.weight_scale_2` (f32 tensor scale)
/// and `.input_scale` (static activation scale). Legs joined along rows keep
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
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut tensors = Vec::new();
    let mut legs = Vec::new();
    for part in &parts {
        let stem = part.strip_suffix(".weight").ok_or_else(|| {
            illegible(format!(
                "`{part}` holds NVFP4 codes, whose scales are named beside a `.weight`, \
                 and it does not end in one"
            ))
        })?;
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
        let scale = format!("{stem}.weight_scale");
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
        let tensor = format!("{stem}.weight_scale_2");
        one_f32(src, &tensor, &w.name)?;
        let rows = usize::try_from(unpacked[0]).expect("a row count inside usize");
        codes
            .push(Expr::src(part.clone()).transmute(TensorType::new(unpacked.clone(), grouped(w))));
        scales.push(Expr::src(scale));
        let one = Expr::src(tensor).transmute(TensorType::new(vec![1], f32_raw.clone()));
        tensors.push(if rows > 1 {
            one.gather(0, vec![0; rows])
        } else {
            one
        });
        legs.push(unpacked);
    }
    holds_the_declared_rectangle(w, axis, &legs)?;
    let first = parts[0].strip_suffix(".weight").unwrap_or(&parts[0]);
    let input = format!("{first}.input_scale");
    one_f32(src, &input, &w.name)?;
    // One product quantizes its activations under one static scale.
    let inputs: Vec<String> = parts
        .iter()
        .map(|part| {
            format!(
                "{}.input_scale",
                part.strip_suffix(".weight").unwrap_or(part)
            )
        })
        .collect();
    let input_expr = input_scale(src, &inputs, &w.name)?;
    let counted = divided(
        &extents(w),
        pairing.channel_axis,
        pairing.group_size,
        &w.name,
    )?;
    let rows = extents(w)[..1].to_vec();
    Ok(vec![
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
    ])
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
        let stem = part
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Illegible {
                name: w.name.clone(),
                detail: format!(
                    "`{part}` holds MLX affine codes, whose scales and biases \
                     are named beside a `.weight`, and it does not end in one"
                ),
            })?;
        let unpacked = unpacked_extents(src, w, part)?;
        legs.push(unpacked.clone());
        codes.push(Expr::src(part.clone()).transmute(TensorType::new(unpacked, grouped(w))));
        scales.push(crate::scales_name(stem));
        biases.push(crate::biases_name(stem));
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
        ScaleForm::Bf16AffineFactors => vec![
            plane(crate::scales_name(of), Dtype::Bf16, declared.clone()).scaling(pairing),
            plane(crate::biases_name(of), Dtype::Bf16, declared).offsetting(of),
        ],
        ScaleForm::E4m3TensorScaled => {
            // The tensor and input scales stop short of the contracted axis,
            // so a cut there holds them whole; a cut before it bands them.
            let lead = &shape[..shape.len() - 1];
            let short = |name: String, shape: &[i64]| {
                let expr = match &bands {
                    Some((axis, _)) if (*axis as usize) < shape.len() => {
                        banded(&name, bands.as_ref())
                    }
                    _ => Expr::src(name.clone()),
                };
                TensorContract::new(name, expr, shape.to_vec(), encoding(Dtype::F32))
            };
            let input = crate::input_scales_name(of);
            if src.get(&input).is_none() {
                return Err(Error::Missing(input));
            }
            vec![
                plane(crate::scales_name(of), Dtype::E4m3, declared).scaling(pairing),
                short(crate::global_scales_name(of), lead).offsetting(of),
                short(input, &lead[..lead.len().saturating_sub(1)]),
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
        // A table a package spells out itself (Bonsai's sign diagonals,
        // decoded from GGUF metadata) is stored as its own constant says.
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

/// The dtype a weight `w` served as its checkpoint stores it is held at,
/// by its leg `name`: an artifact's encoding; MLX's affine codes at their
/// width and grouping, or at bf16 where they are six bits wide; e4m3 codes
/// by the scales beside them (block factors or ModelOpt's one scale,
/// 128-square tiles; one a row, per-channel; e8m0
/// exponents, MXFP8); ModelOpt's NVFP4 pairs beside their tensor scale;
/// MXFP4 codes beside their e8m0 exponents (mlx_lm's words, Transformers'
/// `_blocks` bytes, a release's `.weight` pairs); and a plain tensor at its
/// own dtype.
pub(crate) fn stored_dtype(src: &ztensor::Source, w: &Weight, name: &str) -> Result<Dtype, Error> {
    let illegible = |detail: String| Error::Illegible {
        name: w.name.clone(),
        detail,
    };
    let stored = stored_encoding(src, name)?;
    if let Encoding::Quant(spec) = &stored {
        // A dtype stored in its own encoding, else the dtype whose format a
        // container's block spelling is (a GGUF's MXFP4 blocks are MXFP4's
        // codes and exponents interleaved), which an import lays out anew.
        return Dtype::ALL
            .into_iter()
            .filter(|d| names_a_plane(*d))
            .find(|d| encoding(*d) == stored)
            .or_else(|| {
                spec.term()
                    .and_then(|f| Dtype::of_fmt(&f))
                    .filter(|d| names_a_plane(*d))
            })
            .ok_or_else(|| illegible(format!("`{name}` is stored {stored:?}, which no dtype is")));
    }
    let Encoding::Raw(raw) = stored else {
        unreachable!("an encoding is raw or quantized")
    };
    let stem = name.strip_suffix(".weight");
    let has = |n: &str| src.get(n).is_some();
    let beside = |leaf: &str| stem.map(|s| format!("{s}.{leaf}"));
    match raw {
        // mlx_lm's MXFP4: u32 words beside u8 e8m0 `.scales` and no
        // `.biases`, which affine codes would hold.
        DType::U32
            if stem.is_some_and(|s| {
                !has(&format!("{s}.biases"))
                    && matches!(
                        stored_encoding(src, &crate::scales_name(s)),
                        Ok(Encoding::Raw(DType::U8))
                    )
            }) =>
        {
            Ok(Dtype::Mxfp4)
        }
        // Transformers' MXFP4: `{stem}_blocks` bytes beside u8 e8m0
        // `{stem}_scales`.
        DType::U8
            if name.strip_suffix("_blocks").is_some_and(|s| {
                matches!(
                    stored_encoding(src, &format!("{s}_scales")),
                    Ok(Encoding::Raw(DType::U8))
                )
            }) =>
        {
            Ok(Dtype::Mxfp4)
        }
        // MXFP4 as a release stores it a leg at a time (MiMo-V2): e2m1 pairs
        // beside u8 e8m0 `.weight_scale` exponents, where NVFP4's are e4m3
        // beside a `.weight_scale_2`.
        DType::U8
            if beside("weight_scale").is_some_and(|n| {
                matches!(stored_encoding(src, &n), Ok(Encoding::Raw(DType::U8)))
            }) && beside("weight_scale_2").is_none_or(|n| !has(&n)) =>
        {
            Ok(Dtype::Mxfp4)
        }
        // MXFP4 as releases otherwise spell it (Ergo's banks, ERNIE 5.5's
        // experts): e2m1 pairs (u8 or i8) beside e8m0 exponents named
        // `{name}_scale`, `{name}.scale` or `{name}_scale_inv`, one a 32
        // values (a sixteenth of the codes' bytes), with no tensor scale
        // beside them as NVFP4's e4m3 ones have.
        DType::U8 | DType::I8
            if ["_scale", ".scale", "_scale_inv"].iter().any(|leaf| {
                let scale = format!("{name}{leaf}");
                let last = |n: &str| src.get(n).and_then(|t| t.shape().last().copied());
                matches!(
                    stored_encoding(src, &scale),
                    Ok(Encoding::Raw(DType::U8 | DType::E8m0))
                ) && last(&scale).is_some_and(|c| c > 0 && last(name) == Some(16 * c))
                    && !has(&format!("{scale}2"))
                    && !has(&format!("{scale}_2"))
            }) =>
        {
            Ok(Dtype::Mxfp4)
        }
        // DeepSeek-V4's experts: the same pairs (i8) beside `{stem}.scale`.
        DType::U8 | DType::I8
            if beside("scale").is_some_and(|scale| {
                let shape = |n: &str| stored_shape(src, n).unwrap_or_default();
                matches!(
                    stored_encoding(src, &scale),
                    Ok(Encoding::Raw(DType::U8 | DType::E8m0))
                ) && matches!(
                    (&shape(name)[..], &shape(&scale)[..]),
                    ([rows, bytes], [n, blocks]) if rows == n && *bytes == 16 * blocks
                )
            }) =>
        {
            Ok(Dtype::Mxfp4)
        }
        // compressed-tensors' MXFP4: e2m1 pairs as
        // `.weight_packed` beside u8 e8m0 `.weight_scale` exponents, and no
        // `.weight_global_scale`, which NVFP4's pairs keep beside theirs.
        DType::U8
            if name.strip_suffix(".weight_packed").is_some_and(|stem| {
                matches!(
                    stored_encoding(src, &format!("{stem}.weight_scale")),
                    Ok(Encoding::Raw(DType::U8))
                ) && !has(&format!("{stem}.weight_global_scale"))
            }) =>
        {
            Ok(Dtype::Mxfp4)
        }
        DType::U32 if stored_mlx_codes(src, name)? => {
            // No dtype holds codes at a width and grouping no affine row
            // names (six bits, eight in groups of 128): they are read decoded.
            if mlx_unnamed(src, w, name)?.is_some() {
                return Ok(Dtype::Bf16);
            }
            let columns = w.shape.last().copied().unwrap_or(0);
            let columns = i64::try_from(columns).expect("an extent inside i64");
            mlx_stored(src, w, name, columns)
        }
        DType::E4m3 => {
            let inv = format!("{name}_scale_inv");
            if has(&inv) {
                // MXFP8 releases (MiniMax-M3's) name their e8m0 exponents
                // `_scale_inv` too; block FP8's factors are f32 or bf16.
                if matches!(
                    stored_encoding(src, &inv)?,
                    Encoding::Raw(DType::U8 | DType::E8m0)
                ) {
                    return Ok(Dtype::Mxfp8);
                }
                return Ok(Dtype::E4m3tile128);
            }
            let scale = beside("weight_scale").filter(|n| has(n));
            if let Some(scale) = &scale {
                let shape = stored_shape(src, scale).unwrap_or_default();
                let rows = stored_shape(src, name).and_then(|s| s.first().copied());
                if matches!(
                    stored_encoding(src, scale)?,
                    Encoding::Raw(DType::U8 | DType::E8m0)
                ) {
                    return Ok(Dtype::Mxfp8);
                }
                if shape.iter().product::<i64>() == 1 {
                    // ModelOpt's one scale a projection, read as 128-square
                    // tiles every one of which it scales.
                    return Ok(Dtype::E4m3tile128);
                }
                if shape.len() == 2 && Some(shape[0]) == rows && shape[1] == 1 {
                    return Ok(Dtype::E4m3g128);
                }
                if holds_block_factors(src, name, scale) {
                    return Ok(Dtype::E4m3tile128);
                }
            }
            // MXFP8 is told by its exponents, not by their name: factors
            // under the same name (block FP8's, at another block) are not.
            if matches!(
                stored_encoding(src, &format!("{name}_scale")),
                Ok(Encoding::Raw(DType::U8 | DType::E8m0))
            ) {
                return Ok(Dtype::Mxfp8);
            }
            // DeepSeek-V4's: e8m0 exponents at `{stem}.scale`, one a block,
            // whose extents their count tells.
            if let Some(scale) = beside("scale").filter(|n| has(n)) {
                let codes = stored_shape(src, name).unwrap_or_default();
                let exponents = stored_shape(src, &scale).unwrap_or_default();
                let told = [Dtype::Mxfp8, Dtype::Fp8b32, Dtype::Fp8b128]
                    .into_iter()
                    .find(|d| {
                        let (br, bc) = d.fp8_blocks().expect("a block-fp8 dtype");
                        let blocks = |n: i64, b: u32| (n + i64::from(b) - 1) / i64::from(b);
                        matches!(
                            (&codes[..], &exponents[..]),
                            ([n, k], [r, c]) if blocks(*n, br) == *r && blocks(*k, bc) == *c
                        )
                    });
                if let (Some(dtype), Encoding::Raw(DType::E8m0)) =
                    (told, stored_encoding(src, &scale)?)
                {
                    return Ok(dtype);
                }
            }
            Err(illegible(format!(
                "`{name}` holds e4m3 codes beside no scales a reader here names"
            )))
        }
        DType::U8 if beside("weight_scale_2").is_some_and(|n| has(&n)) => Ok(Dtype::Nvfp4),
        // The same stacked a bank at a time (Muse Spark's experts), the
        // scales under `{name}_weight_scale` and `{name}_weight_scale_2`.
        DType::U8
            if matches!(
                stored_encoding(src, &format!("{name}_weight_scale")),
                Ok(Encoding::Raw(DType::E4m3))
            ) && has(&format!("{name}_weight_scale_2")) =>
        {
            Ok(Dtype::Nvfp4)
        }
        // compressed-tensors' NVFP4: e2m1 pairs (`.weight_packed`) beside a
        // `.weight_global_scale`.
        DType::U8
            if name
                .strip_suffix(".weight_packed")
                .is_some_and(|stem| has(&format!("{stem}.weight_global_scale"))) =>
        {
            Ok(Dtype::Nvfp4)
        }
        plain @ (DType::Bf16 | DType::F16 | DType::F32) => Ok(plain),
        // Integers are no weight's values: they are codes, and codes whose
        // scales are not found are refused, never served as the bytes they
        // are stored in.
        codes => Err(illegible(format!(
            "`{name}` holds {codes:?} codes beside no scales a reader here names"
        ))),
    }
}

pub(crate) fn stored_encoding(src: &ztensor::Source, name: &str) -> Result<Encoding, Error> {
    let Some(tensor) = src.get(name) else {
        return Err(Error::Missing(name.to_string()));
    };
    let illegible = |why: &dyn std::fmt::Display| Error::Illegible {
        name: name.to_string(),
        detail: why.to_string(),
    };
    checkpoint::file::encoding_of(&tensor).map_err(|why| illegible(&why))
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
        (Encoding::Quant(_), Encoding::Quant(_)) => Err(Error::Incompatible {
            name: name.to_string(),
            stored: stored.clone(),
            want: want.clone(),
        }),
    }
}

/// Each segment of `w`'s cut as the checkpoint holds it whole, and how many
/// ranks in a row read the same share of it.
fn banding(w: &Weight, tp: u32) -> Option<Bands> {
    match &w.shard {
        // A weight whose cut was left to the compiler and reaches the
        // import without one is read whole, as one stated whole is.
        Split::Replicated | Split::Inferred => None,
        Split::Cut {
            axis,
            segments,
            heads,
        } => Some((
            *axis,
            segments
                .iter()
                .enumerate()
                .map(|(i, segment)| {
                    let parts = cut_parts(w, heads.get(i).copied(), tp);
                    (leg_extent(*segment, parts, &w.name), tp / parts)
                })
                .collect(),
        )),
    }
}

/// The ways `tp` ranks cut a segment of `heads` heads.
fn cut_parts(w: &Weight, heads: Option<u64>, tp: u32) -> u32 {
    let parts =
        Split::parts(heads, u64::from(tp)).unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
    u32::try_from(parts).expect("no more parts than ranks")
}

fn banded(name: &str, bands: Option<&Bands>) -> Expr {
    let Some((axis, extents)) = bands else {
        return Expr::src(name);
    };
    let at = as_axis(*axis, name);
    match extents.as_slice() {
        [] => panic!("`{name}` is cut at no seam at all"),
        [(_, replicas)] => Expr::src(name).shard_among(at, *replicas),
        many => {
            let mut start = 0;
            let legs = many
                .iter()
                .map(|(extent, replicas)| {
                    let leg = Expr::src(name)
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
    let tensor = src.get(name)?;
    Some(
        tensor
            .shape()
            .iter()
            .map(|extent| i64::try_from(*extent).expect("an extent no i64 holds"))
            .collect(),
    )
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

pub fn scaling(w: &Weight) -> Scales {
    let form = match w.dtype {
        Dtype::Mxfp4 => ScaleForm::RawE8M0,
        Dtype::Nvfp4 => ScaleForm::E4m3TensorScaled,
        Dtype::E4m3tensor => ScaleForm::F32Tensor,
        // A block-FP8 release's f32 factors, one a 128x128 block.
        Dtype::E4m3tile128 | Dtype::E4m3g128 => ScaleForm::F32Factors,
        Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U4g32
        | Dtype::U4g64tiled
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => ScaleForm::Bf16AffineFactors,
        other => panic!(
            "`{}` is {other:?}, which pairs with nothing; only a packed bank \
             has scales",
            w.name
        ),
    };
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
/// whole table from row shards (Qwen4's PLE n-gram table, from any layout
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

    const ROWS: u64 = 32;
    const K: u64 = 128;

    fn raw_source(dir: &std::path::Path) -> ztensor::Source {
        let path = dir.join("dense.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let values = vec![0u8; (ROWS * K * 2) as usize];
        writer
            .add("proj", vec![ROWS, K], ztensor::Leaf::BF16, &values)
            .expect("the plane lands");
        writer.finish().expect("the container closes");
        ztensor::Source::open(&path).expect("it reads back")
    }

    #[test]
    fn lib_every_case() {
        a_placed_row_lands_the_placement_over_the_codes_an_encode_wrote();
        a_placed_slice_lands_the_placement_too();
        an_uncovered_placement_still_refuses_by_name();
        the_unplaced_sibling_of_that_row_still_reads_it();
        the_mlx_road_lands_the_placed_order_and_bands_its_rows();
        a_dense_row_is_untouched_by_the_guard();
        modelopt_nvfp4_legs_land_their_codes_scales_and_a_tensor_scale_a_row();
        deepseek_fp8_legs_land_their_codes_and_block_exponents_as_stored();
        a_gather_over_k_quants_computes_over_their_decoded_values();
        an_expert_rank_loads_its_slots_of_a_bank();
        a_tensor_rank_loads_its_block_of_a_bank_cut_by_its_experts();
        mxfp4_codes_are_told_as_mxfp4_however_they_are_spelled();
        deepseek_s_planes_are_told_by_the_blocks_their_exponents_scale();
        mlx_codes_no_dtype_holds_are_told_and_read_as_bf16();
        banks_of_six_bit_codes_are_joined_expert_by_expert();
        block_factors_are_told_from_exponents_under_the_same_name();
        codes_whose_scales_are_not_found_are_refused();
        a_weight_of_no_whole_blocks_is_refused_by_name_and_extents();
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

    /// A routed bank's gate and up of six-bit codes, joined along their rows,
    /// land each expert's gate beside its up, as each lands alone.
    fn banks_of_six_bit_codes_are_joined_expert_by_expert() {
        use checkpoint::executor::Execution;
        use checkpoint::executor::sink::MemorySink;
        use checkpoint::plan::{StorageTarget, compile};

        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        for (leg, seed) in [("gate", 1u8), ("up", 2)] {
            // 1.0, 1.5, 2.0, ... as bf16, one a group.
            let factors: Vec<u8> = (0..8u8).flat_map(|i| [0x80 + 4 * i, 0x3f]).collect();
            let codes: Vec<u8> = (0..2 * 2 * 24 * 4u32)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
                .collect();
            for (plane, columns, of, bytes) in [
                ("biases", 2, ztensor::Leaf::BF16, &factors),
                ("scales", 2, ztensor::Leaf::BF16, &factors),
                ("weight", 24, ztensor::Leaf::U32, &codes),
            ] {
                writer
                    .add(format!("{leg}.{plane}"), vec![2, 2, columns], of, bytes)
                    .expect("a plane lands");
            }
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).expect("it parses");
        let legs = ModelContract {
            alignment: ALIGNMENT,
            tensors: ["gate", "up"]
                .into_iter()
                .flat_map(|leg| {
                    let w = Weight::sym(leg, [2, 2, 128], Dtype::Bf16);
                    affine_decoded(&src, &w, format!("{leg}.weight")).expect("it is read")
                })
                .collect(),
            groups: Vec::new(),
        };
        let landed = |contract: &ModelContract| {
            let plan = compile(&metadata, contract, StorageTarget::default()).expect("compiles");
            let mut sink = MemorySink::default();
            Execution::new(&plan, dir.path())
                .sink(&mut sink)
                .run()
                .expect("the plan executes");
            sink.tensors
        };
        let mut whole = legs.clone();
        let join = crate::Join {
            name: "gate_up".to_string(),
            legs: vec!["gate".to_string(), "up".to_string()],
            axis: 1,
        };
        join_read(&src, &mut whole, &join).expect("the legs join");
        let (apart, joined) = (landed(&legs), landed(&whole));
        assert_ne!(apart["gate"], apart["up"]);
        let an_expert = 2 * 128 * 2;
        let want: Vec<u8> = apart["gate"]
            .chunks(an_expert)
            .zip(apart["up"].chunks(an_expert))
            .flat_map(|(gate, up)| [gate, up].concat())
            .collect();
        assert_eq!(joined.keys().collect::<Vec<_>>(), ["gate_up"]);
        assert_eq!(joined["gate_up"], want);
    }

    /// No dtype holds MLX's codes at three, five or six bits, so a weight
    /// stored at them is told as bf16 and read decoded.
    fn mlx_codes_no_dtype_holds_are_told_and_read_as_bf16() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        for bits in [3u64, 4, 5, 6] {
            for (leaf, columns, of) in [
                ("biases", 4, ztensor::Leaf::BF16),
                ("scales", 4, ztensor::Leaf::BF16),
                ("weight", 8 * bits, ztensor::Leaf::U32),
            ] {
                let width = if leaf == "weight" { 4 } else { 2 };
                let bytes = vec![0u8; (128 * columns * width) as usize];
                writer
                    .add(format!("b{bits}.{leaf}"), vec![128, columns], of, &bytes)
                    .expect("a plane lands");
            }
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let w = Weight::sym("w", [128, 256], Dtype::Bf16);
        let told = |name: &str| stored_dtype(&src, &w, name);
        assert_eq!(told("b4.weight").expect("told"), Dtype::U4g64);
        for name in ["b3.weight", "b5.weight", "b6.weight"] {
            assert_eq!(told(name).expect("told"), Dtype::Bf16, "{name}");
            let read = affine_decoded(&src, &w, name.to_string()).expect("it is read");
            let landed = read.last().expect("the weight lands");
            assert_eq!(
                (landed.name.as_str(), &landed.encoding),
                ("w", &encoding(Dtype::Bf16)),
                "{name}"
            );
        }
    }

    /// A container of zeroed planes, each at its leaf.
    fn planes_of(
        dir: &std::path::Path,
        planes: &[(&str, &[u64], ztensor::Leaf, u64)],
    ) -> ztensor::Source {
        let path = dir.join("model.zt");
        let mut planes = planes.to_vec();
        // A container is written in its names' order.
        planes.sort_by(|a, b| a.0.cmp(b.0));
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        for (name, shape, leaf, width) in planes {
            let bytes = vec![0u8; (shape.iter().product::<u64>() * width) as usize];
            writer
                .add(name, shape.to_vec(), leaf, &bytes)
                .expect("a plane lands");
        }
        writer.finish().expect("the container closes");
        ztensor::Source::open(&path).expect("it reads back")
    }

    /// e4m3 codes beside `{stem}.weight_scale` are told by what it holds: one
    /// plain factor a 128x128 block is block FP8 (compressed-tensors'), one a
    /// row per-channel FP8, bytes a 32 MXFP8; factors of no such block are
    /// refused, under whatever name.
    fn block_factors_are_told_from_exponents_under_the_same_name() {
        use ztensor::Leaf;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = planes_of(
            dir.path(),
            &[
                ("block.weight", &[256, 512], Leaf::E4M3, 1),
                ("block.weight_scale", &[2, 4], Leaf::BF16, 2),
                ("row.weight", &[256, 512], Leaf::E4M3, 1),
                ("row.weight_scale", &[256, 1], Leaf::BF16, 2),
                ("one.weight", &[256, 512], Leaf::E4M3, 1),
                ("one.weight_scale", &[1], Leaf::BF16, 2),
                ("mx.weight", &[256, 512], Leaf::E4M3, 1),
                ("mx.weight_scale", &[256, 16], Leaf::U8, 1),
                ("bank", &[2, 256, 512], Leaf::E4M3, 1),
                ("bank_scale", &[2, 256, 16], Leaf::U8, 1),
                ("odd.weight", &[256, 512], Leaf::E4M3, 1),
                ("odd.weight_scale", &[4, 8], Leaf::BF16, 2),
            ],
        );
        let w = Weight::sym("w", [256, 512], Dtype::Bf16);
        for (name, want) in [
            ("block.weight", Dtype::E4m3tile128),
            ("row.weight", Dtype::E4m3g128),
            ("one.weight", Dtype::E4m3tile128),
            ("mx.weight", Dtype::Mxfp8),
            ("bank", Dtype::Mxfp8),
        ] {
            assert_eq!(stored_dtype(&src, &w, name).expect("told"), want, "{name}");
        }
        let why = stored_dtype(&src, &w, "odd.weight").expect_err("no block is told");
        assert!(why.to_string().contains("odd.weight"), "{why}");
    }

    /// Bytes are codes: NVFP4 where their scales are beside them, however a
    /// release spells them, and refused by name where none are found. Plain
    /// floats are told as they are.
    fn codes_whose_scales_are_not_found_are_refused() {
        use ztensor::Leaf;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = planes_of(
            dir.path(),
            &[
                ("bank", &[2, 8, 32], Leaf::U8, 1),
                ("bank_weight_scale", &[2, 8, 4], Leaf::E4M3, 1),
                ("bank_weight_scale_2", &[2], Leaf::F32, 4),
                ("half", &[2, 8, 32], Leaf::U8, 1),
                ("half_weight_scale", &[2, 8, 4], Leaf::E4M3, 1),
                ("bare.weight", &[8, 32], Leaf::U8, 1),
                ("signed.weight", &[8, 32], Leaf::I8, 1),
                ("words.weight", &[8, 8], Leaf::U32, 4),
                ("plain.weight", &[8, 64], Leaf::BF16, 2),
            ],
        );
        let w = Weight::sym("w", [8, 64], Dtype::Bf16);
        assert_eq!(stored_dtype(&src, &w, "bank").expect("told"), Dtype::Nvfp4);
        let plain = stored_dtype(&src, &w, "plain.weight").expect("told");
        assert_eq!(plain, Dtype::Bf16);
        for name in ["half", "bare.weight", "signed.weight", "words.weight"] {
            let why = stored_dtype(&src, &w, name).expect_err(name);
            assert!(why.to_string().contains(name), "{why}");
        }
    }

    /// DeepSeek-V4's planes beside `{stem}.scale` e8m0 exponents: e4m3 codes
    /// are told by the block one exponent scales (1x32, 32x32, 128x128), i8
    /// pairs beside one a 32 as MXFP4; codes beside exponents of no such
    /// block are refused.
    fn deepseek_s_planes_are_told_by_the_blocks_their_exponents_scale() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        use ztensor::Leaf::{E4M3, E8M0};
        for (name, shape, leaf) in [
            ("expert.scale", [256, 8], E8M0),
            ("expert.weight", [256, 128], ztensor::Leaf::I8),
            ("odd.scale", [256, 1], E8M0),
            ("odd.weight", [256, 256], E4M3),
            ("row.scale", [256, 8], E8M0),
            ("row.weight", [256, 256], E4M3),
            ("tile128.scale", [2, 2], E8M0),
            ("tile128.weight", [256, 256], E4M3),
            ("tile32.scale", [8, 8], E8M0),
            ("tile32.weight", [256, 256], E4M3),
        ] {
            let bytes = vec![0u8; (shape[0] * shape[1]) as usize];
            writer
                .add(name, shape.to_vec(), leaf, &bytes)
                .expect("a plane lands");
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let w = Weight::sym("w", [256, 256], Dtype::Bf16);
        for (name, want) in [
            ("expert.weight", Dtype::Mxfp4),
            ("row.weight", Dtype::Mxfp8),
            ("tile32.weight", Dtype::Fp8b32),
            ("tile128.weight", Dtype::Fp8b128),
        ] {
            assert_eq!(stored_dtype(&src, &w, name).expect("told"), want, "{name}");
        }
        let why = stored_dtype(&src, &w, "odd.weight").expect_err("no block is told");
        assert!(why.to_string().contains("odd.weight"), "{why}");
    }

    /// MXFP4 codes beside u8 e8m0 exponents are told as MXFP4 in each
    /// spelling a checkpoint stores them in (mlx_lm's u32 words beside
    /// `.scales`, Transformers' `_blocks` beside `_scales`, a release's
    /// `.weight` bytes beside `.weight_scale`, compressed-tensors'
    /// `.weight_packed` beside `.weight_scale`, bytes beside `_scale`,
    /// `.scale` or `_scale_inv` a sixteenth as wide), where affine words beside
    /// bf16 `.scales` and `.biases` keep their width and grouping and NVFP4
    /// pairs beside e4m3 scales and a tensor scale stay NVFP4.
    fn mxfp4_codes_are_told_as_mxfp4_however_they_are_spelled() {
        const R: u64 = 8;
        const C: u64 = 64;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("model.zt");
        let mut planes: Vec<(&str, Vec<u64>, ztensor::Leaf, u64)> = Vec::new();
        let mut add = |name, shape, leaf, width| planes.push((name, shape, leaf, width));
        add("mlx.weight", vec![R, C / 8], ztensor::Leaf::U32, 4);
        add("mlx.scales", vec![R, C / 32], ztensor::Leaf::U8, 1);
        add("affine.weight", vec![R, C / 8], ztensor::Leaf::U32, 4);
        add("affine.scales", vec![R, C / 64], ztensor::Leaf::BF16, 2);
        add("affine.biases", vec![R, C / 64], ztensor::Leaf::BF16, 2);
        add("hf_blocks", vec![R, C / 32, 16], ztensor::Leaf::U8, 1);
        add("hf_scales", vec![R, C / 32], ztensor::Leaf::U8, 1);
        add("leg.weight", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("leg.weight_scale", vec![R, C / 32], ztensor::Leaf::U8, 1);
        add("packed.weight_packed", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("packed.weight_scale", vec![R, C / 32], ztensor::Leaf::U8, 1);
        add("ctnv.weight_packed", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("ctnv.weight_scale", vec![R, C / 16], ztensor::Leaf::U8, 1);
        add("ctnv.weight_global_scale", vec![], ztensor::Leaf::F32, 4);
        add("nv.weight", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("nv.weight_scale", vec![R, C / 16], ztensor::Leaf::E4M3, 1);
        add("nv.weight_scale_2", vec![], ztensor::Leaf::F32, 4);
        add("bank", vec![2, R, C / 2], ztensor::Leaf::U8, 1);
        add("bank_scale", vec![2, R, C / 32], ztensor::Leaf::U8, 1);
        add("dotted", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("dotted.scale", vec![R, C / 32], ztensor::Leaf::U8, 1);
        add("expert.weight", vec![R, C / 2], ztensor::Leaf::I8, 1);
        add(
            "expert.weight_scale_inv",
            vec![R, C / 32],
            ztensor::Leaf::E8M0,
            1,
        );
        add("odd", vec![R, C / 2], ztensor::Leaf::U8, 1);
        add("odd_scale", vec![R, C / 16], ztensor::Leaf::U8, 1);
        // A container is written in its names' order.
        planes.sort_by(|a, b| a.0.cmp(b.0));
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        for (name, shape, leaf, width) in planes {
            let bytes = vec![0u8; (shape.iter().product::<u64>() * width) as usize];
            writer
                .add(name, shape, leaf, &bytes)
                .expect("a plane lands");
        }
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");
        let w = Weight::sym("w", [R, C], Dtype::Bf16);
        let told = |name: &str| stored_dtype(&src, &w, name).expect("a dtype is told");
        assert_eq!(told("mlx.weight"), Dtype::Mxfp4);
        assert_eq!(told("hf_blocks"), Dtype::Mxfp4);
        assert_eq!(told("leg.weight"), Dtype::Mxfp4);
        assert_eq!(told("packed.weight_packed"), Dtype::Mxfp4);
        assert_ne!(told("ctnv.weight_packed"), Dtype::Mxfp4);
        assert_eq!(told("affine.weight"), Dtype::U4g64);
        assert_eq!(told("nv.weight"), Dtype::Nvfp4);
        assert_eq!(told("bank"), Dtype::Mxfp4);
        assert_eq!(told("dotted"), Dtype::Mxfp4);
        assert_eq!(told("expert.weight"), Dtype::Mxfp4);
        // Bytes beside a scale of another extent are told as nothing.
        let why = stored_dtype(&src, &w, "odd").expect_err("no scales are found");
        assert!(why.to_string().contains("odd"), "{why}");
    }

    /// A bank of four experts cut along its experts over two tensor ranks:
    /// each rank's plane is its even block of whole experts, rank 0 experts
    /// 0 and 1, rank 1 experts 2 and 3, bytes as stored.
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
        let param = crate::Param {
            name: "bank".into(),
            shape: vec![2, 2, 2],
            shard: crate::Split::Cut {
                axis: 0,
                segments: vec![2],
                heads: Vec::new(),
            },
            dtype: Dtype::Bf16,
            layout: poem_ir::ParamLayout::Natural,
            placement: poem_ir::ParamPlacement::Device,
            experts: None,
            format: None,
        };
        let contract =
            own_contract(&src, &[param], 2, Platform::Metal).expect("the bank's contract");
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

    fn deepseek_fp8_legs_land_their_codes_and_block_exponents_as_stored() {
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
        let read = planes_fused(&src, &w, parts).expect("the legs read as one fp8b128 weight");
        let names: Vec<&str> = read.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["gate_up", "gate_up.scales"]);
        let contract = ModelContract {
            alignment: ALIGNMENT,
            tensors: read,
            groups: Vec::new(),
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
        assert!(
            planes_fused(&src, &short, parts).is_err(),
            "legs narrower than the declared weight are refused"
        );
    }

    fn modelopt_nvfp4_legs_land_their_codes_scales_and_a_tensor_scale_a_row() {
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
        let read = planes_fused(&src, &w, parts).expect("the legs read as one nvfp4 weight");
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
            groups: Vec::new(),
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

    /// A container of K-quant blocks, `(name, [rows, cols], scheme)`.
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
                QuantScheme::GgufQ4K => 144,
                _ => 210,
            };
            let bytes = vec![0u8; (shape[0] * shape[1] / 256) as usize * block];
            writer.add_tensor(&decl, &bytes).expect("the blocks land");
        }
        writer.finish().expect("the container closes");
        ztensor::Source::open(&path).expect("it reads back")
    }

    /// llama.cpp's qwen35 GGUFs tile the GDN v-heads; un-tiling `out_proj`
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
            groups: Vec::new(),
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

    fn a_placed_row_lands_the_placement_over_the_codes_an_encode_wrote() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = raw_source(dir.path());
        let w = Weight::sym("proj", [ROWS, K], Dtype::U4g64tiled);
        let landed = planes(&src, &w, "proj").expect("the encode road states the placement");
        let public: Vec<&TensorContract> = landed
            .iter()
            .filter(|c| c.visibility == Visibility::Public)
            .collect();
        assert_eq!(
            public.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["proj", "proj.scales", "proj.biases"],
            "a placed bank publishes its three planes and nothing else"
        );
        assert!(
            matches!(
                &public[0].expr,
                Expr::Repack { layout, .. } if *layout == RepackLayout::TiledAffineU4Weight
            ),
            "the public codes must be the fragment repack, not the encode: {:?}",
            public[0].expr
        );
        assert!(
            landed
                .iter()
                .any(|c| c.name == "proj.canon" && c.visibility == Visibility::Internal),
            "the encode itself stays internal"
        );
    }

    fn a_placed_slice_lands_the_placement_too() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = raw_source(dir.path());
        let w = Weight::sym("proj", [ROWS, K / 2], Dtype::U4g64tiled);
        let landed = computed(
            &src,
            &w,
            Expr::src("proj").slice(1, K as i64 / 2, K as i64 / 2),
        )
        .expect("a slice of a raw plane encodes");
        let codes = landed
            .iter()
            .find(|c| c.name == "proj")
            .expect("the bank lands");
        assert!(
            matches!(&codes.expr, Expr::Repack { layout, .. } if *layout == RepackLayout::TiledAffineU4Weight),
            "{:?}",
            codes.expr
        );
    }

    fn an_uncovered_placement_still_refuses_by_name() {
        let w = Weight::sym("proj", [ROWS, K], Dtype::U4g64tiled);
        let why = placed_wants_its_own_order(&w, "a raw plane")
            .expect_err("a placed declaration this road cannot state is a refusal");
        let said = format!("{why}");
        assert!(
            said.contains("U4g64tiled") && said.contains("byte order"),
            "the refusal must name the placement and why it cannot be met: {said}"
        );
    }

    fn the_unplaced_sibling_of_that_row_still_reads_it() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = raw_source(dir.path());
        let w = Weight::sym("proj", [ROWS, K], Dtype::U4g64);
        planes(&src, &w, "proj").expect("the canonical order is what an encode publishes");
    }

    fn the_mlx_road_lands_the_placed_order_and_bands_its_rows() {
        const ODD: u64 = 24;
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("affine.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let groups = (K / 64) as usize;
        for plane in ["proj.biases", "proj.scales"] {
            writer
                .add(
                    plane,
                    vec![ODD, groups as u64],
                    ztensor::Leaf::BF16,
                    &vec![0u8; ODD as usize * groups * 2],
                )
                .expect("factors land");
        }
        writer
            .add(
                "proj.weight",
                vec![ODD, K / 8],
                ztensor::Leaf::U32,
                &vec![0u8; (ODD * K / 8 * 4) as usize],
            )
            .expect("codes land");
        writer.finish().expect("the container closes");
        let src = ztensor::Source::open(&path).expect("it reads back");

        let w = Weight::sym("proj", [ODD, K], Dtype::U4g64tiled);
        let read = planes(&src, &w, "proj.weight").expect("MLX codes take the placed road");
        let codes = read
            .iter()
            .find(|t| t.name == "proj")
            .expect("the bank keeps its declared name");
        let checkpoint::contract::Expr::Repack { layout, to, .. } = &codes.expr else {
            panic!(
                "the placed road puts a Repack on the codes, got {:?}",
                codes.expr
            );
        };
        assert_eq!(*layout, RepackLayout::TiledAffineU4Weight);
        assert_eq!(
            to.shape,
            vec![32, K as i64],
            "24 rows band up to 32; no other road here rounds a row count"
        );
    }

    fn a_dense_row_is_untouched_by_the_guard() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let src = raw_source(dir.path());
        let w = Weight::sym("proj", [ROWS, K], Dtype::Bf16);
        planes(&src, &w, "proj").expect("bf16 in, bf16 out");
    }
}
