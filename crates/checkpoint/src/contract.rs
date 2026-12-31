use serde::{Deserialize, Serialize};

use crate::codec::coded::Code;
use crate::error::{Error, OrOverflow};
pub use crate::types::Visibility;
use crate::types::{Axis, DType, Encoding, QuantGranularity, RepackLayout, ScaleForm};

pub mod compile;
pub mod infer;
pub mod materialize;
pub mod rewrite;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Expr {
    Src(String),
    Out(String),
    Fill {
        value: u32,
        ty: TensorType,
    },
    /// A tensor the contract carries itself: values a model derives from what
    /// a checkpoint states rather than reads from its planes, laid out as `ty`
    /// stores them.
    Const {
        ty: TensorType,
        bytes: Vec<u8>,
    },
    Slice {
        src: Box<Expr>,
        axis: Axis,
        start: i64,
        len: i64,
    },
    Stride {
        src: Box<Expr>,
        axis: Axis,
        start: i64,
        len: i64,
        step: i64,
    },
    Gather {
        src: Box<Expr>,
        axis: Axis,
        indices: Vec<i64>,
    },
    Concat {
        axis: Axis,
        parts: Vec<Expr>,
    },
    Transmute {
        src: Box<Expr>,
        to: TensorType,
    },
    /// A rank's share of `src` along `axis`: one of `world / replicas`
    /// equal parts, the same one for each group of `replicas` ranks in a row.
    Shard {
        src: Box<Expr>,
        axis: Axis,
        replicas: u32,
    },
    /// An expert-parallel rank's slots of the routed bank `src`, whose
    /// leading axis is its `experts`: slot `s` of rank `r` holds expert
    /// `(r * slots + s) % experts`, the placement a group loads at.
    Experts {
        src: Box<Expr>,
        experts: i64,
        slots: i64,
    },
    SrcIndexed(String),
    Select {
        src: Box<Expr>,
        axis: Axis,
        stride: i64,
        len: i64,
    },
    Repack {
        src: Box<Expr>,
        layout: RepackLayout,
        to: TensorType,
    },
    /// `src` re-encoded as `to`. A block-scaled FP8 source read so states
    /// `chunks`, the shards its rows are stored cut into, each scaled apart
    /// (0: one grid over every row).
    Cast {
        src: Box<Expr>,
        to: Encoding,
        #[serde(default, skip_serializing_if = "is_zero")]
        chunks: u32,
    },
    Scale {
        src: Box<Expr>,
        factor: ScaleFactor,
    },
    Bias {
        src: Box<Expr>,
        by: BiasBy,
    },
    Unary {
        src: Box<Expr>,
        op: UnaryOp,
    },
    /// The operand summed over `axes`, each kept at extent 1; accumulated
    /// and held in f32 whatever the operand's dtype.
    Sum {
        src: Box<Expr>,
        axes: Vec<u32>,
    },
    /// The values a release's own codes hold, read out as `to`: `src` its
    /// first plane, `by` the others (each a declared tensor), `code` how.
    Coded {
        src: Box<Expr>,
        by: Vec<Expr>,
        code: Box<Code>,
        to: Encoding,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnaryOp {
    NegLn,
    Sqrt,
    Rsqrt,
    Sigmoid,
    Square,
    /// `1 / x`: a compressed-tensors global scale, which divides where modelopt's multiplies.
    Recip,
    /// `max(x, floor)`, the floor an f32's bits.
    AtLeast(u32),
    /// `x mod m`, non-negative: ids folded into the first `m` (a cut's
    /// experts). Integers land exactly.
    Rem(u32),
}

impl UnaryOp {
    #[must_use]
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Self::NegLn => (-x).ln(),
            Self::Sqrt => x.sqrt(),
            Self::Rsqrt => x.sqrt().recip(),
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Self::Square => x * x,
            Self::Recip => x.recip(),
            Self::AtLeast(floor) => x.max(f64::from(f32::from_bits(floor))),
            Self::Rem(m) => x.rem_euclid(f64::from(m)),
        }
    }

    #[must_use]
    pub fn defined_at(self, x: f64) -> bool {
        match self {
            Self::NegLn => x < 0.0,
            Self::Sqrt => x >= 0.0,
            Self::Rsqrt => x > 0.0,
            Self::Recip => x != 0.0 && !x.is_nan(),
            Self::Sigmoid | Self::Square | Self::AtLeast(_) | Self::Rem(_) => !x.is_nan(),
        }
    }

    #[must_use]
    pub const fn domain(self) -> &'static str {
        match self {
            Self::NegLn => "strictly negative",
            Self::Sqrt => "non-negative",
            Self::Rsqrt => "strictly positive",
            Self::Recip => "a non-zero number",
            Self::Sigmoid | Self::Square | Self::AtLeast(_) | Self::Rem(_) => "a number",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BiasBy {
    Uniform(u32),
    PerBlock { by: Box<Expr> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaleFactor {
    Uniform(u32),
    PerBlock { by: Box<Expr> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorType {
    pub shape: Vec<i64>,
    pub encoding: Encoding,
}

impl TensorType {
    pub fn new(shape: Vec<i64>, encoding: Encoding) -> Self {
        Self { shape, encoding }
    }

    pub fn raw(shape: Vec<i64>, dtype: DType) -> Self {
        Self {
            shape,
            encoding: Encoding::Raw(dtype),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn element_count(&self) -> Result<i64, Error> {
        self.shape.iter().try_fold(1_i64, |acc, dim| {
            acc.checked_mul(*dim)
                .or_overflow(format!("shape {:?} overflows i64", self.shape))
        })
    }

    pub fn byte_size(&self) -> Result<u64, Error> {
        crate::types::encoding_nbytes(&self.shape, &self.encoding).ok_or_else(|| {
            Error::Contract(format!(
                "shape {:?} of {:?} has no whole-byte size",
                self.shape, self.encoding
            ))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisLeg {
    pub extent: i64,
    pub replicas: u32,
}

impl AxisLeg {
    #[must_use]
    pub const fn new(extent: i64, replicas: u32) -> Self {
        Self { extent, replicas }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorContract {
    pub name: String,
    pub expr: Expr,
    pub shape: Option<Vec<i64>>,
    pub encoding: Encoding,
    pub scales: Option<Scales>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_points: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite_axis: Option<(Axis, Vec<AxisLeg>)>,
    #[serde(default)]
    pub visibility: Visibility,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scales {
    pub of: String,
    pub granularity: QuantGranularity,
    pub group_size: u32,
    pub channel_axis: u32,
    pub form: ScaleForm,
}

impl TensorContract {
    pub fn new(name: impl Into<String>, expr: Expr, shape: Vec<i64>, encoding: Encoding) -> Self {
        Self {
            name: name.into(),
            expr,
            shape: Some(shape),
            encoding,
            scales: None,
            zero_points: None,
            composite_axis: None,
            visibility: Visibility::Public,
        }
    }

    pub fn inferred(name: impl Into<String>, expr: Expr, encoding: Encoding) -> Self {
        Self {
            name: name.into(),
            expr,
            shape: None,
            encoding,
            scales: None,
            zero_points: None,
            composite_axis: None,
            visibility: Visibility::Public,
        }
    }

    pub fn internal(mut self) -> Self {
        self.visibility = Visibility::Internal;
        self
    }

    pub fn scaling(mut self, scales: Scales) -> Self {
        self.scales = Some(scales);
        self
    }

    pub fn offsetting(mut self, of: impl Into<String>) -> Self {
        self.zero_points = Some(of.into());
        self
    }

    #[must_use]
    pub fn with_composite_axis(mut self, axis: u8, legs: Vec<AxisLeg>) -> Self {
        self.composite_axis = Some((Axis(axis), legs));
        self
    }
}

/// How a backend asks for the contract a trace's params land from a
/// checkpoint by (the runtime's `contract_for`), over the trace type `T`.
pub type ContractFor<T> = fn(&T, &std::path::Path) -> Result<ModelContract, String>;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelContract {
    pub alignment: u32,
    pub tensors: Vec<TensorContract>,
    #[serde(default)]
    pub groups: Vec<GroupContract>,
    /// The block factors (or e8m0 exponents) each release's FP8 plane read
    /// through a cast is scaled by, by the plane's name, as its import states
    /// them: a release spells them beside its codes, and only its reader
    /// names them. A `.zt`'s typed planes state their own.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub factors: std::collections::BTreeMap<String, String>,
}

impl ModelContract {
    /// The stored plane the tensor `name` is, byte for byte, where it is one:
    /// a tensor the contract reads whole from a plane (`Src`), or one it
    /// declares nothing of, by its own name. `None` for a tensor the contract
    /// derives, cuts or re-encodes, which lands through the contract.
    #[must_use]
    pub fn stored_plane<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        match self.tensors.iter().find(|tensor| tensor.name == name) {
            None => Some(name),
            Some(tensor) => match &tensor.expr {
                Expr::Src(plane) => Some(plane),
                _ => None,
            },
        }
    }

    /// The checkpoint's planes the tensor `name` is read of, through those the
    /// contract computes between: a joined weight's legs', where it holds them
    /// apart.
    #[must_use]
    pub fn read_of<'a>(&'a self, name: &'a str) -> Vec<&'a str> {
        let (mut planes, mut under, mut seen) = (Vec::new(), vec![name], Vec::new());
        while let Some(name) = under.pop() {
            let Some(tensor) = self.tensors.iter().find(|tensor| tensor.name == name) else {
                continue;
            };
            if seen.contains(&name) {
                continue;
            }
            seen.push(name);
            planes.extend(tensor.expr.sources());
            under.extend(tensor.expr.outputs());
        }
        planes
    }

    /// Whether the tensor `name` reads its plane's bytes as stored, whole or
    /// a run of them ([`Expr::reads_as_stored`]); one the contract declares
    /// nothing of does.
    #[must_use]
    pub fn reads_as_stored(&self, name: &str) -> bool {
        self.tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .is_none_or(|tensor| tensor.expr.reads_as_stored())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupContract {
    pub name: String,
    pub arity: u32,
    pub tensors: Vec<TensorContract>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition {
    pub rank: u32,
    pub world: u32,
}

impl Partition {
    pub const WHOLE: Self = Self { rank: 0, world: 1 };

    pub fn new(rank: u32, world: u32) -> Self {
        Self { rank, world }
    }

    /// The partition among groups of `replicas` ranks in a row, each group
    /// holding one share. The whole is one share however it is replicated.
    pub fn grouped(self, replicas: u32) -> Result<Self, Error> {
        if self.world <= 1 {
            return Ok(Self::WHOLE);
        }
        let replicas = replicas.max(1);
        if !self.world.max(1).is_multiple_of(replicas) {
            return Err(Error::Shard(format!(
                "tp_size {} is no whole number of groups of {replicas} ranks",
                self.world
            )));
        }
        Ok(Self {
            rank: self.rank / replicas,
            world: self.world.max(1) / replicas,
        })
    }
}

impl Default for Partition {
    fn default() -> Self {
        Self::WHOLE
    }
}

pub fn local_range(full: i64, world: u32, rank: u32, what: &str) -> Result<(i64, i64), Error> {
    let world = world.max(1);
    if rank >= world {
        return Err(Error::Shard(format!(
            "tp_rank {rank} is out of range for tp_size {world}; ranks are 0..{world}"
        )));
    }
    let world = i64::from(world);
    if full % world != 0 {
        return Err(Error::Shard(format!(
            "{what} is {full}, which tp_size {world} does not divide; use a \
             tp_size that divides it or run single-GPU"
        )));
    }
    let local = full / world;
    Ok((i64::from(rank) * local, local))
}

pub fn resolve_extents(requested: &[i64], total: i64) -> Result<Vec<i64>, Error> {
    if requested.is_empty() {
        return Err(Error::Contract(
            "Transmute needs at least one extent".to_string(),
        ));
    }
    let mut wildcard = None;
    let mut known = 1_i64;
    for (index, extent) in requested.iter().enumerate() {
        match *extent {
            -1 if wildcard.is_some() => {
                return Err(Error::Contract(
                    "Transmute allows at most one -1 extent".to_string(),
                ));
            }
            -1 => wildcard = Some(index),
            extent if extent < 1 => {
                return Err(Error::Contract(format!(
                    "Transmute extent {extent} must be >= 1 or -1"
                )));
            }
            extent => {
                known = known
                    .checked_mul(extent)
                    .or_overflow("Transmute extent overflows i64")?;
            }
        }
    }
    let mut shape = requested.to_vec();
    match wildcard {
        Some(index) if known > 0 && total % known == 0 => shape[index] = total / known,
        Some(_) => {
            return Err(Error::Contract(format!(
                "Transmute to {requested:?} does not divide {total} elements evenly"
            )));
        }
        None if known == total => {}
        None => {
            return Err(Error::Contract(format!(
                "Transmute to {requested:?} is {known} elements, not the {total} the operand's bytes hold"
            )));
        }
    }
    Ok(shape)
}

impl Expr {
    /// Whether this reads its source's bytes as they are stored: a plane, or
    /// a run of one (a slice, a rank's share, an expert's slots), never a
    /// re-encoding, a repack, its rows gathered in another order or a value
    /// the contract derives. A load maps such a tensor out of the file; every
    /// other one lands through the contract.
    #[must_use]
    pub fn reads_as_stored(&self) -> bool {
        match self {
            Expr::Src(_) | Expr::SrcIndexed(_) => true,
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Shard { src, .. }
            | Expr::Experts { src, .. }
            | Expr::Select { src, .. } => src.reads_as_stored(),
            _ => false,
        }
    }

    pub fn node_name(&self) -> &'static str {
        match self {
            Expr::Src(_) => "Src",
            Expr::Out(_) => "Out",
            Expr::Fill { .. } => "Fill",
            Expr::Const { .. } => "Const",
            Expr::Slice { .. } => "Slice",
            Expr::Stride { .. } => "Stride",
            Expr::Gather { .. } => "Gather",
            Expr::Concat { .. } => "Concat",
            Expr::Transmute { .. } => "Transmute",
            Expr::Shard { .. } => "Shard",
            Expr::Experts { .. } => "Experts",
            Expr::Repack { .. } => "Repack",
            Expr::Cast { .. } => "Cast",
            Expr::Scale { .. } => "Scale",
            Expr::Bias { .. } => "Bias",
            Expr::Unary { .. } => "Unary",
            Expr::Sum { .. } => "Sum",
            Expr::Coded { .. } => "Coded",
            Expr::SrcIndexed(_) => "SrcIndexed",
            Expr::Select { .. } => "Select",
        }
    }

    #[must_use]
    pub fn is_sharded(&self) -> bool {
        match self {
            Expr::Shard { .. } | Expr::Experts { .. } => true,
            Expr::Src(_)
            | Expr::Out(_)
            | Expr::Fill { .. }
            | Expr::Const { .. }
            | Expr::SrcIndexed(_) => false,
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Gather { src, .. }
            | Expr::Select { src, .. }
            | Expr::Transmute { src, .. }
            | Expr::Repack { src, .. }
            | Expr::Unary { src, .. }
            | Expr::Sum { src, .. }
            | Expr::Cast { src, .. } => src.is_sharded(),
            Expr::Bias { src, by } => {
                src.is_sharded()
                    || match by {
                        BiasBy::Uniform(_) => false,
                        BiasBy::PerBlock { by } => by.is_sharded(),
                    }
            }
            Expr::Scale { src, factor } => {
                src.is_sharded()
                    || match factor {
                        ScaleFactor::Uniform(_) => false,
                        ScaleFactor::PerBlock { by } => by.is_sharded(),
                    }
            }
            Expr::Concat { parts, .. } => parts.iter().any(Expr::is_sharded),
            Expr::Coded { src, by, .. } => src.is_sharded() || by.iter().any(Expr::is_sharded),
        }
    }

    pub fn src(name: impl Into<String>) -> Self {
        Expr::Src(name.into())
    }

    pub fn out(name: impl Into<String>) -> Self {
        Expr::Out(name.into())
    }

    pub fn src_indexed(template: impl Into<String>) -> Self {
        Expr::SrcIndexed(template.into())
    }

    pub fn select(self, axis: u8, stride: i64, len: i64) -> Self {
        Expr::Select {
            src: Box::new(self),
            axis: Axis(axis),
            stride,
            len,
        }
    }

    pub fn slice(self, axis: u8, start: i64, len: i64) -> Self {
        Expr::Slice {
            src: Box::new(self),
            axis: Axis(axis),
            start,
            len,
        }
    }

    pub fn stride(self, axis: u8, start: i64, len: i64, step: i64) -> Self {
        Expr::Stride {
            src: Box::new(self),
            axis: Axis(axis),
            start,
            len,
            step,
        }
    }

    pub fn gather(self, axis: u8, indices: Vec<i64>) -> Self {
        Expr::Gather {
            src: Box::new(self),
            axis: Axis(axis),
            indices,
        }
    }

    pub fn concat(axis: u8, parts: Vec<Expr>) -> Self {
        Expr::Concat {
            axis: Axis(axis),
            parts,
        }
    }

    /// The tensor `bytes` hold, laid out as `ty` stores it.
    pub fn constant(ty: TensorType, bytes: Vec<u8>) -> Self {
        Expr::Const { ty, bytes }
    }

    pub fn fill(value: f32, ty: TensorType) -> Self {
        Expr::Fill {
            value: value.to_bits(),
            ty,
        }
    }

    pub fn transmute(self, to: TensorType) -> Self {
        Expr::Transmute {
            src: Box::new(self),
            to,
        }
    }

    pub fn repack(self, layout: RepackLayout, to: TensorType) -> Self {
        Expr::Repack {
            src: Box::new(self),
            layout,
            to,
        }
    }

    pub fn cast(self, to: Encoding) -> Self {
        self.cast_chunked(to, 0)
    }

    /// [`Expr::cast`] of a block-scaled FP8 source whose rows are stored cut
    /// into `chunks` shards, each under a factor grid of its own.
    pub fn cast_chunked(self, to: Encoding, chunks: u32) -> Self {
        Expr::Cast {
            src: Box::new(self),
            to,
            chunks,
        }
    }

    pub fn scale(self, factor: f32) -> Self {
        Expr::Scale {
            src: Box::new(self),
            factor: ScaleFactor::Uniform(factor.to_bits()),
        }
    }

    pub fn unary(self, op: UnaryOp) -> Self {
        Expr::Unary {
            src: Box::new(self),
            op,
        }
    }

    /// The values summed over `axes`, each kept at extent 1.
    pub fn sum(self, axes: Vec<u32>) -> Self {
        Expr::Sum {
            src: Box::new(self),
            axes,
        }
    }

    /// The values this release plane's codes hold, read with the declared
    /// tensors `by` ([`Expr::Coded`]).
    pub fn coded(self, by: Vec<Expr>, code: Code, to: Encoding) -> Self {
        Expr::Coded {
            src: Box::new(self),
            by,
            code: Box::new(code),
            to,
        }
    }

    pub fn bias(self, by: f32) -> Self {
        Expr::Bias {
            src: Box::new(self),
            by: BiasBy::Uniform(by.to_bits()),
        }
    }

    pub fn bias_per_block(self, by: Expr) -> Self {
        Expr::Bias {
            src: Box::new(self),
            by: BiasBy::PerBlock { by: Box::new(by) },
        }
    }

    pub fn scale_per_block(self, by: Expr) -> Self {
        Expr::Scale {
            src: Box::new(self),
            factor: ScaleFactor::PerBlock { by: Box::new(by) },
        }
    }

    pub fn shard(self, axis: u8) -> Self {
        self.shard_among(axis, 1)
    }

    /// An expert-parallel rank's `slots` of this bank of `experts`
    /// ([`Expr::Experts`]).
    #[must_use]
    pub fn experts(self, experts: i64, slots: i64) -> Self {
        Expr::Experts {
            src: Box::new(self),
            experts,
            slots,
        }
    }

    /// A rank's share of this along `axis`, each share held by `replicas`
    /// ranks in a row.
    pub fn shard_among(self, axis: u8, replicas: u32) -> Self {
        Expr::Shard {
            src: Box::new(self),
            axis: Axis(axis),
            replicas,
        }
    }

    pub fn is_affine(&self) -> bool {
        match self {
            Expr::Src(_)
            | Expr::Out(_)
            | Expr::Fill { .. }
            | Expr::Const { .. }
            | Expr::SrcIndexed(_) => true,
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Gather { src, .. }
            | Expr::Transmute { src, .. } => src.is_affine(),
            Expr::Concat { parts, .. } => parts.iter().all(Expr::is_affine),
            Expr::Shard { src, .. } | Expr::Select { src, .. } | Expr::Experts { src, .. } => {
                src.is_affine()
            }
            Expr::Repack { .. }
            | Expr::Cast { .. }
            | Expr::Scale { .. }
            | Expr::Bias { .. }
            | Expr::Unary { .. }
            | Expr::Sum { .. }
            | Expr::Coded { .. } => false,
        }
    }

    pub fn sources(&self) -> Vec<&str> {
        let mut found = Vec::new();
        self.visit_sources(&mut found);
        found
    }

    fn visit_sources<'a>(&'a self, found: &mut Vec<&'a str>) {
        self.visit(&mut |expr| {
            if let Expr::Src(name) = expr {
                found.push(name.as_str());
            }
        });
    }

    pub fn outputs(&self) -> Vec<&str> {
        let mut found = Vec::new();
        self.visit(&mut |expr| {
            if let Expr::Out(name) = expr {
                found.push(name.as_str());
            }
        });
        found
    }

    pub fn visit<'a>(&'a self, seen: &mut impl FnMut(&'a Expr)) {
        seen(self);
        match self {
            Expr::Src(_)
            | Expr::Out(_)
            | Expr::Fill { .. }
            | Expr::Const { .. }
            | Expr::SrcIndexed(_) => {}
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Gather { src, .. }
            | Expr::Transmute { src, .. }
            | Expr::Repack { src, .. }
            | Expr::Shard { src, .. }
            | Expr::Experts { src, .. }
            | Expr::Select { src, .. }
            | Expr::Unary { src, .. }
            | Expr::Sum { src, .. }
            | Expr::Cast { src, .. } => src.visit(seen),
            Expr::Bias { src, by } => {
                src.visit(seen);
                if let BiasBy::PerBlock { by } = by {
                    by.visit(seen);
                }
            }
            Expr::Scale { src, factor } => {
                src.visit(seen);
                if let ScaleFactor::PerBlock { by } = factor {
                    by.visit(seen);
                }
            }
            Expr::Concat { parts, .. } => {
                for part in parts {
                    part.visit(seen);
                }
            }
            Expr::Coded { src, by, .. } => {
                src.visit(seen);
                for part in by {
                    part.visit(seen);
                }
            }
        }
    }

    pub fn map_children(
        self,
        mut f: impl FnMut(Expr) -> Result<Expr, Error>,
    ) -> Result<Expr, Error> {
        let mut boxed = |src: Box<Expr>| -> Result<Box<Expr>, Error> { Ok(Box::new(f(*src)?)) };
        Ok(match self {
            Expr::Src(_)
            | Expr::Out(_)
            | Expr::Fill { .. }
            | Expr::Const { .. }
            | Expr::SrcIndexed(_) => self,
            Expr::Slice {
                src,
                axis,
                start,
                len,
            } => Expr::Slice {
                src: boxed(src)?,
                axis,
                start,
                len,
            },
            Expr::Stride {
                src,
                axis,
                start,
                len,
                step,
            } => Expr::Stride {
                src: boxed(src)?,
                axis,
                start,
                len,
                step,
            },
            Expr::Gather { src, axis, indices } => Expr::Gather {
                src: boxed(src)?,
                axis,
                indices,
            },
            Expr::Select {
                src,
                axis,
                stride,
                len,
            } => Expr::Select {
                src: boxed(src)?,
                axis,
                stride,
                len,
            },
            Expr::Transmute { src, to } => Expr::Transmute {
                src: boxed(src)?,
                to,
            },
            Expr::Repack { src, layout, to } => Expr::Repack {
                src: boxed(src)?,
                layout,
                to,
            },
            Expr::Unary { src, op } => Expr::Unary {
                src: boxed(src)?,
                op,
            },
            Expr::Sum { src, axes } => Expr::Sum {
                src: boxed(src)?,
                axes,
            },
            Expr::Coded { src, by, code, to } => Expr::Coded {
                src: boxed(src)?,
                by: by.into_iter().map(f).collect::<Result<_, _>>()?,
                code,
                to,
            },
            Expr::Cast { src, to, chunks } => Expr::Cast {
                src: boxed(src)?,
                to,
                chunks,
            },
            Expr::Scale { src, factor } => Expr::Scale {
                src: boxed(src)?,
                factor: match factor {
                    ScaleFactor::PerBlock { by } => ScaleFactor::PerBlock { by: boxed(by)? },
                    uniform => uniform,
                },
            },
            Expr::Bias { src, by } => Expr::Bias {
                src: boxed(src)?,
                by: match by {
                    BiasBy::PerBlock { by } => BiasBy::PerBlock { by: boxed(by)? },
                    uniform => uniform,
                },
            },
            Expr::Shard {
                src,
                axis,
                replicas,
            } => Expr::Shard {
                src: boxed(src)?,
                axis,
                replicas,
            },
            Expr::Experts {
                src,
                experts,
                slots,
            } => Expr::Experts {
                src: boxed(src)?,
                experts,
                slots,
            },
            Expr::Concat { axis, parts } => Expr::Concat {
                axis,
                parts: parts.into_iter().map(f).collect::<Result<_, _>>()?,
            },
        })
    }
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

#[cfg(test)]
mod as_stored_tests {
    use super::*;
    use crate::types::DType;

    fn tensor(name: &str, expr: Expr) -> TensorContract {
        TensorContract::new(name, expr, vec![4, 4], Encoding::Raw(DType::Bf16))
    }

    /// A load maps a plane out of the file only where the contract reads
    /// its bytes as stored; a re-encoded or derived one lands through it.
    #[test]
    fn only_a_plane_read_as_stored_is_mapped() {
        let to = TensorType::new(vec![4, 4], Encoding::Raw(DType::Bf16));
        let contract = ModelContract {
            tensors: vec![
                tensor("whole", Expr::src("whole")),
                tensor("renamed", Expr::src("stored")),
                tensor("share", Expr::src("share").shard(0)),
                tensor("cast", Expr::src("cast").transmute(to)),
                tensor("turned", Expr::src("turned").gather(0, vec![0, 2, 1, 3])),
            ],
            ..ModelContract::default()
        };
        assert_eq!(contract.stored_plane("whole"), Some("whole"));
        assert_eq!(contract.stored_plane("renamed"), Some("stored"));
        assert_eq!(contract.stored_plane("undeclared"), Some("undeclared"));
        assert_eq!(contract.stored_plane("share"), None);
        assert_eq!(contract.stored_plane("cast"), None);
        assert!(contract.reads_as_stored("share"));
        assert!(contract.reads_as_stored("undeclared"));
        assert!(!contract.reads_as_stored("cast"));
        assert!(!contract.reads_as_stored("turned"));
    }
}
