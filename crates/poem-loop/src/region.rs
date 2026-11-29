//! The region form: what a fused chain computes, a function of one row.
//!
//! Values `0..params.len()` are the parameters, each op's result the next
//! value. Every value is the row's (one element a column, `width` of them),
//! one a row (a scalar: a mean, an `rsqrt`, a layer's scale or a row's
//! position), or one a head (the row read as runs of `size` columns, its
//! heads: a head's mean square). An op over a row and a scalar, or a head's
//! value, reads the scalar at every column, the head's at each of its
//! columns. Values compute in f32 (or are bools, or the u32 a column's index
//! computes); `rounds` names the values rounded where they are defined,
//! each to the narrower dtype the unfused ops store it in, and read on as
//! rounded, so a fusion lands what the ops it replaces land. How a parameter
//! is stored (a row of its own, one every row reads, one element) is the
//! backend's, not the region's.

use std::fmt;

use dtype::Dtype;

/// A value of a region: a parameter, or an op's result.
pub type ValueId = u32;

/// What one value holds: the row's elements, one value a row, or one a
/// head of `size` columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Row,
    Scalar,
    Head(u32),
}

/// What a value's elements are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    F32,
    Bool,
    U32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Literal {
    F32(f32),
    Bool(bool),
    U32(u32),
}

/// Tier 2 specialization/launch scalar (`SpecScalar`, Axiom 3.2):
/// `eps`, `sm_scale`, `softcap`, activation enum, bool flags — passed as
/// launch-time scalars (CUDA/ROCm `Body` fields), MSL `[[function_constant(k)]]`,
/// or Slang `[SpecializationConstant]` (SPIR-V `OpSpecConstant` / WGSL `override`),
/// never triggering a recompile and never sizing an array (WGSL §7.3.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpecScalar {
    F32(f32),
    U32(u32),
    Bool(bool),
}

impl SpecScalar {
    /// Canonical 32-bit wire/ABI bits (IEEE-754 f32 bits, u32, or 0/1).
    #[must_use]
    pub const fn to_bits(self) -> u32 {
        match self {
            SpecScalar::F32(x) => x.to_bits(),
            SpecScalar::U32(u) => u,
            SpecScalar::Bool(b) => b as u32,
        }
    }

    #[must_use]
    pub const fn elem(self) -> Elem {
        match self {
            SpecScalar::F32(_) => Elem::F32,
            SpecScalar::U32(_) => Elem::U32,
            SpecScalar::Bool(_) => Elem::Bool,
        }
    }
}

/// Tier 1 compile-time structural stem (`ShapeStem`, Axiom 3.2):
/// array/register/workgroup sizes, unroll bounds, binding masks, dtypes, and
/// the region's op topology with Tier 2 scalar literals hoisted into positional
/// [`Op::Spec`] slots. Two regions differing only in `eps`, `sm_scale`,
/// `softcap`, or other hoisted scalars share the exact same [`ShapeStem`] and
/// compile cache key (0 extra compiles).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShapeStem {
    /// Deterministic hash of the canonicalized stem region.
    pub stem_hash: u64,
    pub width: u32,
    pub param_count: u32,
    pub result_count: u32,
    pub spec_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Exp,
    Log,
    Recip,
    Sin,
    Cos,
    Sqrt,
    Rsqrt,
    /// `tanh(x)`, as `tanhf` computes it.
    Tanh,
    /// `erf(x)`, as `erff` computes it.
    Erf,
    /// `floor(x)`, as `floorf` computes it.
    Floor,
    Neg,
    Abs,
    Sign,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Rem,
    Gt,
    Ge,
    Eq,
    Ne,
    Lt,
    Le,
    And,
    Or,
    /// `a` raised to `b` (f32).
    Pow,
}

impl Binary {
    /// Whether it compares two numbers into a bool.
    #[must_use]
    pub const fn compares(self) -> bool {
        matches!(
            self,
            Binary::Gt | Binary::Ge | Binary::Eq | Binary::Ne | Binary::Lt | Binary::Le
        )
    }

    /// Whether it joins two bools.
    #[must_use]
    pub const fn logic(self) -> bool {
        matches!(self, Binary::And | Binary::Or)
    }
}

/// A reduction over the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduce {
    Sum,
    Max,
    Min,
}

/// One primitive op of a region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Const(Literal),
    /// Tier 2 specialization/launch scalar slot (`SpecScalar`, Axiom 3.2).
    Spec(u32, Elem),
    Unary(Unary, ValueId),
    Binary(Binary, ValueId, ValueId),
    /// `cond ? a : b`.
    Select(ValueId, ValueId, ValueId),
    /// The value as `Elem` (a bool as 0 or 1, a number as whether it is
    /// nonzero).
    Cast(ValueId, Elem),
    /// A scalar, or a head's value, across the row.
    Broadcast(ValueId),
    /// The row combined into one value.
    Reduce(Reduce, ValueId),
    /// Each head of `size` columns of the row combined into one value.
    ReduceHeads(Reduce, ValueId, u32),
    /// `a * b + c`, rounded once (f32).
    Fma(ValueId, ValueId, ValueId),
    /// The column of each element (u32).
    Column,
    /// The row `src` at the column `at` names (u32), for each element: a
    /// gather within the row (a rotation's mate).
    Peer(ValueId, ValueId),
    /// Floor atom: unpack `bits` (`1`, `2`, `4`, or `8`) at `lane` (u32) from
    /// packed `word` (u32), sign-extending when `signed`, returning `F32`.
    BitUnpack {
        word: ValueId,
        lane: ValueId,
        bits: u8,
        signed: bool,
    },
    /// Floor atom: codebook LUT gather `table[index]` (row `table`, u32 `index`).
    CodebookLut {
        table: ValueId,
        index: ValueId,
    },
    /// Floor atom: IEEE/OCP minifloat decode (`to_f32`: u32 bits -> f32) or
    /// encode (`!to_f32`: f32 -> u32 bits) for `e4m3`, `e5m2`, `e2m1`, `ue8m0`.
    MinifloatCast {
        value: ValueId,
        fmt: crate::MinifloatFmt,
        to_f32: bool,
    },
}

impl Op {
    /// The values it reads, in order.
    #[must_use]
    pub fn args(&self) -> Vec<ValueId> {
        match *self {
            Op::Const(_) | Op::Spec(..) | Op::Column => Vec::new(),
            Op::Unary(_, a)
            | Op::Cast(a, _)
            | Op::Broadcast(a)
            | Op::Reduce(_, a)
            | Op::ReduceHeads(_, a, _)
            | Op::MinifloatCast { value: a, .. } => vec![a],
            Op::Binary(_, a, b)
            | Op::Peer(a, b)
            | Op::BitUnpack {
                word: a, lane: b, ..
            }
            | Op::CodebookLut {
                table: a, index: b, ..
            } => vec![a, b],
            Op::Select(c, a, b) | Op::Fma(c, a, b) => vec![c, a, b],
        }
    }
}

/// A function of one row: parameters in, primitive ops over them, results
/// out.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    /// The row's elements.
    pub width: u32,
    /// Values `0..n`: each parameter a row or one value a row, f32.
    pub params: Vec<Shape>,
    /// Their results numbered from `n`, in order.
    pub ops: Vec<Op>,
    /// What leaves the kernel; `results[k]` is written through output `k`.
    pub results: Vec<ValueId>,
    /// The values rounded where they are defined, each to a dtype narrower
    /// than the f32 it is computed in: the rounding points of the program
    /// the region came from. A result rounds by its store, its plane of the
    /// dtype it rounds to.
    pub rounds: Vec<(ValueId, Dtype)>,
}

/// Why a region is not a function of one row.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegionError {
    /// An op reads a value no earlier op defines.
    Undefined { op: u32, value: ValueId },
    /// An op over values it does not take (a number's op over bools, a
    /// reduction of a scalar, a broadcast of a row).
    Mistyped { op: u32 },
    /// A result that names no value.
    NoSuchResult { result: u32 },
    /// A rounding of no f32 value, or to a dtype that is not a narrower
    /// float.
    Rounding { value: ValueId },
    /// A row of no width.
    Width,
}

impl fmt::Display for RegionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegionError::Undefined { op, value } => {
                write!(
                    f,
                    "op {op} reads value {value}, which nothing before it defines"
                )
            }
            RegionError::Mistyped { op } => write!(f, "op {op} is over values it does not take"),
            RegionError::NoSuchResult { result } => {
                write!(f, "result {result} names a value nothing defines")
            }
            RegionError::Rounding { value } => write!(
                f,
                "value {value} is rounded, and it is no f32 value or rounded to no narrower float"
            ),
            RegionError::Width => f.write_str("the region's row is no element wide"),
        }
    }
}

impl std::error::Error for RegionError {}

impl Region {
    /// The shape and elements of every value, the parameters first, or why
    /// the region is not a function of one row.
    pub fn types(&self) -> Result<Vec<(Shape, Elem)>, RegionError> {
        if self.width == 0 {
            return Err(RegionError::Width);
        }
        let mut types: Vec<(Shape, Elem)> = self
            .params
            .iter()
            .map(|&shape| (shape, Elem::F32))
            .collect();
        for (op, at) in self.ops.iter().zip(0u32..) {
            let get = |v: ValueId| {
                types
                    .get(v as usize)
                    .copied()
                    .ok_or(RegionError::Undefined { op: at, value: v })
            };
            let mistyped = RegionError::Mistyped { op: at };
            // A row with anything is a row; a head's value with a scalar
            // one a head (of one size).
            let joined = |a: Shape, b: Shape| -> Result<Shape, RegionError> {
                Ok(match (a, b) {
                    (Shape::Row, _) | (_, Shape::Row) => Shape::Row,
                    (Shape::Head(x), Shape::Head(y)) if x != y => return Err(mistyped.clone()),
                    (Shape::Head(x), _) | (_, Shape::Head(x)) => Shape::Head(x),
                    (Shape::Scalar, Shape::Scalar) => Shape::Scalar,
                })
            };
            let ty = match *op {
                Op::Const(Literal::F32(_)) => (Shape::Scalar, Elem::F32),
                Op::Const(Literal::Bool(_)) => (Shape::Scalar, Elem::Bool),
                Op::Const(Literal::U32(_)) => (Shape::Scalar, Elem::U32),
                Op::Spec(_, elem) => (Shape::Scalar, elem),
                Op::Unary(unary, a) => {
                    let (shape, elem) = get(a)?;
                    let fits = match unary {
                        Unary::Not => elem == Elem::Bool,
                        Unary::Abs | Unary::Neg | Unary::Sign => elem != Elem::Bool,
                        _ => elem == Elem::F32,
                    };
                    if !fits {
                        return Err(mistyped);
                    }
                    (shape, elem)
                }
                Op::Binary(binary, a, b) => {
                    let ((sa, ea), (sb, eb)) = (get(a)?, get(b)?);
                    let fits = if binary.logic() {
                        ea == Elem::Bool && eb == Elem::Bool
                    } else if binary == Binary::Pow {
                        ea == Elem::F32 && eb == Elem::F32
                    } else {
                        ea == eb && ea != Elem::Bool
                    };
                    if !fits {
                        return Err(mistyped);
                    }
                    let elem = if binary.compares() || binary.logic() {
                        Elem::Bool
                    } else {
                        ea
                    };
                    (joined(sa, sb)?, elem)
                }
                Op::Select(c, a, b) => {
                    let ((sc, ec), (sa, ea), (sb, eb)) = (get(c)?, get(a)?, get(b)?);
                    if ec != Elem::Bool || ea != eb {
                        return Err(mistyped);
                    }
                    (joined(sc, joined(sa, sb)?)?, ea)
                }
                Op::Fma(a, b, c) => {
                    let ((sa, ea), (sb, eb), (sc, ec)) = (get(a)?, get(b)?, get(c)?);
                    if ea != Elem::F32 || eb != Elem::F32 || ec != Elem::F32 {
                        return Err(mistyped);
                    }
                    (joined(sa, joined(sb, sc)?)?, Elem::F32)
                }
                Op::Cast(a, elem) => (get(a)?.0, elem),
                Op::Broadcast(a) => {
                    let (shape, elem) = get(a)?;
                    if shape == Shape::Row {
                        return Err(mistyped);
                    }
                    (Shape::Row, elem)
                }
                Op::Reduce(_, a) => {
                    let (shape, elem) = get(a)?;
                    if shape != Shape::Row || elem != Elem::F32 {
                        return Err(mistyped);
                    }
                    (Shape::Scalar, Elem::F32)
                }
                Op::ReduceHeads(_, a, size) => {
                    let (shape, elem) = get(a)?;
                    if shape != Shape::Row
                        || elem != Elem::F32
                        || size == 0
                        || size % 8 != 0
                        || !(size / 8).is_power_of_two()
                        || !self.width.is_multiple_of(size)
                    {
                        return Err(mistyped);
                    }
                    (Shape::Head(size), Elem::F32)
                }
                Op::Column => (Shape::Row, Elem::U32),
                Op::Peer(src, at) => {
                    let ((ss, es), (sa, ea)) = (get(src)?, get(at)?);
                    if ss != Shape::Row || sa != Shape::Row || ea != Elem::U32 {
                        return Err(mistyped);
                    }
                    (Shape::Row, es)
                }
                Op::BitUnpack {
                    word,
                    lane,
                    bits,
                    ..
                } => {
                    let ((sw, ew), (sl, el)) = (get(word)?, get(lane)?);
                    if ew != Elem::U32
                        || el != Elem::U32
                        || !matches!(bits, 1 | 2 | 4 | 8)
                        || (sw != sl && sw != Shape::Scalar && sl != Shape::Scalar)
                    {
                        return Err(mistyped);
                    }
                    let shape = if sw == Shape::Row || sl == Shape::Row {
                        Shape::Row
                    } else if matches!(sw, Shape::Head(_)) {
                        sw
                    } else {
                        sl
                    };
                    (shape, Elem::F32)
                }
                Op::CodebookLut { table, index } => {
                    let ((st, et), (si, ei)) = (get(table)?, get(index)?);
                    if st != Shape::Row || si != Shape::Row || ei != Elem::U32 {
                        return Err(mistyped);
                    }
                    (Shape::Row, et)
                }
                Op::MinifloatCast { value, to_f32, .. } => {
                    let (sv, ev) = get(value)?;
                    let expected = if to_f32 { Elem::U32 } else { Elem::F32 };
                    if ev != expected {
                        return Err(mistyped);
                    }
                    (sv, if to_f32 { Elem::F32 } else { Elem::U32 })
                }
            };
            types.push(ty);
        }
        for (result, &value) in (0u32..).zip(&self.results) {
            if value as usize >= types.len() {
                return Err(RegionError::NoSuchResult { result });
            }
        }
        for &(value, dtype) in &self.rounds {
            let f32_value = types
                .get(value as usize)
                .is_some_and(|ty| ty.1 == Elem::F32);
            if !f32_value || !matches!(dtype, Dtype::Bf16 | Dtype::F16) {
                return Err(RegionError::Rounding { value });
            }
        }
        Ok(types)
    }

    /// The region's key: a hash of what it is (its width, parameters, ops,
    /// results and roundings), not of any text a backend writes for it.
    /// Two regions of one key are the same function.
    #[must_use]
    pub fn key(&self) -> u64 {
        crate::fnv1a64(format!("{self:?}").as_bytes())
    }

    /// The dtype `value` rounds to where it is defined, if it rounds.
    #[must_use]
    pub fn rounding(&self, value: ValueId) -> Option<Dtype> {
        self.rounds
            .iter()
            .find(|(v, _)| *v == value)
            .map(|(_, dtype)| *dtype)
    }

    /// Splits this region's constants into a Tier 1 compile-time [`ShapeStem`]
    /// (structural topology + array/workgroup/head sizes + algebraic identities)
    /// and Tier 2 [`SpecScalar`]s (e.g. `eps`, `sm_scale`, `softcap`, `theta`),
    /// returning `(canonical_region, stem, specs)`.
    ///
    /// Two regions that differ only in hoisted float scalars produce identical
    /// `canonical_region` and `stem.stem_hash` — zero extra compiles.
    /// Integer/array-sizing constants (`U32`, `width`, `ReduceHeads` head_dim)
    /// remain in Tier 1 so no specialization constant ever sizes an array
    /// (WGSL §7.3.2).
    #[must_use]
    pub fn hoist_spec_scalars(&self) -> (Region, ShapeStem, Vec<SpecScalar>) {
        /// Maximum Tier 2 scalar slots hoisted into a single kernel stem.
        const MAX_HOISTED: usize = 16;

        let is_algebraic_identity = |x: f32| -> bool {
            x == 0.0 || x == 1.0 || x == -1.0 || x == 2.0 || x == -2.0 || x == 0.5 || x == -0.5
        };

        let mut specs: Vec<SpecScalar> = Vec::new();
        let mut ops = self.ops.clone();
        // Preserve any already-explicit `Op::Spec` slots by counting them first.
        let explicit_max = ops
            .iter()
            .filter_map(|op| match *op {
                Op::Spec(slot, _) => Some(slot as usize + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if explicit_max == 0 {
            for op in &mut ops {
                if let Op::Const(Literal::F32(x)) = *op
                    && x.is_finite()
                    && !is_algebraic_identity(x)
                {
                    let bits = x.to_bits();
                    if let Some(existing) = specs
                        .iter()
                        .position(|s| matches!(s, SpecScalar::F32(v) if v.to_bits() == bits))
                    {
                        *op = Op::Spec(existing as u32, Elem::F32);
                    } else if specs.len() < MAX_HOISTED {
                        let slot = specs.len() as u32;
                        specs.push(SpecScalar::F32(x));
                        *op = Op::Spec(slot, Elem::F32);
                    }
                }
            }
        }
        let canonical = Region {
            width: self.width,
            params: self.params.clone(),
            ops,
            results: self.results.clone(),
            rounds: self.rounds.clone(),
        };
        let stem = ShapeStem {
            stem_hash: canonical.key(),
            width: canonical.width,
            param_count: canonical.params.len() as u32,
            result_count: canonical.results.len() as u32,
            spec_count: specs.len().max(explicit_max) as u32,
        };
        (canonical, stem, specs)
    }
}
