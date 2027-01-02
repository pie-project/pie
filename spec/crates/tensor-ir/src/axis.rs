//! A length answers how many. A named axis also tells us which rows.
use crate::Value;
use dtype::{DType, Scalar};
use spec_macros::spec;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AxisId(pub u32);
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SymbolId(pub String);
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ExprId(pub u32);

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Axis {
    Dense(Extent),
    Named(AxisId),
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Extent {
    Fixed(u64),
    Symbol(SymbolId),
    Expr(ExprId),
    /// An earlier nonnegative scalar. Never infer availability from an allocation size.
    Value(Value),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Expr {
    Length(AxisId),
    Add(Extent, Extent),
    /// Reject a negative extent before use, including on dynamic paths.
    CheckedSub(Extent, Extent),
    Multiply(Extent, Extent),
    ExactDiv(Extent, Extent),
    CeilDiv(Extent, Extent),
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[spec(
    "Declare each named axis once per graph. Reject cycles through expressions, values or their producers. Check every size calculation, including divisibility, overflow and zero divisors.",
    "Only declared input restrictions limit legal calls. Keep sizing estimates and the current memory budget out of the graph."
)]
pub struct Axes {
    pub lengths: Vec<Extent>,
    pub expressions: Vec<Expr>,
}

impl Axes {
    pub fn extent(&self, id: AxisId) -> Option<&Extent> {
        self.lengths.get(id.0 as usize)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TensorType {
    pub dtype: DType,
    pub axes: Vec<Axis>,
    /// `Index<T>[R]` is stored as integers on R. Only active entries must address T.
    pub index_of: Option<AxisId>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Invalid {
    Axis,
    Index,
    Shape,
    Effect,
    Rule(String),
}

impl TensorType {
    #[spec(
        "A pointwise map requires equal axes after explicit broadcast. Matching lengths cannot rename an axis."
    )]
    pub fn aligned(&self, other: &Self) -> bool {
        self.axes == other.axes
    }

    #[spec(
        "Replace the selected axis with the index axes. Shared leading axes occur once. Check validity and bounds separately before lookup. Arithmetic on indices needs fresh evidence.",
        "A one-past-end boundary can delimit a segment but cannot index an element."
    )]
    pub fn gather(&self, axis: usize, indices: &Self, shared: usize) -> Result<Self, Invalid> {
        let target = match self.axes.get(axis).ok_or(Invalid::Axis)? {
            Axis::Named(id) => Some(*id),
            Axis::Dense(_) => None,
        };
        if indices.index_of != target
            || !matches!(
                indices.dtype,
                DType::Scalar(Scalar::Unsigned(_) | Scalar::Signed(_))
            )
        {
            return Err(Invalid::Index);
        }
        if shared > axis || indices.axes.get(..shared) != self.axes.get(..shared) {
            return Err(Invalid::Shape);
        }
        let mut result = self.clone();
        result
            .axes
            .splice(axis..=axis, indices.axes[shared..].iter().cloned());
        Ok(result)
    }
}
