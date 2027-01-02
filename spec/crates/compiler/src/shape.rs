//! Substitute known sizes once. A dynamic extent remains a dependency.
use std::collections::HashMap;
use tensor::TensorType;
use tensor_ir::{Axes, Axis, Expr, Extent, SymbolId, TensorType as Logical};

#[derive(Debug, Eq, PartialEq)]
pub enum Error {
    Unbound(Extent),
    ConflictingBinding(SymbolId),
    UnknownAxis,
    Invalid(tensor::Invalid),
}

pub struct Bindings(HashMap<SymbolId, u64>);

impl Bindings {
    pub fn new(entries: &[(SymbolId, u64)]) -> Result<Self, Error> {
        let mut sizes = HashMap::new();
        for (name, n) in entries {
            if sizes.insert(name.clone(), *n).is_some_and(|old| old != *n) {
                return Err(Error::ConflictingBinding(name.clone()));
            }
        }
        Ok(Self(sizes))
    }

    fn bind(&self, e: &mut Extent) {
        if let Extent::Symbol(id) = e
            && let Some(&n) = self.0.get(id)
        {
            *e = Extent::Fixed(n);
        }
    }

    pub fn specialize(&self, axes: &mut Axes, values: &mut [Logical]) {
        for length in &mut axes.lengths {
            self.bind(length);
        }
        for expression in &mut axes.expressions {
            match expression {
                Expr::Length(_) => (),
                Expr::Add(a, b)
                | Expr::CheckedSub(a, b)
                | Expr::Multiply(a, b)
                | Expr::ExactDiv(a, b)
                | Expr::CeilDiv(a, b) => {
                    self.bind(a);
                    self.bind(b);
                }
            }
        }
        for value in values {
            for axis in &mut value.axes {
                if let Axis::Dense(e) = axis {
                    self.bind(e);
                }
            }
        }
    }
}

/// Obtain concrete geometry only where required, after folding any known expressions.
/// Keep the logical type for subsequent row checks.
pub fn concrete(value: &Logical, axes: &Axes) -> Result<TensorType, Error> {
    let shape = value
        .axes
        .iter()
        .map(|axis| {
            let extent = match axis {
                Axis::Named(id) => axes.extent(*id).ok_or(Error::UnknownAxis)?,
                Axis::Dense(e) => e,
            };
            match extent {
                Extent::Fixed(n) => Ok(*n),
                other => Err(Error::Unbound(other.clone())),
            }
        })
        .collect::<Result<_, _>>()?;
    let tensor = TensorType {
        element: value.dtype.clone(),
        shape,
    };
    tensor.validate().map_err(Error::Invalid)?;
    Ok(tensor)
}
