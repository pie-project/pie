//! Concrete tensor geometry and execution layout. A descriptor owns no bytes.
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]
extern crate alloc;

mod layout;
pub mod parameter;
use alloc::{string::String, vec::Vec};
use dtype::DType;
pub use layout::{Layout, Packing, Plane, PlaneLayout, Records, Slice, Storage, storage_bytes};
use spec_macros::spec;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "All dimensions are concrete before a tensor enters an execution contract. Shape and element type alone carry no storage or identity."
)]
pub struct TensorType {
    pub element: DType,
    pub shape: Vec<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Invalid {
    Type(dtype::Invalid),
    Shape,
    Overflow,
    Slice,
    Layout,
    UnsupportedPacking(String),
}
impl From<dtype::Invalid> for Invalid {
    fn from(error: dtype::Invalid) -> Self {
        Self::Type(error)
    }
}

impl TensorType {
    #[spec("Check each shape product, including factors that survive an empty code axis.")]
    pub fn validate(&self) -> Result<(), Invalid> {
        fn visit(element: &DType, shape: &[u64]) -> Result<(), Invalid> {
            elements(shape)?;
            if let DType::Grouped {
                group,
                gain,
                offset,
                ..
            } = element
            {
                let factors = group.factor_shape(shape)?;
                visit(gain, &factors)?;
                if let dtype::Offset::Bias(t) | dtype::Offset::ZeroPoint(t) = offset {
                    visit(t, &factors)?;
                }
            }
            Ok(())
        }
        self.element.validate_shape(&self.shape)?;
        visit(&self.element, &self.shape)
    }
}

#[spec(
    "A scalar has one element. A zero dimension makes the product zero regardless of axis order."
)]
pub fn elements(shape: &[u64]) -> Result<u64, Invalid> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1_u64, |n, &d| n.checked_mul(d).ok_or(Invalid::Overflow))
}
