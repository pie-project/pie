//! Builds trusted tile algorithms in Rust.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use kernel_ir::{DType, Invalid, Kernel, View};

pub struct Product {
    pub left: View,
    pub right: View,
    pub output: View,
    pub codes: DType,
    pub accumulator: DType,
    pub factors: Vec<View>,
}

#[spec(
    "Trusted Rust builders return logical kernels. Preserve grouping, factor coordinates and accumulator precision."
)]
pub fn product(matrix: Product, expert_rows: Option<View>) -> Result<Kernel, Invalid> {
    sketch! { r#"
        Route each logical row to the selected expert when routing is supplied.
        Mask tails before loading. Interpret packed fields with their matching scales.
        Accumulate tiles in the requested precision and round at the declared boundary.
    "# }
}

#[spec(
    "Masked positions do not enter the normalization. State updates follow the declared row order."
)]
#[ensures(
    "Preserve the declared normalization axis, rounding and fully masked row behavior, including latent attention."
)]
pub fn attention(
    inputs: &[View],
    visibility: &View,
    output: View,
    accumulation: DType,
) -> Result<Kernel, Invalid> {
    sketch!(
        "Visit key blocks and carry a running maximum, sum and weighted output. Handle fully masked rows explicitly."
    )
}

#[spec("A recurrent update exposes the new state independently of the rows requested as output.")]
pub fn delta(inputs: &[View], prior: View, next: View, output: View) -> Result<Kernel, Invalid> {
    sketch!(
        "Scan the declared transitions. Preserve every rounding point where multiple products reuse state."
    )
}
