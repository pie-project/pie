//! The C++ every SIMT GPU backend compiles at runtime (NVRTC, hiprtc): one
//! text for the runtime and each emitted region, under a [`Dialect`] that
//! says what differs between the compilers.

pub mod fused;
pub mod matmul;
pub mod order;
pub mod region_analysis;
pub mod rows;
pub mod runtime;
pub mod sampler;
pub mod scan;
mod stream;
pub use stream::{emitted_order, folded_reductions, spent_values};
pub mod validate;

pub use fused::emit_fused_region;
pub use matmul::{emit_matmul_region, is_matmul_region};
pub use order::{emit_order_region, is_order_region};
pub use runtime::Dialect;
pub use scan::{emit_scan_region, is_scan_region};
pub use validate::{second_party_region_supported, validate_generated_region};

use crate::codegen::error::EmitError;
use crate::plan::{CompiledStage, Region};
use alloc::string::String;

pub fn emit_region(
    dialect: Dialect,
    entry_name: &str,
    stage: &CompiledStage,
    region: &Region,
    rows: &rows::Rows,
) -> Result<String, EmitError> {
    if is_order_region(stage, region) {
        return emit_order_region(dialect, entry_name, stage, region, rows);
    }
    if is_scan_region(stage, region) {
        return emit_scan_region(dialect, entry_name, stage, region);
    }
    if is_matmul_region(stage, region) {
        return emit_matmul_region(dialect, entry_name, stage, region);
    }
    if sampler::is_sampler_region(stage, region) {
        return sampler::emit_sampler_region(dialect, entry_name, stage, region);
    }
    emit_fused_region(dialect, entry_name, stage, region, rows)
}

fn valid_identifier(name: &str) -> bool {
    let alpha = |byte: u8| byte.is_ascii_alphabetic() || byte == b'_';
    let mut bytes = name.bytes();
    match bytes.next() {
        None => false,
        Some(first) if !alpha(first) => false,
        Some(_) => bytes.all(|byte| alpha(byte) || byte.is_ascii_digit()),
    }
}
