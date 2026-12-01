/// A fingerprint of this crate's sources, taken at build (`build.rs`):
/// what the programs its ops lower to depend on beside their tuning.
pub const SOURCE_FINGERPRINT: &str = env!("XLA_STABLEHLO_SOURCE_FINGERPRINT");

pub mod attn;
pub mod beam;
pub mod blocks;
pub mod check;
pub mod collective;
pub mod conv;
pub mod elemwise;
pub mod error;
pub mod gather;
pub mod hlo;
pub mod lanes;
pub mod linear;
pub mod mosaic;
pub mod pack;
pub mod sampling;
pub mod ssm;
pub mod synth;
pub mod tensor;
pub mod tuning;

pub use attn::{DecodePlan, PrefillPlan};
pub use check::elem_of;
pub use error::Error;
pub use tensor::{Bank, KvPool, Landing, Operand, RaggedTensor, RecurrentPool, Stored};
