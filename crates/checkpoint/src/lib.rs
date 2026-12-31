pub mod bicubic;
pub mod blobs;
pub mod codec;
pub mod consume;
pub mod contract;
pub mod dump;
pub mod error;
pub mod executor;
pub mod extent;
pub mod file;
pub mod layout;
pub mod overwrite;
pub mod plan;
pub mod recipe;
pub mod slice_recipe;
#[cfg(not(target_arch = "wasm32"))]
pub mod stream;

/// The block a serving artifact's digests each cover: small enough that a
/// load reading an expert, or a row of a table, checks the blocks it lies in.
pub const BLOCK_BYTES: u64 = 1 << 20;
/// Bytes per block of a plane read a few rows here and there: a page.
pub const ROW_BLOCK_BYTES: u64 = 4096;
mod term;

pub use term::{gguf_name, spec_of_term, term_of};
#[cfg(feature = "testkit")]
pub mod testkit;
pub mod types;
pub mod verify;
