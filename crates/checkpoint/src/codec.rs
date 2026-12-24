pub mod cast;
pub mod coded;
pub mod e8m0;
pub mod fp8;
pub mod gguf_split;
#[cfg(feature = "import")]
pub mod mlx;
pub mod mxfp4;
pub mod mxfp8;
pub mod nvfp4;
pub mod ptq1_0;
pub mod rows;
pub mod tq1_0;
pub mod trellis;

use crate::error::Error;

fn invalid(message: impl Into<String>) -> Error {
    Error::Contract(message.into())
}
