//! One kernel tree for Vulkan and WebGPU, in Slang. A unit under `kernels/`
//! is one algorithm; its `// pie:instantiate` lines name its entrypoints, and
//! build.rs compiles each to SPIR-V and WGSL as the features ask. Buffers hold
//! bf16 two to a word (`prim/bf16.slang`) and scalars sit in a `PIE_PARAMS`
//! block (`prim/params.slang`), so one source reads the same on both.

pub mod attn;
pub mod collective;
pub mod conv;
#[cfg(feature = "probe")]
pub mod cores;
pub mod elemwise;
pub mod encode;
pub mod error;
pub mod gather;
pub mod linear;
pub mod runtime;
pub mod sampling;
pub mod sources;
pub mod ssm;
pub mod synth;
pub mod tensor;

pub use encode::{
    ABSENT, Arg, ArgValue, Ctx, Element, Encode, Fire, Geometry, Grid, Naming, Target, Tier, reads,
};
pub use error::Error;
pub use sources::{
    CENSUS, POOL_OWN_MAX, SPIRV, WGSL, elements, holds_lanes, key, spirv, wgsl, wgsl_one_segment,
};
pub use tensor::{Bank, Comm, KvPool, RaggedTensor, Ring, SEGMENTS, Segments, Tensor, words_of};
