//! Linear algebra in every form, from `kernels/linear/`.

pub mod gemm;
pub mod glu;
pub mod heads;
pub mod kquant;
pub mod lora;
pub mod moe;
pub mod qmm;
pub mod qmv;
pub mod rel_bias;

#[cfg(test)]
mod dispatch_tests;
