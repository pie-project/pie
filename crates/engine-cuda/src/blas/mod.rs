//! Engine-owned vendor BLAS accelerator layer (`cuBLAS` / `cuBLASLt` on CUDA,
//! `hipBLAS` / `hipBLASLt` on ROCm).
//!
//! Provides dense float GEMM primitives for both `floor/` (dense float matmul
//! baseline) and Tier-1 `blas_gemm(...)` passes, plus tile/wave queries for
//! roof-line scheduling.

pub use crate::kernels_cuda::linear::gemm::{matmul, matmul_f32};

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub use crate::kernels_cuda::linear::gemm::{
    Tile, cublas_lt_fp8, few_rows_grid, multiprocessors, skinny_rows, tile, tile_rows, waves,
};
