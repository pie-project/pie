//! Engine-owned device runtime helpers (guest ring channels, beam stepping,
//! page-plane copies, and CUDA/HIP Graph conditional/switch node setters).

pub use crate::kernels_cuda::runtime::{channel, graph};
