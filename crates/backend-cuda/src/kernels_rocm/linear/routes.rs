//! The table of decode products' measured times (`[rates] product_ns`): the
//! shared one ([`profile::routes`]). No dense product of this backend has a
//! rival of its own order: where the turned kernel's rows
//! (`kernel.gemm.turn_*`) hold a product it takes it, and the skinny kernel
//! the rest, so the device's profile states each (`super::dense`).

pub use profile::routes::{Candidate, Kind, Reduction, Routes, Shape, Wanted, product_times};
