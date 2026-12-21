//! Host-only: the choice between the kernels that can serve a decode
//! product, by their times measured in place (`[rates] product_ns`): the
//! shared table ([`profile::routes`]) with this backend's candidates, the
//! skinny skeleton and cuBLASLt's first algorithms
//! ([`crate::kernels_cuda::linear::gemm::candidates`]).
//!
//! A candidate's code is its key in the profile: a hash of the device's
//! arch, its driver and cuBLASLt, the kernel's own code (a JIT kernel's
//! source, headers, options and instantiation; a cuBLASLt algorithm's
//! config) and the measuring method's version, never the pie version, so a
//! profile that holds a shape's candidates measures nothing again whatever
//! build reads it.
//!
//! The skinny skeleton sums in the tensor cores' order, and so do the
//! cuBLASLt algorithms the load finds landing its bits on the device it
//! runs on ([`crate::kernels_cuda::linear::gemm`]'s `order_check`): those
//! rival each other. Any other cuBLASLt algorithm
//! sums in an order cuBLASLt does not state, so it rivals no other
//! candidate: it serves only where it is the stated one.

pub use profile::routes::{Candidate, Kind, Reduction, Routes, Shape, Wanted, product_times};

/// The measuring method's version: a change to how a product is timed
/// measures every shape again (it is folded into each kernel's code).
pub const METHOD: u32 = 1;

/// The code a kernel whose own code fingerprints as `fingerprint` is kept
/// under on `platform` (the device's arch, driver and cuBLASLt).
#[must_use]
pub fn code(platform: &str, fingerprint: &str) -> u32 {
    let hash = crate::kernels_cuda::source::fnv1a64(
        format!("{platform}|{fingerprint}|method {METHOD}").as_bytes(),
    );
    (hash ^ (hash >> 32)) as u32
}
