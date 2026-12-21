//! The choice between the kernels that can serve a decode product, by their
//! times measured in place (`[rates] product_ns`): the shared table
//! ([`profile::routes`]), with this backend's two candidates.
//!
//! The two sum a product's K in different orders (a wavefront's lanes; the
//! matrix core's 16-row tiles), so a time never chooses between them: a
//! product both cover takes the skinny kernel, by stated rule.

pub use profile::routes::{Candidate, Kind, Reduction, Routes, Shape, Wanted, product_times};

/// A kernel that can serve a product: its code in `[rates] product_ns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kernel {
    /// The skinny kernel (`skinny_bf16`): a weight row a wavefront.
    Skinny = 0,
    /// The turned kernel (`skinnyt_bf16`): 16-row tiles through the matrix core.
    Turned = 1,
}

impl Kernel {
    /// The candidates of a product both cover, the stated one first.
    pub const CANDIDATES: [Candidate; 2] = [
        Candidate {
            code: Kernel::Skinny as u32,
            reduction: Reduction::Stated("wavefront"),
        },
        Candidate {
            code: Kernel::Turned as u32,
            reduction: Reduction::Stated("matrix core"),
        },
    ];

    /// The kernel coded `code`, where it is one of this backend's.
    #[must_use]
    pub fn of(code: u32) -> Option<Kernel> {
        [Kernel::Skinny, Kernel::Turned]
            .into_iter()
            .find(|k| *k as u32 == code)
    }
}

/// The kernel `routes` picks for `shape` (its weight `weight`), between the
/// skinny kernel (stated) and the turned kernel.
#[must_use]
pub fn pick(routes: &Routes, shape: Shape, weight: u64) -> Kernel {
    Kernel::of(routes.pick(shape, weight, &Kernel::CANDIDATES)).unwrap_or(Kernel::Skinny)
}
