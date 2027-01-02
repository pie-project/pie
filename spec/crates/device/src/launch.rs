//! Evidence for one build in one context. Never a device-wide capability.
use program::{Dispatch, Geometry, Width};
use target::Architecture;

#[derive(Clone, Copy)]
pub struct Function {
    pub max_threads: u32,
    pub subgroup: Option<Width>,
    pub linear_lanes: bool,
    pub static_shared_bytes: u64,
    pub max_dynamic_shared_bytes: u64,
}

impl Function {
    /// Necessary envelope check. CUDA additionally checks the actual selected
    /// mode, toolkit, opt-in, cluster attributes, residency and dependency flags.
    pub fn permits(&self, t: &Architecture, d: &Dispatch) -> bool {
        let (Some(limits), Some(grid)) = (t.dispatch_limits(), d.groups()) else {
            return false;
        };
        d.supported(t)
            && d.workgroup
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_some_and(|n| n <= self.max_threads)
            && d.dynamic_shared_bytes <= self.max_dynamic_shared_bytes
            && self
                .static_shared_bytes
                .checked_add(d.dynamic_shared_bytes)
                .is_some_and(|bytes| limits.permits(d.workgroup, grid, bytes))
            && (!d.requires_linear_lanes || self.linear_lanes)
            && match (d.width, self.subgroup) {
                (None, _) => true,
                (Some(w), Some(Width::Exact(n))) => {
                    w.accepts(n)
                        && match t {
                            Architecture::Rocm(g) => n == 32 && g.wave32 || n == 64 && g.wave64,
                            Architecture::Cuda(_) => n == 32,
                            Architecture::WebGpu(g) => g
                                .subgroups
                                .is_some_and(|s| (s.min_width..=s.max_width).contains(&n)),
                            _ => true,
                        }
                }
                (Some(w @ Width::AtLeast(_)), Some(Width::AtLeast(n))) => w.accepts(n),
                _ => false,
            }
    }
}

/// After producer success, before dereference. A zero count skips local work only.
pub fn indirect(geometry: &Geometry, bytes: u64, actual: [u32; 3]) -> bool {
    matches!(geometry,Geometry::Indirect{offset,max_groups,..}
        if offset.is_multiple_of(4) && offset.checked_add(12).is_some_and(|end|end<=bytes)
        && actual.into_iter().zip(max_groups).all(|(n,max)|n<=*max))
}
