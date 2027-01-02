//! Requirements for one specialized kernel. The device checks the built function.
use target::{Architecture, cuda};

#[derive(Clone, Copy)]
pub enum Width {
    Exact(u32),
    AtLeast(u32),
}

impl Width {
    pub fn accepts(self, width: u32) -> bool {
        match self {
            Self::Exact(n) => n > 0 && n == width,
            Self::AtLeast(n) => n > 0 && n <= width,
        }
    }
}

pub struct Cuda {
    /// Select one mode for the exact SM given by the program target.
    pub mode: cuda::Variant,
    pub minimum_toolkit: (u16, u16),
    pub cluster: Option<[u32; 3]>,
    pub cooperative: bool,
    pub dependent: bool,
}

pub enum Geometry {
    Groups([u32; 3]),
    Threads([u32; 3]),
    /// Control is a logical operand index. The producer writes three u32s.
    Indirect {
        control: u32,
        offset: u64,
        max_groups: [u32; 3],
    },
}

pub struct Dispatch {
    pub workgroup: [u32; 3],
    pub geometry: Geometry,
    pub dynamic_shared_bytes: u64,
    pub width: Option<Width>,
    pub requires_linear_lanes: bool,
    pub cuda: Option<Cuda>,
}

impl Dispatch {
    pub fn groups(&self) -> Option<[u32; 3]> {
        match self.geometry {
            Geometry::Groups(g) | Geometry::Indirect { max_groups: g, .. } => Some(g),
            Geometry::Threads(n) => {
                if self.workgroup.contains(&0) {
                    return None;
                }
                Some(std::array::from_fn(|i| n[i].div_ceil(self.workgroup[i])))
            }
        }
    }

    pub fn supported(&self, t: &Architecture) -> bool {
        let (Some(limits), Some(grid)) = (t.dispatch_limits(), self.groups()) else {
            return false;
        };
        if !limits.permits(self.workgroup, grid, self.dynamic_shared_bytes)
            || matches!(self.geometry, Geometry::Threads(_)) && !matches!(t, Architecture::Metal(_))
            || self.requires_linear_lanes && self.width.is_none()
        {
            return false;
        }
        match (&self.cuda, t) {
            (Some(c), Architecture::Cuda(gpu)) => {
                if !gpu.modes.contains(&c.mode)
                    || c.cooperative && !gpu.cooperative_launch
                    || c.dependent && !gpu.programmatic_dependent_launch
                {
                    return false;
                }
                if let Some(shape) = c.cluster
                    && (shape.contains(&0)
                        || !grid
                            .into_iter()
                            .zip(shape)
                            .all(|(n, k)| n.is_multiple_of(k))
                        || !shape
                            .into_iter()
                            .try_fold(1u32, u32::checked_mul)
                            .zip(gpu.max_cluster_blocks)
                            .is_some_and(|(n, max)| n <= max))
                {
                    return false;
                }
            }
            (Some(_), _) | (None, Architecture::Cuda(_)) => return false,
            _ => {}
        }
        let Some(w) = self.width else { return true };
        match t {
            Architecture::Cuda(_) => w.accepts(32),
            Architecture::Rocm(g) => g.wave32 && w.accepts(32) || g.wave64 && w.accepts(64),
            Architecture::WebGpu(g) => g.subgroups.is_some_and(|s| match w {
                Width::Exact(_) => s.min_width == s.max_width && w.accepts(s.min_width),
                Width::AtLeast(_) => w.accepts(s.min_width),
            }),
            Architecture::Vulkan(g) => g.subgroup.is_some_and(|s| match w {
                Width::Exact(n) => s.can_request(n),
                Width::AtLeast(n) => s.guarantees_at_least(n) || s.can_request(n),
            }),
            Architecture::Metal(_) => matches!(w, Width::Exact(1..) | Width::AtLeast(1..)),
            _ => false,
        }
    }
}
