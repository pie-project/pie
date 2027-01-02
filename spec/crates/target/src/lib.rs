//! Stable assumptions for compiling one execution path. See the [crate guide](../README.md).
#![forbid(unsafe_code)]

use spec_macros::spec;

pub mod cerebras;
pub mod cpu;
pub mod cuda;
pub mod metal;
pub mod rocm;
pub mod vulkan;
pub mod wgpu;
pub mod xla;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[spec(
    "An opened device publishes the guarantees of its enabled context. Replace the snapshot when those guarantees change. A synthetic value permits offline compilation only. Recheck assumptions on the actual device before use.",
    "A flag grants only the named guarantee. False grants nothing, including when probing failed. None on an optional limit means unknown. Omit inapplicable fields by construction. Estimates and diagnostic reasons stay with their owners.",
    "Equality covers compilation assumptions only. Never infer device identity, available libraries, build compatibility, memory reservations or peer access from it."
)]
pub enum Architecture {
    Cpu(cpu::Target),
    Cuda(cuda::Target),
    Rocm(rocm::Target),
    Metal(metal::Target),
    Vulkan(vulkan::Target),
    WebGpu(wgpu::Target),
    Xla(xla::Target),
    Cerebras(cerebras::Target),
}

/// Content identity for caching, authorization and offline deployment. Never a call index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Revision {
    pub name: String,
    pub revision: String,
}

/// Static guarantees for this exact revision and build mode. Zero is a guarantee too.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Implementation {
    pub id: Revision,
    pub mode: String,
    pub scratch_bound: u64,
    pub persistent_bound: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[spec(
    "Freeze all enabled guarantees, tool and library compatibility, build modes and installed identities before compilation. Canonicalize lists and reject ambiguous revisions. Compare the required facts with the live context before use.",
    "Exclude unproved implementations. Use verified upper bounds for hidden allocation and verified lower bounds for usable limits. Profiles cannot establish support. A build never feeds information back into compilation. Keep mandatory driver exclusions and watchdog limits effective without any file or timing probe.",
    "No addresses, queues, current free memory, observations from a request or mutable driver objects. A hypothetical target is valid for offline use."
)]
pub struct Target {
    pub architecture: Architecture,
    pub driver: Option<Revision>,
    pub toolchain: Option<Revision>,
    pub libraries: Vec<Revision>,
    pub installed: Vec<Implementation>,
}

impl Target {
    pub fn installed(&self, id: &Revision) -> Option<&Implementation> {
        let mut matches = self.installed.iter().filter(|entry| &entry.id == id);
        let entry = matches.next()?;
        (!id.name.is_empty()
            && !id.revision.is_empty()
            && !entry.mode.is_empty()
            && matches.next().is_none())
        .then_some(entry)
    }
}

/// Limits for storage bindings in one compute invocation. Count reflected storage bindings,
/// including implicit ones. Logical operand count can differ. Allocation size and uniform buffers have separate limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindingLimits {
    pub max_bytes: u64,
    pub max_bindings: u32,
    pub offset_alignment: u64,
    pub allow_overlap: bool,
}

impl BindingLimits {
    /// Check the table as a whole. A positive result grants no alias rights.
    pub fn permits_table(&self, count: usize, overlaps: bool) -> bool {
        count <= self.max_bindings as usize && (!overlaps || self.allow_overlap)
    }

    #[spec(
        "Check one storage view. The caller also checks the underlying allocation, alias rights and simultaneous binding count."
    )]
    pub fn permits_view(&self, offset: u64, bytes: u64) -> bool {
        self.offset_alignment != 0
            && offset.is_multiple_of(self.offset_alignment)
            && bytes <= self.max_bytes
            && offset.checked_add(bytes).is_some()
    }
}

/// Common bounds used by kernel scheduling and launch validation. A native
/// build can tighten these bounds for one particular entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DispatchLimits {
    pub workgroup: [u32; 3],
    pub max_threads: u32,
    pub grid: [u32; 3],
    pub shared_bytes: u64,
}

impl DispatchLimits {
    #[spec(
        "An empty operation must omit its launch. Check each dimension as well as the total thread count. Include static and dynamic shared storage."
    )]
    pub fn permits(&self, group: [u32; 3], grid: [u32; 3], shared: u64) -> bool {
        let fits = |shape: [u32; 3], limit: [u32; 3]| {
            shape
                .into_iter()
                .zip(limit)
                .all(|(n, max)| n > 0 && n <= max)
        };
        shared <= self.shared_bytes
            && fits(group, self.workgroup)
            && fits(grid, self.grid)
            && group
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_some_and(|n| n <= self.max_threads)
    }
}

impl Architecture {
    /// Only paths with a storage binding table share this check.
    /// Absence never authorizes an unchecked pointer or allocation.
    pub fn binding_limits(&self) -> Option<&BindingLimits> {
        match self {
            Self::Vulkan(t) => Some(&t.storage),
            Self::WebGpu(t) => Some(&t.storage),
            Self::Metal(t) => Some(&t.buffers),
            Self::Cpu(_) | Self::Cuda(_) | Self::Rocm(_) | Self::Xla(_) | Self::Cerebras(_) => None,
        }
    }

    pub fn dispatch_limits(&self) -> Option<&DispatchLimits> {
        match self {
            Self::Cuda(t) => Some(&t.launch),
            Self::Rocm(t) => Some(&t.launch),
            Self::Metal(t) => Some(&t.launch),
            Self::Vulkan(t) => Some(&t.launch),
            Self::WebGpu(t) => Some(&t.launch),
            Self::Cpu(_) | Self::Xla(_) | Self::Cerebras(_) => None,
        }
    }
}
