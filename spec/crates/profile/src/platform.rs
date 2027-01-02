//! Examples of data each path can preserve. A preferred revision still needs independent approval.
use super::Fit;
use target::{Architecture, Revision};

pub enum Platform {
    Cpu {
        vector_widths: Vec<Fit<u32>>,
    },
    Cuda {
        gemm_routes: Vec<Fit<Revision>>,
    },
    Rocm {
        wave_preferences: Vec<Fit<u32>>,
    },
    Metal {
        qmm_split_thresholds: Vec<Fit<u32>>,
    },
    Vulkan {
        matrix_choices: Vec<Fit<Revision>>,
    },
    WebGpu {
        workgroup_shapes: Vec<Fit<[u32; 3]>>,
    },
    Xla {
        compilation_times: Vec<Fit<std::time::Duration>>,
    },
    Cerebras {
        fabric_cycles_per_hop: Vec<Fit<f64>>,
    },
}

impl Platform {
    pub(super) fn matches(&self, arch: &Architecture) -> bool {
        matches!(
            (self, arch),
            (Self::Cpu { .. }, Architecture::Cpu(_))
                | (Self::Cuda { .. }, Architecture::Cuda(_))
                | (Self::Rocm { .. }, Architecture::Rocm(_))
                | (Self::Metal { .. }, Architecture::Metal(_))
                | (Self::Vulkan { .. }, Architecture::Vulkan(_))
                | (Self::WebGpu { .. }, Architecture::WebGpu(_))
                | (Self::Xla { .. }, Architecture::Xla(_))
                | (Self::Cerebras { .. }, Architecture::Cerebras(_))
        )
    }
}
