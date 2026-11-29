pub mod adapter;
pub mod api;
pub mod beam;
pub mod bench;
pub mod boot;
pub mod chip;
pub mod chunks;
pub mod device;
mod dispatch;
pub mod dit;
pub mod emit;
mod error;
pub mod exec;
pub mod guest;
pub mod handle;
pub mod inputs;
pub mod lower;
pub mod mask;
pub mod pack;
pub mod pjrt;
pub mod program;
pub mod readout;
pub mod rows;
pub mod rs;
pub mod run;
pub mod serve;
pub mod settle;
pub mod snapshot;
pub mod store;
pub mod stored;
pub mod trace;
pub mod weights;
pub mod window;

pub use api::{ContractFor, DeviceBoot, Xla};
pub use boot::open;
pub use error::{Fault, Result, kernel};
pub use serve::{Boot, Fired, Lane, Media, Seated, Shell};

/// The fusions this backend implements: the routed MLP on one sort
/// (`kernels_xla::linear::moe::experts`) and a dense GeGLU's gate-up with its
/// GLU (`kernels_xla::linear::glu_gemm`), their parts run one by one where
/// the kernel declines them.
pub static FUSIONS: std::sync::LazyLock<Vec<poem_compiler::fuse::Rule>> =
    std::sync::LazyLock::new(|| {
        vec![
            poem_compiler::fuse::rules::moe_experts(),
            poem_compiler::fuse::rules::matmul_glu(&[poem_ir::GluAct::GegluTanh]),
            poem_compiler::fuse::rules::softcap(),
            poem_compiler::fuse::rules::mla_latents_rope(),
            poem_compiler::fuse::rules::mla_latents(),
            poem_compiler::fuse::rules::hc_mix(),
            poem_compiler::fuse::rules::hc_inject(),
            poem_compiler::fuse::rules::clamp(),
            poem_compiler::fuse::rules::standardize(),
            poem_compiler::fuse::rules::ple_gate(),
            poem_compiler::fuse::rules::hc_rmsnorm_f32(),
            poem_compiler::fuse::rules::hc_gates(),
            poem_compiler::fuse::rules::hc_collapse(),
            poem_compiler::fuse::rules::hc_fold(),
            poem_compiler::fuse::rules::merge_lse(),
            poem_compiler::fuse::rules::index_layernorm_rope(),
            poem_compiler::fuse::rules::index_rope(),
            poem_compiler::fuse::rules::gate_sigmoid_mul(),
            poem_compiler::fuse::rules::relu2(),
            poem_compiler::fuse::rules::moe_sigmoid_gate_add(),
            poem_compiler::fuse::rules::modulate(),
            poem_compiler::fuse::rules::moe_bias_sum(),
            poem_compiler::fuse::rules::add_bias(),
            poem_compiler::fuse::rules::gdn_gates(),
            poem_compiler::fuse::rules::residual_add(),
            poem_compiler::fuse::rules::glu(),
            poem_compiler::fuse::rules::layernorm(),
            poem_compiler::fuse::rules::rmsnorm_gated(),
            poem_compiler::fuse::rules::norm_gate(),
            poem_compiler::fuse::rules::res_blend(),
            poem_compiler::fuse::rules::rmsnorm(),
        ]
    });
