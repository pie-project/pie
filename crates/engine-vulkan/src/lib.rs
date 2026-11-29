pub mod api;
pub mod boot;
pub mod check;
pub mod chip;
pub mod comm;
pub mod device;
pub mod encode;
pub mod guest;
pub mod program;
pub mod rates;
pub(crate) mod record;
pub mod serve;
pub mod tune;
pub mod tuning;

pub use boot::open;

/// The fusions this backend implements.
pub static FUSIONS: std::sync::LazyLock<Vec<poem_compiler::fuse::Rule>> =
    std::sync::LazyLock::new(|| {
        vec![
            poem_compiler::fuse::rules::gdn_gates(),
            poem_compiler::fuse::rules::add_bias(),
            poem_compiler::fuse::rules::residual_add(),
            poem_compiler::fuse::rules::glu(),
            poem_compiler::fuse::rules::layernorm(),
            poem_compiler::fuse::rules::rmsnorm_gated(),
            poem_compiler::fuse::rules::res_blend(),
            poem_compiler::fuse::rules::rmsnorm(),
        ]
    });
