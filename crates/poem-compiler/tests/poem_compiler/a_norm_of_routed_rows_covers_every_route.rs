//! A value of routed rows (`[TokensTimes(k), W]`, a token's `k` routes) is
//! bucketed by its tokens: a norm over it covers `k` rows a bucket row.
//! Ergo norms its routed experts' outputs; a cover launching only the
//! tokens' rows left every route past the first unnormed.

use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{BoundAttr, Dtype, KernelImpl, PassOp};

const TOKENS: u32 = 4;
const FAN: u32 = 3;

#[test]
fn a_norm_of_routed_rows_launches_every_route() {
    let mut call = CallSnapshot {
        symbol: "fused.rmsnorm".into(),
        bucket_rows: TOKENS,
        fan: FAN,
        ..Default::default()
    };
    for name in ["x", "y"] {
        call.dtypes.insert(name.into(), Dtype::Bf16);
        call.rows.insert(name.into(), TOKENS * FAN);
        call.cols.insert(name.into(), 256);
        call.strides.insert(name.into(), 256);
    }
    call.attrs.insert("head_dim".into(), BoundAttr::U32(256));
    call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
    call.attrs.insert("plus_one".into(), BoundAttr::Bool(false));
    for target in ["cuda", "rocm", "vulkan", "wgpu", "metal"] {
        let dev = DevSnapshot {
            target: target.into(),
            sm_major: 8,
            sm_minor: 6,
            sm_count: 84,
            max_smem: 101_376,
            max_smem_optin: 101_376,
            max_storage_buffers: 16,
            rows_vec: true,
            max_cluster: 1,
            ..Default::default()
        };
        let plan = poem_compiler::kernels::builtin_specs(target)
            .iter()
            .filter(|spec| spec.symbol == "fused.rmsnorm")
            .find_map(|spec| match &spec.impl_ {
                KernelImpl::PoemConfigure(cfg) => {
                    eval_configure_variants(cfg, &call, &dev).expect("the norm configures")
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("[{target}] a norm of routed rows launches"));
        let Some(PassOp::Launch(pass)) = plan.passes.first() else {
            panic!("[{target}] the norm launches a kernel");
        };
        // A block a row of one head: each of a token's routes is a row.
        assert_eq!(
            pass.grid.iter().product::<u32>(),
            TOKENS * FAN,
            "[{target}] {:?}",
            pass.grid
        );
    }
}
