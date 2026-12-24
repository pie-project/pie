//! A value of routed rows (`[TokensTimes(k), W]`, a token's `k` routes) is
//! windowed by its tokens: a staged window of `rows` tokens from `offset`
//! holds routes `k * offset .. k * (offset + rows)`. Ergo norms its routed
//! experts' outputs and scales each by its expert's gathered gain; read as
//! token rows, a window held only its first `rows` routes.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::Tensor;
use poem::Dtype;
use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{BoundAttr, KernelImpl, PassOp};

const TOKENS: usize = 4;
const FAN: usize = 3;
const VOCAB: usize = 8;
const WIDTH: usize = 16;

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

#[test]
fn an_embed_of_routed_ids_lands_every_route_of_its_window() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("bind cuda device 0");
    let table: Vec<u16> = (0..VOCAB * WIDTH).map(|i| bf16(i as f32)).collect();
    let ids: Vec<i32> = (0..TOKENS * FAN)
        .map(|i| ((i * 5 + 1) % VOCAB) as i32)
        .collect();
    let poison = 0x7fc1u16;
    let mut d_table = Buffer::zeroed(table.len() * 2).expect("table");
    let mut d_ids = Buffer::zeroed(ids.len() * 4).expect("ids");
    let mut d_y = Buffer::zeroed(TOKENS * FAN * WIDTH * 2).expect("y");
    let mut d_win = Buffer::zeroed(16).expect("win");
    d_table
        .write(
            0,
            &table
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("upload table");
    d_ids
        .write(
            0,
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("upload ids");
    d_y.write(0, &[poison.to_le_bytes(); TOKENS * FAN * WIDTH].concat())
        .expect("poison y");
    // Two tokens from token 1: routes 3 to 8.
    let (rows, offset) = (2usize, 1usize);
    d_win
        .write(
            0,
            &[rows as u32, offset as u32, 1, 1]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("upload window");

    let ids_t = Tensor::new(d_ids.ptr(), TOKENS as u32, FAN as u32, Dtype::I32);
    let table_t = Tensor::new(d_table.ptr(), VOCAB as u32, WIDTH as u32, Dtype::Bf16);
    let mut y_t = Tensor::new(d_y.ptr(), (TOKENS * FAN) as u32, WIDTH as u32, Dtype::Bf16);
    device.ctx().arm_stage(d_win.ptr());
    let landed = backend_cuda::kernels_cuda::gather::embed(
        device.ctx(),
        ids_t,
        table_t,
        VOCAB as u32,
        &mut y_t,
    );
    device.ctx().disarm_stage();
    landed.expect("the gather launches");
    device.synchronize().expect("sync");

    let mut raw = vec![0u8; TOKENS * FAN * WIDTH * 2];
    d_y.read(0, &mut raw).expect("read y");
    let y: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let live = FAN * offset..FAN * (offset + rows);
    for route in 0..TOKENS * FAN {
        for c in 0..WIDTH {
            let want = if live.contains(&route) {
                table[ids[route] as usize * WIDTH + c]
            } else {
                poison
            };
            assert_eq!(
                y[route * WIDTH + c],
                want,
                "route {route} column {c} (the window holds routes {live:?})"
            );
        }
    }
}

#[test]
fn a_norm_of_routed_rows_launches_every_route() {
    let mut call = CallSnapshot {
        symbol: "fused.rmsnorm".into(),
        bucket_rows: TOKENS as u32,
        fan: FAN as u32,
        ..Default::default()
    };
    for name in ["x", "y"] {
        call.dtypes.insert(name.into(), Dtype::Bf16);
        call.rows.insert(name.into(), (TOKENS * FAN) as u32);
        call.cols.insert(name.into(), 256);
        call.strides.insert(name.into(), 256);
    }
    call.attrs.insert("head_dim".into(), BoundAttr::U32(256));
    call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
    call.attrs.insert("plus_one".into(), BoundAttr::Bool(false));
    let dev = DevSnapshot {
        target: "cuda".into(),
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
    let plan = poem_compiler::kernels::builtin_specs("cuda")
        .iter()
        .filter(|spec| spec.symbol == "fused.rmsnorm")
        .find_map(|spec| match &spec.impl_ {
            KernelImpl::PoemConfigure(cfg) => {
                eval_configure_variants(cfg, &call, &dev).expect("the norm configures")
            }
            _ => None,
        })
        .expect("a norm of routed rows launches");
    let Some(PassOp::Launch(pass)) = plan.passes.first() else {
        panic!("the norm launches a kernel");
    };
    // A block a token and a head, each of a token's routes a head.
    assert_eq!(pass.grid[..2], [TOKENS as u32, FAN as u32]);
}
