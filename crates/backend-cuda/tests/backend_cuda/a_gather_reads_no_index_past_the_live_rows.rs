//! Rows gathered by an index the fire computed: past the window's live rows
//! nothing wrote the index, and none of it is read. ACE Music turns a song's
//! rows about so, and a pass short of its bucket followed what an earlier fire
//! had left there, off the device's memory.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::Tensor;
use poem::Dtype;
use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{BoundAttr, KernelImpl, LaunchArg, PassOp};

const ROWS: usize = 6;
const WIDTH: usize = 5;

fn bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `fan` gathered rows a row of the window, `rows` of it live from `first`.
fn gathered(device: &Context, fan: usize, first: usize, rows: usize) {
    let wide: Vec<i32> = (0..ROWS * WIDTH).map(|i| i as i32).collect();
    let live = first * fan..(first + rows) * fan;
    // (the last row stands for whatever lay there: a row the test can tell)
    let index: Vec<i32> = (0..ROWS * fan)
        .map(|at| match live.contains(&at) {
            true => ((at * 5 + 1) % (ROWS - 1)) as i32,
            false => ROWS as i32 - 1,
        })
        .collect();
    let held = |values: &[i32]| {
        let mut buffer = Buffer::zeroed(values.len() * 4).expect("a buffer");
        buffer.write(0, &bytes(values)).expect("it lands");
        buffer
    };
    let untouched = vec![-7; index.len() * WIDTH];
    let (d_wide, d_index, d_tight) = (held(&wide), held(&index), held(&untouched));
    let window = held(&[rows as i32, first as i32, 1, 0]);
    let tensor = |at: &Buffer, rows: usize, width: usize| {
        Tensor::new(at.ptr(), rows as u32, width as u32, Dtype::I32)
    };
    let mut tight = tensor(&d_tight, index.len(), WIDTH);
    device.ctx().arm_stage(window.ptr());
    let launched = backend_cuda::kernels_cuda::gather::gather_rows(
        device.ctx(),
        tensor(&d_wide, ROWS, WIDTH),
        tensor(&d_index, index.len(), 1),
        fan as u32,
        &mut tight,
    );
    device.ctx().disarm_stage();
    launched.expect("the gather launches");
    device.synchronize().expect("it ends");
    let mut raw = vec![0u8; untouched.len() * 4];
    d_tight.read(0, &mut raw).expect("the rows read");
    for (at, row) in raw.chunks(WIDTH * 4).enumerate() {
        let want = match live.contains(&at) {
            true => &wide[index[at] as usize * WIDTH..][..WIDTH],
            false => &untouched[..WIDTH],
        };
        assert_eq!(row, bytes(want), "row {at}, live {live:?}");
    }
}

#[test]
fn a_gather_reads_no_index_past_the_live_rows() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("a device context");
    gathered(&device, 1, 0, ROWS - 2);
    gathered(&device, 1, 1, 3);
    gathered(&device, 2, 1, 3);
}

/// The launch the manifest states takes the window too.
#[test]
fn a_gather_by_rows_is_launched_over_its_window() {
    let mut call = CallSnapshot {
        symbol: "gather.rows".into(),
        bucket_rows: ROWS as u32,
        fan: 1,
        ..Default::default()
    };
    for (name, dtype, width) in [
        ("x", Dtype::Bf16, 64),
        ("y", Dtype::Bf16, 64),
        ("rows", Dtype::I32, 1),
    ] {
        call.dtypes.insert(name.into(), dtype);
        call.rows.insert(name.into(), ROWS as u32);
        call.cols.insert(name.into(), width);
        call.strides.insert(name.into(), width);
    }
    call.attrs.insert("wide_x".into(), BoundAttr::Bool(true));
    for target in ["cuda", "rocm"] {
        let dev = DevSnapshot {
            target: target.into(),
            ..Default::default()
        };
        let plan = poem_compiler::kernels::builtin_specs(target)
            .iter()
            .filter(|spec| spec.symbol == "gather.rows")
            .find_map(|spec| match &spec.impl_ {
                KernelImpl::PoemConfigure(cfg) => {
                    eval_configure_variants(cfg, &call, &dev).expect("it configures")
                }
                _ => None,
            })
            .expect("a gather launches");
        let Some(PassOp::Launch(pass)) = plan.passes.first() else {
            panic!("the gather launches a kernel");
        };
        assert!(
            pass.args
                .iter()
                .any(|arg| matches!(arg, LaunchArg::DeviceWindowPtr)),
            "{target}"
        );
    }
}
