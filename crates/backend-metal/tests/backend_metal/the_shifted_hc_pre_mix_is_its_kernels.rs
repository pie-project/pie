#![cfg(target_vendor = "apple")]

//! A Single-Pass mHC pre-mix in two launches (`fused.hc_fold_pre_shifted`,
//! and `fused.hc_pre_shifted` without its fold) lands, bit for bit, what
//! the kernels it replaces land one after another: the fold into the
//! streams, their unscaled f32 norm and projection into the mixes, the
//! mixes' post and Sinkhorn combine gates, the previous mixes' pre-mixed row
//! and its RMS norm, at a width norming on 256 threads and one on 128.

use crate::common::{bf16_bytes, bf16_floats, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::elemwise::{hc, norm};
use poem_ir::Dtype;

const M: usize = 4;
const MIX: usize = 2 * M + M * M;
const MIX_EPS: f32 = 1e-6;
const GATE_EPS: f32 = 1e-6;
const PREV_EPS: f32 = 2e-6;
const ALPHA: f32 = 2.0;
const SINKHORN: u32 = 20;
const NORM_EPS: f32 = 1e-6;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn f32_floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

struct Planes<'a> {
    device: &'a Context,
    handles: &'a Handles,
    held: Vec<Buffer>,
}

impl Planes<'_> {
    fn of(&mut self, rows: usize, width: usize, dtype: Dtype, data: Option<&[f32]>) -> Tensor {
        let size = if dtype == Dtype::F32 { 4 } else { 2 };
        let mut buf = Buffer::zeroed(self.device, (rows * width * size) as u64).expect("a buffer");
        if let Some(data) = data {
            let bytes = if dtype == Dtype::F32 {
                f32_bytes(data)
            } else {
                bf16_bytes(data)
            };
            buf.write(0, &bytes).expect("the upload");
        }
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("a handle");
        self.held.push(buf);
        Tensor::new(handle, rows as u32, width as u32, dtype)
    }

    fn read(&self, t: Tensor) -> Vec<f32> {
        let size = if t.dtype == Dtype::F32 { 4 } else { 2 };
        let bytes = self
            .handles
            .read(t.buf, u64::from(t.rows) * u64::from(t.width) * size)
            .expect("the read");
        if t.dtype == Dtype::F32 {
            f32_floats(&bytes)
        } else {
            bf16_floats(&bytes)
        }
    }
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let differ: Vec<usize> = (0..got.len())
        .filter(|&at| got[at].to_bits() != want[at].to_bits())
        .collect();
    assert!(
        differ.is_empty(),
        "{what}: {} of {} differ, first at {}: {} against {}",
        differ.len(),
        got.len(),
        differ[0],
        got[differ[0]],
        want[differ[0]]
    );
}

fn agrees(device: &Context, handles: &Handles, pipelines: &Pipelines, rows: usize, h: usize) {
    let wide = M * h;
    let salt = (rows * 1000 + h) as u64;
    let scaled = |n: usize, s: u64, by: f32| -> Vec<f32> {
        vals(n, s ^ salt).iter().map(|v| v * by).collect()
    };
    // Post and combine gates as a previous sublayer lands them: positive,
    // the combine rows near a distribution.
    let post_in: Vec<f32> = scaled(rows * M, 3, 0.25).iter().map(|v| v + 1.0).collect();
    let comb_in: Vec<f32> = scaled(rows * M * M, 5, 0.05)
        .iter()
        .map(|v| v + 0.25)
        .collect();
    let mut p = Planes {
        device,
        handles,
        held: Vec::new(),
    };
    let x = p.of(rows, h, Dtype::Bf16, Some(&vals(rows * h, 1 ^ salt)));
    let residual = p.of(rows, wide, Dtype::Bf16, Some(&vals(rows * wide, 2 ^ salt)));
    let post_in = p.of(rows, M, Dtype::F32, Some(&post_in));
    let comb_in = p.of(rows, M * M, Dtype::F32, Some(&comb_in));
    let plane = p.of(MIX, wide, Dtype::F32, Some(&scaled(MIX * wide, 7, 0.02)));
    let scale = p.of(1, 3, Dtype::F32, Some(&scaled(3, 11, 0.5)));
    let base = p.of(1, MIX, Dtype::F32, Some(&scaled(MIX, 13, 1.0)));
    let prev = p.of(rows, MIX, Dtype::F32, Some(&scaled(rows * MIX, 17, 2.0)));
    let prev_scale = p.of(1, 3, Dtype::F32, Some(&scaled(3, 19, 0.5)));
    let prev_base = p.of(1, MIX, Dtype::F32, Some(&scaled(MIX, 23, 1.0)));
    let weight = p.of(1, h, Dtype::Bf16, Some(&scaled(h, 29, 0.5)));
    let gates = hc::ShiftedGates {
        scale,
        base,
        prev,
        prev_scale,
        prev_base,
        gate_eps: GATE_EPS,
        prev_eps: PREV_EPS,
        alpha: ALPHA,
        sinkhorn: SINKHORN,
    };

    // The kernels the fused launches replace, one after another.
    let folded_ref = p.of(rows, wide, Dtype::Bf16, None);
    let normed = p.of(rows, wide, Dtype::F32, None);
    let mixes_ref = p.of(rows, MIX, Dtype::F32, None);
    let own_x = p.of(rows, h, Dtype::Bf16, None);
    let post_ref = p.of(rows, M, Dtype::F32, None);
    let comb_ref = p.of(rows, M * M, Dtype::F32, None);
    let pre = p.of(rows, h, Dtype::Bf16, None);
    let prev_post = p.of(rows, M, Dtype::F32, None);
    let prev_comb = p.of(rows, M * M, Dtype::F32, None);
    let y_ref = p.of(rows, h, Dtype::Bf16, None);
    {
        let frame = device.frame().expect("a frame");
        let ctx = Sink::new(device, &frame, pipelines, handles);
        hc::fold(&ctx, x, residual, post_in, comb_in, folded_ref).expect("hc_fold");
        hc::rmsnorm_f32(&ctx, folded_ref, MIX_EPS, normed).expect("hc_rmsnorm_f32");
        hc::project(&ctx, normed, plane, M as u32, mixes_ref).expect("hc_project");
        hc::gates(
            &ctx, mixes_ref, folded_ref, scale, base, M as u32, GATE_EPS, ALPHA, SINKHORN, true,
            own_x, post_ref, comb_ref,
        )
        .expect("the own gates");
        hc::gates(
            &ctx, prev, folded_ref, prev_scale, prev_base, M as u32, PREV_EPS, ALPHA, SINKHORN,
            true, pre, prev_post, prev_comb,
        )
        .expect("the previous gates");
        norm::rmsnorm(&ctx, pre, weight, NORM_EPS, y_ref).expect("rmsnorm");
        frame.commit().expect("the commit");
    }

    // Folding first.
    let folded = p.of(rows, wide, Dtype::Bf16, None);
    let mixes = p.of(rows, MIX, Dtype::F32, None);
    let post = p.of(rows, M, Dtype::F32, None);
    let comb = p.of(rows, M * M, Dtype::F32, None);
    let y = p.of(rows, h, Dtype::Bf16, None);
    {
        let frame = device.frame().expect("a frame");
        let ctx = Sink::new(device, &frame, pipelines, handles);
        let fold = hc::Fold {
            x,
            post_mix: post_in,
            comb_mix: comb_in,
            folded,
        };
        hc::fold_norm_project(&ctx, Some(fold), residual, plane, M as u32, MIX_EPS, mixes)
            .expect("the fold, norm and projection");
        hc::gates_shifted_norm(&ctx, mixes, gates, folded, weight, NORM_EPS, post, comb, y)
            .expect("the gates and norm");
        frame.commit().expect("the commit");
    }
    let at = format!("{rows} rows of {h}");
    same(
        &format!("{at}: folded"),
        &p.read(folded),
        &p.read(folded_ref),
    );
    same(&format!("{at}: mixes"), &p.read(mixes), &p.read(mixes_ref));
    same(&format!("{at}: post"), &p.read(post), &p.read(post_ref));
    same(&format!("{at}: comb"), &p.read(comb), &p.read(comb_ref));
    same(&format!("{at}: y"), &p.read(y), &p.read(y_ref));

    // Over streams that stand: no fold.
    let mixes = p.of(rows, MIX, Dtype::F32, None);
    let post = p.of(rows, M, Dtype::F32, None);
    let comb = p.of(rows, M * M, Dtype::F32, None);
    let y = p.of(rows, h, Dtype::Bf16, None);
    {
        let frame = device.frame().expect("a frame");
        let ctx = Sink::new(device, &frame, pipelines, handles);
        hc::fold_norm_project(&ctx, None, folded_ref, plane, M as u32, MIX_EPS, mixes)
            .expect("the norm and projection");
        hc::gates_shifted_norm(
            &ctx, mixes, gates, folded_ref, weight, NORM_EPS, post, comb, y,
        )
        .expect("the gates and norm");
        frame.commit().expect("the commit");
    }
    same(
        &format!("{at}, unfolded: mixes"),
        &p.read(mixes),
        &p.read(mixes_ref),
    );
    same(
        &format!("{at}, unfolded: post"),
        &p.read(post),
        &p.read(post_ref),
    );
    same(
        &format!("{at}, unfolded: comb"),
        &p.read(comb),
        &p.read(comb_ref),
    );
    same(&format!("{at}, unfolded: y"), &p.read(y), &p.read(y_ref));

    // The gates are gates: each combine row and column sums near one.
    let comb = p.read(comb);
    for r in 0..rows {
        for j in 0..M {
            let col: f32 = (0..M).map(|i| comb[r * M * M + i * M + j]).sum();
            assert!(
                (col - 1.0).abs() < 1e-3,
                "{at}: row {r} column {j} sums {col}"
            );
        }
    }
}

#[test]
fn the_shifted_hc_pre_mix_is_its_kernels() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // DeepSeek-V4.1-Flash's width (a 256-thread norm), and a narrow one
    // (128 threads, a ragged last read).
    for (rows, h) in [(1, 5120), (3, 5120), (2, 384)] {
        agrees(&device, &handles, &pipelines, rows, h);
    }
}

/// Per-launch device time of the per-op chain and the fused pair at
/// DeepSeek-V4.1-Flash's decode shape (`cargo test ... -- --ignored`).
#[test]
#[ignore = "a timing, not a check"]
fn the_shifted_hc_pre_mix_times() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let (rows, h) = (1usize, 5120usize);
    let wide = M * h;
    let mut p = Planes {
        device: &device,
        handles: &handles,
        held: Vec::new(),
    };
    let x = p.of(rows, h, Dtype::Bf16, Some(&vals(rows * h, 1)));
    let residual = p.of(rows, wide, Dtype::Bf16, Some(&vals(rows * wide, 2)));
    let post_in = p.of(rows, M, Dtype::F32, Some(&vec![1.0; rows * M]));
    let comb_in = p.of(rows, M * M, Dtype::F32, Some(&vec![0.25; rows * M * M]));
    let plane = p.of(MIX, wide, Dtype::F32, Some(&vals(MIX * wide, 7)));
    let scale = p.of(1, 3, Dtype::F32, Some(&vals(3, 11)));
    let base = p.of(1, MIX, Dtype::F32, Some(&vals(MIX, 13)));
    let prev = p.of(rows, MIX, Dtype::F32, Some(&vals(rows * MIX, 17)));
    let weight = p.of(1, h, Dtype::Bf16, Some(&vals(h, 29)));
    let gates = hc::ShiftedGates {
        scale,
        base,
        prev,
        prev_scale: scale,
        prev_base: base,
        gate_eps: GATE_EPS,
        prev_eps: PREV_EPS,
        alpha: ALPHA,
        sinkhorn: SINKHORN,
    };
    let folded = p.of(rows, wide, Dtype::Bf16, None);
    let normed = p.of(rows, wide, Dtype::F32, None);
    let mixes = p.of(rows, MIX, Dtype::F32, None);
    let own_x = p.of(rows, h, Dtype::Bf16, None);
    let post = p.of(rows, M, Dtype::F32, None);
    let comb = p.of(rows, M * M, Dtype::F32, None);
    let pre = p.of(rows, h, Dtype::Bf16, None);
    let y = p.of(rows, h, Dtype::Bf16, None);
    const RUNS: usize = 200;
    backend_metal::reset_kernel_profile();
    backend_metal::encode::profile_kernels(true);
    for _ in 0..RUNS {
        let frame = device.frame().expect("a frame");
        let ctx = Sink::new(&device, &frame, &pipelines, &handles);
        hc::fold(&ctx, x, residual, post_in, comb_in, folded).expect("hc_fold");
        hc::rmsnorm_f32(&ctx, folded, MIX_EPS, normed).expect("hc_rmsnorm_f32");
        hc::project(&ctx, normed, plane, M as u32, mixes).expect("hc_project");
        hc::gates(
            &ctx, mixes, folded, scale, base, M as u32, GATE_EPS, ALPHA, SINKHORN, true, own_x,
            post, comb,
        )
        .expect("the own gates");
        hc::gates(
            &ctx, prev, folded, scale, base, M as u32, PREV_EPS, ALPHA, SINKHORN, true, pre, post,
            comb,
        )
        .expect("the previous gates");
        norm::rmsnorm(&ctx, pre, weight, NORM_EPS, y).expect("rmsnorm");
        let fold = hc::Fold {
            x,
            post_mix: post_in,
            comb_mix: comb_in,
            folded,
        };
        hc::fold_norm_project(&ctx, Some(fold), residual, plane, M as u32, MIX_EPS, mixes)
            .expect("the fold, norm and projection");
        hc::gates_shifted_norm(&ctx, mixes, gates, folded, weight, NORM_EPS, post, comb, y)
            .expect("the gates and norm");
        frame.commit().expect("the commit");
    }
    backend_metal::encode::profile_kernels(false);
    for (name, ns, n) in backend_metal::kernel_profile() {
        eprintln!(
            "{:>8.2} us/launch  {n:>5}  {name}",
            ns as f64 / n as f64 / 1e3
        );
    }
}
