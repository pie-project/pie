//! A latents lane's voxels attending a context lane's rows in its group, as
//! a UNet's cross-attention does: the group's bounds are read from the
//! group's first, whatever the lane's place in the fire, as they stand and
//! as made over again, deeper than any fixed horizon of ops would follow.

use std::path::{Path, PathBuf};

use crate::backend::{self, Boot, Clips, Context, Lane, Seated, Shell};
use crate::gpu::{bf16, widen};
use poem::{
    Dtype, ForwardHybrid, Input, RaggedMask, Request, StateRows, Trace, Weight, fact, ops,
    trace_hybrid,
};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const VOCAB: u32 = 64;
const WIDTH: u32 = 64;
const HEAD_DIM: u32 = 40;
const SM_SCALE: f32 = 0.125;
const CONTEXT: u32 = 5;
const BOX: [u32; 3] = [1, 4, 6];

struct Micro {
    made: bool,
}

fn w(name: &str, out: u32, inner: u32) -> Weight {
    Weight::sym(name, [u64::from(out), u64::from(inner)], Dtype::Bf16)
}

const PLANES: [(&str, u32, u32); 4] = [
    ("embed", VOCAB, WIDTH),
    ("k", HEAD_DIM, WIDTH),
    ("q", HEAD_DIM, WIDTH),
    ("v", HEAD_DIM, WIDTH),
];

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["context", "latents"]);
        let context = inputs.on(fact::switch_is("stream", "context"));
        let latents = inputs.on(!fact::switch_is("stream", "context"));

        let table = w("embed", VOCAB, WIDTH);
        let c = ops::gather::embed(&context.tokens(), &table, VOCAB);
        let perm = context.row_permutation();
        let k = ops::gather::pack_rows(&ops::linear::matmul(&c, &w("k", HEAD_DIM, WIDTH)), &perm);
        let v = ops::gather::pack_rows(&ops::linear::matmul(&c, &w("v", HEAD_DIM, WIDTH)), &perm);
        let kv_bounds = context.group_indptr();
        let bounds = latents.group_indptr();
        let bounds = if self.made {
            let mut f = ops::elemwise::cast(&bounds, Dtype::F32);
            for at in 0..12 {
                f = ops::elemwise::mul_scalar(if at % 2 == 0 { 0.5 } else { 2.0 }, &f);
            }
            let sum = ops::elemwise::add(
                &ops::elemwise::mul_scalar(0.25, &f),
                &ops::elemwise::mul_scalar(0.75, &f),
            );
            ops::elemwise::cast(&ops::elemwise::min(&sum, &f), Dtype::I32)
        } else {
            bounds
        };

        let grid = latents.grid();
        let cells = latents.token_grid([1, 1, 1]);
        let rows = ops::gather::embed(&latents.tokens(), &table, VOCAB);
        let x = ops::elemwise::add(
            &latents.input("voxels", Dtype::Bf16, InputAxis::Voxel, WIDTH, None),
            &ops::conv::unpatchify(&rows, &cells, [1, 1, 1], &grid),
        );
        let q = ops::linear::matmul(&x, &w("q", HEAD_DIM, WIDTH));
        let o = ops::attn::ragged(
            &q,
            &k,
            &v,
            &bounds,
            &kv_bounds,
            HEAD_DIM,
            SM_SCALE,
            RaggedMask::None,
        )
        .unwrap();
        poem::output("y", &o, Some(&grid));
    }
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-packing-bounds-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

fn write_checkpoint(path: &Path) {
    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    for (seed, (name, out, inner)) in PLANES.into_iter().enumerate() {
        let n = (out * inner) as usize;
        let bytes: Vec<u8> = crate::gpu::noise(1109 + seed as u64, n)
            .into_iter()
            .flat_map(|x| bf16(x * 0.25).to_le_bytes())
            .collect();
        writer
            .add(
                name,
                vec![u64::from(out), u64::from(inner)],
                ztensor::Leaf::BF16,
                &bytes,
            )
            .expect(name);
    }
    writer.finish().expect("the container closes");
}

fn answer(trace: &Trace, container: &Path) -> Vec<f32> {
    let device = crate::gpu::device_boot();
    let source = ztensor::Source::open(container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, backend::PLATFORM);
        for (name, out, inner) in PLANES {
            let plane = w(name, out, inner);
            b.read_own(&plane)
                .unwrap_or_else(|why| panic!("`{name}`: {why}"));
        }
        b.build().expect("the contract builds")
    };
    drop(source);
    let voxels = BOX.iter().product::<u32>();
    let mut shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: container,
        budget: Budget::new(2, 32),
        patches: None,
        voxels: Some(VoxelLadder::new((voxels + 8) * 2, 2)),
        profile: None,
        page_size: 16,
        context: 64,
        slots: 2,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: None,
        places_programs: false,
    })
    .expect("the shell loads");
    // The load's bind walk, as a served load's: what a fire binds is built
    // there (a rebased twin of a kernel whose window starts past an aligned
    // row), never by the fire.
    shell.walk_binds().expect("the bind walk");
    shell.open(0).expect("the context slot opens");
    shell.open(1).expect("the latents slot opens");
    let word = |rows: u32, stream: &str| {
        trace
            .facts
            .word(&Request::new(rows, false).switched("stream", stream))
    };
    let context: Vec<u32> = (0..CONTEXT).map(|at| (at * 7 + 3) % VOCAB).collect();
    let cells: Vec<u32> = (0..voxels).map(|at| (at * 13 + 5) % VOCAB).collect();
    let payload: Vec<u8> = (0..voxels * WIDTH)
        .flat_map(|at| bf16(((at * 37 % 101) as f32 / 101.0) - 0.5).to_le_bytes())
        .collect();
    let lanes = [
        Seated {
            group: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(CONTEXT, "context"),
                tokens: &context,
            })
        },
        Seated {
            group: Some(0),
            ..Seated::of(Lane {
                slot: 1,
                word: word(voxels, "latents"),
                tokens: &cells,
            })
        },
    ];
    let boxes = [BOX];
    let clips = [Clips {
        lane: 1,
        boxes: &boxes,
        payload: &payload,
        input: 0,
    }];
    shell.fire_voxels(&lanes, &clips).expect("the fire runs")
}

/// The answer a host reads: each latents row's attention over the
/// context's rows, from the same bf16 planes, in f64.
fn reference() -> Vec<f32> {
    let plane = |seed: usize, n: u32| -> Vec<f64> {
        crate::gpu::noise(1109 + seed as u64, n as usize)
            .into_iter()
            .map(|x| f64::from(widen(bf16(x * 0.25))))
            .collect()
    };
    let (embed, k, q, v) = (
        plane(0, VOCAB * WIDTH),
        plane(1, HEAD_DIM * WIDTH),
        plane(2, HEAD_DIM * WIDTH),
        plane(3, HEAD_DIM * WIDTH),
    );
    let (width, head) = (WIDTH as usize, HEAD_DIM as usize);
    let project = |x: &[f64], m: &[f64]| -> Vec<f64> {
        (0..head)
            .map(|o| (0..width).map(|i| x[i] * m[o * width + i]).sum())
            .collect()
    };
    let row = |token: u32| &embed[token as usize * width..][..width];
    let context: Vec<(Vec<f64>, Vec<f64>)> = (0..CONTEXT)
        .map(|at| {
            let x = row((at * 7 + 3) % VOCAB);
            (project(x, &k), project(x, &v))
        })
        .collect();
    let voxels = BOX.iter().product::<u32>();
    (0..voxels)
        .flat_map(|cell| {
            let x: Vec<f64> = (0..WIDTH)
                .map(|i| {
                    let fed = widen(bf16((((cell * WIDTH + i) * 37 % 101) as f32 / 101.0) - 0.5));
                    f64::from(fed) + row((cell * 13 + 5) % VOCAB)[i as usize]
                })
                .collect();
            let q = project(&x, &q);
            let logits: Vec<f64> = (context.iter())
                .map(|(k, _)| {
                    f64::from(SM_SCALE) * q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>()
                })
                .collect();
            let top = logits.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            (0..head)
                .map(|d| {
                    (weights.iter().zip(&context))
                        .map(|(w, (_, v))| w * v[d])
                        .sum::<f64>() as f32
                        / total as f32
                })
                .collect::<Vec<f32>>()
        })
        .collect()
}

// A latents lane after a context lane, in one group: its bounds, as they
// stand and as made of them, are read from the group's first, not from the
// lane's place in the fire.
#[test]
fn a_selections_group_bounds_and_what_is_made_of_them_are_not_sliced_by_its_lanes() {
    let device = crate::gpu::device_boot();
    if Context::bind(&device, backend::ALLOWANCE).is_err() {
        eprintln!("not asked: no device");
        return;
    }
    drop(device);
    let dir = scratch();
    let container = dir.join("bounds.zt");
    write_checkpoint(&container);
    let want = reference();
    for made in [false, true] {
        let trace = trace_hybrid("bounds-micro", &Micro { made }, backend::PLATFORM);
        let got = answer(&trace, &container);
        assert!(
            got.len() >= want.len(),
            "made {made}: {} rows of y, {} wanted",
            got.len(),
            want.len()
        );
        let worst = (got.iter().zip(&want))
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "made {made}: max |err| {worst:.4} over {} values",
            want.len()
        );
        assert!(
            worst < 5e-2,
            "made {made}: the latents' rows drift {worst} from their attention over the \
             context's"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
