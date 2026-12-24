#![cfg(feature = "device")]

use std::path::Path;

use crate::common::bf16_bits;
use crate::common_encoder::{Weights, contract_for};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, RaggedMask, Request, StateRows, Trace, Weight, fact,
    ops, trace_hybrid,
};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const VOCAB: u32 = 64;
const WIDTH: u32 = 64;
// (a head width the scheduled kernels take none of: the general kernel's,
// which finds each query row's group in its bounds, as a UNet's heads do)
const HEAD_DIM: u32 = 40;
const SM_SCALE: f32 = 0.125;
const CONTEXT: u32 = 5;
const BOX: [u32; 3] = [1, 4, 6];

/// A latents lane's voxels attending a context lane's rows in its group, as
/// a UNet's cross-attention does: the context's tokens projected on the
/// token rows, the latents' on its voxels, the latents' group bounds read as
/// they stand (`made: false`) or made over again (`made: true`): through f32,
/// a dozen exact scalings deep, a sum of two scaled copies and the least of
/// it and them, and back, deeper than any fixed horizon of ops would follow.
struct Micro {
    made: bool,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["context", "latents"]);
        let w = |name: &str, out: u32, inner: u32| {
            Weight::sym(name, [u64::from(out), u64::from(inner)], Dtype::Bf16)
        };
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

fn answer(trace: &Trace, path: &Path) -> Vec<f32> {
    let contract = contract_for(trace, path).expect("the random planes fit the trace");
    let voxels = BOX.iter().product::<u32>();
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new((voxels + 8) * 16, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, path, Budget::new(2, 64), 64, 2)
    })
    .expect("the shell loads");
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
        .flat_map(|at| bf16_bits(((at * 37 % 101) as f32 / 101.0) - 0.5).to_le_bytes())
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
    let clips = [Clips {
        lane: 1,
        clips: &[BOX],
        payload: &payload,
        input: 0,
    }];
    let mut answered = shell.fire_voxels(&lanes, &clips).expect("the fire runs");
    answered.pop().expect("the latents lane answers").0
}

// A latents lane after a context lane, in one group: bounds made of its
// selection's group bounds read from the group's first, as the bounds
// themselves are read, not from the lane's place in the fire.
#[test]
fn a_table_made_of_a_selections_group_bounds_is_not_sliced_by_its_lanes() {
    if !crate::common::require_device() {
        return;
    }
    let stood = trace_hybrid("bounds-micro", &Micro { made: false }, Platform::Cuda);
    let made = trace_hybrid("bounds-micro", &Micro { made: true }, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&stood, 1109).write(dir.path());

    let want = answer(&stood, &path);
    let got = answer(&made, &path);
    assert_eq!(
        got,
        answer(&made, &path),
        "the made bounds answer the same fire alike"
    );
    assert_eq!(want.len(), got.len());
    assert!(
        want.iter().chain(&got).all(|x| x.is_finite()),
        "every row is finite"
    );
    assert!(
        want.iter().any(|x| x.abs() > 1e-3),
        "the stood bounds attend the context"
    );
    let off = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        off <= 1e-3,
        "the made bounds answer {off} away from the bounds they are made of"
    );
}
