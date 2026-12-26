use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::fire::{Fault, Lane, compose_axes};
use poem_ir::ops::Elemwise;
use poem_ir::{
    CacheRow, Def, Dim, Dtype, Guard, GuestInput, InputAxis, Node, Platform, RowAxis, RuntimeInput,
    Trace, Ty, ValueDecl, ValueId,
};

const WIDTH: u64 = 8;

fn act() -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Tokens, Dim::Const(WIDTH)],
        dtype: Dtype::Bf16,
    }
}

fn voxel(rows: Dim) -> Ty {
    Ty::Tensor {
        shape: vec![rows, Dim::Const(WIDTH)],
        dtype: Dtype::Bf16,
    }
}

struct Build {
    trace: Trace,
}

impl Build {
    fn new() -> Build {
        Build {
            trace: Trace {
                facts: Default::default(),
                name: "hand-built decoder".to_string(),
                platform: Platform::Cuda,
                params: Vec::new(),
                caches: vec![CacheRow::State {
                    name: "state".to_string(),
                    slab: vec![1],
                    dtype: Dtype::Bf16,
                    shard: poem_ir::Split::Replicated,
                }],
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                inputs: Vec::new(),
                covers: Vec::new(),
                cover_hints: Vec::new(),
                banks: Vec::new(),
                drafting: Default::default(),
                whole_tokens: Vec::new(),
                patches: None,
                ragged_axes: Vec::new(),
            },
        }
    }

    fn value(&mut self, def: Def, ty: Ty) -> ValueId {
        self.trace.values.push(ValueDecl { def, ty });
        ValueId((self.trace.values.len() - 1) as u32)
    }

    fn op(&mut self, x: ValueId, ty: Ty, guard: Guard) -> ValueId {
        let node = self.trace.nodes.len() as u32;
        let y = self.value(Def::Op(node), ty);
        self.trace.nodes.push(Node {
            op: Elemwise::Cast { x, y }.into(),
            guard,
        });
        y
    }
}

fn trunk_and_decoder() -> Trace {
    let mut b = Build::new();
    let tokens = b.value(Def::Input(RuntimeInput::Tokens), act());
    b.trace.inputs.push(GuestInput {
        name: "latent".to_string(),
        rows: None,
        lanes: None,
        default: None,
        grid: None,
    });
    let latent = b.value(
        Def::Input(RuntimeInput::Guest {
            id: 0,
            axis: InputAxis::Voxel,
            width: WIDTH as u32,
            dtype: Dtype::Bf16,
        }),
        voxel(Dim::Voxels),
    );
    let seeded = b.op(tokens, act(), Guard::Always);
    let y = b.op(seeded, act(), Guard::Always);
    b.trace.outputs.push(poem_ir::Output {
        name: "logits".to_string(),
        value: y,
        grid: None,
        planes: Vec::new(),
    });
    let h = b.op(latent, voxel(Dim::Voxels), Guard::Fact(0));
    let pixels = b.op(h, voxel(Dim::VoxelsScaled(4, 1)), Guard::Fact(0));
    b.trace.outputs.push(poem_ir::Output {
        name: "pixels".to_string(),
        value: pixels,
        grid: None,
        planes: Vec::new(),
    });
    b.trace
}

fn tokens_budget() -> Budget {
    Budget::new(8, 64)
}

fn budgets() -> Budgets {
    Budgets::of(tokens_budget()).with_voxels(VoxelLadder {
        max_voxels: 512,
        buckets: vec![128, 256, 512],
        max_clips: 4,
        class_rows: Vec::new(),
    })
}

#[test]
fn the_voxel_axis_seriates_its_own_clips_every_case() {
    a_class_with_rows_and_no_clips_has_a_token_window_and_no_voxel_window();
    a_fire_past_the_voxel_ceilings_is_refused_by_name();
    each_voxel_input_is_staged_at_its_own_element();
}

/// Pixels f32 and codes i32 beside a bf16 latent, the pixels' rows as many
/// bytes as the latent's: each payload staged at the element of the input
/// it names.
fn each_voxel_input_is_staged_at_its_own_element() {
    let mut trace = trunk_and_decoder();
    for (id, width, dtype) in [(1, 4, Dtype::F32), (2, 1, Dtype::I32)] {
        trace.values.push(ValueDecl {
            def: Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                width,
                dtype,
            }),
            ty: Ty::Tensor {
                shape: vec![Dim::Voxels, Dim::Const(u64::from(width))],
                dtype,
            },
        });
    }
    let inputs = poem_exec::feeds::voxel_inputs(&trace);
    let named: Vec<_> = inputs.iter().map(|s| (s.id, s.width, s.dtype)).collect();
    assert_eq!(
        named,
        [(0, 8, Dtype::Bf16), (1, 4, Dtype::F32), (2, 1, Dtype::I32)]
    );
    let values: Vec<f32> = (0..8).map(|v| v as f32).collect();
    let (latent, bytes) = poem_exec::feeds::voxel_payload(&inputs, 0, &values, 1).expect("bf16");
    assert_eq!((latent.dtype, bytes.len()), (Dtype::Bf16, 16));
    let (pixels, bytes) = poem_exec::feeds::voxel_payload(&inputs, 1, &values, 2).expect("f32");
    assert_eq!((pixels.dtype, bytes.len()), (Dtype::F32, 32));
    assert_eq!(&bytes[4..8], &1f32.to_le_bytes());
    let (_, codes) = poem_exec::feeds::voxel_payload(&inputs, 2, &[3.0, 1.0], 2).expect("i32");
    assert_eq!(codes, [3i32.to_le_bytes(), 1i32.to_le_bytes()].concat());
    assert!(poem_exec::feeds::voxel_payload(&inputs, 1, &values, 1).is_err());
}

fn a_class_with_rows_and_no_clips_has_a_token_window_and_no_voxel_window() {
    let trace = trunk_and_decoder();
    let budgets = budgets();
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("bakes");
    assert_eq!(compiled.units, vec![RowAxis::Tokens, RowAxis::Voxels]);

    let lanes = [
        Lane::with_clips(1, 5, 2, 100),
        Lane::new(0, 3),
        Lane::with_clips(1, 4, 1, 28),
        Lane::new(0, 1),
    ];
    let fire = compose_axes(&compiled, &budgets, &lanes).expect("the mixed fire composes");
    assert_eq!(fire.rows(), 13);
    assert_eq!(fire.voxel_rows(), 128);
    assert_eq!(
        fire.voxel_widest(),
        512,
        "admitted at the ceiling over the class's growth"
    );
    assert_eq!(fire.clips(), 3);
    assert_eq!(
        fire.voxel_bucket(),
        128,
        "the voxel ladder rounds on its own rungs"
    );
    assert_eq!(fire.patch_rows(), 0, "no patch axis was stated");

    let plain = [
        Lane::new(1, 5),
        Lane::new(0, 3),
        Lane::new(1, 4),
        Lane::new(0, 1),
    ];
    let bare = compose_axes(&compiled, &budgets, &plain).expect("composes");
    assert_eq!(fire.classes(), bare.classes());
    assert_eq!(fire.bucket(), bare.bucket());

    let with_clips = compiled.classes.class_of(1).expect("word 1 is a class");
    let text_class = compiled.classes.class_of(0).expect("word 0 is a class");
    let tokens = fire.classes();
    let voxels = fire.voxel_classes();
    assert_eq!(tokens.class(with_clips).rows, 9);
    assert_eq!(tokens.class(text_class).rows, 4);
    assert_eq!(voxels.class(with_clips).rows, 128);
    assert_eq!(voxels.class(with_clips).lanes, 3, "clips, not lanes");
    assert_eq!(voxels.class(text_class).rows, 0);
    assert_eq!(voxels.class(text_class).lanes, 0);

    let placed: Vec<(u32, u32, u32, u32, u32)> = fire
        .lanes()
        .iter()
        .map(|row| {
            (
                row.source,
                row.voxel_offset,
                row.voxels,
                row.clip_offset,
                row.clips,
            )
        })
        .collect();
    assert!(placed.contains(&(0, 0, 100, 0, 2)));
    assert!(placed.contains(&(2, 100, 28, 2, 1)));
    assert!(placed.contains(&(1, 0, 0, 0, 0)));
}

fn a_fire_past_the_voxel_ceilings_is_refused_by_name() {
    let trace = trunk_and_decoder();
    let budgets = budgets();
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("bakes");

    let rows = compose_axes(
        &compiled,
        &budgets,
        &[
            Lane::with_clips(1, 1, 1, 100),
            Lane::with_clips(1, 1, 1, 29),
        ],
    )
    .expect_err("129 voxel rows grown four times past a 512 ceiling");
    assert_eq!(
        rows,
        Fault::TooManyVoxels {
            voxels: 516,
            max: 512
        }
        .into()
    );
    assert!(rows.to_string().contains("every VAE column was cut at 512"));

    let clips = compose_axes(
        &compiled,
        &budgets,
        &[Lane::with_clips(1, 1, 3, 3), Lane::with_clips(1, 1, 3, 3)],
    )
    .expect_err("six clips past a ceiling of four");
    assert_eq!(clips, Fault::TooManyClips { clips: 6, max: 4 }.into());

    let short = Budgets::of(tokens_budget()).with_voxels(VoxelLadder {
        max_voxels: 512,
        buckets: vec![64],
        max_clips: 4,
        class_rows: Vec::new(),
    });
    let compiled = compile_axes(&trace, &short, &DeviceProfile::default()).expect("bakes");
    let rung = compose_axes(&compiled, &short, &[Lane::with_clips(1, 1, 1, 128)])
        .expect_err("128 voxel rows over a ladder that stops at 64");
    assert_eq!(
        rung,
        Fault::NoVoxelBucket {
            voxels: 128,
            top: 64
        }
        .into()
    );

    let geometry = compose_axes(&compiled, &short, &[Lane::with_clips(1, 1, 1, 0)])
        .expect_err("a clip is at least one voxel");
    assert_eq!(
        geometry,
        Fault::ClipGeometry {
            lane: 0,
            clips: 1,
            voxels: 0
        }
        .into()
    );
}
