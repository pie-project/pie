use backend_metal::window::{Copies, Windows};
use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, PatchLadder, RowAxis, compile_axes,
};
use poem_exec::fire::{Lane, compose_axes};
use poem_exec::store::arena::rect;
use poem_ir::ops::Elemwise;
use poem_ir::{
    CacheRow, Def, Dim, Dtype, Guard, Node, Output, Platform, RuntimeInput, Trace, Ty, ValueDecl,
    ValueId,
};

const WIDTH: u64 = 8;

fn act() -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Tokens, Dim::Const(WIDTH)],
        dtype: Dtype::Bf16,
    }
}

fn patch() -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Patches, Dim::Const(WIDTH)],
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
                name: "hand-built tower".to_string(),
                platform: Platform::Metal,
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

fn tower_and_trunk() -> Trace {
    let mut b = Build::new();
    let pixels = b.value(Def::Input(RuntimeInput::Patches), patch());
    let tokens = b.value(Def::Input(RuntimeInput::Tokens), act());

    let tower = b.op(pixels, patch(), Guard::Always);
    let deeper = b.op(tower, patch(), Guard::Always);
    let merged = b.op(deeper, act(), Guard::Always);
    let seeded = b.op(tokens, act(), Guard::Always);
    let d = b.op(merged, act(), Guard::Fact(0));
    let p = b.op(seeded, act(), !Guard::Fact(0));
    let o = b.value(
        Def::Merge(vec![(d, Guard::Fact(0)), (p, !Guard::Fact(0))]),
        act(),
    );
    let y = b.op(o, act(), Guard::Always);
    b.trace.outputs.push(Output {
        name: "logits".to_string(),
        value: y,
        grid: None,
        planes: Vec::new(),
    });
    b.trace
}

fn budgets() -> Budgets {
    Budgets::of(Budget::new(8, 64)).with_patches(PatchLadder {
        max_patches: 256,
        buckets: vec![64, 128, 256],
        max_images: 4,
    })
}

fn baked() -> (Trace, CompiledModel) {
    let trace = tower_and_trunk();
    let compiled =
        compile_axes(&trace, &budgets(), &DeviceProfile::default()).expect("the tower bakes");
    assert_eq!(
        compiled.units,
        vec![RowAxis::Patches, RowAxis::Tokens],
        "the tower stands before the trunk that reads it",
    );
    (trace, compiled)
}

fn indptr(rows: &[u32]) -> Vec<i32> {
    let mut out = vec![0i32];
    for &n in rows {
        out.push(out[out.len() - 1] + n as i32);
    }
    out
}

fn axis_of(compiled: &CompiledModel, region: usize) -> RowAxis {
    compiled.units[compiled.unit_of(region) as usize]
}

#[test]
fn a_tower_region_reads_the_patch_window_every_case() {
    let _device = crate::device_alone();
    each_region_is_cut_at_its_own_axis_s_window();
    a_fire_with_no_image_gets_the_token_windows_it_always_had();
    a_patch_rectangle_is_carved_at_the_compositions_own_patch_rows();
}

fn each_region_is_cut_at_its_own_axis_s_window() {
    let (trace, compiled) = baked();
    let budgets = budgets();
    let lanes = [
        Lane::with_images(1, 5, 2, 128),
        Lane::new(0, 3),
        Lane::with_images(1, 4, 1, 64),
    ];
    let fire = compose_axes(&compiled, &budgets, &lanes).expect("the mixed fire composes");
    assert_eq!(fire.rows(), 12);
    assert_eq!(fire.patch_rows(), 192);
    assert_eq!(fire.images(), 3);

    let windows = Windows::of(
        &trace,
        &compiled,
        fire.classes(),
        fire.patch_classes(),
        fire.voxel_classes(),
        &indptr(&[5, 3, 4]),
        Copies::off(),
    )
    .expect("every region seats a window");

    let mut towers = 0;
    let mut trunks = 0;
    let mut merge_saw_the_tower = false;
    for (at, region) in compiled.template().iter().enumerate() {
        let window = windows
            .at(at as u32, 0)
            .expect("the fire cut this region into this run");
        match axis_of(&compiled, at) {
            RowAxis::Patches => {
                towers += 1;
                assert_eq!(
                    window.span.rows,
                    fire.patch_classes().rows_of(&region.mask),
                    "a tower region's launch runs over PATCH rows",
                );
                assert_eq!(
                    window.span.lanes,
                    fire.patch_classes().lanes_of(&region.mask),
                    "and its lane count is images",
                );
                assert_eq!(window.span, window.patch, "one axis, one window");
                assert!(
                    window.indptr_host.is_empty(),
                    "region {at} is a tower and was handed token qo boundaries",
                );
            }
            RowAxis::Tokens => {
                trunks += 1;
                assert_eq!(
                    window.span.rows,
                    fire.classes().rows_of(&region.mask),
                    "a trunk region's launch runs over token rows",
                );
                assert_eq!(
                    window.patch.rows,
                    fire.patch_classes().rows_of(&region.mask),
                );
                merge_saw_the_tower |=
                    window.patch.rows == fire.patch_rows() && window.span.rows == fire.rows();
            }
            RowAxis::Voxels => unreachable!("this trace declares no voxel input"),
        }
    }
    assert!(towers > 0 && trunks > 0, "{towers} tower, {trunks} trunk");
    assert!(
        merge_saw_the_tower,
        "no token region was handed the whole patch rectangle, so the embed merge \
         would read somebody else's rows",
    );

    let text_class = compiled.classes.class_of(0).expect("word 0 is a class");
    assert!(fire.classes().as_slice()[text_class].rows > 0);
    assert_eq!(fire.patch_classes().as_slice()[text_class].rows, 0);
}

fn a_fire_with_no_image_gets_the_token_windows_it_always_had() {
    let (trace, compiled) = baked();
    let budgets = budgets();
    let words: [(u64, u32); 3] = [(1, 5), (0, 3), (1, 4)];

    let bare: Vec<Lane> = words.iter().map(|&(w, r)| Lane::new(w, r)).collect();
    let carried: Vec<Lane> = words
        .iter()
        .map(|&(w, r)| {
            if w == 1 {
                Lane::with_images(w, r, 1, 64)
            } else {
                Lane::new(w, r)
            }
        })
        .collect();

    let plain = compose_axes(&compiled, &budgets, &bare).expect("composes");
    let mixed = compose_axes(&compiled, &budgets, &carried).expect("composes");
    let boundaries = indptr(&[5, 3, 4]);

    let of = |fire: &poem_exec::fire::Composition| {
        Windows::of(
            &trace,
            &compiled,
            fire.classes(),
            fire.patch_classes(),
            fire.voxel_classes(),
            &boundaries,
            Copies::off(),
        )
        .expect("every region seats a window")
    };
    let without = of(&plain);
    let with = of(&mixed);

    for at in 0..compiled.template().len() {
        let a = without
            .at(at as u32, 0)
            .expect("the fire cut this region into this run");
        let b = with
            .at(at as u32, 0)
            .expect("the fire cut this region into this run");
        if axis_of(&compiled, at) == RowAxis::Tokens {
            assert_eq!(a.span, b.span, "region {at}'s token window moved");
            assert_eq!(a.indptr_host, b.indptr_host);
        }
        assert_eq!(
            a.patch.rows, 0,
            "region {at} found patch rows in a text fire"
        );
    }
    assert_eq!(plain.patch_rows(), 0);
    assert_eq!(mixed.patch_rows(), 128);
}

fn a_patch_rectangle_is_carved_at_the_compositions_own_patch_rows() {
    let (trace, compiled) = baked();
    let budgets = budgets();
    let fire = compose_axes(
        &compiled,
        &budgets,
        &[Lane::with_images(1, 5, 2, 128), Lane::new(0, 3)],
    )
    .expect("composes");

    let pixels = trace
        .values
        .iter()
        .position(|decl| {
            matches!(decl.def, Def::Op(_))
                && matches!(&decl.ty, Ty::Tensor { shape, .. }
                    if shape.first() == Some(&Dim::Patches))
        })
        .map(|at| ValueId(at as u32))
        .expect("the hand-built tower computes patch rows");

    let honest = rect(
        &compiled.arena,
        pixels,
        poem_compiler::FireRows {
            tokens: u64::from(fire.rows()),
            lanes: u64::from(fire.lane_count()),
            patches: u64::from(fire.patch_rows()),
            images: u64::from(fire.images()),
            voxels: 0,
            clips: 0,
            readouts: 0,
        },
    )
    .expect("the patch input is carved");
    assert_eq!(
        honest.rows,
        fire.patch_rows(),
        "the patch column is as tall as the fire's patch rows",
    );
    assert_eq!(honest.width as u64, WIDTH);

    let text_only = rect(
        &compiled.arena,
        pixels,
        poem_compiler::FireRows::text_only(u64::from(fire.rows()), u64::from(fire.lane_count())),
    )
    .expect("it is carved either way — which is the point");
    assert_eq!(
        text_only.rows, 0,
        "a token-only carve sizes a tower's input at nothing and does not fault",
    );
}

#[cfg(target_vendor = "apple")]
#[test]
fn a_narrow_text_fire_fits_its_image_patches() {
    use super::a_refused_lane_is_refused_alone::contract_for;
    use super::a_scattered_pool_serves_the_same_logits::fixture_from;
    use backend_metal::device::ctx::wired_limit;
    use backend_metal::store::accounting::DRIVER_FLOOR;
    use backend_metal::{Context, DeviceBoot, Metal, Top};
    use engine::Engine;
    use engine::load::{Budgets, Checkpoint, ContextFrom, LoadRequest, Residency};
    let _device = crate::device_alone();
    let name = "qwen3-vl-mini-vision-bf16-kv-bf16";
    let deployment = poem_compiler::catalog::deployment(name).expect("the vision miniature");
    let fixture = fixture_from(deployment.trace(Platform::Metal), name);
    let block = fixture.trace.facts.image_block.expect("a patch block");
    let device = Context::bind().expect("the Metal device");
    let limit = i64::try_from(wired_limit().unwrap_or(device.recommended_working_set())).unwrap();
    // Leave room for the declared context beside the weights, but force a narrower fire.
    let asked = 4096;
    let boot = DeviceBoot {
        top: Some(Top::EveryRung),
        measure: engine::rates::Measuring::Skip,
        ..DeviceBoot::default()
    };
    let load = |cap: u64, max_patches, split_picture_rows| {
        let mut trace = fixture.trace.clone();
        trace.facts.split_picture_rows = split_picture_rows;
        let mut residency = Residency::default();
        // Leave the fixture's stated model room beside existing GPU use.
        let room = Context::host_room().expect("the Metal device's available room");
        let startup = u64::try_from(limit - room).unwrap() - DRIVER_FLOOR;
        residency.device.budget = Some((cap << 20) + startup);
        Metal::new(boot.clone(), contract_for).load(LoadRequest {
            trace,
            checkpoint: Checkpoint::Path(fixture.container.clone()),
            budgets: Budgets {
                max_tokens: asked,
                max_lanes: 1,
                max_patches,
                max_context: 16 << 10,
                context_from: ContextFrom::Declared,
                ..Budgets::default()
            },
            residency,
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
        })
    };
    let loaded = load(344, None, false).expect("a narrower fire fits");
    let limits = loaded.caps.limits;
    assert!(limits.max_tokens < asked, "memory narrows the fire");
    assert_eq!(limits.max_patch_rows, block * block * limits.max_tokens);
    assert_eq!(limits.max_images, limits.max_patch_rows / 64);
    let tight = load(310, None, false).expect("the default patch limit shrinks to fit");
    assert!(tight.caps.limits.max_patch_rows < limits.max_patch_rows);
    assert!(
        tight.caps.limits.max_patch_rows <= tight.caps.limits.max_tokens,
        "the retried patch limit exceeds the fitted text width: {:?}",
        tight.caps.limits
    );
    assert!(matches!(
        load(310, Some(limits.max_patch_rows), false),
        Err(engine::Error::DoesNotFit { .. })
    ));
    let split_load = load(310, None, true);
    assert!(matches!(split_load, Err(engine::Error::DoesNotFit { .. })));
}
