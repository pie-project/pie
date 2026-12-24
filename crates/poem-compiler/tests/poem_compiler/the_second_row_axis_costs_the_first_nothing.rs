use poem_compiler::{
    Budget, Budgets, DeviceProfile, PatchLadder, Phase, RowAxis, compile, compile_axes,
};
use poem_ir::{
    CacheRow, Def, Dim, Dtype, Guard, Node, Operation, Param, Trace, Ty, ValueDecl, ValueId,
};

#[test]
fn a_plan_that_states_patch_rows_bakes_two_units_and_stands_the_fold_down() {
    let trace = tower_and_trunk();
    let budgets = Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
        max_patches: 64,
        buckets: vec![64],
        max_images: 1,
    });

    let compiled =
        compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("the tower bakes");
    assert_eq!(compiled.units, vec![RowAxis::Patches, RowAxis::Tokens]);
    assert!(compiled.fold_refused);
    assert!(compiled.patches.is_some());
    assert!(compiled.order_for(RowAxis::Patches).is_some());
    for unit in 0..2 {
        assert!(
            (compiled.regions.iter().enumerate())
                .any(|(r, region)| region.phase == Phase::Capture && compiled.unit_of(r) == unit),
            "unit {unit} captures"
        );
    }
    assert!(compiled.arena.clashes(&compiled.concurrency).is_empty());

    let refusal = compile(&trace, &Budget::new(4, 16), &DeviceProfile::default())
        .expect_err("no patch ceiling, no load");
    assert!(refusal.to_string().contains("patches"), "{refusal}");
}

fn tower_and_trunk() -> Trace {
    let mut values: Vec<ValueDecl> = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();

    let push = |values: &mut Vec<ValueDecl>, def, ty| {
        values.push(ValueDecl { def, ty });
        ValueId((values.len() - 1) as u32)
    };
    let patch = |width: u64| Ty::Tensor {
        shape: vec![Dim::Patches, Dim::Const(width)],
        dtype: Dtype::Bf16,
    };
    let token = |width: u64| Ty::Tensor {
        shape: vec![Dim::Tokens, Dim::Const(width)],
        dtype: Dtype::Bf16,
    };

    let pixels = push(
        &mut values,
        Def::Input(poem_ir::RuntimeInput::Patches),
        patch(8),
    );
    let mut chain = pixels;
    for (at, ty) in [patch(8), patch(8), token(8), token(8)]
        .into_iter()
        .enumerate()
    {
        let y = push(&mut values, Def::Op(at as u32), ty);
        nodes.push(Node {
            op: Operation::Elemwise(poem_ir::Elemwise::Cast { x: chain, y }),
            guard: Guard::Always,
        });
        chain = y;
    }

    Trace {
        facts: Default::default(),
        name: "tower-and-trunk".to_string(),
        platform: poem_ir::Platform::Cuda,
        params: Vec::<Param>::new(),
        caches: vec![CacheRow::State {
            name: "state".to_string(),
            slab: vec![1],
            dtype: Dtype::Bf16,
            shard: poem_ir::Split::Replicated,
        }],
        values,
        nodes,
        outputs: vec![poem_ir::Output {
            name: "logits".to_string(),
            value: chain,
            grid: None,
            planes: Vec::new(),
        }],
        drafter: None,
        inputs: Vec::new(),
        covers: Vec::new(),
        cover_hints: Vec::new(),
        banks: Vec::new(),
        drafting: Default::default(),
        whole_tokens: Vec::new(),
        patches: None,
        ragged_axes: Vec::new(),
    }
}
