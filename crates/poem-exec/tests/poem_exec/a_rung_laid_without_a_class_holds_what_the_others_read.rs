use poem_compiler::{
    ArenaMap, Budget, Budgets, CompiledModel, DeviceProfile, Placement, VoxelLadder, arena_rung,
    arena_rung_for, compile_axes,
};
use poem_ir::{ClassSet, Operands, Trace, ValueId};

/// `stem` compiled for fires of `tokens` rows.
fn compiled(stem: &str, tokens: u32) -> (Trace, Budgets, CompiledModel) {
    let name = format!("{stem}-bf16-kv-bf16");
    let deployed = poem_compiler::catalog::deployment(&name).expect("the catalog lists it");
    let trace = (deployed.try_trace(poem_ir::Platform::Vulkan)).expect("it traces");
    let budgets = Budgets::of(Budget::new(4, tokens)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("it compiles");
    (trace, budgets, compiled)
}

/// What a carve lays for `value`: the rows it counts and their bytes.
fn laid(map: &ArenaMap, value: ValueId) -> Option<(String, u64, u64)> {
    match map.placements.get(map.root(value).0 as usize)? {
        Placement::Arena {
            rows, width, bytes, ..
        } => Some((format!("{rows:?}"), *width, *bytes)),
        _ => None,
    }
}

/// A rung laid without the classes whose own pass is within `whole` rows
/// lays every value the other classes' nodes touch as the whole carve does,
/// in no more room, and holds no fire of a class it was laid without.
#[test]
fn a_rung_laid_without_a_class_holds_what_the_others_read() {
    for (stem, whole, tokens) in [
        ("wan2(size=t2v_1p3b)", 8192, 33280),
        ("ltx2(size=2p5)", 2048, 10240),
        ("flito(size=1step)", 10240, 40960),
    ] {
        let (trace, budgets, model) = compiled(stem, tokens);
        let most = trace.pass_rows(&model.classes);
        let of = |held: bool| {
            let holds = |class: &usize| most[*class].is_some_and(|rows| rows <= whole) == held;
            ClassSet::of((0..most.len()).filter(holds))
        };
        let (held, kept) = (of(true), of(false));
        assert!(!held.is_empty() && !kept.is_empty(), "{stem}: {most:?}");

        let all = arena_rung(&trace, &budgets, &model, tokens).expect("it carves");
        let map = arena_rung_for(&trace, &budgets, &model, tokens, Some(&kept)).expect("it carves");
        assert!(
            map.bytes < all.bytes,
            "{stem}: {} of {}",
            map.bytes,
            all.bytes
        );
        assert!(map.clashes(&model.concurrency).is_empty(), "{stem}");
        assert!(map.holds(&kept) && all.holds(&held), "{stem}");
        for class in held.iter() {
            assert!(!map.holds(&ClassSet::of([class])), "{stem}: class {class}");
        }
        let mut touched = Vec::new();
        for (node, mask) in trace.nodes.iter().zip(&model.classes.node_mask) {
            if mask.disjoint(&kept) {
                continue;
            }
            touched.clear();
            node.op.inputs(&mut touched);
            node.op.outputs(&mut touched);
            for &value in &touched {
                assert_eq!(laid(&map, value), laid(&all, value), "{stem}: {value:?}");
            }
        }
    }
}

/// A class's pass is its group's: the picture and the latents of a denoiser,
/// the latents and the cells of a decoder, whichever lane states fewer.
#[test]
fn a_pass_counts_every_lane_of_its_group() {
    let (trace, _, model) = compiled("flito(size=1step)", 40960);
    let mut passes: Vec<_> = trace.pass_rows(&model.classes);
    passes.sort_unstable();
    passes.dedup();
    let (picture, latents) = (37 * 37 + 5, 8192);
    assert_eq!(
        passes,
        [
            Some(picture),
            Some(picture + 96 + latents),
            Some(latents + 16 * 16 * 16),
            Some(latents + 32768),
        ]
    );
}

/// The latents a decoder reads a run at a time are its denoiser's too, which
/// reads them whole: the run bounds no pass of the denoiser's, and the rungs
/// past `whole` hold it.
#[test]
fn a_decoder_s_run_bounds_no_pass_of_its_denoiser() {
    for (stem, whole, run, all) in [
        ("hunyuan_video(size=13b)", 10240, 17408, 4 * 67320),
        ("ltx2(size=2p5)", 2048, 3840, 6144),
    ] {
        let (mut trace, _, model) = compiled(stem, 10240);
        for input in trace
            .inputs
            .iter_mut()
            .filter(|input| input.name == "latents")
        {
            input.rows = Some(poem_ir::RowCount::Sized {
                most: run,
                of: Some(all),
            });
        }
        let most = trace.pass_rows(&model.classes);
        let written = poem_exec::feeds::class_outputs(&trace, &model, 4096, 16).unwrap();
        let draws: Vec<usize> = (written.iter())
            .filter(|out| out.decl.name.ends_with("velocity"))
            .flat_map(|out| out.classes.iter())
            .collect();
        assert!(!draws.is_empty(), "{stem}");
        for class in draws {
            assert!(
                most[class].is_none_or(|rows| rows > whole),
                "{stem}: {most:?}"
            );
        }
    }
}

/// A clip's sound reads a context its picture never does, and one fire holds
/// the four of them: each is read in the picture's pass.
#[test]
fn a_lane_met_through_another_is_of_its_pass() {
    let (trace, _, model) = compiled("ltx2(size=2p5)", 10240);
    let most = trace.pass_rows(&model.classes);
    let streams = ["latents", "audio", "context", "audio_context"];
    let classes = streams.map(|stream| {
        let lane = (poem_ir::Request::new(1024, false).switched("reading", "denoise"))
            .switched("stream", stream);
        (model.classes)
            .class_of(trace.facts.word(&lane))
            .expect("its word has a class")
    });
    let fires = trace.fires(&model.classes);
    let fire = (fires.iter())
        .find(|fire| fire.contains(classes[0]))
        .expect("a class is of one fire");
    for (stream, class) in streams.into_iter().zip(classes) {
        assert!(fire.contains(class), "{stream}: {fires:?}");
        assert_eq!(most[class], None, "{stream}: {most:?}");
    }
}

/// Whatever rung lies whole, the streams a reading fires together are laid
/// in the wider ones together or not at all, in every program.
#[test]
fn a_reading_s_streams_are_laid_together() {
    // (its host fires the clock's one row in a pass of its own)
    let apart = [("hunyuan3_image", "timestep")];
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    let asked =
        poem_compiler::testing::over_traced(&formats, poem_ir::Platform::Cuda, |row, trace| {
            let classes = poem_ir::resolve_classes(trace).expect("its classes resolve");
            let (mut streams, mut alone) = (0u64, 0u64);
            for (bit, fact) in trace.facts.table.iter().enumerate() {
                if let poem_ir::Fact::Switch { name, value } = fact
                    && name == "stream"
                {
                    streams |= 1 << bit;
                    let of = |&(stem, stream): &(&str, &str)| {
                        row.name.starts_with(stem) && value == stream
                    };
                    alone |= u64::from(apart.iter().any(of)) << bit;
                }
            }
            let readings = trace.readings(&classes);
            let mut fired = std::collections::BTreeMap::<u64, Vec<(usize, Option<u32>)>>::new();
            for (at, rows) in trace.pass_rows(&classes).into_iter().enumerate() {
                for word in (classes.classes[at].words.iter()).filter(|&word| word & alone == 0) {
                    if readings[at].is_some() {
                        fired.entry(word & !streams).or_default().push((at, rows));
                    }
                }
            }
            fired.retain(|_, lanes| lanes.len() > 1);
            let parted = |lanes: &&Vec<(usize, Option<u32>)>| {
                (0..32).map(|at| 1u32 << at).any(|whole| {
                    let kept =
                        |&(_, rows): &(usize, Option<u32>)| rows.is_none_or(|rows| rows > whole);
                    lanes.iter().any(kept) && !lanes.iter().all(kept)
                })
            };
            let wrong: Vec<String> = (fired.values().filter(parted))
                .map(|lanes| format!("{}: {lanes:?}", row.name))
                .collect();
            (fired.len(), wrong)
        });
    assert!(asked.iter().any(|(fired, _)| *fired > 0));
    let wrong: Vec<&String> = asked.iter().flat_map(|(_, wrong)| wrong).collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}
