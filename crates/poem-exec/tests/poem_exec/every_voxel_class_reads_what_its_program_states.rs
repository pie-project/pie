use poem_compiler::{Budget, Budgets, DeviceProfile, PatchLadder, VoxelLadder, compile_axes};
use poem_exec::feeds::{VoxelNeed, voxel_needs};

/// Each voxel class of `name` by its input, with what a fire of it reads.
fn needs(name: &str) -> Vec<(String, Option<VoxelNeed>)> {
    let trace = (poem_compiler::catalog::deployment(name).cloned())
        .or_else(|| poem_compiler::catalog::parse(name))
        .unwrap_or_else(|| panic!("no program serves `{name}`"))
        .trace(poem_ir::Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 4096))
        .with_patches(PatchLadder::new(4096, 4))
        .with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("`{name}` bakes: {why}"));
    voxel_needs(&trace, &compiled)
        .into_iter()
        .map(|class| (class.input, class.need))
        .collect()
}

/// A video model's decode reads the latents its denoiser's patches are, at
/// their scale, and its encode what the decode makes: none is left what the
/// denoiser leaves (Wan2's VAE was, and refused a one-frame decode).
#[test]
fn a_decode_and_an_encode_read_what_the_denoiser_patches() {
    let wan2 = needs("wan2-bf16-kv-bf16");
    assert!(!wan2.is_empty(), "wan2 seats voxel classes");
    for (input, need) in &wan2 {
        assert!(
            need.is_some(),
            "wan2's `{input}` class states what it reads: {wan2:?}"
        );
    }
    // a fire of 1024 tokens over 2x2 patches: 4096 latents
    let read = |name: &str| {
        (wan2.iter())
            .filter(|(input, need)| input == name && matches!(need, Some(VoxelNeed::PerToken(..))))
            .map(|(_, need)| need.unwrap().voxels(1024, 1))
            .max()
    };
    assert_eq!(read("latents"), Some(4096), "{wan2:?}");
    // its decode reads one latent frame a lane, of the release's largest
    // frame (832x480 at 8x: 104x60), whatever the fire's tokens (a tile of
    // it a fire, past what one fire seats)
    let decoded = |tokens| {
        (wan2.iter())
            .filter(|(input, need)| {
                input == "latents"
                    && matches!(need, Some(VoxelNeed::PerLane(..) | VoxelNeed::Tiled { .. }))
            })
            .map(|(_, need)| need.unwrap().voxels(tokens, 1))
            .max()
    };
    assert_eq!(decoded(1024), Some(104 * 60), "{wan2:?}");
    assert_eq!(decoded(8192), Some(104 * 60), "{wan2:?}");
}

/// A model whose voxel inputs state the most a lane reads (`most(n)`) reads
/// that many a lane, its encode as many pixels as the decode makes; its
/// denoiser, whose guided pair is one pass that is never cut (`lanes = 2`),
/// a fire of both.
#[test]
fn a_stated_most_is_what_a_lane_reads() {
    let sdxl = needs("sdxl-bf16-kv-bf16");
    assert!(
        sdxl.iter().all(|(_, need)| need.is_some()),
        "every sdxl class states what it reads: {sdxl:?}"
    );
    let latents: Vec<u64> = (sdxl.iter())
        .filter(|(input, _)| input == "latents")
        .map(|(_, need)| need.unwrap().voxels(4096, 1))
        .collect();
    assert_eq!(latents, [2 * 16384, 16384], "{sdxl:?}");
    let pixels: Vec<u64> = (sdxl.iter())
        .filter(|(input, _)| input == "pixels")
        .map(|(_, need)| need.unwrap().voxels(4096, 1))
        .collect();
    assert_eq!(pixels, [1024 * 1024], "{sdxl:?}");
}

/// A picture model's VAE reads, a lane, the latents and pixels of the
/// largest picture its release documents, whatever a fire's tokens: its
/// classes are seated for that, not for the token top's latents.
#[test]
fn a_picture_vae_reads_its_largest_picture() {
    for (name, largest, factor) in [
        ("krea2-bf16-kv-bf16", 2048 * 2048, 8),
        ("flux3-bf16-kv-bf16", 4096 * 4096, 8),
        ("qwen_image-bf16-kv-bf16", 2400 * 1792, 16),
        ("flux2-bf16-kv-bf16", 2048 * 2048, 8),
        ("z_image-bf16-kv-bf16", 2048 * 2048, 8),
        ("flux-bf16-kv-bf16", 2 * 1024 * 1024, 8),
        ("sd35-bf16-kv-bf16", 3072 * 3072, 8),
    ] {
        let classes = needs(name);
        let read = |input: &str, tokens| -> Vec<u64> {
            (classes.iter())
                .filter(|(at, need)| at == input && need.is_some_and(|need| need.voxels(1, 1) > 1))
                .map(|(_, need)| need.unwrap().voxels(tokens, 1))
                .collect()
        };
        let latents = largest / (factor * factor);
        for tokens in [1024, 8192] {
            assert!(
                read("latents", tokens).contains(&latents),
                "{name}: its decode reads {latents} latents a lane at {tokens} tokens: {classes:?}"
            );
            assert_eq!(read("pixels", tokens), [largest], "{name}: {classes:?}");
        }
    }
}

/// A model whose meta states its release's tiled decode reads a picture or
/// a frame past what one fire seats a tile a fire: its decode states the
/// tile, in latents, whatever a fire's tokens, beside the whole it reads.
#[test]
fn a_tiled_decode_states_its_tile() {
    for (name, tile) in [
        ("qwen_image-bf16-kv-bf16", 16 * 16),
        ("krea2-bf16-kv-bf16", 32 * 32),
        ("z_image-bf16-kv-bf16", 128 * 128),
        ("wan2-bf16-kv-bf16", 32 * 32),
        // (a run of 7 latent frames of a 256-pixel tile, 16 pixels a latent)
        ("minimax_h3-bf16-kv-bf16", 7 * 16 * 16),
    ] {
        let classes = needs(name);
        let tiles: Vec<u64> = (classes.iter())
            .filter_map(|(input, need)| match need {
                Some(VoxelNeed::Tiled { tile, .. }) if input == "latents" => Some(*tile),
                _ => None,
            })
            .collect();
        assert!(
            !tiles.is_empty() && tiles.iter().all(|&t| t == tile),
            "{name}: its decode reads {tile}-latent tiles: {classes:?}"
        );
    }
}

/// The voxel inputs `trace` reads that state no rows a lane: neither a
/// bound nor `unbounded()`, by name.
fn silent_voxel_inputs(trace: &poem_ir::Trace) -> Vec<String> {
    let mut silent: Vec<String> = (trace.values.iter())
        .filter_map(|decl| match decl.def {
            poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                ..
            }) => trace.inputs.get(id as usize),
            _ => None,
        })
        .filter(|input| input.rows.is_none())
        .map(|input| input.name.clone())
        .collect();
    silent.sort();
    silent.dedup();
    silent
}

/// Families whose programs still read a voxel input stating nothing: each
/// branch stating one takes it off. A family not listed reads none, and a
/// listed one still does.
const SILENT: &[&str] = &["flux3"];

/// Every voxel input a program reads states the most a lane reads of it,
/// or that its release states none (`rows = unbounded()`): none is bound
/// by another input's statement of its name. Those families that state
/// nothing yet are listed, exactly.
#[test]
fn every_voxel_input_states_its_bound_or_none() {
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    let silent: Vec<(String, Vec<String>)> =
        poem_compiler::testing::over_traced(&formats, poem_ir::Platform::Cuda, |row, trace| {
            (family(&row.name).to_string(), silent_voxel_inputs(trace))
        })
        .into_iter()
        .filter(|(_, inputs)| !inputs.is_empty())
        .collect();
    let families: Vec<&str> = silent.iter().map(|(stem, _)| stem.as_str()).collect();
    assert_eq!(families, SILENT, "voxel inputs stating nothing: {silent:?}");
}

/// The family a deployment's name spells (`wan2` of `wan2(size=...)-bf16-kv-bf16`).
fn family(name: &str) -> &str {
    name.split(['(', '-']).next().unwrap_or(name)
}

/// The voxel inputs a program reads by one name under different
/// statements (a denoiser's `latents` and its decode's): each such pair is
/// where a class could borrow another reading's bound through the name.
fn shared_names(trace: &poem_ir::Trace) -> Vec<String> {
    let mut by_name: std::collections::BTreeMap<&str, Vec<Option<poem_ir::RowCount>>> =
        std::collections::BTreeMap::new();
    for decl in &trace.values {
        if let poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
            id,
            axis: poem_ir::InputAxis::Voxel,
            ..
        }) = decl.def
        {
            let input = &trace.inputs[id as usize];
            let stated = by_name.entry(input.name.as_str()).or_default();
            if !stated.contains(&input.rows) {
                stated.push(input.rows);
            }
        }
    }
    (by_name.into_iter())
        .filter(|(_, stated)| stated.len() > 1)
        .map(|(name, _)| name.to_string())
        .collect()
}

/// A class reads each input by the input as stated (its id), never another
/// of its name: one reading an input stating its bound reads that bound,
/// and one reading an input whose release states none (`unbounded()`)
/// takes no bound of a same-named input another reading states (Wan2's
/// denoiser took its decode's frame); one attending patches is read a
/// token at a time, whatever most its input states. Every family reading
/// one name under different statements is checked, and those this states
/// every input of read none stating nothing.
#[test]
fn a_class_reads_no_bound_through_another_inputs_name() {
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    // (flux2 states its denoiser's and its decode's `latents` alike, so it
    // shares no name under different statements; its classes are still read,
    // as a release's other size and sdxl's)
    let also = ["sdxl-bf16-kv-bf16", "flux2-bf16-kv-bf16"];
    let sizes = ["wan2(size=t2v_a14b)-bf16-kv-bf16"];
    let check = |row: &poem_compiler::catalog::Deployment, trace: &poem_ir::Trace| {
        let shared = !shared_names(trace).is_empty();
        let read =
            shared || also.contains(&row.name.as_str()) || sizes.contains(&row.name.as_str());
        (
            row.name.clone(),
            shared,
            read.then(|| misread(&row.name, trace)),
        )
    };
    let mut checked = poem_compiler::testing::over_traced(&formats, poem_ir::Platform::Cuda, check);
    checked.extend(poem_compiler::testing::sweep_over(
        poem_compiler::testing::rows(&sizes),
        poem_ir::Platform::Cuda,
        |row, trace| check(row, &trace),
    ));
    // (the picture and video families: a release's every size, and one
    // reading a guided pair whole)
    for name in [
        "qwen_image-bf16-kv-bf16",
        "krea2-bf16-kv-bf16",
        "z_image-bf16-kv-bf16",
        "flux3-bf16-kv-bf16",
        "wan2-bf16-kv-bf16",
    ] {
        assert!(
            checked.iter().any(|(n, shared, _)| n == name && *shared),
            "{name} reads one name under different statements"
        );
    }
    let misread: Vec<String> = (checked.into_iter())
        .filter_map(|(_, _, found)| found)
        .flatten()
        .collect();
    assert!(misread.is_empty(), "{misread:#?}");
}

/// Each class of `name` that reads a bound its inputs do not state, or an
/// input stating nothing where its family is not [`SILENT`], by name.
fn misread(name: &str, trace: &poem_ir::Trace) -> Vec<String> {
    let mut found = Vec::new();
    if !SILENT.contains(&family(name)) {
        let silent = silent_voxel_inputs(trace);
        if !silent.is_empty() {
            found.push(format!("{name}: its voxel inputs {silent:?} state nothing"));
        }
    }
    let budgets = Budgets::of(Budget::new(4, 4096))
        .with_patches(PatchLadder::new(4096, 4))
        .with_voxels(VoxelLadder::new(65536, 4));
    let compiled = match compile_axes(trace, &budgets, &DeviceProfile::default()) {
        Ok(compiled) => compiled,
        Err(why) => {
            found.push(format!("`{name}` does not bake: {why}"));
            return found;
        }
    };
    for class in voxel_needs(trace, &compiled) {
        let stated: Vec<_> = (class.read.iter())
            .map(|&id| trace.inputs[id as usize].rows)
            .collect();
        // (one reading only inputs stating nothing takes a need of what
        // another makes, as a decode's pixels an encode reads)
        if stated.iter().all(Option::is_none) {
            continue;
        }
        match class.need {
            Some(VoxelNeed::PerToken(..)) | None => {}
            Some(VoxelNeed::PerLane(n, _)) => {
                // (an exact count, that many times over its lanes)
                if !class.read.iter().any(|&id| {
                    let input = &trace.inputs[id as usize];
                    let stated = match input.rows {
                        Some(poem_ir::RowCount::Exact(rows)) => {
                            Some(rows * input.lanes.unwrap_or(1))
                        }
                        rows => rows.and_then(poem_ir::RowCount::most),
                    };
                    stated.is_some_and(|most| n % u64::from(most) == 0)
                }) {
                    found.push(format!(
                        "{name}: class {} reads {n} a lane, which none it reads states: {stated:?}",
                        class.class
                    ));
                }
            }
            Some(VoxelNeed::Tiled { most, tile }) => {
                if !stated.contains(&Some(poem_ir::RowCount::Tiled {
                    most: most as u32,
                    tile: tile as u32,
                })) {
                    found.push(format!(
                        "{name}: class {} reads tiles its inputs do not state: {stated:?}",
                        class.class
                    ));
                }
            }
        }
    }
    found
}

/// MiniMax H3's decode reads, a lane, the latents of the largest clip its
/// release generates, 15 s (345 frames, 102 latent frames) on its 768x1344
/// canvas of 48x84 latents, a run of one tile a fire; its denoiser, which
/// attends their patches, reads them a token at a time, 2x2 a patch.
#[test]
fn a_clip_decode_reads_its_largest_clip_a_run_a_fire() {
    let classes = needs("minimax_h3-bf16-kv-bf16");
    let of = |input: &str| -> Vec<VoxelNeed> {
        (classes.iter())
            .filter(|(at, _)| at == input)
            .filter_map(|(_, need)| *need)
            .collect()
    };
    let latents = of("latents");
    assert!(
        latents.contains(&VoxelNeed::Tiled {
            most: 102 * 48 * 84,
            tile: 7 * 16 * 16,
        }),
        "{classes:?}"
    );
    for input in ["latents", "reference"] {
        assert!(
            of(input).contains(&VoxelNeed::PerToken(4, 1)),
            "{input}: {classes:?}"
        );
    }
}

/// A clip model's VAE reads, a lane, the latents and pixels of the largest
/// clip its release documents, a run of its maker's at a time, whatever a
/// fire's tokens: hunyuan_video's decode a run of 17 latent frames of 32x32,
/// its encode one of 65 frames of 256x256.
#[test]
fn a_clip_vae_reads_its_largest_clip() {
    let classes = needs("hunyuan_video-bf16-kv-bf16");
    let read = |input: &str, tokens| -> Vec<(u64, Option<u64>)> {
        (classes.iter())
            .filter(|(at, need)| at == input && matches!(need, Some(VoxelNeed::PerLane(..))))
            .map(|(_, need)| match need.unwrap() {
                VoxelNeed::PerLane(_, of) => (need.unwrap().voxels(tokens, 1), of),
                _ => unreachable!(),
            })
            .collect()
    };
    // 720x1280 at 129 frames: 33 latent frames of 90x160
    for tokens in [1024, 8192] {
        assert!(
            read("latents", tokens).contains(&(17 * 32 * 32, Some(33 * 90 * 160))),
            "{classes:?}"
        );
        assert_eq!(
            read("pixels", tokens),
            [(65 * 256 * 256, Some(129 * 720 * 1280))],
            "{classes:?}"
        );
    }
}
