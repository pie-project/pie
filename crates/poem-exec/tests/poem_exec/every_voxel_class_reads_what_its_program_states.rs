use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{VoxelNeed, voxel_needs};

/// Each voxel class of `name` by its input, with what a fire of it reads.
fn needs(name: &str) -> Vec<(String, Option<VoxelNeed>)> {
    let trace = (poem_compiler::catalog::deployment(name).cloned())
        .or_else(|| poem_compiler::catalog::parse(name))
        .unwrap_or_else(|| panic!("no program serves `{name}`"))
        .trace(poem_ir::Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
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
                    && matches!(need, Some(VoxelNeed::PerLane(_) | VoxelNeed::Tiled { .. }))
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

/// A voxel input whose release states no longest clip says so
/// (`rows = unbounded()`): its class states no need a deployment fits it
/// to, and a lane of it reads at least the fewest voxels the program's
/// convolutions map to a row, which a deployment seats it no fewer than.
/// Wav2Vec2's and WavLM's stem reads 400 samples to its first row.
#[test]
fn an_input_of_no_stated_most_reads_at_least_what_its_convolutions_map() {
    for name in [
        "wav2vec2(size=base_960h)-bf16-kv-bf16",
        "wav2vec2(size=large_xlsr_53)-bf16-kv-bf16",
        "wav2vec2(size=wavlm_large)-bf16-kv-bf16",
    ] {
        let trace = poem_compiler::catalog::parse(name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"))
            .trace(poem_ir::Platform::Cuda);
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`{name}` bakes: {why}"));
        let audio: Vec<_> = voxel_needs(&trace, &compiled)
            .into_iter()
            .filter(|class| class.input == "audio")
            .collect();
        assert!(!audio.is_empty(), "`{name}` reads its audio in a class");
        for class in &audio {
            assert_eq!(class.need, None, "`{name}`: {class:?}");
            assert_eq!(class.unbounded, Some(400), "`{name}`: {class:?}");
        }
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
const SILENT: &[&str] = &[
    "convnext",
    "csm",
    "depth_anything2",
    "f5_tts",
    "flux2",
    "flux3",
    "hunyuan3_image",
    "kandinsky_sr",
    "kokoro",
    "ltx2",
    "mimi",
    "minimax_h3",
    "nemotron_asr",
    "p_image",
    "qwen3_tts",
    "sam2",
    "sd15",
    "sdxl",
    "siglip2",
    "vggt",
    "vit",
    "vjepa2",
    "vocos",
    "voxcpm2",
    "wan2",
];

/// Every voxel input a program reads states the most a lane reads of it,
/// or that its release states none (`rows = unbounded()`): none is bound
/// by another input's statement of its name. Those families that state
/// nothing yet are listed, exactly.
#[test]
fn every_voxel_input_states_its_bound_or_none() {
    let mut silent = Vec::new();
    for stem in poem_compiler::catalog::entries() {
        let name = format!("{stem}-bf16-kv-bf16");
        let Some(program) = poem_compiler::catalog::parse(&name) else {
            continue;
        };
        let inputs = silent_voxel_inputs(&program.trace(poem_ir::Platform::Cuda));
        if !inputs.is_empty() {
            silent.push((stem.as_str(), inputs));
        }
    }
    let families: Vec<&str> = silent.iter().map(|(stem, _)| *stem).collect();
    assert_eq!(families, SILENT, "voxel inputs stating nothing: {silent:?}");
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
    let mut names: Vec<String> = (poem_compiler::catalog::entries().iter())
        .map(|stem| format!("{stem}-bf16-kv-bf16"))
        .filter(|name| {
            poem_compiler::catalog::parse(name).is_some_and(|program| {
                !shared_names(&program.trace(poem_ir::Platform::Cuda)).is_empty()
            })
        })
        .collect();
    // (the picture and video families: a release's every size, and one
    // reading a guided pair whole)
    for name in [
        "qwen_image-bf16-kv-bf16",
        "krea2-bf16-kv-bf16",
        "z_image-bf16-kv-bf16",
        "flux2-bf16-kv-bf16",
        "flux3-bf16-kv-bf16",
        "wan2-bf16-kv-bf16",
    ] {
        assert!(
            names.iter().any(|n| n == name),
            "{name} reads one name under different statements: {names:?}"
        );
    }
    names.extend([
        "wan2(size=t2v_a14b)-bf16-kv-bf16".to_string(),
        "sdxl-bf16-kv-bf16".to_string(),
    ]);
    for name in &names {
        let name = name.as_str();
        let trace = (poem_compiler::catalog::deployment(name).cloned())
            .or_else(|| poem_compiler::catalog::parse(name))
            .unwrap_or_else(|| panic!("no program serves `{name}`"))
            .trace(poem_ir::Platform::Cuda);
        let stem = name.split(['(', '-']).next().unwrap_or(name);
        if !SILENT.contains(&stem) {
            assert_eq!(silent_voxel_inputs(&trace), Vec::<String>::new(), "{name}");
        }
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`{name}` bakes: {why}"));
        for class in voxel_needs(&trace, &compiled) {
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
                Some(VoxelNeed::PerLane(n)) => assert!(
                    stated.iter().any(|rows| rows
                        .and_then(poem_ir::RowCount::most)
                        .is_some_and(|most| n % u64::from(most) == 0)),
                    "{name}: class {} reads {n} a lane, which none it reads states: {stated:?}",
                    class.class
                ),
                Some(VoxelNeed::Tiled { most, tile }) => assert!(
                    stated.contains(&Some(poem_ir::RowCount::Tiled {
                        most: most as u32,
                        tile: tile as u32
                    })),
                    "{name}: class {} reads tiles its inputs do not state: {stated:?}",
                    class.class
                ),
            }
        }
    }
}

/// A clip model's VAE reads, a lane, the latents and pixels of the largest
/// clip its release documents, whatever a fire's tokens.
#[test]
fn a_clip_vae_reads_its_largest_clip() {
    let classes = needs("hunyuan_video-bf16-kv-bf16");
    let read = |input: &str, tokens| -> Vec<u64> {
        (classes.iter())
            .filter(|(at, need)| at == input && matches!(need, Some(VoxelNeed::PerLane(_))))
            .map(|(_, need)| need.unwrap().voxels(tokens, 1))
            .collect()
    };
    // 720x1280 at 129 frames: 33 latent frames of 90x160
    for tokens in [1024, 8192] {
        assert!(
            read("latents", tokens).contains(&(33 * 90 * 160)),
            "{classes:?}"
        );
        assert_eq!(read("pixels", tokens), [129 * 720 * 1280], "{classes:?}");
    }
}
