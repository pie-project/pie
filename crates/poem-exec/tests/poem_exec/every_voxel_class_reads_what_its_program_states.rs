use std::collections::BTreeSet;

use poem_compiler::{Budget, Budgets, DeviceProfile, PatchLadder, VoxelLadder, compile_axes};
use poem_exec::feeds::{ClassNeed, VoxelNeed, voxel_needs};
use poem_ir::{Def, Fact, Guard, InputAxis, Operands, RowCount, RuntimeInput, Trace};

/// The trace of the deployment `name`.
fn traced(name: &str) -> Trace {
    (poem_compiler::catalog::deployment(name).cloned())
        .or_else(|| poem_compiler::catalog::parse(name))
        .unwrap_or_else(|| panic!("no program serves `{name}`"))
        .trace(poem_ir::Platform::Cuda)
}

/// What a fire of each voxel class of `trace` reads.
fn classes(trace: &Trace) -> Vec<ClassNeed> {
    let budgets = Budgets::of(Budget::new(4, 4096))
        .with_patches(PatchLadder::new(4096, 4))
        .with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("`{}` bakes: {why}", trace.name));
    voxel_needs(trace, &compiled)
}

/// `trace`, its voxel input `name` of the lanes that read `reading` stating
/// `pass` of the largest it states: what a load writes where the model's
/// driver asks a tile or a run of it.
pub fn asked(
    mut trace: Trace,
    [reading, name]: [&str; 2],
    pass: impl Fn(u32) -> RowCount,
) -> Trace {
    let on = (trace.facts.table.iter())
        .position(|fact| {
            matches!(fact, Fact::Switch { name, value } if name == "reading" && value == reading)
        })
        .unwrap_or_else(|| panic!("`{}` has a reading `{reading}`", trace.name));
    let on = Guard::Fact(u8::try_from(on).expect("a fact's bit"));
    let mut values = Vec::new();
    for node in trace.nodes.iter().filter(|node| node.guard.implies(&on)) {
        node.op.inputs(&mut values);
    }
    let read: BTreeSet<u32> = (values.into_iter())
        .filter_map(|value| match trace.values[value.0 as usize].def {
            Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                ..
            }) => Some(id),
            _ => None,
        })
        .filter(|&id| trace.inputs[id as usize].name == name)
        .collect();
    assert!(
        !read.is_empty(),
        "`{}` reads `{name}` in `{reading}`",
        trace.name
    );
    for id in read {
        let input = &mut trace.inputs[id as usize];
        let most = input.rows.and_then(RowCount::most);
        input.rows = Some(pass(most.expect("it states its largest")));
    }
    trace
}

/// A model's decode, and its encode, by its reading and what it reads.
pub const DECODE: [&str; 2] = ["vae.decode", "latents"];
const ENCODE: [&str; 2] = ["vae.encode", "pixels"];

/// A tile of `tile` voxels, of an input's largest ([`asked`]).
pub fn tile(tile: u32) -> impl Fn(u32) -> RowCount {
    move |most| RowCount::Tiled { most, tile }
}

/// Each voxel class of `trace` by its input, with what a fire of it reads.
fn needs_of(trace: &Trace) -> Vec<(String, Option<VoxelNeed>)> {
    (classes(trace).into_iter())
        .map(|class| (class.input, class.need))
        .collect()
}

fn needs(name: &str) -> Vec<(String, Option<VoxelNeed>)> {
    needs_of(&traced(name))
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
/// denoiser, of a token row a latent, as many as a fire has tokens.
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
    assert_eq!(latents, [4096, 16384], "{sdxl:?}");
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

/// A decode asked for its release's tile reads a picture or a frame past what
/// one fire seats a tile a fire: that tile, in latents, whatever a fire's
/// tokens, beside the whole it reads.
#[test]
fn a_tiled_decode_reads_the_tile_asked_of_it() {
    for (name, side) in [
        ("qwen_image-bf16-kv-bf16", 16 * 16),
        ("krea2-bf16-kv-bf16", 32 * 32),
        ("z_image-bf16-kv-bf16", 128 * 128),
        ("wan2-bf16-kv-bf16", 32 * 32),
        // (a run of 7 latent frames of a 256-pixel tile, 16 pixels a latent)
        ("minimax_h3-bf16-kv-bf16", 7 * 16 * 16),
    ] {
        let classes = needs_of(&asked(traced(name), DECODE, tile(side)));
        let tiles: Vec<u64> = (classes.iter())
            .filter_map(|(input, need)| match need {
                Some(VoxelNeed::Tiled { tile, .. }) if input == "latents" => Some(*tile),
                _ => None,
            })
            .collect();
        assert!(
            !tiles.is_empty() && tiles.iter().all(|&t| t == u64::from(side)),
            "{name}: its decode reads {side}-latent tiles: {classes:?}"
        );
    }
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
/// and one reading an input that states none
/// takes no bound of a same-named input another reading states (Wan2's
/// denoiser took its decode's frame); one attending patches is read a
/// token at a time, whatever most its input states. Every family reading
/// one name under different statements is checked.
#[test]
fn a_class_reads_no_bound_through_another_inputs_name() {
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    // (flux2 and flux3 state their denoiser's and their decode's `latents`
    // alike, so they share no name under different statements; their classes
    // are still read, as a release's other size and sdxl's)
    let also = [
        "sdxl-bf16-kv-bf16",
        "flux2-bf16-kv-bf16",
        "flux3-bf16-kv-bf16",
    ];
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
    // (the picture and video families, a tile asked of their decode alone)
    for (name, side) in [
        ("qwen_image-bf16-kv-bf16", 16 * 16),
        ("krea2-bf16-kv-bf16", 32 * 32),
        ("z_image-bf16-kv-bf16", 128 * 128),
        ("wan2-bf16-kv-bf16", 32 * 32),
    ] {
        let trace = asked(traced(name), DECODE, tile(side));
        assert!(
            shared_names(&trace).contains(&"latents".to_string()),
            "{name} reads `latents` under different statements"
        );
        checked.push((name.to_string(), true, Some(misread(name, &trace))));
    }
    let misread: Vec<String> = (checked.into_iter())
        .filter_map(|(_, _, found)| found)
        .flatten()
        .collect();
    assert!(misread.is_empty(), "{misread:#?}");
}

/// Each class of `name` that reads a bound its inputs do not state, by name.
fn misread(name: &str, trace: &poem_ir::Trace) -> Vec<String> {
    let mut found = Vec::new();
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
                if !class.read.iter().any(|&id| {
                    let input = &trace.inputs[id as usize];
                    let stated = match input.rows {
                        Some(poem_ir::RowCount::Exact(rows)) => Some(rows),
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
/// attends their patches (and its frames'), reads them a token at a time, 2x2 a patch.
#[test]
fn a_clip_decode_reads_its_largest_clip_a_run_a_fire() {
    let classes = needs_of(&asked(
        traced("minimax_h3-bf16-kv-bf16"),
        DECODE,
        tile(7 * 16 * 16),
    ));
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
    assert!(latents.contains(&VoxelNeed::PerToken(4, 1)), "{classes:?}");
}

/// A clip model's VAE reads, a lane, the latents and pixels of the largest
/// clip its release documents, the run asked of it at a time, whatever a
/// fire's tokens: hunyuan_video's decode a run of 17 latent frames of 32x32,
/// its encode one of 65 frames of 256x256.
#[test]
fn a_clip_vae_reads_its_largest_clip() {
    let run = |most| move |of| RowCount::Sized { most, of: Some(of) };
    let trace = traced("hunyuan_video-bf16-kv-bf16");
    let trace = asked(trace, DECODE, run(17 * 32 * 32));
    let classes = needs_of(&asked(trace, ENCODE, run(65 * 256 * 256)));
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

/// An input whose program states nothing of it and token rows make, a
/// lane's in one fire, is that fire's tokens: depth_anything2's head reads
/// the features its backbone makes of a picture's patches.
#[test]
fn what_whole_token_rows_make_is_read_a_voxel_a_token() {
    let classes = needs("depth_anything2-bf16-kv-bf16");
    let head = classes.iter().find(|(input, _)| input == "features");
    assert_eq!(
        head.map(|(_, need)| *need),
        Some(Some(VoxelNeed::PerToken(1, 1)))
    );
}
