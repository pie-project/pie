//! What `ztensor check` says of a model on this backend
//! ([`poem_exec::slang`]), held to what a load of it names. No device is
//! opened: the load is named on one of room for anything.

use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::Path;

use backend_gpu::error::Fault;
use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Shell};
use poem::ops::{elemwise, gather, linear};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Trace, Value, Weight, fact};

use crate::backend;
use crate::coded::{MODEL, weights};

/// Every weight of `trace` stored as zeros.
fn zeros(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    let mut stored: Vec<_> = trace.params.iter().collect();
    stored.sort_by_key(|param| &param.name);
    for param in stored {
        let count = param.shape.iter().product::<u64>() as usize;
        let bytes = vec![0; count * param.dtype.bits() as usize / 8];
        let term = ztensor::Term::parse(param.dtype.term()).expect("its type");
        let shape = param.shape.clone();
        (writer.object(&param.name, |o| {
            o.shape(shape).term(term).planes([&bytes[..]])
        }))
        .expect("it lands");
    }
    writer.finish().expect("the file closes");
}

/// A load of up to `top` rows a fire.
fn boot<'a>(
    trace: Trace,
    contract: &'a checkpoint::contract::ModelContract,
    checkpoint: &'a Path,
    device: &'a backend::DeviceBoot,
    top: u32,
) -> Boot<'a, Named<backend::Api>> {
    let lanes = if top < 32 { 2 } else { 8 };
    Boot {
        trace,
        contract,
        checkpoint,
        budget: poem_compiler::Budget::new(lanes, top),
        patches: None,
        voxels: None,
        profile: None,
        page_size: 16,
        context: 64,
        declared: None,
        slots: lanes,
        runahead: engine::runahead::Runahead::F1,
        device,
        residency: engine::load::Residency::default(),
        handed: None,
        check: None,
        places_programs: false,
    }
}

/// Each weight stored in each plain element: the check refuses one no kernel
/// reads, and where it refuses none the load names a kernel for every op.
#[test]
fn a_model_the_check_passes_names_every_kernel() {
    let source = Source::files([("coded.poem", MODEL.to_string())]).expect("the file is held");
    let program = Program::open(&source, "coded.poem").expect("it opens");
    let whole = (program.trace("coded", backend::PLATFORM, &Knobs::default())).expect("it traces");
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-named-{}",
        backend::NAME,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("a directory");
    let (path, device) = (dir.join("coded.zt"), backend::DeviceBoot::default());
    let mut read = Vec::new();
    for (name, _) in weights() {
        for held in [Dtype::Bf16, Dtype::F16, Dtype::F32, Dtype::E4m3] {
            let mut trace = whole.clone();
            let param = trace.params.iter_mut().find(|param| param.name == name);
            param.expect("the program holds it").dtype = held;
            zeros(&path, &trace);
            let src = ztensor::Source::open(&path).expect("the artifact opens");
            let contract = poem::import::own_contract(&src, &trace.params, 1, backend::PLATFORM)
                .expect("each lands as it lies");
            let checked = poem_exec::slang::admit(&trace);
            let named = Shell::<Named<backend::Api>>::named_on(
                boot(trace, &contract, &path, &device, 16),
                Facts::roomy(),
                backend::tuning(),
            );
            assert_eq!(
                checked.is_ok(),
                named.is_ok(),
                "{name} {held:?}: {checked:?} {named:?}"
            );
            read.extend(checked.is_ok().then_some((name, held)));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let plain = weights().map(|(name, _)| (name, Dtype::Bf16));
    assert!(plain.iter().all(|weight| read.contains(weight)), "{read:?}");
    assert!(!read.contains(&("bank", Dtype::F16)), "{read:?}");
}

/// An artifact at `path` of every weight of `trace`, whose bytes are one hole
/// of a file beside it: a load that lands nothing reads its shapes alone.
fn hollow(path: &Path, trace: &Trace) {
    let packed = |name: &str| {
        (trace.params.iter()).any(|param| param.name == name && param.dtype.elem().is_none())
    };
    let suffixes = [
        poem_ir::SCALES,
        poem_ir::BIASES,
        poem_ir::GLOBAL_SCALES,
        poem_ir::INPUT_SCALES,
    ];
    // (a quantized weight is one object with its scales and biases)
    let own = |param: &&poem_ir::Param| {
        !(suffixes.iter()).any(|suffix| param.name.strip_suffix(suffix).is_some_and(packed))
    };
    let mut stored: Vec<Weight> = trace
        .params
        .iter()
        .filter(own)
        .map(Weight::of_plane)
        .collect();
    stored.sort_by(|a, b| a.name.cmp(&b.name));
    let mut end = 1 << 16;
    let placed: Vec<_> = (stored.into_iter())
        .map(|weight| {
            let term = ztensor::Term::parse(weight.dtype.term()).expect("its type");
            let from: u64 = end;
            let bytes = term.canonical_size(&weight.shape).expect("its size");
            end = (from + bytes).next_multiple_of(1 << 16);
            (weight, term, from..from + bytes)
        })
        .collect();
    // A data shard states no manifest: its frame alone.
    let mut footer = [0u8; ztensor::format::FOOTER_LEN as usize];
    footer[24..28].copy_from_slice(&ztensor::format::VERSION.to_le_bytes());
    footer[32..].copy_from_slice(&ztensor::format::MAGIC);
    let stem = path.file_stem().expect("a name").to_string_lossy();
    let hole = std::fs::File::create(path.with_file_name(format!("{stem}-hole.zt")))
        .expect("the hole opens");
    let mut hole = std::io::BufWriter::new(hole);
    hole.write_all(&ztensor::format::MAGIC).expect("its header");
    hole.seek(SeekFrom::Start(end)).expect("past its hole");
    hole.write_all(&footer).expect("its footer");
    hole.flush().expect("it closes");
    let mut writer = (ztensor::Writer::options().canonical(false))
        .create(path)
        .expect("the file opens");
    let shard = ztensor::Shard {
        size: end + ztensor::format::FOOTER_LEN,
        digest: ztensor::DigestAlgorithm::Xxh3.digest(&[]),
    };
    writer.add_shard("hole", &shard).expect("it is named");
    for (weight, term, at) in placed {
        (writer.object(&weight.name, |o| {
            o.shape(weight.shape.clone())
                .term(term)
                .external("hole", at)
        }))
        .expect("it lands");
    }
    writer.finish().expect("the file closes");
}

/// Every program the repository ships, asked of the check and of the load:
/// the load names a kernel for every op of what the check passes, and none
/// for something of what it refuses. Before a release (`--ignored`).
#[test]
#[ignore = "it names every program: before a release"]
fn every_program_the_check_passes_names_its_kernels() {
    each_program_is_named(false);
}

/// [`every_program_the_check_passes_names_its_kernels`] at each size a
/// program has, before a release (`--ignored`).
#[test]
#[ignore = "it names every size of every program: before a release"]
fn every_size_the_check_passes_names_its_kernels() {
    each_program_is_named(true);
}

fn each_program_is_named(every_size: bool) {
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-programs-{}",
        backend::NAME,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("a directory");
    let count = std::sync::atomic::AtomicUsize::new(0);
    let apart = poem_compiler::testing::refused(backend::PLATFORM, every_size, |trace| {
        let at = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("{at}.zt"));
        let trace = poem_exec::leaving_out(trace.clone(), |_| ());
        // (one that panics is named, and the others asked)
        let said = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            hollow(&path, &trace);
            named_as_checked(trace, &path)
        }))
        .unwrap_or_else(|why| {
            let why = (why.downcast_ref::<String>().cloned())
                .or(why.downcast_ref::<&str>().map(ToString::to_string));
            Some(format!("the load panics: {}", why.unwrap_or_default()))
        });
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(dir.join(format!("{at}-hole.zt")));
        said
    });
    let _ = std::fs::remove_dir_all(&dir);
    let (unasked, apart): (Vec<_>, Vec<_>) =
        (apart.into_iter()).partition(|line| line.contains(UNASKED));
    for line in unasked {
        println!("{line}");
    }
    assert!(apart.is_empty(), "{}", apart.join("\n"));
}

/// A program no load tried had room for: printed, its kernels unasked.
const UNASKED: &str = "not asked, for room";

/// Whether a load refuses for room alone, which a lower top or a larger card
/// gives.
fn for_room(why: &Fault) -> bool {
    use backend_gpu::top::{PAST_ONE_BINDING, PAST_THE_POOL};
    match why {
        Fault::Ceiling { .. } | Fault::Residency(_) => true,
        Fault::Unbound { what } => {
            (what.contains(PAST_ONE_BINDING)) || what.contains(PAST_THE_POOL)
        }
        _ => false,
    }
}

/// What a served load of `trace` from `path` names otherwise than the check
/// says, at the widest top the least card holds, of 24 GiB and up.
fn named_as_checked(trace: Trace, path: &Path) -> Option<String> {
    let stored = poem_exec::Stored {
        at: &|_| None,
        imports_at: &|_| true,
    };
    let checked = poem_exec::admit_on(backend::PLATFORM, trace.clone(), &stored);
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let contract = match poem::import::own_contract(&src, &trace.params, 1, backend::PLATFORM) {
        Ok(contract) => contract,
        Err(why) => return Some(format!("no contract: {why}")),
    };
    let device = backend::DeviceBoot::default();
    let on = |room: u64, top: u32| {
        let budgets = engine::load::Budgets {
            max_tokens: top,
            ..Default::default()
        };
        let boot = boot(trace.clone(), &contract, path, &device, top);
        Shell::<Named<backend::Api>>::named_on(
            Boot {
                budget: poem_compiler::Budget {
                    readouts_per_lane: poem_compiler::arena::readouts_per_lane(&trace),
                    lane_readouts: poem_compiler::arena::lane_readouts(&trace),
                    ..boot.budget.clone()
                },
                patches: backend_gpu::api::patch_ladder(&trace, &budgets),
                voxels: poem_compiler::VoxelLadder::of(&trace, None, None, 8),
                context: budgets.max_context,
                slots: poem_compiler::state_slots(0, &trace, backend_gpu::serve::naming_lanes()),
                places_programs: true,
                ..boot
            },
            Facts::roomy().of_capacity(room).of_binding(8 << 30),
            backend::tuning(),
        )
    };
    let tries = [24, 96, 768, 6144].map(|gib| [1024, 256, 64].map(|top| (gib, top)));
    let mut room = None;
    let named = tries
        .as_flattened()
        .iter()
        .find_map(|&(gib, top)| match on(gib << 30, top) {
            Err(why) if for_room(&why) => {
                room.get_or_insert_with(|| format!("{top} rows on {gib} GiB: {why}"));
                None
            }
            named => Some(named),
        });
    let lacks = match named {
        None => return Some(format!("{UNASKED}: {}", room.unwrap_or_default())),
        Some(Err(why)) => vec![why.to_string()],
        Some(Ok(asks)) => (asks.unservable.iter())
            .map(backend_gpu::naming::Unservable::told)
            .collect(),
    };
    match (checked, lacks.is_empty()) {
        (Ok(()), false) => Some(format!("passed, and the load: {}", lacks.join("; "))),
        (Err(why), true) => Some(format!("refused, and the load serves it: {why}")),
        _ => None,
    }
}

const STREAMS: [&str; 3] = ["one", "two", "three"];
const WIDE: u32 = 32;

/// Three streams, each its own maths, and pictures any of them may bring:
/// no order of the classes leaves every stream's rows and every picture's in
/// one run.
struct Pictured;

impl ForwardHybrid for Pictured {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = |name: &str, rows: u32, cols: u32| {
            Weight::sym(name, [u64::from(rows), u64::from(cols)], Dtype::Bf16)
        };
        inputs.recorder().declare_switch("stream", &STREAMS);
        let media = || fact::has(fact::Media);
        let row = gather::embed(&inputs.tokens(), &table("embed", 64, WIDE), 64);
        let pictured = inputs.on(media());
        let pixels = elemwise::cast(&pictured.pixels(WIDE, None), Dtype::Bf16);
        let merged = gather::pool_rows(&pixels, 2);
        let landed = gather::scatter_live_rows(&merged, &pictured.patch_routes(), &row.on(media()));
        let bare = row.on(!media());
        let row = Value::merge(vec![landed, elemwise::add(&bare, &bare)]);
        let streams = STREAMS
            .map(|s| linear::matmul(&row.on(fact::switch_is("stream", s)), &table(s, WIDE, WIDE)));
        let row = Value::merge(streams.to_vec());
        let read = gather::gather_rows(&elemwise::cast(&row, Dtype::F32), &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

/// Where a fire holds one picture, or too few rows for more, none cuts the
/// pictures' rows into runs: the load stands, naming what its fires run.
#[test]
fn a_load_of_one_picture_to_a_fire_names_its_kernels() {
    let trace = poem::trace_hybrid("pictured", &Pictured, backend::PLATFORM);
    let path = std::env::temp_dir().join(format!(
        "pie-{}-pictured-{}.zt",
        backend::NAME,
        std::process::id()
    ));
    zeros(&path, &trace);
    let device = backend::DeviceBoot::default();
    let mut refused = Vec::new();
    for (top, pictures) in [(32, 1), (64, 1), (256, 1), (256, 4)] {
        let src = ztensor::Source::open(&path).expect("the artifact opens");
        let contract = poem::import::own_contract(&src, &trace.params, 1, backend::PLATFORM)
            .expect("each lands as it lies");
        let named = Shell::<Named<backend::Api>>::named_on(
            Boot {
                patches: Some(poem_compiler::PatchLadder::new(4 * top, pictures)),
                ..boot(trace.clone(), &contract, &path, &device, top)
            },
            Facts::roomy(),
            backend::tuning(),
        );
        if let Err(why) = named {
            refused.push(format!("{pictures} pictures in {top} rows: {why}"));
        }
    }
    let _ = std::fs::remove_file(&path);
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
