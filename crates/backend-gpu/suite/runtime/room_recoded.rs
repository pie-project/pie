//! A release whose weights leave no fire a room is refused with the import that
//! stores them in fewer bytes, where that one fits: its codes, held widened as
//! no kernel here reads them, quantized again, or its plain weights quantized.
//! So stored, it loads in that room. Where neither fits, the refusal names none,
//! nor where a shorter context would do.

use std::path::Path;

use engine::Engine;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::Dtype;
use poem::ops::{attn, elemwise, gather, linear};
use poem::star::{Program, Source};
use poem::{ForwardHybrid, Input, StateRows, Weight, trace_hybrid};
use poem_compiler::catalog::Deployment;

use super::outputs::contract_for;
use crate::backend::{self, Api};
use backend_gpu::serve::Serve;

const HIDDEN: u64 = 2048;
const LAYERS: usize = 32;
const VOCAB: u64 = 128;

const MODEL: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for layer in s.layers:
        x = layer.up(x)
    output("logits", x.read())

def model():
    layers = [struct(up = linear(2048, 2048)) for _ in range(32)]
    return program(struct(embed = embed(128, 2048), layers = layers), forward)
"#;

/// The model's weights in an artifact at `path`, its products stored at `at`.
fn store(path: &Path, at: Dtype) {
    let mut weights = vec![("embed".to_string(), VOCAB, Dtype::Bf16)];
    weights.extend((0..LAYERS).map(|l| (format!("layers.{l}.up"), HIDDEN, at)));
    write(path, weights);
}

/// An artifact at `path` of `weights`, each its name, rows and format.
fn write(path: &Path, mut weights: Vec<(String, u64, Dtype)>) {
    weights.sort_by(|(a, ..), (b, ..)| a.cmp(b));
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    for (name, rows, at) in weights {
        let shape = vec![rows, HIDDEN];
        let term = ztensor::Term::parse(at.term()).expect("its format is a type");
        let planes: Vec<Vec<u8>> = (term.planes(&shape).expect("its planes").iter())
            .map(|plane| vec![0; plane.len as usize])
            .collect();
        writer
            .object(&name, |o| {
                (o.shape(shape.clone()).term(term)).planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the file closes");
}

/// Whether the artifact at `path` loads in `room` bytes, or why not.
fn loads(path: &Path, room: u64) -> Result<(), String> {
    let source = Source::files([("wide.poem", MODEL.to_string())]).expect("the file is held");
    let program = Program::open(&source, "wide.poem").unwrap_or_else(|why| panic!("{why:#}"));
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let platform = backend::PLATFORM;
    let served = Deployment::of_canonical(
        program,
        "wide",
        &src,
        &formats,
        None,
        None,
        1,
        1,
        platform,
        &[],
    )
    .unwrap_or_else(|why| panic!("{}", why.0));
    let contract = served.contract(&src, platform).expect("its contract");
    load(path, served.trace(platform), contract, 64, room)
}

/// Whether `trace` loads of the artifact at `path` in `room` bytes, for a
/// context of so many tokens, or why not.
fn load(
    path: &Path,
    trace: poem_ir::Trace,
    contract: checkpoint::contract::ModelContract,
    context: u32,
    room: u64,
) -> Result<(), String> {
    let mut engine = backend::Engine::new(crate::gpu::fires_stated(boot()), contract_for);
    let budgets = Budgets {
        max_lanes: 1,
        max_tokens: 16,
        buckets: vec![16],
        page_size: 16,
        max_context: context,
        slots: 1,
        ..Budgets::default()
    };
    let loaded = engine.load(LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(path.to_path_buf()),
        budgets,
        residency: Residency {
            device: engine::Allowance { budget: Some(room) },
            ..Residency::default()
        },
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
        contract: Some(contract),
    });
    loaded.map(|_| ()).map_err(|why| why.to_string())
}

#[test]
fn a_release_whose_weights_leave_no_room_is_told_the_import_that_fits() {
    if crate::gpu::bound(&boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let taken = taken();
    let dir = tempdir();
    let [coded, plain, recoded] = [
        ("coded", Dtype::E4m3tile128),
        ("plain", Dtype::Bf16),
        ("recoded", Dtype::U8g64),
    ]
    .map(|(name, at)| {
        let path = dir.join(format!("{name}.serving.zt"));
        store(&path, at);
        path
    });
    // Its products take 256 MiB in bf16, 136 in u8g64 and 72 in u4g64.
    let [between, under] = [200, 60].map(|mib: u64| taken + (mib << 20));
    for (path, told, not) in [
        (
            &coded,
            "--precision u8g64 --recode`, whose weights would take about 13",
            "--precision u4g64",
        ),
        (
            &plain,
            "--precision u8g64`, whose weights would take about 13",
            "--recode",
        ),
    ] {
        let why = loads(path, between).expect_err("its weights are past the room");
        assert!(why.contains("no rung of fires is feasible"), "{why}");
        assert!(why.contains(told) && !why.contains(not), "{why}");
        let why = loads(path, under).expect_err("its weights are past the room");
        assert!(!why.contains("ztensor import"), "{why}");
    }
    loads(&recoded, between).unwrap_or_else(|why| panic!("so stored, it loads: {why}"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The model's products behind an attention layer: 8 KiB of kv a token.
struct Keeping;

const HEADS: u32 = 32;
const HEAD_DIM: u32 = 64;

fn plane(name: &str) -> Weight {
    Weight::sym(name, [HIDDEN; 2], Dtype::Bf16)
}

fn keeping_planes() -> Vec<Weight> {
    let layers = (0..LAYERS).map(|l| plane(&format!("layers.{l}.up")));
    (["embed", "k", "o", "q", "v"].map(plane).into_iter())
        .chain(layers)
        .collect()
}

impl ForwardHybrid for Keeping {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.kv("kv", Dtype::Bf16, [HIDDEN; 2], HEAD_DIM);
        rows
    }

    fn forward(&self, inputs: Input) {
        let table = plane("embed");
        let mut x = gather::embed(&inputs.tokens(), &table, HIDDEN as u32);
        for l in 0..LAYERS {
            x = linear::matmul(&x, &plane(&format!("layers.{l}.up")));
        }
        let [k, q, v] = ["k", "q", "v"].map(|name| linear::matmul(&x, &plane(name)));
        let (page, offset) = (inputs.write_page("kv"), inputs.write_offset("kv"));
        attn::kv_append(&k, Some(&v), inputs.kv("kv"), &page, &offset);
        let read = attn::attend(
            &q, &inputs, "kv", HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, false, None, None,
            false, false,
        );
        let x = elemwise::add(&x, &linear::matmul(&read, &plane("o")));
        let x = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &linear::lm_head(&x, &table), None);
    }
}

/// Its weights take 296 MiB, 176 quantized to 8 bits, and 8,192 tokens 64.
#[test]
fn a_load_a_shorter_context_fits_is_told_no_import() {
    if crate::gpu::bound(&boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let taken = taken();
    let dir = tempdir();
    let path = dir.join("keeping.serving.zt");
    let planes = keeping_planes();
    write(
        &path,
        (planes.iter())
            .map(|weight| (weight.name.to_string(), HIDDEN, Dtype::Bf16))
            .collect(),
    );
    let src = ztensor::Source::open(&path).expect("the artifact opens");
    let loads = |context: u32, mib: u64| {
        let mut builder = poem::import::Builder::new(&src, 1, backend::PLATFORM);
        for weight in &planes {
            builder.read_own(weight).expect("a plane is read");
        }
        let contract = builder.build().expect("the contract builds");
        let trace = trace_hybrid("keeping", &Keeping, backend::PLATFORM);
        load(&path, trace, contract, context, taken + (mib << 20))
    };
    loads(64, 340).unwrap_or_else(|why| panic!("a short context fits: {why}"));
    let why = loads(8192, 340).expect_err("a long one does not");
    assert!(!why.contains("ztensor import"), "{why}");
    let why = loads(64, 240).expect_err("its weights are past the room");
    assert!(why.contains("--precision u8g64`, whose weights"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The boot of these loads: none is weighed by the device's rates, so none is
/// timed.
fn boot() -> backend::DeviceBoot {
    backend::DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::bare_boot()
    }
}

/// What the device holds before a load begins: its staging, booked to it.
fn taken() -> u64 {
    let (open, _) = <Api as Serve>::open(&boot(), crate::gpu::share(), None).expect("it opens");
    open.capacity() - open.left()
}

fn tempdir() -> std::path::PathBuf {
    static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-room-recoded-{}-{}",
        backend::NAME,
        std::process::id(),
        MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}
