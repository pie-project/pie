//! Whole miniature models served by the shell, end to end: two lanes prefill
//! alone and then decode together, every logit row kept. The rows are
//! written bit for bit to `$PIE_VK_LOGITS/<model>.bin` (`$PIE_WGPU_LOGITS`
//! on wgpu) when that is set, so a build can be held against another one
//! (the chunk pool against the per-row slabs it replaced) byte for byte.

use std::path::{Path, PathBuf};

use crate::backend::{self, Boot, Context, DeviceBoot, Lane, Seated, Shell};
use backend_gpu::store::layout::{FIXED, LIST};
use checkpoint::contract::ModelContract;
use engine::chunk::Evacuation;
use poem::{Dtype, Request};
use poem_compiler::Budget;
use poem_compiler::testing;
use poem_ir::Trace;

pub const PAGE: u32 = 16;
pub const CONTEXT: u32 = 256;
pub const SEATS: u32 = 4;

fn fnv(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The packed formats: codes the import makes, with their scales (and zero
/// points), from the floats a checkpoint stores.
fn packed(dtype: Dtype) -> bool {
    matches!(
        dtype,
        Dtype::Mxfp4
            | Dtype::Nvfp4
            | Dtype::E4m3tensor
            | Dtype::U4g64
            | Dtype::U8g64
            | Dtype::U4g32
            | Dtype::U4g64tiled
            | Dtype::U2g32
            | Dtype::U2g64
            | Dtype::U2g128
    )
}

/// The values of the bf16 plane `name` of `count` elements the fixture
/// writes ([`write_checkpoint`]), as f32: what a host oracle reads for it.
pub fn seeded_bf16(name: &str, count: usize) -> Vec<f32> {
    let norm = crate::norm_plane::is_norm_plane(name);
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            f32::from_bits(value.to_bits() & 0xffff_0000)
        })
        .collect()
}

/// A checkpoint of `trace`'s own planes seeded by name: norms near one, the
/// rest small. A packed plane is stored as the bf16 it is quantized from, at
/// its unpacked shape (its scales are made by the import, so none is
/// stored); a plain fp8, block-exponent or byte plane as the bytes served.
fn write_checkpoint(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("the fixture writes");
    let mut planes: Vec<_> = trace.params.iter().collect();
    let made: std::collections::BTreeSet<String> = planes
        .iter()
        .filter(|param| packed(param.dtype))
        .flat_map(|param| {
            [
                poem::scales_name(&param.name),
                poem::biases_name(&param.name),
                poem::global_scales_name(&param.name),
                poem::input_scales_name(&param.name),
            ]
        })
        .collect();
    planes.retain(|param| !made.contains(&param.name));
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let count = shape.iter().product::<u64>() as usize;
        let norm = crate::norm_plane::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed >> 33
        };
        let unit = |bits: u64| (bits as f32 / (1u64 << 31) as f32) - 0.5;
        let value = |bits: u64| {
            if norm {
                1.0 + 0.05 * unit(bits)
            } else {
                0.08 * unit(bits)
            }
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            // As its importer lays it: a one on each channel's first row.
            Dtype::Bf16 if param.name.ends_with("starts.taps") => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|at| {
                        let one = at % shape[1] as usize == 0;
                        (if one { 0x3f80u16 } else { 0 }).to_le_bytes()
                    })
                    .collect(),
            ),
            Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|_| ((value(next()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            Dtype::F32 => (
                ztensor::Leaf::F32,
                (0..count)
                    .flat_map(|_| value(next()).to_le_bytes())
                    .collect(),
            ),
            // Ids (a hash router's token-to-expert table, an n-gram memory's
            // map): of the first sixteen, a row's all apart.
            Dtype::I64 => (
                ztensor::Leaf::I(64),
                (0..count as u64)
                    .flat_map(|at| (at * 5 % 16).to_le_bytes())
                    .collect(),
            ),
            Dtype::I32 => (ztensor::Leaf::I(32), vec![0u8; 4 * count]),
            // e4m3 codes of a small magnitude, each finite.
            Dtype::E4m3 => (
                ztensor::Leaf::E4M3,
                (0..count)
                    .map(|_| {
                        let bits = next();
                        ((bits & 0x80) | (0x18 + (bits >> 8) % 0x28)) as u8
                    })
                    .collect(),
            ),
            // Block exponents near one.
            Dtype::E8m0 => (
                ztensor::Leaf::E8M0,
                (0..count).map(|_| (118 + next() % 6) as u8).collect(),
            ),
            Dtype::U8 => (
                ztensor::Leaf::U8,
                (0..count).map(|_| next() as u8).collect(),
            ),
            dtype if packed(dtype) => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|_| ((value(next()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            other => panic!(
                "`{}` is {other:?}, not a dtype the fixture seeds",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the fixture finishes");
}

pub struct Fixture {
    pub trace: Trace,
    pub contract: ModelContract,
    pub container: PathBuf,
}

/// Qwen 3 at the simulator's widths: a random-weight two-layer slice 256
/// wide over a 512-row table, the suite's own entry ([`DENSE_ENTRY`]) beside
/// the shipped families.
pub const DENSE: &str = "qwen3_dense";

/// [`DENSE`]'s entry: Qwen 3's family at its widths, drafting by nothing.
const DENSE_ENTRY: &str = r#"
load("./qwen3.poem", "qwen3")

def model():
    return qwen3(
        struct(
            layers = 2,
            vocab = 512,
            hidden = 256,
            q_heads = 2,
            kv_heads = 1,
            head_dim = 128,
            inter = 256,
            tied = True,
            theta = 1000000.0,
            norm_eps = 1e-6,
        ),
        drafters = [],
    )
"#;

/// [`DENSE`]'s program, its entry opened beside the shipped families.
fn dense() -> poem::star::Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let file = format!("{DENSE}.poem");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push((file.clone(), DENSE_ENTRY.to_string()));
    let source = poem::star::Source::files(files).expect("the files are held");
    poem::star::Program::open(&source, &file)
        .unwrap_or_else(|why| panic!("the entry `{file}` opens: {why:#}"))
}

/// The model's fixture, cut to `layers` where stated: [`DENSE`] its own
/// entry's, any other the catalog's.
pub fn fixture(model: &str, layers: Option<u32>) -> Fixture {
    if model == DENSE {
        return fixture_in(Some(&dense()), model, layers, "");
    }
    fixture_in(None, model, layers, "")
}

/// [`fixture`] traced out of `program` (else the model as the catalog
/// holds it: a program's by its entry stem), its checkpoint file named
/// apart by `variant`.
pub fn fixture_in(
    program: Option<&poem::star::Program>,
    model: &str,
    layers: Option<u32>,
    variant: &str,
) -> Fixture {
    let deploy = poem::star::Deploy {
        layers,
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    fixture_deployed(program, model, &deploy, variant)
}

/// [`fixture_in`] under `deploy`. A deployment serving a plane in another
/// form than the floats it is stored as (packed codes, fp8) loads from a
/// serving artifact only (a load converts nothing): the seeded floats are
/// imported into one (`checkpoint::testkit::artifact::import`) for this
/// platform.
pub fn fixture_deployed(
    program: Option<&poem::star::Program>,
    model: &str,
    deploy: &poem::star::Deploy,
    variant: &str,
) -> Fixture {
    let trace = match program {
        Some(program) => {
            let knobs = poem::star::Knobs {
                weights: Some(Dtype::Bf16),
                kv: Some(deploy.kv),
                layers: deploy.layers,
                ..poem::star::Knobs::default()
            };
            program
                .trace(model, backend::PLATFORM, &knobs)
                .map_err(|why| format!("{why:#}"))
        }
        None => poem_compiler::catalog::traced(model, deploy, model, backend::PLATFORM)
            .map_err(|why| why.0),
    }
    .unwrap_or_else(|why| panic!("`{model}` traces: {why}"));
    // The written checkpoints are the same bits every time (written from the
    // trace alone), so every run shares one directory: a copy per process or per
    // test would be gigabytes each. `$PIE_VK_FIXTURES` (`$PIE_WGPU_FIXTURES`) names
    // another.
    let dir = std::env::var_os(backend::FIXTURES).map_or_else(
        || std::env::temp_dir().join(format!("pie-{}-fixtures", backend::NAME)),
        PathBuf::from,
    );
    std::fs::create_dir_all(&dir).expect("the fixture dir");
    let encoded = trace.params.iter().any(|param| {
        true && !matches!(
            param.dtype,
            Dtype::Bf16 | Dtype::F32 | Dtype::I64 | Dtype::I32
        )
    });
    // Named by the planes it holds: a program that changes them reads no file
    // an earlier one left.
    let planes: Vec<_> = trace.params.iter().map(|p| (p, p.format)).collect();
    let stem = format!(
        "{model}{variant}-{:016x}",
        fnv(&format!("{planes:?} taps as imported"))
    );
    let container = dir.join(if encoded {
        format!("{stem}.serving.zt")
    } else {
        format!("{stem}.zt")
    });
    if !container.exists() {
        // Written aside and renamed in: tests running at once may each
        // write it, and none opens a file half written.
        let aside = dir.join(format!(
            "{stem}.{}.{:?}.part",
            std::process::id(),
            std::thread::current().id()
        ));
        if encoded {
            let floats = dir.join(format!("{stem}.floats.zt"));
            if !floats.exists() {
                let seeded = dir.join(format!(
                    "{stem}.floats.{}.{:?}.part",
                    std::process::id(),
                    std::thread::current().id()
                ));
                write_checkpoint(&seeded, &trace);
                std::fs::rename(&seeded, &floats).expect("the floats land");
            }
            let source = ztensor::Source::open(&floats).expect("the floats open");
            let contract = poem::import::own_contract(&source, &trace.params, 1, backend::PLATFORM)
                .expect("the floats are read by the plan's own names");
            drop(source);
            checkpoint::testkit::artifact::import(
                &floats,
                &contract,
                &checkpoint::layout::Records::canonical(),
                &aside,
            )
            .unwrap_or_else(|why| panic!("`{model}` imports: {why}"));
        } else {
            write_checkpoint(&aside, &trace);
        }
        std::fs::rename(&aside, &container).expect("the fixture lands");
    }
    let source = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, backend::PLATFORM)
        .expect("the plan reads its own planes");
    Fixture {
        trace,
        contract,
        container,
    }
}

pub fn load(fixture: &Fixture, context: u32) -> Option<Shell> {
    load_at(fixture, context, None)
}

/// [`load`], the pool's recipe aiming at chunks of `chunk` bytes where
/// stated.
pub fn load_at(fixture: &Fixture, context: u32, chunk: Option<u64>) -> Option<Shell> {
    load_paged(fixture, PAGE, context, chunk)
}

/// [`load_at`] with kv pages of `page` tokens.
pub fn load_paged(fixture: &Fixture, page: u32, context: u32, chunk: Option<u64>) -> Option<Shell> {
    load_with(
        fixture,
        page,
        context,
        chunk,
        engine::load::Residency::default(),
    )
}

/// Held over a load: a driver reports what it holds a process, so a load
/// prices what its pipelines take while no other test's load allocates.
/// Taken after the test's share of the device (`gpu::share`), which a test
/// holding this never waits on.
static LOADING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no state, so a holder that panicked left none half-written"
)]
fn loading() -> std::sync::MutexGuard<'static, ()> {
    crate::gpu::share();
    LOADING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// [`load_paged`] for fires of up to `lanes` lanes and `tokens` tokens, a
/// seat a lane.
pub fn load_lanes(
    fixture: &Fixture,
    page: u32,
    context: u32,
    lanes: u32,
    tokens: u32,
) -> Option<Shell> {
    let _alone = loading();
    let device = crate::gpu::device_boot();
    let residency = allowed(&device, engine::load::Residency::default())?;
    let boot = Boot {
        budget: Budget::new(lanes, tokens),
        slots: lanes,
        ..boot(fixture, page, context, &device, residency)
    };
    Some(Shell::load(boot).unwrap_or_else(|why| panic!("the shell loads: {why}")))
}

/// [`load_paged`] under `residency` (a host tier's budget, say).
pub fn load_with(
    fixture: &Fixture,
    page: u32,
    context: u32,
    chunk: Option<u64>,
    residency: engine::load::Residency,
) -> Option<Shell> {
    let device = DeviceBoot {
        chunk_bytes: chunk,
        ..crate::gpu::device_boot()
    };
    load_on(
        fixture,
        page,
        context,
        &device,
        residency,
        engine::runahead::Runahead::F1,
    )
}

/// [`load`] as the engine raises a served load: one whose programs it
/// places once the shell is raised, so the shell fires nothing before
/// (`Boot::places_programs`).
pub fn load_served(fixture: &Fixture, context: u32) -> Option<Shell> {
    let _alone = loading();
    let device = crate::gpu::device_boot();
    let residency = allowed(&device, engine::load::Residency::default())?;
    Some(
        Shell::load(Boot {
            places_programs: true,
            ..boot(fixture, PAGE, context, &device, residency)
        })
        .unwrap_or_else(|why| panic!("the shell loads: {why}")),
    )
}

/// [`load_with`] on the device `device` boots, running ahead by `runahead`
/// (an arm a frame in flight).
pub fn load_on(
    fixture: &Fixture,
    page: u32,
    context: u32,
    device: &DeviceBoot,
    residency: engine::load::Residency,
    runahead: engine::runahead::Runahead,
) -> Option<Shell> {
    let _alone = loading();
    load_booted(fixture, page, context, device, residency, runahead)
}

/// [`load_on`], [`LOADING`] held by the caller.
fn load_booted(
    fixture: &Fixture,
    page: u32,
    context: u32,
    device: &DeviceBoot,
    residency: engine::load::Residency,
    runahead: engine::runahead::Runahead,
) -> Option<Shell> {
    let residency = allowed(device, residency)?;
    Some(
        Shell::load(Boot {
            runahead,
            patches: backend_gpu::api::patch_ladder(
                &fixture.trace,
                &engine::load::Budgets {
                    max_lanes: SEATS,
                    max_tokens: context,
                    ..engine::load::Budgets::default()
                },
            ),
            ..boot(fixture, page, context, device, residency)
        })
        .unwrap_or_else(|why| panic!("the shell loads: {why}")),
    )
}

/// The boot of a suite load of `fixture` on `device`.
fn boot<'a>(
    fixture: &'a Fixture,
    page: u32,
    context: u32,
    device: &'a DeviceBoot,
    residency: engine::load::Residency,
) -> Boot<'a> {
    Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: Budget::new(SEATS, 256),
        patches: None,
        voxels: None,
        profile: None,
        page_size: page,
        context,
        slots: SEATS,
        runahead: engine::runahead::Runahead::F1,
        device,
        residency,
        handed: None,
        check: None,
        places_programs: false,
    }
}

/// `residency` with the device's budget the test's share of the device
/// (`gpu::share`) where it states none; `None` where no device comes up.
fn allowed(
    device: &DeviceBoot,
    residency: engine::load::Residency,
) -> Option<engine::load::Residency> {
    // The device is shared: a driver that fails to come up is asked again
    // before the test is skipped.
    let mut tries = 0;
    while let Err(why) = Context::bind(device, backend::ALLOWANCE) {
        tries += 1;
        if tries == 5 {
            if let Some(var) = crate::gpu::asked() {
                panic!(
                    "a {} device was asked for (`{var}`), and none binds: {why}",
                    backend::NAME
                );
            }
            eprintln!("skipping: no {} device ({why})", backend::NAME);
            return None;
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    let share = crate::gpu::share();
    Some(engine::load::Residency {
        device: engine::Allowance {
            budget: residency.device.budget.or(share.budget),
        },
        ..residency
    })
}

pub fn word(trace: &Trace, rows: u32) -> u64 {
    trace.facts.word(&Request::new(rows, false))
}

/// Lane `slot` seat-addressed, `held` rows before `tokens`.
fn seat<'a>(trace: &Trace, slot: u32, held: u32, tokens: &'a [u32]) -> Seated<'a> {
    Seated {
        held: Some(held),
        ..Seated::of(Lane {
            slot,
            word: word(trace, tokens.len() as u32),
            tokens,
        })
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap_or(0) as u32
}

/// Two prompts long enough to span pages.
pub fn prompts() -> [Vec<u32>; 2] {
    [
        (0..150u32).map(|at| (at * 37 + 11) % 256).collect(),
        (0..90u32).map(|at| (at * 53 + 5) % 256).collect(),
    ]
}

/// Prefills each lane alone (seat-addressed), then decodes both together
/// `steps` times. Every logit row, in order.
pub fn serve_seats(shell: &mut Shell, trace: &Trace, steps: usize) -> Vec<Vec<f32>> {
    let mut fed: [Vec<u32>; 2] = prompts();
    let mut held = [0u32; 2];
    let mut rows = Vec::new();
    for lane in 0..2usize {
        let seated = Seated {
            held: Some(held[lane]),
            ..Seated::of(Lane {
                slot: lane as u32,
                word: word(trace, fed[lane].len() as u32),
                tokens: &fed[lane],
            })
        };
        let got = shell.fire_seated(&[seated]).expect("the prefill lands");
        held[lane] += fed[lane].len() as u32;
        fed[lane] = vec![argmax(&got[0])];
        rows.extend(got);
    }
    for _ in 0..steps {
        let seated: Vec<Seated<'_>> = (0..2usize)
            .map(|lane| Seated {
                held: Some(held[lane]),
                ..Seated::of(Lane {
                    slot: lane as u32,
                    word: word(trace, 1),
                    tokens: &fed[lane],
                })
            })
            .collect();
        let got = shell.fire_seated(&seated).expect("the decode lands");
        for lane in 0..2 {
            held[lane] += 1;
            fed[lane] = vec![argmax(&got[lane])];
        }
        rows.extend(got);
    }
    rows
}

/// Writes `rows` to `$PIE_VK_LOGITS/<name>.bin` (`$PIE_WGPU_LOGITS`) when
/// that is set.
pub fn dump(name: &str, rows: &[Vec<f32>]) {
    let Some(dir) = std::env::var_os(backend::LOGITS) else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("the dump dir");
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|row| row.iter().flat_map(|v| v.to_bits().to_le_bytes()))
        .collect();
    std::fs::write(dir.join(format!("{name}.bin")), bytes).expect("the dump writes");
}

fn seats(model: &str, layers: Option<u32>) {
    let fixture = fixture(model, layers);
    let Some(mut shell) = load(&fixture, CONTEXT) else {
        return;
    };
    let rows = serve_seats(&mut shell, &fixture.trace, 12);
    assert!(rows.iter().all(|row| row.iter().all(|v| v.is_finite())));
    dump(&format!("seats-{model}"), &rows);
}

#[test]
fn a_dense_miniature_serves_two_lanes() {
    seats(DENSE, None);
}

/// The fires of two lanes, the first past a 32-row ring from its prompt on
/// and round it again, the second behind it: prompts alone, steps together,
/// and a prompt's rows beside a step.
pub fn past_the_ring() -> Vec<Vec<(u32, Vec<u32>)>> {
    let mut at = [0u32; 2];
    let mut run = |slot: u32, rows: u32| {
        let from = at[slot as usize];
        at[slot as usize] += rows;
        let token = |t: u32| (t * 37 + 11 + slot * 101) % 2000;
        (slot, (from..from + rows).map(token).collect::<Vec<u32>>())
    };
    let mut fires = vec![vec![run(0, 64)], vec![run(0, 26)], vec![run(1, 20)]];
    fires.extend((0..6).map(|_| vec![run(0, 1), run(1, 1)]));
    fires.push(vec![run(0, 1), run(1, 30)]);
    fires.extend((0..40).map(|_| vec![run(0, 1), run(1, 1)]));
    fires
}

/// A family that keeps several kv rows a windowed layer, cut and narrowed:
/// every expert taken so no rounding tips a route, its window 32 rows and a
/// block pooled over no more.
pub const RINGED: (&str, &str) = (
    "ernie5",
    "size=flash,layers=8,experts=16,top_k=16,window=32,pool_ratio=32,hidden=1024,vocab=2048,\
     dense_inter=1024,moe_latent=256,moe_inter=256,shared_inter=256",
);

/// `family` of the arguments `args` spells (`k=v,k=v`).
pub fn cut_to(family: &str, args: &str) -> poem::star::Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let args = args.split(',').fold(poem::Args::new(), |args, arg| {
        let (key, value) = arg.trim().split_once('=').expect("an argument");
        let value = (value.parse()).map_or_else(|_| poem::Arg::Str(value.into()), poem::Arg::Int);
        args.with(key, value)
    });
    poem::star::Program::open(&poem::star::Source::dir(&models), &format!("{family}.poem"))
        .and_then(|program| program.with_args(&args))
        .unwrap_or_else(|why| panic!("`{family}` opens: {why:#}"))
}

/// A windowed layer's ring holds each of its kv rows apart, and a lane past
/// the ring's length answers what one whose rows are all kept does.
#[test]
fn a_ring_of_several_kv_rows_answers_as_the_full_rows_do() {
    let (family, args) = RINGED;
    let tag = format!("{family}-ringed");
    let mut fixture = fixture_in(Some(&cut_to(family, args)), &tag, None, "");
    let mut answers = Vec::new();
    for full in [false, true] {
        if full {
            for row in &mut fixture.trace.caches {
                if let poem_ir::CacheRow::Kv { window, .. } = row {
                    assert!(window.is_none_or(|w| w <= 32), "{family}: {window:?}");
                    *window = None;
                }
            }
        }
        let Some(mut shell) = load(&fixture, CONTEXT) else {
            return;
        };
        shell.open(0).expect("the slot opens");
        shell.open(1).expect("the slot opens");
        let mut rows = Vec::new();
        let mut at = [0u32; 2];
        for fire in past_the_ring() {
            let lanes: Vec<Seated<'_>> = (fire.iter())
                .map(|(slot, tokens)| {
                    let from = &mut at[*slot as usize];
                    let lane = seat(&fixture.trace, *slot, *from, tokens);
                    *from += tokens.len() as u32;
                    lane
                })
                .collect();
            rows.extend(shell.fire_seated(&lanes).expect("the fire lands"));
        }
        dump(&format!("{tag}{}", if full { "-full" } else { "" }), &rows);
        answers.push(rows);
    }
    let [ringed, full] = &answers[..] else {
        unreachable!("two loads")
    };
    for (at, (got, want)) in ringed.iter().zip(full).enumerate() {
        let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        let off = (got.iter().zip(want)).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(
            off <= 0.03,
            "{family}: row {at} stands {off} from the full rows'"
        );
    }
}

/// Every fire is served from what the load built: on each family, at every
/// rung the load admits (one lane of the rung's rows, every seat sharing
/// them, then a decode of those seats), and on a hybrid the fires that
/// buffer their recurrent rows and commit them at a fold (kernels no folding
/// fire asks for), no pipeline is built after the load.
#[test]
fn every_fire_is_served_from_what_the_load_built() {
    use engine::fire::{FoldLen, Lineage, RsVerb};
    let tokens: Vec<u32> = (0..CONTEXT).map(|at| (at * 37 + 11) % 256).collect();
    for model in [
        DENSE,
        "qwen35(layers=4,size=d0p8b)",
        "gemma4(layers=1,size=e4b,vision=false)",
    ] {
        let fixture = fixture(model, None);
        let Some(mut shell) = load(&fixture, CONTEXT) else {
            return;
        };
        let built = shell.compiled();
        assert_eq!(
            built,
            shell.named().kernels.len() as u64,
            "{model}: the load built other pipelines than the ones its walks named"
        );
        let fire = |shell: &mut Shell, seated: &[Seated<'_>], built: u64, what: &str| {
            let got = shell
                .fire_seated(seated)
                .unwrap_or_else(|why| panic!("{model}: {what} fire(s): {why}"));
            assert!(got.iter().all(|row| row.iter().all(|v| v.is_finite())));
            assert_eq!(
                shell.compiled(),
                built,
                "{model}: {what} built a pipeline the load's walks did not name"
            );
        };
        let lane = |slot: u32, held: u32, rows: usize| {
            seat(&fixture.trace, slot, held, &tokens[held as usize..][..rows])
        };
        let rungs: Vec<u32> = shell
            .pool_chunk_facts()
            .act_chunks
            .iter()
            .map(|&(rung, _)| rung)
            .collect();
        assert!(!rungs.is_empty(), "{model}: the load admits a rung");
        for &rung in &rungs {
            let rung = rung.clamp(1, CONTEXT);
            for lanes in [1, SEATS.min(rung)] {
                let each = (rung / lanes) as usize;
                for (held, rows) in [(0, each), (each as u32, 1)] {
                    if held + rows as u32 > CONTEXT {
                        continue;
                    }
                    let seated: Vec<Seated<'_>> = (0..lanes).map(|l| lane(l, held, rows)).collect();
                    fire(
                        &mut shell,
                        &seated,
                        built,
                        &format!("{lanes} x {rows} rows at rung {rung}"),
                    );
                }
            }
        }
        if shell.pools().rs_rows().is_none() {
            continue;
        }
        // A prefill that folds, two rows buffered, then one row that
        // replays them and folds them, on a load of their own.
        drop(shell);
        let mut shell = load(&fixture, CONTEXT).expect("loaded before");
        let built = shell.compiled();
        let per_page = shell
            .pools()
            .rs_rows()
            .expect("a hybrid's rs list")
            .tokens
            .max(1);
        shell.open(0).expect("the slot opens");
        let buffer = |folded: u32, fold: u32| RsVerb::Buffer {
            pages: vec![0; 8u32.div_ceil(per_page) as usize],
            base: 0,
            folded,
            fold: FoldLen::Host(fold),
            lineage: Lineage::Set,
        };
        for (held, rows, rs) in [
            (0u32, 4usize, RsVerb::Fold),
            (4, 2, buffer(4, 0)),
            (6, 1, buffer(4, 2)),
        ] {
            let seated = [Seated {
                rs: &rs,
                ..lane(0, held, rows)
            }];
            fire(
                &mut shell,
                &seated,
                built,
                &format!("{rows} row(s) held {held} under {rs:?}"),
            );
        }
    }
}

/// Panics at the first row whose logits differ in a bit.
pub fn same(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{what}: rows");
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        let differ = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            differ == 0 && got.len() == want.len(),
            "{what}: row {at} differs in {differ} of {} logits (argmax {} against {})",
            want.len(),
            argmax(got),
            argmax(want)
        );
    }
}

/// Slot refs the runtime would name: pages strided over chunks `first ..
/// first + 3` from the top down, the lanes' pages interleaved in each and
/// scattered over its slots, piece `p` of lane `l`'s record in chunk
/// `first + 3 + l * pieces + p`. No two (lane, page) share a slot while a
/// chunk holds every lane's pages in it ([`Refs::distinct`]).
struct Refs {
    first: u32,
    per_list: u32,
    per_fixed: u32,
    pieces: u32,
}

impl Refs {
    fn page(&self, lane: u32, page: u32) -> u32 {
        let chunk = self.first + 2 - (page % 3);
        let nth = (page / 3) * 2 + lane;
        let stride = (7..)
            .step_by(2)
            .find(|&s| gcd(s, self.per_list) == 1)
            .expect("an odd stride coprime to the slots");
        let index = (stride * nth + 3) % self.per_list;
        chunk * self.per_list + index
    }

    /// Every slot ref of both lanes' `pages` pages is its own.
    fn distinct(&self, pages: u32) -> bool {
        let refs: std::collections::BTreeSet<u32> = (0..2)
            .flat_map(|lane| (0..pages).map(move |p| self.page(lane, p)))
            .collect();
        refs.len() == 2 * pages as usize
    }

    fn record(&self, lane: u32) -> Vec<u32> {
        (0..self.pieces)
            .map(|p| {
                (self.first + 3 + lane * self.pieces + p) * self.per_fixed
                    + (lane * 3 + 1) % self.per_fixed
            })
            .collect()
    }

    /// The chunks these refs hold: three of pages and two records'.
    fn held(&self) -> u32 {
        3 + 2 * self.pieces
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// As [`serve_seats`], every lane addressed by slot refs; after
/// `evacuate_at` decodes, `between` runs (an evacuation).
fn serve_refs(
    shell: &mut Shell,
    trace: &Trace,
    refs: &Refs,
    steps: usize,
    evacuate_at: usize,
    between: &mut dyn FnMut(&mut Shell),
) -> Vec<Vec<f32>> {
    let mut held = [0u32; 2];
    let mut fed: [Vec<u32>; 2] = prompts();
    let page = shell.paging().page_size;
    assert!(
        refs.distinct(CONTEXT.div_ceil(page)),
        "the lanes' pages share no slot"
    );
    let records = [refs.record(0), refs.record(1)];
    let mut rows = Vec::new();
    let table = |lane: usize, upto: u32| -> Vec<u32> {
        (0..upto.div_ceil(page))
            .map(|p| refs.page(lane as u32, p))
            .collect()
    };
    let windowed = shell.pools().rings().is_some();
    let fire = |shell: &mut Shell, lanes: &[(usize, &[u32], u32)]| -> Vec<Vec<f32>> {
        let tables: Vec<Vec<u32>> = lanes
            .iter()
            .map(|&(lane, tokens, have)| table(lane, have + tokens.len() as u32))
            .collect();
        let seated: Vec<Seated<'_>> = lanes
            .iter()
            .zip(&tables)
            .map(|(&(lane, tokens, have), pages)| Seated {
                pages,
                held: Some(have),
                refs: true,
                record: Some(&records[lane][..]),
                folded: have,
                window: folds_all(windowed, have, tokens.len() as u32),
                ..Seated::of(Lane {
                    slot: lane as u32,
                    word: word(trace, tokens.len() as u32),
                    tokens,
                })
            })
            .collect();
        shell.fire_seated(&seated).expect("the fire lands")
    };
    for lane in 0..2usize {
        let got = fire(shell, &[(lane, &fed[lane], held[lane])]);
        held[lane] += fed[lane].len() as u32;
        fed[lane] = vec![argmax(&got[0])];
        rows.extend(got);
    }
    for step in 0..steps {
        if step == evacuate_at {
            between(shell);
        }
        let got = fire(shell, &[(0, &fed[0], held[0]), (1, &fed[1], held[1])]);
        for lane in 0..2 {
            held[lane] += 1;
            fed[lane] = vec![argmax(&got[lane])];
        }
        rows.extend(got);
    }
    rows
}

/// A lane that names no record (ref 0 a piece) of a class that reads
/// recurrent state is refused by name, never served as one that holds none.
#[test]
fn a_lane_that_reads_state_and_names_none_is_refused() {
    let fixture = fixture("qwen35", Some(4));
    let Some(mut shell) = load(&fixture, CONTEXT) else {
        eprintln!("not asked: no device");
        return;
    };
    let none = vec![0; shell.pools().pieces() as usize];
    let refused = shell
        .fire_seated(&[Seated {
            refs: true,
            record: Some(&none),
            ..seat(&fixture.trace, 0, 0, &[1, 2, 3])
        }])
        .expect_err("the lane is refused");
    assert!(refused.to_string().contains("null record"), "{refused}");
}

/// A model served out of the chunk pool lands the same logits, bit for bit,
/// wherever its slots sit: in the seats' own runs, or scattered over chunks
/// the runtime names by slot refs in a segment of their own, those chunks
/// evacuated mid-decode below it and that segment given back (where the
/// pool grows; a pool laid whole at its load keeps it), the decode running
/// on through the moved chunks.
fn scattered(model: &str) -> Vec<Vec<f32>> {
    scattered_at(model, None)
}

/// [`scattered`] over a pool whose recipe aims at `chunk`-byte chunks;
/// the seats' rows.
fn scattered_at(model: &str, chunk: Option<u64>) -> Vec<Vec<f32>> {
    const STEPS: usize = 12;
    let fixture = fixture(model, None);
    let Some(mut shell) = load_at(&fixture, CONTEXT, chunk) else {
        return Vec::new();
    };
    let seats = serve_seats(&mut shell, &fixture.trace, STEPS);
    drop(shell);

    let mut shell = load_at(&fixture, CONTEXT, chunk).expect("loaded before");
    let facts = shell.pool_chunk_facts();
    assert!(facts.shapes.iter().all(|s| s.pinned.is_none()));
    let layout = shell.pool_layout();
    let segment = facts.segment_chunks;
    let low = 1 + layout.seat_chunks();
    let per = |id| facts.shape(id).map_or(1, |s| s.slots_per_chunk);
    let pieces = match facts.shape(FIXED).map(|s| s.kind) {
        Some(engine::chunk::SlotKind::Fixed { pieces }) => pieces,
        _ => 1,
    };
    let held = 3 + 2 * pieces;
    let kept = (low + held).div_ceil(segment);
    let first = kept * segment;
    let commit = (first + held).div_ceil(segment);
    assert!(
        facts.segments.max >= commit,
        "{model}: the pool spans {commit} segments, it has {}",
        facts.segments.max
    );
    let refs = Refs {
        first,
        per_list: per(LIST),
        per_fixed: per(FIXED),
        pieces,
    };
    assert_eq!(refs.held(), held);
    shell.commit_segments(commit).expect("the segments commit");
    let scattered = serve_refs(
        &mut shell,
        &fixture.trace,
        &refs,
        STEPS,
        STEPS / 2,
        &mut |shell| {
            let moves = (0..held).map(|at| (first + at, low + at)).collect();
            shell
                .evacuate(&Evacuation { moves })
                .expect("the evacuation lands");
            shell
                .release_segments(kept)
                .expect("the top segments go back");
            // A pool laid whole at its load (`Growth::Fixed`, as wgpu lays
            // it) stands whole: it gives no segment back.
            let stands = if facts.segments.growth == engine::chunk::Growth::Fixed {
                facts.segments.max
            } else {
                kept
            };
            assert_eq!(shell.pool_chunk_facts().segments.committed, stands);
        },
    );
    same(
        &format!("{model}: scattered and evacuated slots against the seats' runs"),
        &scattered,
        &seats,
    );
    seats
}

/// A record cut over several slots (a chunk smaller than it, as the
/// backend's `CHUNK` variable forces): the same logits, bit for bit, as the
/// record in one slot, its pieces scattered and evacuated as above.
#[test]
fn a_record_in_pieces_serves_the_same_logits() {
    let whole = scattered("qwen35(layers=4,size=d0p8b)");
    let chunk = std::env::var(backend::CHUNK)
        .map_or(64 << 10, |bytes| bytes.parse().expect("the chunk is bytes"));
    let pieces = scattered_at("qwen35(layers=4,size=d0p8b)", Some(chunk));
    same(
        "qwen35(layers=4,size=d0p8b): a record in pieces against one whole",
        &pieces,
        &whole,
    );
}

/// A lane folding every row it brings this fire (`Lane::window` of a
/// windowed load; `None` elsewhere): its buffer table starts at the folded
/// index after the fire, and the fire leaves no row in it.
pub fn folds_all(windowed: bool, have: u32, rows: u32) -> Option<engine::fire::WindowFold> {
    windowed.then(|| engine::fire::WindowFold {
        base: (have + rows) / PAGE * PAGE,
        fold: engine::fire::FoldLen::Host(rows),
        lineage: engine::fire::Lineage::Set,
    })
}

/// Logit rows alike within a bf16-derived bound: every logit within 2^-6
/// of its row's largest magnitude (a few bf16 ulps of the rows that feed
/// it), and the same argmax, or one that ties it within that bound.
pub fn near(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{what}: rows");
    let mut worst = 0f32;
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.len(), want.len(), "{what}: row {at}'s logits");
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let err = testing::worst(got, want);
        worst = worst.max(err / scale);
        assert!(
            err <= scale / 64.0,
            "{what}: row {at} differs by {err} of {scale} (argmax {} against {})",
            argmax(got),
            argmax(want)
        );
        let (g, w) = (argmax(got) as usize, argmax(want) as usize);
        assert!(
            g == w || got[g] - got[w] <= scale / 64.0,
            "{what}: row {at}'s argmax {g} ({}) against {w} ({})",
            got[g],
            got[w]
        );
    }
    eprintln!("{what}: worst {worst:.2e} of a row's largest logit");
}

/// The prompt a windowed check feeds: 184 rows, past a window of 64 twice.
fn windowed_prompt() -> Vec<u32> {
    (0..184).map(|at| (at * 37 + 11) % 256).collect()
}

/// [`load_with`] at a context of 1024 under a device `budget` where stated.
fn load_budget(fixture: &Fixture, page: u32, budget: Option<u64>) -> Option<Shell> {
    let device = engine::Allowance { budget };
    load_with(
        fixture,
        page,
        1024,
        None,
        engine::load::Residency {
            device,
            ..Default::default()
        },
    )
}

/// One seat-addressed lane prefilling `prompt` in fires of 64 rows and
/// decoding `steps` on, each step fed `feed`'s token or else its own
/// argmax: the logit row of each step, and the tokens it fed.
fn windowed_rows(
    fixture: &Fixture,
    page: u32,
    budget: Option<u64>,
    prompt: &[u32],
    steps: usize,
    feed: Option<&[u32]>,
) -> Option<(Vec<Vec<f32>>, Vec<u32>)> {
    let mut shell = load_budget(fixture, page, budget)?;
    let mut have = 0u32;
    let (mut out, mut tokens) = (Vec::new(), Vec::new());
    let mut fed = prompt.to_vec();
    for _ in 0..=steps {
        let mut last = Vec::new();
        for piece in fed.chunks(64) {
            last = shell
                .fire_seated(&[seat(&fixture.trace, 0, have, piece)])
                .expect("the fire lands");
            have += piece.len() as u32;
        }
        let next = feed
            .and_then(|feed| feed.get(tokens.len()).copied())
            .unwrap_or_else(|| argmax(&last[0]));
        tokens.push(next);
        fed = vec![next];
        out.extend(last);
    }
    tokens.pop();
    Some((out, tokens))
}

/// The dense answer to [`windowed_rows`]: the prompt and the first `k`
/// tokens in one fire, for each step `k`, its last row. One fire reads
/// every key from its own rows through the window's mask, so no ring,
/// buffer or fold stands between a row and the keys it reads.
fn dense_rows(fixture: &Fixture, page: u32, prompt: &[u32], tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut shell = load_budget(fixture, page, None).expect("loaded before");
    (0..=tokens.len())
        .map(|k| {
            let rows: Vec<u32> = prompt.iter().chain(&tokens[..k]).copied().collect();
            let got = shell
                .fire_seated(&[seat(&fixture.trace, 0, 0, &rows)])
                .expect("the fire lands");
            got.into_iter().last().expect("a readout row")
        })
        .collect()
}

/// A windowed layer as ring + buffer (CONTRACT-BC 19, 21) answers what
/// one dense fire does: a prefill past its window (narrowed to 64 rows)
/// in fires of 64 (each fire's own rows read from its fire slots and
/// folded into the ring), and 16 decodes reading the ring. A model of a
/// layer only: deeper, a miniature's logits move with how a prompt is cut
/// into fires (bf16 rounding through its random weights, F77).
#[test]
fn a_windowed_layer_answers_what_one_dense_fire_does() {
    const MODEL: &str = "gemma4(layers=1,size=e4b,vision=false)";
    let fixture = narrowed(MODEL, None, "64 if win != None else win", "-window64");
    let prompt = windowed_prompt();
    let Some((rows, tokens)) = windowed_rows(&fixture, PAGE, None, &prompt, 16, None) else {
        return;
    };
    let want = dense_rows(&fixture, PAGE, &prompt, &tokens);
    near(
        &format!("{MODEL}: ring + buffer against one dense fire"),
        &rows,
        &want,
    );
}

/// `model` (cut to `layers`) with its sliding layers' windows as `rule`
/// states them (a Starlark expression of `win` and the layer `l`), in its
/// attention and its readout tail's alike, or none (`"None"`).
fn narrowed(model: &str, layers: Option<u32>, rule: &str, variant: &str) -> Fixture {
    fixture_in(Some(&entry(model, Some(rule))), model, layers, variant)
}

/// The program `model` spells of its entry in `models/`, its sliding layers'
/// windows as `rule` states them where one is given ([`narrowed`]).
fn entry(model: &str, rule: Option<&str>) -> poem::star::Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let (family, args) = model.split_once('(').unwrap_or((model, ")"));
    let args = args.strip_suffix(')').expect("a spelling is closed");
    let args = poem::Args::parse(args.split(',').filter(|arg| !arg.is_empty()))
        .expect("a spelling's arguments parse");
    let file = format!("{family}.poem");
    let text = std::fs::read_to_string(models.join(&file)).expect("the entry is read");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.retain(|(name, _)| *name != file);
    files.push((file.clone(), text));
    if let Some(rule) = rule {
        let target = "    win = None if is_global else c.window\n";
        let mut matched = false;
        for (_, text) in &mut files {
            if text.contains(target) {
                matched = true;
                *text = text.replace(target, &format!("{target}    win = {rule}\n"));
            }
        }
        assert!(matched, "{model}'s family states `{target:?}`");
    }
    let source = poem::star::Source::files(files).expect("the files are held");
    poem::star::Program::open_with_args(&source, &file, &args)
        .unwrap_or_else(|why| panic!("`{model}` opens: {why:#}"))
}

/// A masked fire after a partial fold: a lane's mask speaks of the keys from
/// its committed boundary on (`KvDelta::folded`). Past a boundary at 100 of
/// a 150-key prompt, a mask over the buffer and the fire's own rows lands
/// the same logits, bit for bit, as the same bits over the whole context
/// from a boundary at 0, its committed columns set; the mask is read (it
/// lands other logits than all set), and one short of its buffer and rows
/// is refused for that extent.
#[test]
fn a_masked_fire_after_a_partial_fold_admits_the_committed_keys() {
    let fixture = fixture(DENSE, None);
    let Some(mut shell) = load(&fixture, CONTEXT) else {
        return;
    };
    let [prompt, _] = prompts();
    let have = prompt.len() as u32;
    shell
        .fire_seated(&[Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, have),
                tokens: &prompt,
            })
        }])
        .expect("the prefill lands");

    const ROWS: u32 = 4;
    const FOLDED: u32 = 100;
    let tokens: Vec<u32> = (0..ROWS).map(|at| (at * 29 + 3) % 256).collect();
    let masked = fixture.trace.facts.word(&Request::new(ROWS, true));
    let buffer = u64::from(have - FOLDED);
    // Hides every third buffered key; admits the fire's own rows.
    let hidden = |column: u64| column < buffer && column % 3 == 1;
    let bits = |committed: u64, hide: &dyn Fn(u64) -> bool| {
        let total = committed + buffer + u64::from(ROWS);
        let mut runs = vec![0u32];
        let mut admitted = false;
        for column in 0..total {
            let keep = column < committed || !hide(column - committed);
            if keep != admitted {
                runs.push(0);
                admitted = keep;
            }
            *runs.last_mut().unwrap() += 1;
        }
        engine::fire::Masking::Extent(engine::fire::Mask::new(runs, total))
    };
    let mut fire = |folded: u32, mask: &engine::fire::Masking| {
        shell.fire_seated(&[Seated {
            held: Some(have),
            folded,
            mask: Some(mask),
            ..Seated::of(Lane {
                slot: 0,
                word: masked,
                tokens: &tokens,
            })
        }])
    };
    let past = fire(FOLDED, &bits(0, &hidden)).expect("the masked fire lands");
    let whole = fire(0, &bits(u64::from(FOLDED), &hidden)).expect("the whole mask lands");
    same("a mask past the boundary against the whole", &past, &whole);
    let all = fire(FOLDED, &bits(0, &|_| false)).expect("an all-set mask lands");
    assert!(
        past[0]
            .iter()
            .zip(&all[0])
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the mask hid nothing"
    );
    let short = {
        let engine::fire::Masking::Extent(mask) = bits(0, &hidden) else {
            unreachable!()
        };
        let total = mask.total - 1;
        engine::fire::Masking::Extent(engine::fire::Mask::new(mask.runs, total))
    };
    let refused = fire(FOLDED, &short).expect_err("a mask short of its extent");
    assert!(
        refused
            .to_string()
            .contains(&format!("will read {}", buffer + u64::from(ROWS))),
        "{refused}"
    );
}

/// TEMP: a header of `trace`'s planes, their bytes a hole.
fn zz_sparse(path: &Path, trace: &Trace) {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let (dtype, bytes) = match param.dtype {
            Dtype::Bf16 => ("BF16", 2),
            Dtype::F32 => ("F32", 4),
            Dtype::F16 => ("F16", 2),
            Dtype::I64 => ("I64", 8),
            Dtype::I32 => ("I32", 4),
            Dtype::U8 => ("U8", 1),
            Dtype::E4m3 => ("F8_E4M3", 1),
            Dtype::E8m0 => ("F8_E8M0", 1),
            other => panic!("ZZ plane `{}` is {other:?}", param.name),
        };
        let end = at + shape.iter().product::<u64>() * bytes;
        header.insert(
            param.name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let text = serde_json::Value::Object(header).to_string();
    let mut file = std::fs::File::create(path).unwrap();
    std::io::Write::write_all(&mut file, &(text.len() as u64).to_le_bytes()).unwrap();
    std::io::Write::write_all(&mut file, text.as_bytes()).unwrap();
    file.set_len(8 + text.len() as u64 + at).unwrap();
}

/// TEMP
fn zz_shapes(trace: &Trace, text: &str) -> String {
    let mut form = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("ValueId(") {
        form.push_str(&rest[..at]);
        rest = &rest[at + 8..];
        let end = rest.find(')').unwrap();
        let id: usize = rest[..end].parse().unwrap();
        rest = &rest[end + 1..];
        form.push_str(&match trace.values.get(id).map(|v| &v.ty) {
            Some(poem_ir::Ty::Tensor { shape, dtype }) => format!(
                "<{dtype:?} {}>",
                shape
                    .iter()
                    .map(|d| match d {
                        poem_ir::Dim::Const(n) => n.to_string(),
                        _ => "*".into(),
                    })
                    .collect::<Vec<_>>()
                    .join("x")
            ),
            _ => "<struct>".into(),
        });
    }
    form.push_str(rest);
    form
}

/// TEMP: what each shipped program meets here, dry.
#[test]
fn zz_dry_matrix() {
    use backend_gpu::zz::ROOM;
    use std::io::Write as _;
    use std::sync::atomic::Ordering::Relaxed;
    let Ok(out) = std::env::var("ZZ_OUT") else {
        return;
    };
    let only = std::env::var("ZZ_ONLY").ok();
    let done = std::fs::read_to_string(&out).unwrap_or_default();
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let device = crate::gpu::device_boot();
    let Some(residency) = allowed(&device, engine::load::Residency::default()) else {
        return;
    };
    ROOM.store(true, Relaxed);
    let source = poem::star::Source::dir(poem_compiler::catalog::models_dir());
    let quiet = std::panic::take_hook();
    let last = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let held = last.clone();
    std::panic::set_hook(Box::new(move |info| {
        eprintln!("{info}\n{}", std::backtrace::Backtrace::force_capture());
        *held.lock().unwrap() = info.to_string()
    }));
    // `entry|size|k=v,k=v|noring,real` a line, else every entry's every size.
    let lines: Vec<String> = std::env::var("ZZ_KEYS")
        .ok()
        .map(|p| {
            std::fs::read_to_string(p)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let listed = !lines.is_empty();
    let all: Vec<String> = if listed {
        lines
    } else {
        poem_compiler::catalog::entries().to_vec()
    };
    for line in &all {
        let cells: Vec<&str> = line.split('|').collect();
        let entry = cells[0];
        let (cut, modes) = (
            cells.get(2).copied().unwrap_or(""),
            cells.get(3).copied().unwrap_or(""),
        );
        if only
            .as_ref()
            .is_some_and(|only| !only.split(',').any(|o| o == entry))
        {
            continue;
        }
        let Ok(family) = poem::star::Program::open(&source, &format!("{entry}.poem")) else {
            continue;
        };
        let mut sizes: Vec<Option<String>> = family.sizes().into_iter().map(Some).collect();
        if sizes.is_empty() {
            sizes.push(None);
        }
        if listed {
            sizes = vec![(cells[1] != "-").then(|| cells[1].to_string())];
        }
        for size in sizes {
            let key = if listed {
                line.clone()
            } else {
                format!("{entry}|{}|", size.as_deref().unwrap_or("-"))
            };
            if done.contains(&format!("\"key\":\"{key}\"")) {
                continue;
            }
            let started = std::time::Instant::now();
            let row =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> serde_json::Value {
                    let args = size
                        .as_ref()
                        .map(|s| poem::Args::new().with("size", poem::Arg::Str(s.as_str().into())))
                        .unwrap_or_default();
                    let args = cut
                        .split(',')
                        .filter(|kv| !kv.is_empty())
                        .fold(args, |args, kv| {
                            let (k, v) = kv.split_once('=').unwrap();
                            args.with(
                                k,
                                v.parse()
                                    .map_or_else(|_| poem::Arg::Str(v.into()), poem::Arg::Int),
                            )
                        });
                    let program = match family.with_args(&args) {
                        Ok(p) => p,
                        Err(e) => return serde_json::json!({"program": format!("{e:#}")}),
                    };
                    if modes.contains("real") {
                        let name = format!("zz-{}", key.replace(['|', '=', ',', '/'], "-"));
                        let trace = match program.trace(
                            &name,
                            backend::PLATFORM,
                            &poem::star::Knobs {
                                weights: Some(Dtype::Bf16),
                                kv: Some(Dtype::Bf16),
                                ..Default::default()
                            },
                        ) {
                            Ok(t) => t,
                            Err(e) => return serde_json::json!({"program": format!("{e:#}")}),
                        };
                        drop(trace);
                        return zz_ask(
                            &fixture_in(Some(&program), &name, None, ""),
                            &device,
                            &residency,
                            &last,
                        );
                    }
                    let mut trace = match poem_compiler::catalog::Deployment::of_target(
                        program,
                        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
                    )
                    .map_err(|e| e.0)
                    .and_then(|d| d.try_trace(backend::PLATFORM).map_err(|e| e.0))
                    {
                        Ok(t) => t,
                        Err(e) => return serde_json::json!({"program": e}),
                    };
                    if modes.contains("noring") {
                        for row in &mut trace.caches {
                            if let poem_ir::CacheRow::Kv { window, .. } = row {
                                *window = None;
                            }
                        }
                    }
                    let container = dir.path().join("zz.safetensors");
                    zz_sparse(&container, &trace);
                    let src = checkpoint::file::snapshot::open(&container).unwrap();
                    let contract =
                        match poem::import::own_contract(&src, &trace.params, 1, backend::PLATFORM)
                        {
                            Ok(c) => c,
                            Err(e) => {
                                return serde_json::json!({"program": format!("contract: {e}")});
                            }
                        };
                    let fixture = Fixture {
                        trace,
                        contract,
                        container,
                    };
                    zz_ask(&fixture, &device, &residency, &last)
                }));
            let mut row = row.unwrap_or_else(
                |_| serde_json::json!({"program": format!("panics: {}", last.lock().unwrap())}),
            );
            row["key"] = key.into();
            row["ms"] = (started.elapsed().as_millis() as u64).into();
            writeln!(out, "{row}").unwrap();
        }
    }
    std::panic::set_hook(quiet);
}

/// TEMP
fn zz_ask(
    fixture: &Fixture,
    device: &DeviceBoot,
    residency: &engine::load::Residency,
    last: &std::sync::Mutex<String>,
) -> serde_json::Value {
    use backend_gpu::zz::{ON, SEEN};
    use std::sync::atomic::Ordering::Relaxed;
    let clips = !poem_exec::feeds::voxel_inputs(&fixture.trace).is_empty();
    let make = || Boot {
        budget: Budget::new(SEATS, 256),
        patches: fixture
            .trace
            .patches
            .is_some()
            .then(|| poem_compiler::PatchLadder::new(4096, SEATS)),
        voxels: clips.then(|| poem_compiler::VoxelLadder::new(8192, SEATS)),
        ..boot(fixture, PAGE, 4096, device, residency.clone())
    };
    let ask = |collect: bool| -> serde_json::Value {
        ON.store(collect, Relaxed);
        SEEN.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Shell::zz_dry(make(), !collect)
        }));
        ON.store(false, Relaxed);
        let mut row = match got {
            Ok(Ok(asks)) => {
                serde_json::json!({"load": "stands", "unservable": asks.unservable.iter().map(|u| (u.class, u.why.clone())).collect::<Vec<_>>()})
            }
            Ok(Err(why)) => serde_json::json!({"load": "refused", "why": why.to_string()}),
            Err(_) => serde_json::json!({"load": "panics", "why": last.lock().unwrap().clone()}),
        };
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        row["ops"] = seen
            .iter()
            .map(|((op, why), n)| serde_json::json!([zz_shapes(&fixture.trace, op), why, n]))
            .collect::<Vec<_>>()
            .into();
        row
    };
    let classes = fixture.trace.facts.clone();
    serde_json::json!({"real": ask(false), "all": ask(true), "facts": format!("{classes:?}").chars().take(1500).collect::<String>()})
}

#[path = "zz_ringed.rs"]
mod zz_ringed;

/// TEMP: the other families' answers, dumped.
#[test]
fn zz_others() {
    if std::env::var_os(backend::LOGITS).is_none() {
        return;
    }
    let ringed = zz_ringed::RINGED.map(|(family, args)| (family, args, "ringed"));
    let others = zz_ringed::OTHERS;
    for (family, args, kind) in (ringed.into_iter().chain(others)).chain([zz_ringed::FLOORED]) {
        if std::env::var("ZZ_ONLY").is_ok_and(|only| only != format!("{family}-{kind}")) {
            continue;
        }
        let run = std::panic::AssertUnwindSafe(|| {
            let tag = format!("{family}-{kind}");
            let fixture = fixture_in(Some(&zz_ringed::narrowed(family, args)), &tag, None, "");
            if let Some(to) = std::env::var_os("ZZ_TRACE") {
                let mut text = String::new();
                for (n, node) in fixture.trace.nodes.iter().enumerate() {
                    text += &format!("N{n} {:?}\n", node.op);
                }
                for (v, decl) in fixture.trace.values.iter().enumerate() {
                    text += &format!("V{v} {:?}\n", decl.ty);
                }
                std::fs::write(to, text).unwrap();
                return;
            }
            let mut shell = load(&fixture, CONTEXT).expect("a device");
            if std::env::var("ZZ_WAY").is_ok_and(|way| way.contains("walk")) {
                shell.walk_every_fire();
            }
            shell.open(0).expect("the slot opens");
            shell.open(1).expect("the slot opens");
            let mut rows = Vec::new();
            let mut at = [0u32; 2];
            let (mut held, mut whole) = ([Vec::new(), Vec::new()], Vec::new());
            for (n, fire) in past_the_ring().into_iter().enumerate() {
                backend_gpu::zz::FIRE.store(n as u32, std::sync::atomic::Ordering::SeqCst);
                if let Some(to) = std::env::var_os("ZZ_LOG") {
                    use std::io::Write as _;
                    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(to).unwrap();
                    let _ = writeln!(file, "FIRE {n}");
                    if n == 5 {
                        break;
                    }
                }
                let lanes: Vec<Seated<'_>> = (fire.iter())
                    .map(|(slot, tokens)| {
                        let from = &mut at[*slot as usize];
                        let lane = seat(&fixture.trace, *slot, *from, tokens);
                        *from += tokens.len() as u32;
                        lane
                    })
                    .collect();
                let way = std::env::var("ZZ_WAY").unwrap_or_default();
                if way.contains("alone") {
                    for lane in &lanes {
                        rows.extend(shell.fire_seated(std::slice::from_ref(lane)).expect("the fire lands"));
                    }
                } else if way.contains("swapped") {
                    let lanes: Vec<Seated<'_>> = lanes.iter().rev().copied().collect();
                    let mut got = shell.fire_seated(&lanes).expect("the fire lands");
                    got.reverse();
                    rows.extend(got);
                } else {
                    rows.extend(shell.fire_seated(&lanes).expect("the fire lands"));
                }
                if way.contains("nofresh") {
                    continue;
                }
                for (slot, tokens) in &fire {
                    held[*slot as usize].extend_from_slice(tokens);
                    let tokens = &held[*slot as usize];
                    shell.open(3).expect("the slot opens");
                    let word = word(&fixture.trace, tokens.len() as u32);
                    let lane = [Lane {
                        slot: 3,
                        word,
                        tokens,
                    }];
                    whole.extend(shell.fire(&lane).expect("the prefix lands"));
                }
            }
            dump(&tag, &rows);
            dump(&format!("{tag}-fresh"), &whole);
        });
        println!(
            "zz {family}-{kind} {}",
            if std::panic::catch_unwind(run).is_ok() {
                "landed"
            } else {
                "FAILED"
            }
        );
    }
}

/// TEMP: rows filled where a picture marks them, dumped.
#[test]
fn zz_marks() {
    use zz_ringed::MARKED;
    if std::env::var_os(backend::LOGITS).is_none() {
        return;
    }
    let deploy = poem::star::Deploy {
        parts: vec!["vision".to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let fixture = fixture_deployed(None, MARKED, &deploy, "-marks");
    let device = crate::gpu::device_boot();
    let residency = allowed(&device, engine::load::Residency::default()).expect("a device");
    let mut shell = Shell::load(Boot {
        budget: Budget::new(SEATS, 512),
        patches: Some(poem_compiler::PatchLadder::new(4096, SEATS)),
        ..boot(&fixture, PAGE, 512, &device, residency)
    })
    .unwrap_or_else(|why| panic!("the shell loads: {why}"));
    for slot in 0..SEATS {
        shell.open(slot).expect("the slot opens");
    }
    let mut rows = Vec::new();
    let mut at = [0u32; SEATS as usize];
    for fire in zz_ringed::pictured() {
        let media: Vec<_> = (fire.iter().enumerate())
            .filter_map(|(lane, (_, _, still))| still.as_ref().map(|still| (lane, still)))
            .map(|(lane, still)| backend_gpu::serve::Media {
                lane: lane as u32,
                rows: &[4096],
                patches: &still.patches,
                routes: &still.routes,
                positions: &still.positions,
                grids: &[1, 64, 64],
                token_positions: &[],
                marks: &still.marks,
                ends: &[],
                runs: &[],
                places: &[],
            })
            .collect();
        let seated: Vec<Seated<'_>> = (fire.iter())
            .map(|(slot, tokens, still)| {
                let from = at[*slot as usize];
                at[*slot as usize] += tokens.len() as u32;
                Seated {
                    held: Some(from),
                    ..Seated::of(Lane {
                        slot: *slot,
                        word: fixture.trace.facts.word(
                            &poem::Request::new(tokens.len() as u32, false)
                                .with_media(still.is_some()),
                        ),
                        tokens,
                    })
                }
            })
            .collect();
        rows.extend(shell.zz_media(&seated, &media).expect("the fire lands"));
    }
    dump("marks", &rows);
}
