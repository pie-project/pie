//! A mixture released in block FP8 is refused by these engines, which stream
//! experts out of the file and have no kernel for that: in the words of the
//! import that makes it one they read. So imported, its codes decoded and
//! quantized again, it loads and answers as the values they hold do quantized
//! so once; its projection's rows are gathered in another order on the way.

use std::path::{Path, PathBuf};

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::star::{Program, Source};
use poem::{Dtype, Request};
use poem_compiler::catalog::Deployment;

use super::outputs::contract_for;
use crate::backend;

const HIDDEN: usize = 256;
const VOCAB: usize = 128;

const MODEL: &str = r#"
load("./lib/checkpoints.poem", "read_bank", "read_weight", "told")

def forward(s, inputs):
    l = s.layers[0]
    x = l.up(s.embed(inputs.tokens()))
    routes, weights = ops.linear.moe_route(l.router(x), 2, 1, routing.softmax())
    y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, l.bank, routes, 1), weights)
    output("logits", y.read())

def read(b, s):
    l = s.layers[0]
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, l.up, "up.weight", rows = list(range(128, 256)) + list(range(0, 128)))
    read_weight(b, l.router, "router.weight")
    read_bank(b, l.bank, [["experts.{}.weight".format(e)] for e in range(2)])

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("up.weight"), extra = read)]

def model():
    layer = struct(up = linear(256, 256), router = linear(256, 2), bank = expert_bank(2, 256, 256))
    return program(struct(embed = embed(128, 256), layers = [layer]), forward, checkpoints = checkpoints)
"#;

/// The same, its experts gated and added to the row they read, as a layer's
/// are: so the compiler reads the gate's and the up's bank as one.
const GATED: &str = r#"
def forward(s, inputs):
    l = s.layers[0]
    x = s.embed(inputs.tokens())
    routes, weights = ops.linear.moe_route(l.router(x), 2, 1, routing.softmax())
    gate = ops.linear.indexed_matmul(x, l.gate, routes, 1)
    up = ops.linear.indexed_matmul(x, l.up, routes, 1)
    # (as the models' `glu` spells it: what two banks join over)
    gf, uf = gate.cast(dtype.f32), up.cast(dtype.f32)
    y = (gf.silu() * uf).cast(gate.dtype)
    y = ops.linear.indexed_matmul(y, l.down, routes, 1)
    output("logits", (x + ops.linear.weighted_sum(y, weights)).read())

def model():
    bank = lambda: expert_bank(2, 256, 256)
    layer = struct(router = linear(256, 2), gate = bank(), up = bank(), down = bank())
    return program(struct(embed = embed(128, 256), layers = [layer]), forward)
"#;

fn program() -> Program {
    opened(MODEL)
}

fn opened(text: &str) -> Program {
    let codec = include_str!("../../../../importers/lib/codec.poem");
    let files = [
        ("coded.poem", text.to_string()),
        ("lib/checkpoints.poem", codec.to_string()),
    ];
    let source = Source::files(files).expect("the files are held");
    Program::open(&source, "coded.poem").unwrap_or_else(|why| panic!("{why:#}"))
}

/// The release at `dir`: its projection and experts in block FP8, one f32
/// factor a 128-square block, or, `plain`, in bf16 as the values those hold.
fn release(dir: &Path, plain: bool) {
    let mut seed = 0x0fb8_u64;
    let mut bits = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 33
    };
    let half = |v: f32| {
        assert_eq!(v.to_bits() & 0xffff, 0, "{v} is no bf16");
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    };
    let (mut header, mut body) = (Vec::new(), Vec::new());
    let mut put = |name: &str, [rows, columns]: [usize; 2], dtype: &str, bytes: &[u8]| {
        let at = body.len();
        body.extend_from_slice(bytes);
        let to = body.len();
        header.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{rows},{columns}],"data_offsets":[{at},{to}]}}"#
        ));
    };
    for name in ["embed", "experts.0", "experts.1", "router", "up"] {
        let weight = format!("{name}.weight");
        let rows = match name {
            "embed" => VOCAB,
            "router" => 2,
            _ => HIDDEN,
        };
        if matches!(name, "embed" | "router") {
            let values = (0..rows * HIDDEN).flat_map(|_| {
                let unit = (bits() as f32 / (1u64 << 31) as f32) - 0.5;
                half(f32::from_bits(unit.to_bits() & 0xffff_0000))
            });
            let values: Vec<u8> = values.collect();
            put(&weight, [rows, HIDDEN], "BF16", &values);
            continue;
        }
        let codes: Vec<u8> = (0..rows * HIDDEN)
            .map(|_| {
                let bits = bits();
                ((bits & 0x80) | (0x18 + (bits >> 8) % 0x28)) as u8
            })
            .collect();
        let blocks = HIDDEN / 128;
        let factors: Vec<f32> = (0..rows / 128 * blocks)
            .map(|_| f32::powi(2.0, -4 - (bits() % 4) as i32))
            .collect();
        if plain {
            let values = codes.iter().enumerate().flat_map(|(at, code)| {
                let factor = factors[at / HIDDEN / 128 * blocks + at % HIDDEN / 128];
                let m = 1.0 + f32::from(code & 7) / 8.0;
                let value = m * f32::powi(2.0, i32::from(code >> 3 & 15) - 7) * factor;
                half(if code >> 7 == 1 { -value } else { value })
            });
            let values: Vec<u8> = values.collect();
            put(&weight, [rows, HIDDEN], "BF16", &values);
        } else {
            put(&weight, [rows, HIDDEN], "F8_E4M3", &codes);
            let bytes: Vec<u8> = factors.iter().flat_map(|f| f.to_le_bytes()).collect();
            let scale = format!("{weight}_scale_inv");
            put(&scale, [rows / 128, blocks], "F32", &bytes);
        }
    }
    let header = format!("{{{}}}", header.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&body);
    std::fs::create_dir_all(dir).expect("the release's directory");
    std::fs::write(dir.join("model.safetensors"), file).expect("the release");
}

/// `release` imported to `out`: to `target` where one is named, `recodes`
/// whether its codes are too, else as it is stored.
fn imported(release: &Path, target: Option<Dtype>, recodes: bool, out: &Path) {
    let src = checkpoint::file::snapshot::open(release).expect("the release opens");
    let made = match target {
        Some(target) => Deployment::of_program_at(program(), "coded", &src, target, recodes)
            .map(|(made, _)| made),
        None => Deployment::of_program(program(), "coded", &src, None, None, 1, 1),
    };
    let made = made.unwrap_or_else(|why| panic!("{}", why.0));
    let contract = (made.canonical_contract(&src)).unwrap_or_else(|why| panic!("{why}"));
    drop(src);
    let records = checkpoint::layout::Records::canonical();
    checkpoint::testkit::artifact::import(release, &contract, &records, out)
        .unwrap_or_else(|why| panic!("it imports: {why}"));
}

/// The artifact at `path` an import of the release as it is stored writes: its
/// projection and experts in block FP8 (`coded`, a bank or not), each code and
/// factor one.
fn kept(path: &Path, coded: &[(&str, bool)]) {
    let (k, half) = (HIDDEN as u64, 0x3f80u16.to_le_bytes());
    let mut writer = ztensor::Writer::create(path).expect("the file opens");
    let mut weights = vec![
        ("embed", vec![VOCAB as u64, k], Dtype::Bf16),
        ("layers.0.router", vec![2, k], Dtype::Bf16),
    ];
    weights.extend(coded.iter().map(|(name, bank)| {
        let shape = if *bank { vec![2, k, k] } else { vec![k, k] };
        (*name, shape, Dtype::E4m3tile128)
    }));
    weights.sort_by_key(|(name, ..)| *name);
    for (name, shape, at) in weights {
        let term = ztensor::Term::parse(at.term()).expect("its format is a type");
        let of = |unit: &[u8], len: usize| -> Vec<u8> {
            unit.iter().copied().cycle().take(len).collect()
        };
        let lens: Vec<usize> = (term.planes(&shape).expect("its planes").iter())
            .map(|plane| plane.len as usize)
            .collect();
        let planes = match lens[..] {
            [values] => vec![of(&half, values)],
            [codes, factors] => vec![of(&[0x38], codes), of(&1f32.to_le_bytes(), factors)],
            _ => panic!("{lens:?}"),
        };
        writer
            .object(name, |o| {
                (o.shape(shape.clone()).term(term)).planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the file closes");
}

/// The logits of twelve tokens over the artifact at `path`, or why its load
/// refuses it.
fn answered(path: &Path) -> Result<Vec<f32>, String> {
    answered_by(program(), path)
}

fn answered_by(program: Program, path: &Path) -> Result<Vec<f32>, String> {
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let platform = backend::PLATFORM;
    let served = Deployment::of_canonical(
        program,
        "coded",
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
    let trace = served.trace(platform);
    let contract = served.contract(&src, platform).expect("its contract");
    let mut engine = backend::Engine::new(
        crate::gpu::fires_stated(crate::gpu::device_boot()),
        contract_for,
    );
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path.to_path_buf()),
            budgets: Budgets {
                max_lanes: 2,
                max_tokens: 16,
                buckets: vec![16],
                page_size: 16,
                max_context: 64,
                slots: 2,
                ..Budgets::default()
            },
            residency: Residency {
                device: crate::gpu::share(),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: Some(contract),
        })
        .map_err(|why| why.to_string())?;
    let mut logits = Vec::new();
    for at in 0..12 {
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: vec![(at * 11 + 3) % VOCAB as u32],
                readout: Readout::Rows(vec![0]),
                kv_less: true,
                ..Lane::default()
            }],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("it fires");
        engine.settle_frame(&mut ticket).expect("it settles");
        let row = &ticket.steps[0].readouts[0].values;
        assert_eq!(row.len(), HIDDEN);
        logits.extend_from_slice(row);
    }
    Ok(logits)
}

#[test]
fn a_release_s_experts_quantized_again_are_ones_the_engine_streams() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-recoded-release-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let [coded, plain] = ["coded", "plain"].map(|name| dir.join(name));
    release(&coded, false);
    release(&plain, true);
    let made = |name: &str, release: &Path, target, recodes| {
        let out = dir.join(format!("{name}.serving.zt"));
        imported(release, target, recodes, &out);
        out
    };
    let u8g64 = Some(Dtype::U8g64);

    let as_stored = dir.join("kept.serving.zt");
    kept(
        &as_stored,
        &[("layers.0.bank", true), ("layers.0.up", false)],
    );
    let why = answered(&as_stored).expect_err("no kernel reads them");
    for told in [
        "1 in e4m3tile128 (layers.*.bank)",
        "--precision u8g64 --recode",
    ] {
        assert!(why.contains(told), "{why}: does not say {told}");
    }

    // A gate's and an up's bank are read as one, and may be stored apart.
    let apart = dir.join("apart.serving.zt");
    kept(
        &apart,
        &["down", "gate", "up"]
            .map(|bank| format!("layers.0.{bank}"))
            .each_ref()
            .map(|bank| (bank.as_str(), true)),
    );
    let why = answered_by(opened(GATED), &apart).expect_err("no kernel reads them");
    for told in [
        "2 in e4m3tile128",
        "layers.*.gate_up",
        "--precision u8g64 --recode",
    ] {
        assert!(why.contains(told), "{why}: does not say {told}");
    }

    let logits = |path: PathBuf| answered(&path).unwrap_or_else(|why| panic!("{why}"));
    let recoded = logits(made("recoded", &coded, u8g64, true));
    let once = logits(made("once", &plain, u8g64, false));
    let exact = logits(made("exact", &plain, None, false));
    let rms = |of: &[f32]| (of.iter().map(|v| v * v).sum::<f32>() / of.len() as f32).sqrt();
    let off: Vec<f32> = recoded.iter().zip(&exact).map(|(a, b)| a - b).collect();
    eprintln!(
        "recoded to u8g64, the logits lie {:.5} rms off their bf16 values' {:.5}",
        rms(&off),
        rms(&exact)
    );
    assert!(rms(&exact) > 0.0, "the values answer nothing");
    assert_eq!(recoded, once, "decoded, its codes are the values they hold");
    assert!(rms(&off) < 0.02 * rms(&exact), "{} rms off", rms(&off));

    let _ = std::fs::remove_dir_all(&dir);
}
