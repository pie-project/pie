#![cfg(all(feature = "device", feature = "cuda"))]

//! A plan that holds a dense weight wider than the dtype it computes in —
//! f32 projections under bf16 activations, which the knobs here ask for
//! directly — is refused by name, as `gather.embed` already
//! refuses an f32 table. The dense product reads both operands bf16
//! (`cublas::act_x_wt`), so f32 bytes read at bf16 are halves of other
//! numbers: every value of the fire came back NaN, and nothing said so.
//!
//! Beside it, the answer such a release is served with instead: its f32
//! bytes read over to bf16 at load, which answers what the host does.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::star::{Knobs as StarKnobs, Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

const CEILING: u32 = 64;
const CONTEXT: u32 = 64;
const PAGE: u32 = 16;
const PROMPT: &[u32] = &[0, 5, 7, 9, 2];
/// ESM-2 35M two layers deep: an encoder of this redesign whose rows the
/// shell reads back, so a fire's values can be looked at at all.
const ENTRY: &str = "esm2.poem";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The program traced as an import to `weights` holds it, or — `wide` — as
/// its projections alone are held at `weights`, its table and norms at the
/// compute dtype. No deployment lays a release out so: one served as stored
/// is read over to the compute dtype. These knobs ask for it by hand, as the
/// layout that reaches `act_x_wt` past `gather.embed`'s own refusal.
fn trace_at(weights: Dtype, wide: bool) -> Trace {
    let size = poem::Args::parse(["size=t12_35m", "layers=2"]).expect("the arguments parse");
    let program =
        Program::open_with_args(&Source::dir(models()), ENTRY, &size).expect("the entry opens");
    let mut knobs = StarKnobs {
        kv: Some(Dtype::Bf16),
        ..Default::default()
    };
    if wide {
        let base = program
            .trace(
                "probe",
                Platform::Cuda,
                &StarKnobs {
                    kv: Some(Dtype::Bf16),
                    weights: Some(weights),
                    ..Default::default()
                },
            )
            .expect("traces");
        for p in base
            .params
            .iter()
            .filter(|p| p.dtype == weights)
            .filter(|p| !p.name.contains("embed"))
        {
            knobs
                .precisions
                .insert(p.name.clone(), poem::Precision::of(weights));
        }
    } else {
        knobs.weights = Some(weights);
    }
    program
        .trace("probe", Platform::Cuda, &knobs)
        .expect("traces")
}

/// A checkpoint of `trace`'s planes, each stored f32 where `as_f32` (a
/// release's own width) and at the plane's own dtype otherwise, with the
/// values the host reads beside it.
fn weights_file(path: &Path, trace: &Trace, as_f32: bool) -> HashMap<String, Vec<f32>> {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut host = HashMap::new();
    for param in planes {
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let stored = if as_f32 { Dtype::F32 } else { param.dtype };
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::new();
        let mut vals = Vec::with_capacity(count);
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let raw = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            match stored {
                Dtype::F32 => {
                    bytes.extend_from_slice(&raw.to_le_bytes());
                    vals.push(raw);
                }
                Dtype::Bf16 => {
                    let bits = (raw.to_bits() >> 16) as u16;
                    bytes.extend_from_slice(&bits.to_le_bytes());
                    vals.push(f32::from_bits(u32::from(bits) << 16));
                }
                other => panic!("no fixture plane for {other:?} (`{}`)", param.name),
            }
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                match stored {
                    Dtype::F32 => ztensor::Leaf::F32,
                    _ => ztensor::Leaf::BF16,
                },
                &bytes,
            )
            .expect("write param");
        host.insert(param.name.clone(), vals);
    }
    writer.finish().expect("finish checkpoint");
    host
}

/// The lane's row the device reads back, or the refusal it was given.
fn on_device(trace: &Trace, ckpt: &Path, dir: &Path) -> Result<Vec<f32>, String> {
    let source = ztensor::Source::open(ckpt).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("the fixture's planes are the plan's own");
    drop(source);
    let mut shell = Shell::load(backend_cuda::Boot {
        knobs: backend_cuda::Knobs {
            profiles: Some(dir.to_path_buf()),
            ..Default::default()
        },
        ..crate::common::boot(
            trace.clone(),
            &contract,
            ckpt,
            Budget::new(1, CEILING),
            CONTEXT,
            1,
        )
    })
    .map_err(|e| e.to_string())?;
    shell.open(0).expect("slot 0 opens");
    let word = trace.facts.word(&Request::new(PROMPT.len() as u32, false));
    let mut rows = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: PROMPT,
        }])
        .map_err(|e| e.to_string())?;
    Ok(rows.remove(0))
}

/// The host's own rows of the same plan and planes: the last one, which the
/// device reads back.
fn on_host(trace: &Trace, weights: &HashMap<String, Vec<f32>>, width: usize) -> Vec<f32> {
    let mut forward = backend_cpu::Forward::new(trace.clone(), None, &|name, count| {
        let plane = weights
            .get(name)
            .unwrap_or_else(|| panic!("the fixture holds no `{name}`"));
        assert_eq!(plane.len(), count);
        plane.clone()
    })
    .expect("the host loads")
    .at_context(CONTEXT, PAGE);
    let word = trace.facts.word(&Request::new(PROMPT.len() as u32, false));
    let step = backend_cpu::forward::StreamStep {
        lanes: vec![backend_cpu::forward::StreamLane {
            word,
            rows: PROMPT.len(),
            clip: None,
        }],
        inputs: Vec::new(),
        tokens: PROMPT.to_vec(),
    };
    let outs = forward.stream(&step).expect("the host runs");
    let all = match outs
        .into_iter()
        .find(|o| o.name == "embeddings")
        .expect("the host reads out `embeddings`")
        .values
    {
        backend_cpu::forward::Values::F32(v) => v,
        other => panic!("`embeddings` came back {other:?}"),
    };
    all[all.len() - width..].to_vec()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn scratch(what: &str) -> (Scratch, PathBuf) {
    let dir = std::env::temp_dir().join(format!("pie-wide-weight-{what}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let ckpt = dir.join("fixture.zt");
    (Scratch(dir), ckpt)
}

#[test]
fn a_weight_wider_than_the_compute_dtype_is_refused_by_name() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let (scratch, ckpt) = scratch("wide");
    let trace = trace_at(Dtype::F32, true);
    assert!(
        trace.params.iter().any(|p| p.dtype == Dtype::F32),
        "the plan under test holds no f32 weight"
    );
    let planes = weights_file(&ckpt, &trace, false);
    let why = match on_device(&trace, &ckpt, scratch.0.as_path()) {
        Err(why) => why,
        Ok(rows) => panic!(
            "a plan holding f32 weights under bf16 activations answered {} values ({} of them \
             NaN) instead of refusing by name; the host answers {:?}",
            rows.len(),
            rows.iter().filter(|v| v.is_nan()).count(),
            &on_host(&trace, &planes, rows.len())[..4],
        ),
    };
    assert!(
        why.contains("linear.matmul") && why.contains("F32"),
        "the refusal names neither the op nor the dtype: {why}"
    );
}

/// The same release, served the way a deployment of it is laid out now: its
/// f32 bytes read over to the compute dtype at load, which the products
/// take and the host agrees with.
#[test]
fn a_release_s_f32_bytes_are_read_over_at_load() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let (scratch, ckpt) = scratch("read-over");
    let trace = trace_at(Dtype::Bf16, false);
    assert!(
        trace.params.iter().all(|p| p.dtype == Dtype::Bf16),
        "the plan under test holds a weight the compute dtype is not"
    );
    let planes = weights_file(&ckpt, &trace, true);
    let rows = on_device(&trace, &ckpt, scratch.0.as_path())
        .unwrap_or_else(|why| panic!("the load or the fire refuses f32 bytes: {why}"));
    assert!(
        rows.iter().all(|v| v.is_finite()),
        "the fire answered {} NaN or infinite values",
        rows.iter().filter(|v| !v.is_finite()).count()
    );
    let host = on_host(&trace, &planes, rows.len());
    let cos = cosine(&rows, &host);
    assert!(
        cos >= 0.9995,
        "the device's row and the host's agree to {cos:.6} only: {:?} against {:?}",
        &rows[..4],
        &host[..4]
    );
}
