#![cfg(all(feature = "device", feature = "cuda"))]

//! Every packed format `Platform::reads_stored` keeps on CUDA, laid as the
//! table a token row gather reads, is served, eager and with chains fused,
//! where `Platform::gathers_stored` says CUDA's gather reads it, and refused
//! at load where it says not (such a table lands widened instead).

use std::path::{Path, PathBuf};

use backend_cuda::{Boot, Diagnostics, Graphs, Knobs, Lane, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 256;
const HIDDEN: u64 = 256;
const PAGE: u32 = 16;
const TOKENS: u32 = 1;

struct Micro {
    embed: Weight,
    head: Weight,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let logits = ops::linear::lm_head(&x, &self.head);
        poem::output("logits", &logits, None);
    }
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, table: Dtype) -> Result<(), String> {
    let mut writer = ztensor::Writer::create(path).map_err(|e| e.to_string())?;
    let shape = vec![u64::from(VOCAB), HIDDEN];
    let gguf = match table {
        Dtype::U2g16k => Some("q2_k"),
        Dtype::I3g16k => Some("q3_k"),
        Dtype::U4g32k => Some("q4_k"),
        Dtype::U5g32k => Some("q5_k"),
        Dtype::I6g16k => Some("q6_k"),
        other => other.gguf_block(),
    };
    if let Some(kind) = gguf {
        let row = ztensor::vocab::gguf::row_of(kind).ok_or("no gguf row")?;
        let bytes = u64::from(VOCAB) * (HIDDEN / row.elems_per_block) * row.block_bytes;
        let data = vec![0u8; bytes as usize];
        let attrs = ztensor::format::cbor::map([
            ("elems_per_block", row.elems_per_block),
            ("block_bytes", row.block_bytes),
        ]);
        writer
            .object("embed", |o| {
                let o = o
                    .shape(shape.clone())
                    .layout(row.layout_id())
                    .attributes(attrs.clone());
                match row.term() {
                    Some(term) => o.term(term),
                    None => o,
                }
                .bytes(&data)
            })
            .map_err(|e| e.to_string())?;
    } else {
        let term = ztensor::Term::parse(table.term()).map_err(|e| e.to_string())?;
        let planes: Vec<Vec<u8>> = term
            .planes(&shape)
            .map_err(|e| e.to_string())?
            .iter()
            .map(|p| vec![0u8; p.len as usize])
            .collect();
        writer
            .object("embed", |o| {
                o.shape(shape.clone())
                    .term(term.clone())
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .map_err(|e| e.to_string())?;
        if table == Dtype::Nvfp4 {
            writer
                .add(
                    "embed.input_scales",
                    vec![],
                    ztensor::Leaf::F32,
                    &1f32.to_le_bytes(),
                )
                .map_err(|e| e.to_string())?;
        }
    }
    let head = vec![0u8; (u64::from(VOCAB) * HIDDEN * 2) as usize];
    writer
        .add("lm_head", shape, ztensor::Leaf::BF16, &head)
        .map_err(|e| e.to_string())?;
    writer.finish().map(drop).map_err(|e| e.to_string())
}

fn serve(table: Dtype, fuse: bool) -> Result<(), String> {
    let micro = Micro {
        embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], table),
        head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
    };
    let trace = trace_hybrid("table-sweep", &micro, Platform::Cuda);
    let dir =
        std::env::temp_dir().join(format!("pie-table-sweep-{table:?}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let _scratch = Scratch(dir.clone());
    let container = dir.join("micro.zt");
    write(&container, table).map_err(|e| format!("fixture: {e}"))?;
    let source = ztensor::Source::open(&container).map_err(|e| e.to_string())?;
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .map_err(|e| format!("contract: {e}"))?;
    drop(source);
    let ceiling = TOKENS.next_multiple_of(PAGE);
    let mut shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(1, ceiling),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: ceiling,
        slots: 1,
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(crate::POOL)),
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        knobs: Knobs {
            pin: Some((Graphs::Off, None)),
            diagnostics: Diagnostics {
                fuse_chains: fuse,
                ..Diagnostics::default()
            },
            ..Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .map_err(|e| format!("load: {e}"))?;
    shell.open(0).map_err(|e| e.to_string())?;
    let prompt: Vec<u32> = (0..TOKENS).map(|t| (t * 7 + 11) % VOCAB).collect();
    let rows = shell
        .fire(&[Lane {
            slot: 0,
            word: 0,
            tokens: &prompt,
        }])
        .map_err(|e| format!("fire: {e}"))?;
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err("fire: non-finite".into());
    }
    Ok(())
}

#[test]
fn a_table_format_said_to_be_gathered_is_served_by_the_gather() {
    if !crate::common::require_device() {
        return;
    }
    let packed = Dtype::ALL
        .into_iter()
        .filter(|d| !d.placed() && d.elem().is_none());
    // Neither declares a weight: a row-scaled activation and the KV cache's.
    let weights = packed.filter(|d| !matches!(d, Dtype::E4m3row | Dtype::KvU4));
    let mut wrong = Vec::new();
    for table in weights.filter(|d| Platform::Cuda.reads_stored(*d, 2) == Some(*d)) {
        let said = Platform::Cuda.gathers_stored(table);
        for fuse in [false, true] {
            let served = serve(table, fuse);
            if served.is_ok() != said {
                wrong.push(format!("{table:?} (chains fused: {fuse}): {served:?}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "`gathers_stored` and the gather disagree on: {wrong:#?}"
    );
}
