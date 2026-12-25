#![cfg(all(feature = "device", feature = "cuda"))]

//! Every packed format `Platform::reads_stored` keeps on CUDA, laid as the
//! table a token row gather reads, is served, eager and with chains fused,
//! where `Platform::gathers_stored` says CUDA's gather reads it, and refused
//! at load where it says not; declared at bf16 instead, as the canonical
//! reads leave it, each of the latter lands widened and serves, a 2-bit
//! affine table's rows its codes times their scales past their zero points.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use backend_cuda::{Boot, Diagnostics, Graphs, Knobs, Lane, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 256;
const HIDDEN: u64 = 256;
const PAGE: u32 = 16;
const TOKENS: u32 = 1;

/// Each serve's own scratch directory, whichever test thread serves.
static SERVED: AtomicUsize = AtomicUsize::new(0);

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

/// The table stored at `table`, its planes `planes` where given (else
/// zeros), before a bf16 identity head: a token's logits are its row.
fn write(path: &Path, table: Dtype, planes: Option<&[Vec<u8>]>) -> Result<(), String> {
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
        let planes: Vec<Vec<u8>> = match planes {
            Some(planes) => planes.to_vec(),
            None => term
                .planes(&shape)
                .map_err(|e| e.to_string())?
                .iter()
                .map(|p| vec![0u8; p.len as usize])
                .collect(),
        };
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
    let mut head = vec![0u8; (u64::from(VOCAB) * HIDDEN * 2) as usize];
    for row in 0..VOCAB as usize {
        let at = (row * HIDDEN as usize + row) * 2;
        head[at..at + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    writer
        .add("lm_head", shape, ztensor::Leaf::BF16, &head)
        .map_err(|e| e.to_string())?;
    writer.finish().map(drop).map_err(|e| e.to_string())
}

/// The logits of the prompt's last token, the table stored at `table` and
/// declared at `declared`.
fn serve(
    table: Dtype,
    declared: Dtype,
    planes: Option<&[Vec<u8>]>,
    fuse: bool,
) -> Result<Vec<f32>, String> {
    let micro = Micro {
        embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], declared),
        head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
    };
    let trace = trace_hybrid("table-sweep", &micro, Platform::Cuda);
    let dir = std::env::temp_dir().join(format!(
        "pie-table-sweep-{table:?}-{declared:?}-{}-{}",
        std::process::id(),
        SERVED.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let _scratch = Scratch(dir.clone());
    let container = dir.join("micro.zt");
    write(&container, table, planes).map_err(|e| format!("fixture: {e}"))?;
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
    rows.into_iter().last().ok_or_else(|| "fire: no row".into())
}

/// Every packed format CUDA's products read as stored, less the two that
/// declare no weight: a row-scaled activation and the KV cache's.
fn kept() -> impl Iterator<Item = Dtype> {
    Dtype::ALL
        .into_iter()
        .filter(|d| !d.placed() && d.elem().is_none())
        .filter(|d| !matches!(d, Dtype::E4m3row | Dtype::KvU4))
        .filter(|d| Platform::Cuda.reads_stored(*d, 2) == Some(*d))
}

#[test]
fn a_table_format_said_to_be_gathered_is_served_by_the_gather() {
    if !crate::common::require_device() {
        return;
    }
    let mut wrong = Vec::new();
    for table in kept() {
        let said = Platform::Cuda.gathers_stored(table);
        for fuse in [false, true] {
            let served = serve(table, table, None, fuse);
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

#[test]
fn a_table_format_the_gather_does_not_read_serves_widened() {
    if !crate::common::require_device() {
        return;
    }
    let mut refused = Vec::new();
    for table in kept().filter(|d| !Platform::Cuda.gathers_stored(*d)) {
        for fuse in [false, true] {
            if let Err(why) = serve(table, Dtype::Bf16, None, fuse) {
                refused.push(format!("{table:?} (chains fused: {fuse}): {why}"));
            }
        }
    }
    assert!(
        refused.is_empty(),
        "a table landing widened is not served: {refused:#?}"
    );
}

#[test]
fn a_two_bit_table_lands_as_its_codes_times_their_scales_past_their_zeros() {
    if !crate::common::require_device() {
        return;
    }
    const GROUP: usize = 64;
    let (rows, cols) = (VOCAB as usize, HIDDEN as usize);
    let groups = rows * cols / GROUP;
    let codes: Vec<u8> = (0..rows * cols / 4)
        .map(|at| (at * 37 + 11) as u8)
        .collect();
    // Factors exact in bf16: a scale of 1/4 to 1, a zero point of -1/2 to 1/2.
    let scale = |g: usize| 0.25 + (g % 7) as f32 * 0.125;
    let zero = |g: usize| -0.5 + (g % 5) as f32 * 0.25;
    let bf16 = |f: f32| ((f.to_bits() >> 16) as u16).to_le_bytes();
    let scales: Vec<u8> = (0..groups).flat_map(|g| bf16(scale(g))).collect();
    let zeros: Vec<u8> = (0..groups).flat_map(|g| bf16(zero(g))).collect();
    let planes = [codes.clone(), scales, zeros];
    let token = ((TOKENS - 1) * 7 + 11) % VOCAB;
    for fuse in [false, true] {
        let got = serve(Dtype::U2g64, Dtype::Bf16, Some(&planes), fuse)
            .unwrap_or_else(|why| panic!("u2g64 widened (chains fused: {fuse}): {why}"));
        assert_eq!(got.len(), cols, "a logit a column");
        for (col, got) in got.into_iter().enumerate() {
            let at = token as usize * cols + col;
            let code = (codes[at / 4] >> (2 * (at % 4))) & 3;
            let g = at / GROUP;
            let want = f32::from(code) * scale(g) + zero(g);
            // Within the nearest bf16 to it: half a step of eight bits.
            assert!(
                (got - want).abs() <= want.abs() / 256.0,
                "column {col} (chains fused: {fuse}): {got}, want {want}"
            );
        }
    }
}
