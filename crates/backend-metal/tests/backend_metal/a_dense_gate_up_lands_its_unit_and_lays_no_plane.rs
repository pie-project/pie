#![cfg(target_vendor = "apple")]

//! A dense MLP's `[gate | up]` product and its gated unit are one cover
//! (`fused.matmul_glu`): its plane is laid nowhere in the plan, its weight is
//! stored with the gate's and the up's rows interleaved in the block the
//! kernels' tile states, and the unit lands what the product and the packed
//! launch land over the weight as the checkpoint lays it, bit for bit, at
//! every row count and on every `kernel.dense` rung, for each activation.

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::{gemm, mlp};
use poem_ir::{Def, Dtype, Linear, Operation};

/// Every `[gate | up]` product of a plain bf16 MLP is its unit's alone, so
/// the plan lays no rectangle for it; a 4-bit MLP's stays with its own
/// cover (`fused.matmul_swiglu_matmul`) and is unchanged.
#[test]
fn a_dense_mlp_lays_no_gate_up_plane() {
    let catalog = backend_metal::catalog();
    for (deployment, dense) in [
        ("gemma3-mini-bf16-kv-bf16", true),
        ("qwen3-0.6b-bf16-kv-bf16", true),
        ("qwen35-d0.8b-u4g64-kv-bf16", false),
    ] {
        let row = poem_compiler::catalog::deployment(deployment).expect("a catalog row");
        let lowered =
            poem_compiler::catalog::lowered(row.trace(poem_ir::Platform::Metal), &row.deploy)
                .expect("lowers");
        let trace = poem_compiler::fuse::select::annotate_specs(
            lowered,
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        // The products whose rows a gated unit splits: `[gate | up]`.
        let packed: Vec<poem_ir::ValueId> = trace
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(at, node)| match &node.op {
                Operation::Linear(Linear::Matmul { y, w, .. })
                    if matches!(trace.values[w.0 as usize].def, Def::Weight(_)) =>
                {
                    poem_ir::decode_glu_prefix(&trace.nodes[at + 1..], &trace.values)
                        .filter(|(_, glu)| glu.packed == Some(*y))
                        .map(|_| *y)
                }
                _ => None,
            })
            .collect();
        assert!(!packed.is_empty(), "{deployment} has gated MLPs");
        let unit_calls: Vec<&poem_ir::BoundCall> = trace
            .covers
            .iter()
            .flat_map(|cover| cover.candidates.iter())
            .filter_map(|cand| cand.call.as_ref())
            .filter(|call| call.symbol == "fused.matmul_glu")
            .collect();
        let units = unit_calls.len();
        // Each unit's weight is stored in the block the kernels read, and no
        // other weight is.
        let interleaved: Vec<u32> = unit_calls
            .iter()
            .filter_map(|call| match trace.values[call.req_in(1).0 as usize].def {
                Def::Weight(p) => Some(p),
                _ => None,
            })
            .collect();
        for (p, param) in trace.params.iter().enumerate() {
            let want = if interleaved.contains(&(p as u32)) {
                poem_ir::ParamLayout::GateUpBlocks {
                    block: gemm::GATE_UP_BLOCK,
                }
            } else {
                poem_ir::ParamLayout::Natural
            };
            if matches!(param.layout, poem_ir::ParamLayout::ConvTapsMajor { .. }) {
                continue;
            }
            assert_eq!(param.layout, want, "{deployment}: `{}`", param.name);
        }
        assert_eq!(
            poem_compiler::interleave::misread(&trace, &catalog),
            None,
            "{deployment}: an interleaved weight is read by another kernel"
        );
        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 4096));
        let compiled =
            poem_compiler::compile_axes(&trace, &budgets, &poem_compiler::DeviceProfile::default())
                .expect("compiles");
        let laid = packed
            .iter()
            .filter(|v| {
                !matches!(
                    compiled.arena.placements[v.0 as usize],
                    poem_compiler::Placement::Elided
                )
            })
            .count();
        if dense {
            assert_eq!(
                units,
                packed.len(),
                "{deployment}: each gated MLP's product is a unit cover"
            );
            assert_eq!(
                laid,
                0,
                "{deployment}: {laid} of {} `[gate | up]` planes are still laid",
                packed.len()
            );
        } else {
            assert_eq!(units, 0, "{deployment}: a 4-bit MLP keeps its own cover");
            assert_eq!(
                laid,
                packed.len(),
                "{deployment}: its planes are laid as before"
            );
        }
    }
}

/// The block the Metal catalog's unit pattern states its weight is stored
/// in is the kernels' own: half the rows one simdgroup of the thin block
/// reads, of which every unit form's run is whole.
#[test]
fn the_unit_pattern_states_the_kernels_block() {
    let catalog = backend_metal::catalog();
    let stated: Vec<u32> = catalog
        .patterns
        .iter()
        .filter(|p| p.symbol == "fused.matmul_glu")
        .flat_map(|p| {
            p.require
                .iter()
                .chain(p.alts.iter().flat_map(|a| a.require.iter()))
        })
        .filter(|(slot, _)| slot == "w")
        .map(|(_, req)| {
            req.gate_up_block
                .expect("the unit states its weight's block")
        })
        .collect();
    assert!(
        !stated.is_empty(),
        "the Metal catalog holds the unit pattern"
    );
    assert!(
        stated.iter().all(|&b| b == gemm::GATE_UP_BLOCK),
        "the pattern states {stated:?} and the kernels read {}",
        gemm::GATE_UP_BLOCK
    );
}

/// The weight as the import stores it: logical row `r` at stored row
/// `poem_ir::gate_up_row(r)`.
fn interleave(w: &[u8], rows: u32, k: u32) -> Vec<u8> {
    let pitch = 2 * k as usize;
    let mut out = vec![0u8; w.len()];
    for r in 0..u64::from(rows) {
        let at = poem_ir::gate_up_row(r, u64::from(rows), u64::from(gemm::GATE_UP_BLOCK)) as usize;
        out[at * pitch..(at + 1) * pitch]
            .copy_from_slice(&w[r as usize * pitch..(r as usize + 1) * pitch]);
    }
    out
}

/// Each activation's [`gemm::Glu`] and the packed launch that lands it.
fn units() -> Vec<gemm::Glu> {
    vec![
        gemm::Glu::Swiglu,
        gemm::Glu::SwigluClamp { limit: 0.4 },
        gemm::Glu::SwigluAlpha {
            alpha: 1.702,
            limit: 0.4,
        },
        gemm::Glu::GegluTanh,
        gemm::Glu::Situ {
            beta: 2.0,
            up_cap: 0.3,
        },
        gemm::Glu::Situ {
            beta: 2.0,
            up_cap: 0.0,
        },
    ]
}

fn packed_launch(
    sink: &Sink<'_>,
    unit: gemm::Glu,
    packed: Tensor,
    inter: u32,
    y: Tensor,
) -> Result<(), backend_metal::kernels_metal::Error> {
    match unit {
        gemm::Glu::Swiglu => mlp::swiglu(sink, packed, inter, y),
        gemm::Glu::SwigluClamp { limit } => mlp::swiglu_clamp(sink, packed, inter, limit, y),
        gemm::Glu::SwigluAlpha { alpha, limit } => {
            mlp::swiglu_clamp_alpha(sink, packed, inter, limit, alpha, y)
        }
        gemm::Glu::GegluTanh => mlp::geglu_tanh_packed(sink, packed, inter, y),
        gemm::Glu::Situ { beta, up_cap } => mlp::situ(
            sink,
            packed,
            inter,
            beta,
            (up_cap > 0.0).then_some(up_cap),
            y,
        ),
    }
}

/// The unit at every row count lands the product then the packed launch,
/// bit for bit, and nothing past its rows: on the vector forms, the row
/// tiles and (on a GPU with tensor ops) the thin and whole tensor-op tiles.
#[test]
fn the_fused_unit_lands_what_the_product_and_the_packed_launch_land() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let mut rungs = vec![
        ("tile", "[kernel]\ndense = [\"tile\"]"),
        ("rows", "[kernel]\ndense = [{ use = \"rows\" }, \"tile\"]"),
    ];
    if device.family() >= 10 {
        rungs.push(("mpp", "[kernel]\ndense = [{ use = \"mpp\" }, \"tile\"]"));
    }
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
    let small = |at: u64| {
        let v = (f32::from(noise(at)) - 127.5) / 128.0;
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    };
    // (contraction, unit columns): a one-threadgroup column product (the
    // split dots), whole tensor-op tiles narrow and wide, many columns, and
    // (row tiles alone) a product no tensor-op tile divides.
    for &(k, inter, cut) in &[
        (64u32, 32u32, false),
        (320, 96, false),
        (1152, 640, false),
        (448, 48, true),
    ] {
        let w: Vec<u8> = (0..u64::from(2 * inter) * u64::from(k))
            .flat_map(small)
            .collect();
        let wb = upload(&w);
        let wib = upload(&interleave(&w, 2 * inter, k));
        for &(rung, text) in &rungs {
            if cut && rung == "mpp" {
                continue;
            }
            let tuning = backend_metal::chip::tuning(text, false).with_family(device.family());
            for m in [1u32, 2, 3, 5, 8, 9, 17, 32, 33, 64, 65, 100, 200] {
                let a: Vec<u8> = (0..u64::from(m) * u64::from(k))
                    .flat_map(|i| small(i ^ 0x5a5a_0000))
                    .collect();
                let ab = upload(&a);
                let unit_bytes = u64::from(m) * u64::from(inter) * 2;
                let pb = upload(&vec![0; (2 * unit_bytes) as usize]);
                for unit in units() {
                    let want_b = upload(&vec![0; unit_bytes as usize]);
                    let have_b = upload(&vec![0xa5; unit_bytes as usize + 256]);
                    let (hw, hwi, ha, hp, hwant, hhave) = (
                        bind(&wb),
                        bind(&wib),
                        bind(&ab),
                        bind(&pb),
                        bind(&want_b),
                        bind(&have_b),
                    );
                    let frame = device.frame().expect("frame");
                    let sink = Sink::new(&device, &frame, &pipelines, &handles);
                    gemm::matmul(
                        &sink,
                        &tuning,
                        Tensor::new(ha, m, k, Dtype::Bf16),
                        Tensor::new(hw, 2 * inter, k, Dtype::Bf16),
                        Tensor::new(hp, m, 2 * inter, Dtype::Bf16),
                    )
                    .expect("the product");
                    packed_launch(
                        &sink,
                        unit,
                        Tensor::new(hp, m, 2 * inter, Dtype::Bf16),
                        inter,
                        Tensor::new(hwant, m, inter, Dtype::Bf16),
                    )
                    .expect("the packed launch");
                    gemm::matmul_glu(
                        &sink,
                        &tuning,
                        Tensor::new(ha, m, k, Dtype::Bf16),
                        Tensor::new(hwi, 2 * inter, k, Dtype::Bf16),
                        Tensor::new(hhave, m, inter, Dtype::Bf16),
                        unit,
                    )
                    .expect("the unit");
                    frame.commit().expect("commit");
                    let want = handles.read(hwant, unit_bytes).expect("read");
                    let have = handles.read(hhave, unit_bytes + 256).expect("read");
                    assert!(
                        have[unit_bytes as usize..].iter().all(|&b| b == 0xa5),
                        "{unit:?} on {rung} wrote past its rows at M={m} K={k} N={inter}"
                    );
                    let first = (0..unit_bytes as usize / 2)
                        .find(|&at| have[2 * at..2 * at + 2] != want[2 * at..2 * at + 2]);
                    assert!(
                        first.is_none(),
                        "{unit:?} on {rung} at M={m} K={k} N={inter} ({}): unit ({}, {}) differs",
                        gemm::route_of(&tuning, m, inter, k, gemm::Out::Glu(unit.form())),
                        first.unwrap_or(0) / inter as usize,
                        first.unwrap_or(0) % inter as usize,
                    );
                }
            }
        }
    }
}
