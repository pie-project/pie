#![cfg(target_vendor = "apple")]

//! A routed layer whose experts are all seated does not wait for the host to
//! land its fill, so the GPU stages the next layer's routes before the host
//! has read this one's. The host still reads each layer's own: a fire of
//! experts already seated reads nothing of the serving file.

use std::collections::BTreeMap;
use std::time::Duration;

use checkpoint::file::emit::{self, Object, Payload};
use checkpoint::layout::Records;
use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::live::Tally;
use engine::load::{Allowance, Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::{gather, linear};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight};
use poem_ir::RouteScore;

use crate::a_refused_lane_is_refused_alone::contract_for;

const LAYERS: usize = 12;
/// The experts of a layer, and the width and rows of each.
const EXPERTS: u32 = 256;
const VOCAB: u32 = 16;
/// Less than the layers' experts take, so a ring of slots streams them.
const BUDGET: u64 = 96 << 20;

fn bank(layer: usize) -> Weight {
    let n = u64::from(EXPERTS);
    Weight::sym(format!("bank{layer}"), [n, n, n], Dtype::Mxfp4)
}

struct Routed;

impl ForwardHybrid for Routed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(EXPERTS)], Dtype::Bf16);
        let mut x = gather::embed(&inputs.tokens(), &table, VOCAB);
        for layer in 0..LAYERS {
            let (routes, weights) = linear::moe_route(
                &x,
                EXPERTS,
                2,
                RouteScore::Softmax,
                None,
                None,
                None,
                None,
                None,
                None,
            );
            let routed = linear::indexed_matmul(&x, &bank(layer), &routes, 2, None);
            x = linear::weighted_sum(&routed, &weights);
        }
        // A plane no cache streams: the load maps the file for it.
        let head = Weight::sym("head", [u64::from(EXPERTS); 2], Dtype::Bf16);
        let x = linear::matmul(&x, &head);
        poem::output(
            "logits",
            &gather::gather_rows(&x, &inputs.readout_rows()),
            None,
        );
    }
}

#[test]
fn a_held_fill_reads_its_own_routes() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-fills-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("routed.zt");
    let mut state = 0x5eed_u64;
    let mut noise = |values: usize| -> Vec<u8> {
        (0..values)
            .flat_map(|_| {
                state = (state.wrapping_mul(6_364_136_223_846_793_005))
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = (state >> 40) as f32 / 8_388_608.0 - 1.0;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    };
    let n = EXPERTS as usize;
    let table = noise(VOCAB as usize * n);
    let head = noise(n * n);
    // Each expert its layer's one, a row further on: codes, then a scale a
    // block of 32.
    let banks: Vec<[Vec<u8>; 2]> = (0..LAYERS)
        .map(|_| {
            let (rows, row) = (noise(n * n / 2), n / 2);
            let codes = (0..n).flat_map(|expert| &rows[row * expert..][..row * n]);
            [codes.copied().collect(), vec![121; n * n * n / 32]]
        })
        .collect();
    let names: Vec<String> = (0..LAYERS).map(|layer| format!("bank{layer}")).collect();
    let leaf = |name, shape, bytes| Object::leaf(name, shape, ztensor::Leaf::BF16, bytes);
    let mut objects = vec![
        leaf("embed", vec![u64::from(VOCAB), n as u64], &table),
        leaf("head", vec![n as u64; 2], &head),
    ];
    objects.extend(names.iter().zip(&banks).map(|(name, bank)| Object {
        term: Some(Dtype::Mxfp4.term().parse().expect("its term")),
        planes: bank.iter().map(|plane| Payload::Whole(plane)).collect(),
        ..leaf(name, vec![n as u64; 3], &[])
    }));
    emit::write(
        &path,
        &Records::canonical(),
        &BTreeMap::new(),
        4096,
        &objects,
        |o, p, _| panic!("{o}/{p} is not streamed here"),
    )
    .expect("the artifact writes");

    let trace = poem::trace_hybrid("held-fills-mini", &Routed, Platform::Metal);
    let request = LoadRequest {
        trace: trace.clone(),
        checkpoint: Checkpoint::Path(path),
        budgets: Budgets {
            max_lanes: 1,
            max_tokens: 1,
            buckets: vec![1],
            max_adapters: 0,
            page_size: 16,
            max_context: 64,
            context_from: Default::default(),
            slots: 1,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        },
        residency: Residency {
            device: Allowance {
                budget: Some(BUDGET),
            },
            weights_held: true,
            ..Residency::default()
        },
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
        contract: None,
    };
    let load = |budget| {
        let boot = backend_metal::DeviceBoot {
            profiles: Some(dir.join("profiles")),
            measure: engine::rates::Measuring::Skip,
            ..Default::default()
        };
        let mut engine = backend_metal::Metal::new(boot, contract_for);
        let mut request = request.clone();
        request.residency.device.budget = Some(budget);
        let loaded = engine.load(request).expect("the miniature loads");
        let shell = engine.shell_mut().expect("loaded");
        let key = shell.pipeline_cache_key(&loaded.caps.steps.shapes);
        let atoms = shell.weight_atoms().1;
        let rings = !shell.weight_rings().is_empty();
        (engine, key, atoms, rings)
    };
    let fire = |engine: &mut backend_metal::Metal| {
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: vec![3],
                readout: Readout::Last,
                kv_less: true,
                ..Lane::default()
            }],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        (
            ticket.steps[0].readouts[0].values.clone(),
            engine.live().tallied(Tally::WeightsFilledBytes),
        )
    };
    let (mut whole, whole_key, atoms, rings) = load(256 << 20);
    assert!(!rings && atoms < (LAYERS as u64 * u64::from(EXPERTS)));
    fire(&mut whole);
    drop(whole);
    let (whole, again_key, _, _) = load(256 << 20);
    assert_eq!(whole_key, again_key);
    drop(whole);

    let (mut engine, ring_key, atoms, rings) = load(BUDGET);
    assert!(rings && atoms >= (LAYERS as u64 * u64::from(EXPERTS)));
    let (first, read) = fire(&mut engine);
    assert_ne!(whole_key, ring_key);
    assert!(read > 0, "the first fire seats its experts from the file");
    backend_metal::device::land_fills_late(Duration::from_millis(20));
    let (again, read_again) = fire(&mut engine);
    backend_metal::device::land_fills_late(Duration::ZERO);
    assert_eq!(read_again, read, "every expert was seated already");
    assert_eq!(again, first);
    drop(engine);
    let (mut engine, again_key, _, _) = load(BUDGET);
    assert_eq!(ring_key, again_key);
    fire(&mut engine);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
