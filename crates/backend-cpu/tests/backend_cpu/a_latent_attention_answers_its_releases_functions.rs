//! Latent attention and what picks its keys answer the functions their releases run
//! (`transformers`: GLM-5.3-Flash's Kimi delta rule, its group selection and its latent
//! attention, DeepSeek-V4's overlapping compression, Qwen 4's n-gram hashes), the last rows in a
//! fire of their own. Every input and weight is `drawn` alike there.

use backend_cpu::Forward;
use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use poem::ops::{attn, gather, ssm};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{IndexScore, InputAxis};

const ROWS: usize = 7;
const IDS: [u32; ROWS] = [5, 7, 9, 4, 900, 31, 8];
const INPUTS: [(&str, usize); 13] = [
    ("x1", 18),
    ("x2", 6),
    ("x3", 2),
    ("x6", 4),
    ("x7", 4),
    ("x9", 8),
    ("x10", 2),
    ("x11", 6),
    ("x12", 4),
    ("x13", 4),
    ("x14", 2),
    ("x16", 6),
    ("x17", 6),
];

struct Latent;

impl ForwardHybrid for Latent {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.state("bounded", [2, 3, 3], Dtype::F32);
        rows.state("unbounded", [2, 3, 3], Dtype::F32);
        rows.state("ids", [2], Dtype::I32);
        rows.kv("keys", Dtype::F32, [4], 4);
        rows.kv("latent", Dtype::F32, [4, 2], 4);
        rows.kv("wide", Dtype::F32, [3], 3);
        rows
    }

    fn forward(&self, inputs: Input) {
        let (state, mults) = (
            inputs.state("ids"),
            [5159850018220775, 4902196785138501, 6891410296393783],
        );
        let (primes, offsets) = ([53, 59, 61, 67], [0, 53, 112, 173]);
        let ids = inputs.tokens();
        let grams = gather::ngram_ids(&ids, state, 9, &mults, &primes, &offsets, 2, None);
        poem::output("grams", &grams, None);

        let width = |name: &str| INPUTS.iter().find(|i| i.0 == name).expect("an input").1;
        let row =
            |name: &str| inputs.input(name, Dtype::F32, InputAxis::Row, width(name) as u32, None);
        let w = |name: &str, dims: &[u64]| Weight::sym(name, dims.to_vec(), Dtype::F32);

        let (mixed, f, b) = (row("x1"), row("x2"), row("x3"));
        let (dt_bias, a_log) = (w("w4", &[2, 3]), w("w5", &[2]));
        for (name, floor) in [("bounded", -5.0), ("unbounded", 0.0)] {
            let state = inputs.state(name);
            let y = ssm::kda(&mixed, &f, &b, &dt_bias, &a_log, state, 2, 3, 1e-6, floor);
            poem::output(name, &y, None);
        }

        let (pos, req, _) = attn::pool_boundary(&inputs.positions(), &inputs.row_valid(), 2);
        let at = |rows: &str| (inputs.write_page(rows), inputs.write_offset(rows));
        let (keys, (page, offset)) = (inputs.kv("keys"), at("keys"));
        attn::pool_state_write(&row("x6"), &row("x7"), keys, &page, &offset, 4, 2);
        let ape = w("w8", &[2, 4]);
        let pooled = attn::pool_gather(&pos, &req, keys, Some(&ape), 4, 2, Dtype::F32);
        attn::pool_kv_append(&pooled, &pos, &req, keys, &page, &offset);
        let score = IndexScore::PooledTokens;
        let picked = attn::index_topk(&row("x9"), Some(&row("x10")), keys, 2, 4, 1, 2, score);

        let (latent, (page, offset)) = (inputs.kv("latent"), at("latent"));
        attn::mla_kv_append(&row("x13"), &row("x14"), latent, &page, &offset);
        let kv_b = w("w15", &[10, 4]);
        let q = attn::mla_absorb_q(&row("x11"), &kv_b, 2, 4, 3, 2);
        let plan = attn::mla_plan(&inputs, 2, 4);
        let turned = row("x12");
        let (o, _) = attn::mla_paged(
            &q,
            &plan,
            &turned,
            latent,
            2,
            4,
            0.5,
            None,
            false,
            Some(&picked),
        );
        let o = attn::mla_absorb_out(&o, &kv_b, 2, 4, 3, 2);
        poem::output("attended", &o, None);
        poem::output("picked", &picked, None);

        let (wide, (page, offset)) = (inputs.kv("wide"), at("wide"));
        attn::pool_state_write(&row("x16"), &row("x17"), wide, &page, &offset, 3, 2);
        let ape = w("w18", &[2, 6]);
        let pooled = attn::pool_gather(&pos, &req, wide, Some(&ape), 3, 2, Dtype::F32);
        poem::output("overlapping", &pooled, None);
    }
}

/// `n` numbers of the seed `name` ends in.
fn drawn(name: &str, n: usize) -> Vec<f32> {
    let seed: usize = name[1..].parse().expect("a seed");
    (0..n)
        .map(|i| ((i * 37 + seed * 11) % 64) as f32 / 32.0 - 1.0)
        .collect()
}

#[test]
fn a_latent_attention_answers_its_releases_functions() {
    let trace = poem::trace_hybrid("latent", &Latent, Platform::Cuda);
    let mut forward = (Forward::new(trace.clone(), None, &drawn))
        .expect("the forward builds")
        .exact();
    let word = trace.facts.word(&poem_ir::Request::new(ROWS as u32, false));
    let mut got = std::collections::BTreeMap::<String, Vec<f32>>::new();
    for (from, to) in [(0, 4), (4, ROWS)] {
        let of = |(name, width): (&'static str, usize)| {
            let rows = &drawn(name, ROWS * width)[from * width..to * width];
            (name, rows.to_vec())
        };
        let positions: Vec<i32> = (from as i32..to as i32).collect();
        let step = StreamStep {
            lanes: vec![StreamLane {
                word,
                rows: to - from,
                clip: None,
            }],
            inputs: INPUTS.map(of).to_vec(),
            tokens: IDS[from..to].to_vec(),
        };
        let fire = Fire {
            positions: Some(&positions),
            readout: None,
            groups: None,
            seats: None,
            media: &[],
        };
        for out in forward.stream_fire(&step, &fire).expect("the fire runs") {
            let held = got.entry(out.name.clone()).or_default();
            match out.values {
                Values::F32(v) => held.extend(v),
                Values::I32(v) => held.extend(v.iter().map(|&v| v as f32)),
            }
        }
    }
    // The rows that close an entry are the odd ones; the others make none.
    let closed =
        |v: &[f32]| -> Vec<f32> { v.chunks(3).skip(1).step_by(2).flatten().copied().collect() };
    let overlapping = closed(&got["overlapping"]);
    got.insert("overlapping".into(), overlapping);
    let wants: [(&str, &[f32]); 6] = [
        (
            "grams",
            &[
                37.0, 83.0, 169.0, 194.0, 35.0, 86.0, 155.0, 235.0, 19.0, 92.0, 168.0, 234.0, 39.0,
                95.0, 143.0, 185.0, 14.0, 101.0, 148.0, 182.0, 39.0, 55.0, 155.0, 214.0, 21.0,
                60.0, 126.0, 191.0,
            ],
        ),
        (
            "bounded",
            &[
                0.198502, -0.095281, 0.119101, -0.031018, 0.00705, 0.045117, -0.047733, 0.192271,
                -0.097658, 0.09877, -0.083763, -0.040296, -0.100287, 0.015176, 0.093515, -0.083351,
                0.13523, -0.143143, -0.087745, -0.106895, 0.137598, 0.214823, -0.079039, 0.146547,
                -0.057648, 0.049859, -0.09344, -0.040258, 0.15153, -0.070713, 0.159933, -0.10155,
                0.112573, -0.05253, 0.01669, 0.073096, -0.027221, 0.159251, -0.089975, 0.093502,
                -0.052943, -0.073038,
            ],
        ),
        (
            "unbounded",
            &[
                0.198502, -0.095281, 0.119101, -0.031018, 0.00705, 0.045117, -0.054541, 0.195539,
                -0.101742, 0.149132, -0.095209, -0.113549, -0.101543, 0.03598, 0.084529, -0.128886,
                0.186356, -0.145656, -0.09157, -0.109601, 0.144784, 0.253861, -0.138309, 0.198292,
                -0.051373, 0.039297, -0.094861, -0.187801, 0.211407, -0.137473, 0.159003,
                -0.105669, 0.119017, 0.002064, 0.041683, 0.090723, -0.044692, 0.171077, -0.104991,
                0.275106, -0.097492, -0.235093,
            ],
        ),
        (
            "picked",
            &[
                -1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 2.0, 2.0, 3.0, -1.0, 0.0, 1.0, 4.0, 0.0,
                1.0, -1.0, 0.0, 1.0, 6.0,
            ],
        ),
        (
            "attended",
            &[
                -1.068359, -0.560547, 1.345703, -0.021484, -0.614432, -0.315322, -0.464753,
                -0.304574, -0.16886, -0.15337, 0.308035, -0.284099, -0.524229, -0.534672, 0.46196,
                -0.345564, -0.133466, -0.128077, 0.02357, -0.232085, 0.062486, 0.05037, 0.828558,
                -0.102347, -0.43784, -0.401291, 1.094735, -0.073661,
            ],
        ),
        (
            "overlapping",
            &[
                0.068772, -0.062154, 0.167891, -0.031383, -0.059634, -0.000696, -0.156383,
                -0.038577, 0.026342,
            ],
        ),
    ];
    for (name, want) in wants {
        let got = &got[name];
        let off = (want.iter().zip(got)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            want.len() == got.len() && off < 2e-6,
            "{name}: off by {off}"
        );
    }
}
