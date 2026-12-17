//! `attn.rel_pos`'s host reference against HF Parakeet's relative-position attention
//! (`ParakeetEncoderAttention`: `bias_u`, `bias_v`, `relative_k_proj` over the sinusoids and
//! its `rel_shift`), as `relative_position_attention.py` writes it in torch float64 to
//! `relative_position_attention.f32`: two clips of 13 and 30 rows, 2 heads of 96, over the
//! whole clip and then by 4-row chunks reading 2 chunks back. The inputs are the LCG draws the
//! script makes.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_ir::{InputAxis, Request, Trace};

const GOLDEN: &[u8] = include_bytes!("relative_position_attention.f32");
const HEADS: usize = 2;
const HEAD_DIM: usize = 96;
const C: usize = HEADS * HEAD_DIM;
const CLIPS: [usize; 2] = [13, 30];
const N: usize = 13 + 30;

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// The script's draws: `x` (`[N, 3C]`, q k v side by side), `rel_k`, `bias_u`, `bias_v`.
fn draws() -> [Vec<f32>; 4] {
    let mut rng = Lcg(0x05E1_FA77);
    let x = (0..N * 3 * C).map(|_| bf16(rng.unit() * 2.0)).collect();
    let w = (0..C * C).map(|_| bf16(rng.unit() * 0.2)).collect();
    let u = (0..C).map(|_| rng.unit() * 0.5).collect();
    let v = (0..C).map(|_| rng.unit() * 0.5).collect();
    [x, w, u, v]
}

struct RelPos {
    chunks: Option<(u32, u32)>,
}

impl ForwardHybrid for RelPos {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 3 * C as u32, None);
        let qkv = poem::ops::gather::split_cols(&x, &[C as u32; 3]);
        let rel_k = Weight::sym("rel_k", [C as u64, C as u64], Dtype::Bf16);
        let bias_u = Weight::sym("bias_u", [HEADS as u64, HEAD_DIM as u64], Dtype::F32);
        let bias_v = Weight::sym("bias_v", [HEADS as u64, HEAD_DIM as u64], Dtype::F32);
        let o = poem::ops::attn::rel_pos(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            &grid,
            &rel_k,
            &bias_u,
            &bias_v,
            1.0 / (HEAD_DIM as f32).sqrt(),
            self.chunks.map(|c| c.0),
            self.chunks.map(|c| c.1),
            None,
        )
        .unwrap();
        poem::output("o", &o, Some(&grid));
    }
}

/// `trace`'s `o` over the two clips on the host.
fn run(trace: &Trace) -> Vec<f32> {
    let [x, w, u, v] = draws();
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let p = match name {
            "rel_k" => &w,
            "bias_u" => &u,
            "bias_v" => &v,
            other => panic!("no weight `{other}`"),
        };
        assert_eq!(p.len(), count, "`{name}`");
        p.clone()
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the trace loads");
    let step = StreamStep {
        lanes: CLIPS
            .iter()
            .map(|&n| StreamLane {
                word: trace.facts.word(&Request::new(n as u32, false)),
                rows: n,
                clip: Some([1, 1, n as u32]),
            })
            .collect(),
        inputs: vec![("x", x)],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    match outs.iter().find(|o| o.name == "o") {
        Some(Output {
            values: Values::F32(v),
            rows,
            width,
            ..
        }) => {
            assert_eq!((*rows, *width), (N, C));
            v.clone()
        }
        _ => panic!("the step reads out no `o`"),
    }
}

fn golden(at: usize) -> Vec<f32> {
    let all: Vec<f32> = GOLDEN
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(all.len(), 2 * N * C);
    all[at * N * C..(at + 1) * N * C].to_vec()
}

fn max_err(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

#[test]
fn relative_position_attention_answers_transformers() {
    for (at, chunks) in [None, Some((4, 2))].into_iter().enumerate() {
        let mut trace = trace_hybrid("rel-pos", &RelPos { chunks }, Platform::Cuda);
        let want = golden(at);
        let bf16_err = max_err(&run(&trace), &want);
        for decl in &mut trace.values {
            if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
                && *dtype == Dtype::Bf16
            {
                *dtype = Dtype::F32;
            }
        }
        let f32_err = max_err(&run(&trace), &want);
        eprintln!(
            "rel_pos {chunks:?} vs transformers: max |err| {f32_err:.3e} (f32 activations), \
             {bf16_err:.3e} (bf16 output)"
        );
        assert!(f32_err <= 1e-6, "{chunks:?}: max |err| {f32_err} in f32");
        assert!(
            bf16_err <= 8e-3,
            "{chunks:?}: max |err| {bf16_err} rounded to bf16"
        );
    }
}

/// A chunked read is not the whole clip's: the chunks narrow what a row reads.
#[test]
fn chunks_narrow_what_a_row_reads() {
    let (whole, chunked) = (golden(0), golden(1));
    let first = CLIPS[0] * C;
    assert!(
        max_err(&whole[first..], &chunked[first..]) > 1e-2,
        "the 30-row clip's chunks read less than its whole"
    );
}
