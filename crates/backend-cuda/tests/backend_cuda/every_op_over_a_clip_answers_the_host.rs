#![cfg(feature = "device")]
//! Each op over a clip's voxels, fired on the card, answers what the host
//! forward answers of the same program: `backend-cpu`'s own tests hold it to
//! torch.

use std::collections::BTreeMap;

use crate::common::clips::{Clip, eager, load, on_card, on_host};
use crate::common::{Lcg, bf16, recorded, written};
use backend_cuda::Knobs;
use poem::ops::conv::{self, ConvShape};
use poem::ops::{attn, elemwise, gather};
use poem::{Dtype, Input, Request, Value, Weight, fact};
use poem_compiler::VoxelLadder;
use poem_ir::{InputAxis, PadMode, Param, RaggedMask, RowCount, Trace, Turn, VoxelSegment};

/// A program, its planes, the lanes of its one fire, and how far a value may
/// stand from the host's, of the larger of it and one.
struct Case {
    trace: Trace,
    planes: Planes,
    lanes: Vec<Clip>,
    bar: f32,
}

type Planes = BTreeMap<&'static str, Vec<f32>>;

/// The most voxel rows any value of a case's fire holds.
const MOST: u32 = 1 << 14;

/// `n` bf16 values in `[-1, 1)`.
fn drawn(mut seed: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            bf16(((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        })
        .collect()
}

/// The next `n` draws of `rng` in `[-scale / 2, scale / 2)`, as bf16.
fn halves_of(rng: &mut Lcg, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| bf16(rng.wide() * scale)).collect()
}

fn voxels(inputs: &Input, width: u32) -> Value {
    inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, width, None)
}

fn sized(clip: [u32; 3]) -> usize {
    clip.iter().product::<u32>() as usize
}

/// Whole numbers in `[-2, 2]`, `width` a voxel.
fn small(clip: [u32; 3], width: usize) -> Clip {
    let n = sized(clip) * width;
    Clip::of(clip, (0..n).map(|n| (n % 5) as f32 - 2.0).collect())
}

fn random(clips: &[[u32; 3]], width: usize) -> Vec<Clip> {
    (clips.iter().enumerate())
        .map(|(at, &clip)| Clip::of(clip, drawn(at as u64 + 7, sized(clip) * width)))
        .collect()
}

/// A convolution of `c_in` channels to `c_out`, alone.
fn convolved(name: &str, (c_in, c_out): (u32, u32), shape: ConvShape, clip: [u32; 3]) -> Case {
    let taps: u32 = shape.k.iter().product();
    let own = if shape.depthwise { 1 } else { c_in };
    let trace = recorded(name, |inputs: Input| {
        let w = Weight::sym("w", [u64::from(c_out), u64::from(own * taps)], Dtype::Bf16);
        let w = match shape.depthwise {
            true => w,
            false => w.conv_taps_major(c_in, taps),
        };
        let x = voxels(&inputs, c_in);
        let (y, to) = conv::conv3d(&x, &inputs.grid(), &w, None, shape, None);
        poem::output("y", &y, Some(&to));
    });
    // (taps of -1, 0 and 1)
    let (own, taps) = (own as usize, taps as usize);
    let tap = |n: usize| {
        let (o, i, tap) = (n / (own * taps), n / taps % own, n % taps);
        ((o + 2 * i + tap) % 3) as f32 - 1.0
    };
    let w = (0..c_out as usize * own * taps).map(tap).collect();
    Case {
        trace,
        planes: BTreeMap::from([("w", w)]),
        lanes: vec![small(clip, c_in as usize)],
        bar: 0.02,
    }
}

/// The pads a convolution reads past its clip: mirrored on every side, past
/// the far sides alone and strided over; the edge voxels again, causal in
/// time or at both its ends.
fn convolutions() -> Vec<Case> {
    vec![
        convolved(
            "reflecting every axis",
            (2, 1),
            ConvShape::conv3d([3, 3, 3], [1, 1, 1], [1, 0, 2])
                .pad_back([1, 2, 0])
                .time_pad(PadMode::Reflect)
                .space_pad(PadMode::Reflect),
            [3, 4, 3],
        ),
        convolved("reflecting past the far sides", (2, 1), back(), [1, 4, 3]),
        convolved(
            "striding over a reflected side",
            (2, 1),
            ConvShape::conv3d([1, 3, 3], [1, 2, 2], [0, 0, 0])
                .pad_back([0, 1, 1])
                .space_pad(PadMode::Reflect),
            [1, 6, 7],
        ),
        convolved(
            "replicating, causal in time",
            (8, 2),
            ConvShape::conv3d([3, 3, 3], [2, 2, 2], [2, 1, 1])
                .pad_back([0, 1, 1])
                .causal_pad(2, PadMode::Replicate)
                .space_pad(PadMode::Replicate),
            [2, 3, 3],
        ),
        convolved(
            "depthwise, replicating both ends of time",
            (3, 3),
            ConvShape::conv3d([4, 1, 1], [1, 1, 1], [2, 0, 0])
                .pad_back([4, 0, 0])
                .time_pad(PadMode::Replicate)
                .dilated([2, 1, 1])
                .depthwise(),
            [9, 1, 1],
        ),
    ]
}

fn back() -> ConvShape {
    ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 0, 0])
        .pad_back([0, 2, 1])
        .space_pad(PadMode::Reflect)
}

/// A decoder of a VAE's ops, its two lanes one class or, where `classes`, two
/// that part at its end.
fn decoder(classes: bool) -> Case {
    const IN: u32 = 8;
    const MID: u32 = 16;
    const OUT: u32 = 12;
    let trace = recorded("decoder", |inputs: Input| {
        let conv_of = |name: &str, out: u32, inner: u32| {
            let w = Weight::sym(name, [u64::from(out), u64::from(inner * 27)], Dtype::Bf16);
            let bias = Weight::sym(format!("{name}.bias"), [u64::from(out)], Dtype::F32);
            (w.conv_taps_major(inner, 27), bias)
        };
        let ((first, first_b), (last, last_b)) =
            (conv_of("first", MID, IN), conv_of("last", OUT, MID));
        let [scale, shift] =
            ["scale", "shift"].map(|name| Weight::sym(name, [u64::from(MID)], Dtype::F32));
        if classes {
            (inputs.recorder()).declare_switch("stream", &["image", "reference"]);
        }
        let (x, g) = (voxels(&inputs, IN), inputs.grid());
        let same = ConvShape::same3();
        let (h, g) = conv::conv3d(&x, &g, &first, Some(&first_b), same, None);
        let h = conv::group_norm(&h, &g, 4, &scale, &shift, 1e-6, true);
        let (h, g) = conv::upsample_nearest(&h, &g, [1, 2, 2], false);
        let (h, g) = conv::conv3d(&h, &g, &last, Some(&last_b), same, None);
        let (mut y, g) = conv::pixel_shuffle(&h, &g, [1, 2, 2]);
        if classes {
            let image = fact::switch_is("stream", "image");
            let other = elemwise::silu(&y.on(!image.clone()));
            y = Value::merge(vec![y.on(image), other]);
        }
        poem::output("y", &y, Some(&g));
    });
    let mut rng = Lcg(0xc11d);
    let mut lanes: Vec<Clip> = [[2, 4, 6], [1, 3, 5]]
        .map(|clip| Clip::of(clip, halves_of(&mut rng, sized(clip) * IN as usize, 1.0)))
        .into();
    if classes {
        for (lane, stream) in lanes.iter_mut().zip(["image", "reference"]) {
            let request = Request::new(1, false).switched("stream", stream);
            lane.word = trace.facts.word(&request);
        }
    }
    let mut rng = Lcg(0xd8_c0de);
    let mut planes = Planes::new();
    let mut conv_planes = |rng: &mut Lcg, [name, bias]: [&'static str; 2], out: u32, inner: u32| {
        let across = (inner * 27) as f32;
        let n = (out * inner * 27) as usize;
        planes.insert(name, halves_of(rng, n, 2.0 / across.sqrt()));
        planes.insert(bias, (0..out).map(|_| rng.wide() * 0.2).collect());
    };
    conv_planes(&mut rng, ["first", "first.bias"], MID, IN);
    let scale = (0..MID).map(|_| 1.0 + rng.wide() * 0.5).collect();
    let shift = (0..MID).map(|_| rng.wide() * 0.5).collect();
    conv_planes(&mut rng, ["last", "last.bias"], OUT, MID);
    planes.extend([("scale", scale), ("shift", shift)]);
    Case {
        trace,
        planes,
        lanes,
        bar: 0.06,
    }
}

/// A norm of more groups (an instance norm's, a channel each) than a block
/// has threads.
fn wide_group_norm() -> Case {
    const C: u32 = 1090;
    let trace = recorded("wide group norm", |inputs: Input| {
        let [w, b] = ["w", "b"].map(|name| Weight::sym(name, [u64::from(C)], Dtype::F32));
        let (x, g) = (voxels(&inputs, C), inputs.grid());
        let y = conv::group_norm(&x, &g, C, &w, &b, 1e-5, false);
        poem::output("y", &y, Some(&g));
    });
    let lane = |(at, frames): (usize, u32)| {
        let value = |n: usize| {
            let (t, c) = (n / C as usize, n % C as usize);
            let wobble = ((t * 7 + c * 13 + at * 5) % 11) as f32 - 5.0;
            bf16(c as f32 * 0.01 + wobble * (1.0 + (c % 3) as f32))
        };
        let n = (frames * C) as usize;
        Clip::of([frames, 1, 1], (0..n).map(value).collect())
    };
    Case {
        trace,
        planes: BTreeMap::from([
            ("w", (0..C).map(|c| 1.0 + (c % 5) as f32 * 0.25).collect()),
            ("b", (0..C).map(|c| (c % 7) as f32 * 0.1 - 0.3).collect()),
        ]),
        lanes: [7, 12].into_iter().enumerate().map(lane).collect(),
        bar: 0.03,
    }
}

/// What moves voxels without weights.
fn moved() -> Vec<Case> {
    let case = |trace, lanes, bar| Case {
        trace,
        planes: Planes::new(),
        lanes,
        bar,
    };
    let resized = recorded("bilinear resize", |inputs: Input| {
        let (x, g) = (voxels(&inputs, 1), inputs.grid());
        let to = conv::upsample_grid(&g, [1, 2, 2], false);
        poem::output("y", &conv::resize_bilinear(&x, &g, &to, true), Some(&to));
    });
    let pooled = recorded("max pool", |inputs: Input| {
        let (y, to) = conv::max_down(&voxels(&inputs, 3), &inputs.grid(), [2, 2, 2]);
        poem::output("y", &y, Some(&to));
    });
    let blocks = [[2, 4, 6], [3, 2, 2]].map(|clip| {
        let n = sized(clip) * 3;
        let value = |k: usize| ((k * 37 + clip[0] as usize * 11) % 101) as f32 - 50.0;
        Clip::of(clip, (0..n).map(value).collect())
    });
    // (f32 columns move as they are: a bf16 would round them)
    let patched = recorded("a patch and back, f32", |inputs: Input| {
        let x = inputs.input("voxels", Dtype::F32, InputAxis::Voxel, 3, None);
        let (p, to) = conv::pixel_unshuffle(&x, &inputs.grid(), [1, 2, 2]);
        let (y, to) = conv::pixel_shuffle(&p, &to, [1, 2, 2]);
        poem::output("y", &y, Some(&to));
    });
    let exact = (0..48 * 3).map(|k| 1.0 + k as f32 / 1000.0).collect();
    // (two inputs of two elements)
    let paired = recorded("ids beside spans", |inputs: Input| {
        let ids = inputs.input("ids", Dtype::I32, InputAxis::Voxel, 1, None);
        let spans = inputs.input("spans", Dtype::F32, InputAxis::Voxel, 2, None);
        let rows = gather::concat_cols(&[&elemwise::cast(&ids, Dtype::F32), &spans]);
        poem::output("y", &rows, Some(&inputs.grid()));
    });
    let both = Clip {
        clip: [5, 1, 1],
        inputs: vec![
            (0, vec![7.0, 1.0, 300.0, 0.0, 65_537.0]),
            (1, (0..10).map(|k| 1.0 + k as f32 / 1000.0).collect()),
        ],
        ..Clip::default()
    };
    let six = vec![0.0, 1.0, 2.0, 3.0, 4.0, 8.0];
    vec![
        case(resized, vec![Clip::of([1, 2, 3], six)], 0.02),
        case(pooled, blocks.to_vec(), 0.0),
        case(patched, vec![Clip::of([2, 4, 6], exact)], 0.0),
        case(paired, vec![both], 0.0),
    ]
}

const C: u32 = 64;

/// An attention over a clip's `[q | k | v]` rows, by `attend` over its grid.
fn attended(
    (name, dtype, c): (&str, Dtype, u32),
    clips: &[[u32; 3]],
    bar: f32,
    attend: impl Fn(&Value, &Value, &Value, &Value) -> Value,
) -> Case {
    let trace = recorded(name, |inputs: Input| {
        let grid = inputs.grid();
        let x = inputs.input("qkv", dtype, InputAxis::Voxel, 3 * c, None);
        let (q, k, v) = gather::split_qkv(&x, c, c);
        poem::output("y", &attend(&q, &k, &v, &grid), Some(&grid));
    });
    Case {
        trace,
        planes: Planes::new(),
        lanes: random(clips, 3 * c as usize),
        bar,
    }
}

fn attentions() -> Vec<Case> {
    let boxed = |q: &Value, k: &Value, v: &Value, grid: &Value| {
        attn::voxel_window(q, k, v, grid, [5, 3, 5], C / 2, 0.2).expect("recorded")
    };
    let around = [[7, 10, 9], [2, 7, 1]];
    let mut causal = attended(
        ("each frame and those before it", Dtype::Bf16, 32),
        &[[3, 1, 2]],
        0.02,
        |q, k, v, grid| {
            let scale = 32f32.powf(-0.5);
            attn::voxel_over(q, k, v, grid, VoxelSegment::Causal, scale).expect("recorded")
        },
    );
    let rows = (0..6 * 96).map(|n| {
        let (j, c) = ((n / 96) as f32, n % 96);
        match c / 32 {
            0 => (j + 1.0) / 8.0,
            1 => (j - 2.5) / 8.0,
            _ => j + (c % 32) as f32 / 32.0,
        }
    });
    causal.lanes[0].inputs[0].1 = rows.collect();
    let mut cases = vec![
        causal,
        attended(("a box", Dtype::Bf16, C), &around, 8e-3, boxed),
        attended(("a box, f32", Dtype::F32, C), &around, 1e-5, boxed),
        attended(
            ("channels", Dtype::Bf16, C),
            &[[1, 24, 24], [1, 5, 7]],
            4e-3,
            |q, k, v, grid| attn::channel(q, k, v, grid, 32).expect("recorded"),
        ),
    ];
    // Windows, one clip's padded to whole ones; their queries pooled or not.
    for pool in [false, true] {
        let trace = recorded("windowed", |inputs: Input| {
            const SHARE: [u32; 2] = [16, 9];
            let (x, g) = (voxels(&inputs, C), inputs.grid());
            let scale = (C as f32).sqrt().recip();
            let (xw, kv) = conv::windows(&x, &g, [4, 4], SHARE);
            if !pool {
                let o = attn::dense(&xw, &xw, &xw, &kv, C, scale);
                poem::output("y", &conv::unwindows(&o, &g, [4, 4], SHARE), Some(&g));
                return;
            }
            let laid = conv::unwindows(&xw, &g, [4, 4], SHARE);
            let (q, to) = conv::max_down(&laid, &g, [1, 2, 2]);
            let (qw, qp) = conv::windows(&q, &to, [2, 2], SHARE);
            let o = attn::ragged(&qw, &xw, &xw, &qp, &kv, C, scale, RaggedMask::None);
            let o = o.expect("recorded");
            poem::output("y", &conv::unwindows(&o, &to, [2, 2], SHARE), Some(&to));
        });
        cases.push(Case {
            trace,
            planes: Planes::new(),
            lanes: random(&[[1, 6, 6], [1, 4, 8]], C as usize),
            bar: 0.02,
        });
    }
    cases.extend([
        relative(0x7e1, (2, 96), None, [13, 30]),
        relative(0x7e2, (2, 96), Some((4, 2)), [13, 30]),
        relative(0x7e3, (8, 128), None, [37, 150]),
        relative(0x7e4, (8, 128), Some((4, 14)), [37, 150]),
        relative(0x7e5, (8, 160), None, [64, 101]),
    ]);
    cases
}

/// A relative-position attention over whole clips or by chunks of
/// `(chunk, left chunks)`.
fn relative(
    seed: u64,
    (heads, head): (u32, u32),
    chunks: Option<(u32, u32)>,
    clips: [u32; 2],
) -> Case {
    let c = heads * head;
    let trace = recorded("relative positions", |inputs: Input| {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 3 * c, None);
        let qkv = gather::split_cols(&x, &[c; 3]);
        let (h, d, c) = (u64::from(heads), u64::from(head), u64::from(c));
        let o = attn::rel_pos(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            &grid,
            &Weight::sym("rel_k", [c, c], Dtype::Bf16),
            &Weight::sym("bias_u", [h, d], Dtype::F32),
            &Weight::sym("bias_v", [h, d], Dtype::F32),
            (head as f32).sqrt().recip(),
            chunks.map(|k| k.0),
            chunks.map(|k| k.1),
            None,
        );
        poem::output("y", &o.expect("recorded"), Some(&grid));
    });
    let (mut rng, c) = (Lcg(seed), c as usize);
    let lanes = clips.map(|n| Clip::of([1, 1, n], halves_of(&mut rng, n as usize * 3 * c, 2.0)));
    let rel_k = halves_of(&mut rng, c * c, 2.0 / (c as f32).sqrt());
    let mut bias = || (0..c).map(|_| rng.wide() * 0.5).collect();
    let planes = BTreeMap::from([("rel_k", rel_k), ("bias_u", bias()), ("bias_v", bias())]);
    Case {
        trace,
        planes,
        lanes: lanes.into(),
        bar: 2e-3,
    }
}

/// Lanes that embed tokens beside their clip: laid over it a token a voxel,
/// or a text beside a picture it does not read.
fn beside_tokens() -> Vec<Case> {
    let table = || Weight::sym("table", [32, 4], Dtype::Bf16);
    let linked = recorded("tokens over a clip", |inputs: Input| {
        let (grid, cells) = (inputs.grid(), inputs.token_grid([1, 1, 1]));
        let rows = gather::embed(&inputs.tokens(), &table(), 32);
        let x = conv::unpatchify(&rows, &cells, [1, 1, 1], &grid);
        let (y, to) = conv::max_down(&x, &grid, [2, 2, 2]);
        poem::output("y", &y, Some(&to));
    });
    let unrelated = recorded("a text beside a picture", |inputs: Input| {
        poem::output("text", &gather::embed(&inputs.tokens(), &table(), 32), None);
        let (y, to) = conv::max_down(&voxels(&inputs, 4), &inputs.grid(), [2, 2, 2]);
        poem::output("y", &y, Some(&to));
    });
    let over = Clip {
        clip: [4, 2, 2],
        tokens: (0..16).map(|k| (k * 7 + 3) % 32).collect(),
        ..Clip::default()
    };
    let picture = (0..48 * 4).map(|k| ((k * 37) % 101) as f32 - 50.0);
    let apart = Clip {
        tokens: vec![5, 9, 2],
        ..Clip::of([2, 4, 6], picture.collect())
    };
    [(linked, over), (unrelated, apart)]
        .map(|(trace, lane)| Case {
            trace,
            planes: BTreeMap::from([(
                "table",
                (0..32 * 4).map(|k| ((k * 29) % 61) as f32 - 30.0).collect(),
            )]),
            lanes: vec![lane],
            bar: 0.0,
        })
        .into()
}

/// The `(width, row)` pairs of [`lines`]: weights of no whole vectors tiled
/// under rows they divide.
const WIDTHS: [(usize, usize); 16] = [
    (1, 12),
    (1, 16),
    (3, 3),
    (3, 12),
    (3, 24),
    (4, 4),
    (4, 8),
    (4, 12),
    (4, 16),
    (12, 12),
    (12, 24),
    (12, 36),
    (20, 20),
    (20, 40),
    (20, 60),
    (8, 24),
];

/// Each row scaled and shifted by a weight narrower than it, again across it.
fn lines(name: &str) -> Case {
    let width: usize = WIDTHS.iter().map(|(_, n)| n).sum();
    let entry = format!(
        r#"
WIDTHS = [{}]

def line(w):
    return struct(scale = weight([w], dtype.{name}), shift = weight([w], dtype.{name}))

def forward(s, arm):
    g = arm.grid()
    x = arm.input("x", "voxel", {width}, dtype.{name}, default = [2, 3, 5])
    ys = []
    for l, (w, n), x in zip(s.lines, WIDTHS, ops.gather.split_cols(x, [n for _, n in WIDTHS])):
        scale, shift = l.scale, l.shift
        if w not in (1, n):
            scale, shift = scale.tiled(n // w), shift.tiled(n // w)
        ys.append(x * scale + shift)
    y = ops.gather.concat_cols(ys)
    output("y", y, grid = g)
    return y

def model():
    return program(struct(lines = [line(w) for w, _ in WIDTHS]), forward)
"#,
        WIDTHS.map(|(w, n)| format!("({w}, {n})")).join(", "),
    );
    let trace = written("lines", &entry);
    let word = trace.facts.word(&Request::new(1, false));
    let planes = (trace.params.iter())
        .map(|param| {
            let scales = param.name.ends_with("scale");
            let value = |c: u64| 1.0 + (if scales { c % 2 } else { c }) as f32;
            let name: &'static str = Box::leak(param.name.clone().into_boxed_str());
            (name, (0..param.shape[0]).map(value).collect())
        })
        .collect();
    Case {
        trace,
        planes,
        lanes: vec![Clip {
            word,
            ..Clip::of(
                [2, 3, 5],
                (0..30 * width).map(|i| (i % 7) as f32 - 3.0).collect(),
            )
        }],
        bar: 0.0,
    }
}

/// Every arm of an f16 model but its product and its attention
/// (`an_f16_layer_runs_as_torch_half_runs_it`): tokens embedded, turned
/// interleaved and by halves, through gelu, silu, sums and products, laid
/// over the clip; then a direct convolution, its f16 bias added after it
/// lands, a depthwise one and a voxel attention.
fn halves() -> Case {
    const HEAD: u32 = 64;
    const TEXT: u32 = 2 * HEAD;
    let trace = recorded("f16 arms", |inputs: Input| {
        use poem::ops::elemwise::{add, cast, gelu, mul, mul_scalar, rope, silu};
        let w = |name: &str, shape: &[u32], dtype| {
            Weight::sym(
                name,
                shape.iter().map(|&n| u64::from(n)).collect::<Vec<_>>(),
                dtype,
            )
        };
        let table = w("table", &[16, TEXT], Dtype::F16);
        let direct = w("direct", &[HEAD, TEXT * 3], Dtype::F16).conv_taps_major(TEXT, 3);
        let deep = w("deep", &[HEAD, 3], Dtype::F16).conv_taps_major(1, 3);
        let (grid, cells) = (inputs.grid(), inputs.token_grid([1, 1, 1]));
        let positions = inputs.positions();
        let t = gather::embed(&inputs.tokens(), &table, 16);
        let turn = |interleaved, q: f32, k: f32| {
            let (q, k) = (mul_scalar(q, &t), mul_scalar(k, &t));
            let turn = Turn::Full { interleaved };
            let (q, k) = rope(&q, &positions, HEAD, 100.0, turn, Some(&k), None);
            (q, k.expect("a turned k"))
        };
        let (qi, ki) = turn(true, 0.75, 0.5);
        let (qh, kh) = turn(false, 1.25, -2.0);
        let text = add(
            &mul(&gelu(&qi, true), &silu(&kh)),
            &add(&gelu(&ki, false), &qh),
        );
        let x = conv::unpatchify(&cast(&text, Dtype::F32), &cells, [1, 1, 1], &grid);
        let shape = ConvShape::conv3d([3, 1, 1], [1, 1, 1], [1, 0, 0]);
        let bias = w("direct.bias", &[HEAD], Dtype::F16);
        let half = cast(&x, Dtype::F16);
        let (h, g) = conv::conv3d(&half, &grid, &direct, Some(&bias), shape, None);
        let bias = w("deep.bias", &[HEAD], Dtype::F32);
        let (h, g) = conv::conv3d(&h, &g, &deep, Some(&bias), shape.depthwise(), None);
        let o = attn::voxel(&h, &mul_scalar(0.5, &h), &h, &g, 0.125).expect("recorded");
        let y = gather::concat_cols(&[&x, &cast(&o, Dtype::F32)]);
        poem::output("y", &y, Some(&g));
    });
    let plane = |(name, seed, n, scale): (&'static str, u64, u32, f32)| {
        let mut rng = crate::common::Lcg::seeded(seed);
        let held = |v| {
            if name == "deep.bias" {
                v
            } else {
                crate::common::f16(v)
            }
        };
        (name, (0..n).map(|_| held(rng.wide() * scale)).collect())
    };
    Case {
        trace,
        planes: [
            ("table", 3, 16 * TEXT, 1.5),
            ("direct", 5, HEAD * TEXT * 3, 0.1),
            ("direct.bias", 7, HEAD, 0.5),
            ("deep", 11, HEAD * 3, 0.6),
            ("deep.bias", 13, HEAD, 0.25),
        ]
        .map(plane)
        .into(),
        lanes: vec![Clip {
            clip: [8, 2, 1],
            tokens: (0..16).map(|k| (k * 7 + 3) % 16).collect(),
            ..Clip::default()
        }],
        // (four f16 steps at one: a value lands in f16 as often)
        bar: 4.0 / 1024.0,
    }
}

#[test]
fn every_op_over_a_clip_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let cases = [
        convolutions(),
        vec![decoder(false), decoder(true), wide_group_norm()],
        moved(),
        attentions(),
        beside_tokens(),
        vec![lines("bf16"), lines("f32"), halves()],
    ];
    let mut wrong = Vec::new();
    for case in cases.into_iter().flatten() {
        let name = case.trace.name.clone();
        let planes = |param: &Param| case.planes[param.name.as_str()].clone();
        let want = on_host(&case.trace, &planes, &case.lanes, "y");
        assert!(want.iter().any(|v| *v != 0.0), "{name}: all zeros");
        let ladder = VoxelLadder::new(MOST, 4);
        let mut shell = load(&case.trace, &planes, ladder, eager(), None);
        let answered = match on_card(&mut shell, &case.trace, &case.lanes) {
            Ok(answered) => answered,
            Err(why) => {
                wrong.push(format!("{name}: {why}"));
                continue;
            }
        };
        let got: Vec<f32> = answered.into_iter().flat_map(|(rows, _)| rows).collect();
        if got.len() != want.len() {
            wrong.push(format!("{name}: {} values, not {}", got.len(), want.len()));
            continue;
        }
        let off = (got.iter().zip(&want).enumerate())
            .find(|(_, (g, w))| (*g - *w).abs() > case.bar * w.abs().max(1.0) || g.is_nan());
        if let Some((at, (g, w))) = off {
            wrong.push(format!("{name}: value {at} is {g}, the host's {w}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn planeless(param: &Param) -> Vec<f32> {
    panic!("`{}` is no plane of this program", param.name)
}

/// A clip whose reflected side is as wide as its axis has no voxels to
/// mirror: refused before it fires.
#[test]
fn a_clip_too_small_to_mirror_is_refused() {
    if !crate::common::require_device() {
        return;
    }
    let case = convolved("mirrored", (2, 1), back(), [1, 2, 3]);
    let planes = |param: &Param| case.planes[param.name.as_str()].clone();
    let ladder = VoxelLadder::new(256, 4);
    let mut shell = load(&case.trace, &planes, ladder, eager(), None);
    let refused = on_card(&mut shell, &case.trace, &case.lanes);
    let why = refused.expect_err("a clip it can't mirror").to_string();
    assert!(why.contains("height") && why.contains("2 long"), "{why}");
}

/// Two classes, each reading its own input at its own most, fired in turn:
/// each reads back its own bits, the narrow one after the wide one filled
/// the store.
#[test]
fn two_voxel_classes_each_read_their_own_rows() {
    if !crate::common::require_device() {
        return;
    }
    let clips = [[1u32, 4, 16], [1, 2, 4]];
    let trace = recorded("two readers", |inputs: Input| {
        (inputs.recorder()).declare_switch("stream", &["wide", "narrow"]);
        for (name, clip) in ["wide", "narrow"].into_iter().zip(clips) {
            let arm = inputs.on(fact::switch_is("stream", name));
            let most = Some(RowCount::Most(clip.iter().product()));
            let x = arm.input(name, Dtype::Bf16, InputAxis::Voxel, 4, most);
            let x = elemwise::cast(&x, Dtype::F32);
            poem::output("y", &x, Some(&arm.grid()));
        }
    });
    let mut shell = load(&trace, &planeless, VoxelLadder::new(64, 4), eager(), None);
    for (round, input) in [0, 1, 0, 1].into_iter().enumerate() {
        let stream = ["wide", "narrow"][input];
        let request = Request::new(1, false).switched("stream", stream);
        let value = |at| bf16(round as f32 + 1.0 + at as f32 / 64.0);
        let values: Vec<f32> = (0..sized(clips[input]) * 4).map(value).collect();
        let lane = Clip {
            word: trace.facts.word(&request),
            clip: clips[input],
            tokens: Vec::new(),
            inputs: vec![(input, values.clone())],
        };
        let answered = on_card(&mut shell, &trace, &[lane]).expect("the lane fires");
        assert_eq!(answered, [(values, vec![clips[input]])], "round {round}");
    }
}

/// A shuffle whose value may hold past 2^31 elements binds, and lands its
/// clip.
#[test]
fn a_pixel_shuffle_past_two_to_the_31_elements_still_binds() {
    if !crate::common::require_device() {
        return;
    }
    let trace = recorded("wide shuffle", |inputs: Input| {
        let (y, to) = conv::pixel_shuffle(&voxels(&inputs, 32), &inputs.grid(), [1, 1, 2]);
        poem::output("y", &y, Some(&to));
    });
    let ladder = VoxelLadder::new(140_000_000, 1);
    let mut shell = load(&trace, &planeless, ladder, eager(), None);
    let lanes = [small([2, 3, 5], 32)];
    let answered = on_card(&mut shell, &trace, &lanes).expect("the shuffle fires");
    assert_eq!(answered[0].0, on_host(&trace, &planeless, &lanes, "y"));
}

/// A relative-position attention over whole clips lays two tables of twice
/// its rows, by chunks a window's: under one allowance the load that derives
/// its own voxel rows leaves room for them.
#[test]
fn a_derived_voxel_rung_leaves_room_for_the_tables_its_attention_states() {
    if !crate::common::require_device() {
        return;
    }
    let [whole, chunked] = [None, Some((4, 14))].map(|chunks| {
        let case = relative(1, (8, 128), chunks, [37, 150]);
        let planes = |param: &Param| case.planes[param.name.as_str()].clone();
        let ladder = VoxelLadder::new(0, 4);
        let knobs = Knobs::default();
        let shell = load(&case.trace, &planes, ladder, knobs, Some(6 << 30));
        shell.voxel_limits().1
    });
    assert!(whole > 0, "the whole-clip load seats a voxel rung");
    assert!(
        whole * 3 < chunked * 2,
        "whole {whole}, by chunks {chunked}"
    );
}
