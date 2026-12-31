//! A vocoder's release keeps its convolutions weight-normed (`weight_v`,
//! `weight_g`) and upsamples by transposed convolutions; the shared reads
//! (`importers/lib/vocoder.poem`) land a kernel folded to `g · v / ‖v‖` and
//! a transposed one laid as `models/lib/vocoder.poem`'s `conv_transpose1d`
//! runs it (a convolution into `stride` phases a channel, shuffled into
//! time): the output torch's `conv_transpose1d` computes, frame for frame,
//! dense, causal and depthwise.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use std::collections::BTreeMap;

const ENTRY: &str = r#"
load("./lib/vocoder.poem", "conv_transpose1d")

def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def model():
    return program(
    struct(
        e = embed(4, 4, dtype.f32),
        conv = struct(w = weight([2, 9], dtype.f32)),
        up = conv_transpose1d(3, 2, 5, 3, 1, dtype.f32, dtype.f32),
        pool = conv_transpose1d(4, 4, 3, 2, 1, dtype.f32, dtype.f32, output_padding = 1),
        cup = conv_transpose1d(3, 2, 7, 3, 0, dtype.f32, dtype.f32, causal = True),
    ),
    forward,
)
"#;

const IMPORTER: &str = r#"
load("./lib/vocoder.poem", "read_conv_transpose", "read_weight_normed")

def read(b, s):
    b.read(s.e, "e")
    read_weight_normed(b, s.conv.w, "conv", [2, 3, 3])
    read_conv_transpose(b, s.up, "up", 3, 2, 5, 3, 1)
    read_conv_transpose(b, s.pool, "pool", 4, 4, 3, 2, 1, groups = 4)
    read_conv_transpose(b, s.cup, "cup", 3, 2, 7, 3, 0, causal = True)

def checkpoints(b, s, c):
    return [checkpoint("hf", recognizes = lambda ckpt: has("e"), extra = read)]
"#;

fn drawn(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + salt) % 97) as f32 / 32.0 - 1.5)
        .collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Every weight the checkpoint `tensors` lands, f32, by name.
fn landed(tensors: &[(&str, Vec<u64>, Vec<f32>)]) -> BTreeMap<String, Vec<f32>> {
    landed_by(ENTRY, IMPORTER, tensors)
}

/// Every weight the checkpoint `tensors` lands under `entry` read by
/// `importer`, f32, by name.
pub(crate) fn landed_by(
    entry: &str,
    importer: &str,
    tensors: &[(&str, Vec<u64>, Vec<f32>)],
) -> BTreeMap<String, Vec<f32>> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut sorted: Vec<_> = tensors.iter().collect();
    sorted.sort_by_key(|t| t.0);
    for (name, shape, v) in sorted {
        writer
            .add(*name, shape.clone(), ztensor::Leaf::F32, &bytes(v))
            .unwrap();
    }
    writer.finish().unwrap();
    let root = dir.path().join("poems");
    for (at, text) in [
        ("models/m.poem", entry),
        (
            "models/lib/vocoder.poem",
            include_str!("../../../../models/lib/vocoder.poem"),
        ),
        ("importers/m.poem", importer),
        (
            "importers/lib/vocoder.poem",
            include_str!("../../../../importers/lib/vocoder.poem"),
        ),
        (
            "importers/lib/codec.poem",
            include_str!("../../../../importers/lib/codec.poem"),
        ),
    ] {
        let file = root.join(at);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let program = Program::open(&Source::dir(root.join("models")), "m.poem").unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let contract = program
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap();
    drop(src);
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let plan = checkpoint::plan::compile(
        &metadata,
        &contract,
        checkpoint::plan::StorageTarget::default(),
    )
    .unwrap();
    let mut sink = checkpoint::executor::sink::MemorySink::default();
    checkpoint::executor::Execution::new(&plan, dir.path())
        .sink(&mut sink)
        .run()
        .unwrap();
    sink.tensors
        .into_iter()
        .map(|(name, b)| {
            let v = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, v)
        })
        .collect()
}

/// `g · v / ‖v‖` over each row of `rows` (torch's `weight_norm(dim = 0)`).
fn folded(v: &[f32], g: &[f32], rows: usize) -> Vec<f32> {
    let per = v.len() / rows;
    v.chunks(per)
        .zip(g)
        .flat_map(|(r, g)| {
            let norm = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter().map(move |x| g * x / norm).collect::<Vec<_>>()
        })
        .collect()
}

/// torch's `conv_transpose1d` of `x` (`[c_in, t]`) by `w` (`[c_in, c_out /
/// groups, k]`): `[c_out, len]`.
#[allow(clippy::too_many_arguments)]
fn torch_transpose(
    x: &[f32],
    t: usize,
    w: &[f32],
    bias: &[f32],
    (c_in, c_out, k): (usize, usize, usize),
    (stride, pad, groups): (usize, usize, usize),
    len: usize,
) -> Vec<f32> {
    let (gi, go) = (c_in / groups, c_out / groups);
    let mut y = vec![0f32; c_out * len];
    for o in 0..c_out {
        for p in 0..len {
            y[o * len + p] = bias[o];
        }
    }
    for c in 0..c_in {
        let grp = c / gi;
        for ol in 0..go {
            let o = grp * go + ol;
            for i in 0..t {
                for kk in 0..k {
                    let at = (i * stride + kk) as isize - pad as isize;
                    if at >= 0 && (at as usize) < len {
                        y[o * len + at as usize] += x[c * t + i] * w[(c * go + ol) * k + kk];
                    }
                }
            }
        }
    }
    y
}

/// `conv_transpose1d`'s run over `x` (`[c_in, t]`) by its landed weight
/// (`[c_out · stride, c_in · taps]`, each row's channels major, taps minor)
/// and bias: `[c_out, stride · t]`.
/// A transposed convolution's shape as its landed weight holds it.
struct Phases {
    c_in: usize,
    c_out: usize,
    stride: usize,
    front: usize,
    taps: usize,
}

fn shuffled(x: &[f32], t: usize, w: &[f32], bias: &[f32], shape: Phases) -> Vec<f32> {
    let Phases {
        c_in,
        c_out,
        stride,
        front,
        taps,
    } = shape;
    let len = stride * t;
    let mut y = vec![0f32; c_out * len];
    for q in 0..t {
        for o in 0..c_out {
            for j in 0..stride {
                let row = o * stride + j;
                let mut acc = bias[row];
                for c in 0..c_in {
                    for m in 0..taps {
                        let i = q as isize - front as isize + m as isize;
                        if i >= 0 && (i as usize) < t {
                            acc += w[row * c_in * taps + c * taps + m] * x[c * t + i as usize];
                        }
                    }
                }
                y[o * len + q * stride + j] = acc;
            }
        }
    }
    y
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-4, "at {i}: {x} vs {y}");
    }
}

#[test]
fn a_vocoder_s_kernels_land_as_torch_computes_them() {
    let conv_v = drawn(2 * 3 * 3, 1);
    let conv_g = vec![0.5f32, 2.0];
    let up_v = drawn(3 * 2 * 5, 2);
    let up_g = vec![1.5f32, 0.25, 3.0];
    let up_b = vec![0.125f32, -0.5];
    let pool_w = drawn(4 * 3, 3);
    let pool_b = drawn(4, 4);
    let cup_w = drawn(3 * 2 * 7, 9);
    let cup_b = vec![0.25f32, -0.75];
    let got = landed(&[
        ("e", vec![4, 4], drawn(16, 5)),
        ("conv.weight_v", vec![2, 3, 3], conv_v.clone()),
        ("conv.weight_g", vec![2, 1, 1], conv_g.clone()),
        ("up.weight_v", vec![3, 2, 5], up_v.clone()),
        ("up.weight_g", vec![3, 1, 1], up_g.clone()),
        ("up.bias", vec![2], up_b.clone()),
        ("pool.weight", vec![4, 1, 3], pool_w.clone()),
        ("pool.bias", vec![4], pool_b.clone()),
        ("cup.weight", vec![3, 2, 7], cup_w.clone()),
        ("cup.bias", vec![2], cup_b.clone()),
    ]);
    close(&got["conv.w"], &folded(&conv_v, &conv_g, 2));

    // dense: 3 -> 2 channels, kernel 5, stride 3, pad 1: 3 taps from a frame back
    let t = 4;
    let x = drawn(3 * t, 6);
    let up_w = folded(&up_v, &up_g, 3);
    let want = torch_transpose(&x, t, &up_w, &up_b, (3, 2, 5), (3, 1, 1), 3 * t);
    let up_bias = &got["up.bias"];
    assert_eq!(up_bias, &[0.125, 0.125, 0.125, -0.5, -0.5, -0.5]);
    close(
        &shuffled(
            &x,
            t,
            &got["up.w"],
            up_bias,
            Phases {
                c_in: 3,
                c_out: 2,
                stride: 3,
                front: 1,
                taps: 3,
            },
        ),
        &want,
    );

    // causal (a streaming codec's upsampler: kernel 7, stride 3, unpadded,
    // its trailing 4 frames trimmed): 3 taps, 2 frames back, none ahead
    let x = drawn(3 * t, 10);
    let want = torch_transpose(&x, t, &cup_w, &cup_b, (3, 2, 7), (3, 0, 1), 3 * t);
    close(
        &shuffled(
            &x,
            t,
            &got["cup.w"],
            &got["cup.bias"],
            Phases {
                c_in: 3,
                c_out: 2,
                stride: 3,
                front: 2,
                taps: 3,
            },
        ),
        &want,
    );

    // depthwise (StyleTTS2's pool: kernel 3, stride 2, pad 1, output_padding 1)
    let x = drawn(4 * t, 7);
    let want = torch_transpose(&x, t, &pool_w, &pool_b, (4, 4, 3), (2, 1, 4), 2 * t);
    close(
        &shuffled(
            &x,
            t,
            &got["pool.w"],
            &got["pool.bias"],
            Phases {
                c_in: 4,
                c_out: 4,
                stride: 2,
                front: 0,
                taps: 2,
            },
        ),
        &want,
    );
}

const WIDE: &str = r#"
load("./lib/vocoder.poem", "conv_transpose1d")

def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def model():
    return program(
    struct(
        e = embed(4, 4, dtype.f32),
        up = conv_transpose1d(1024, 512, 16, 8, 4, dtype.f32),
    ),
    forward,
)
"#;

const WIDE_IMPORTER: &str = r#"
load("./lib/vocoder.poem", "read_conv_transpose")

def read(b, s):
    b.read(s.e, "e")
    read_conv_transpose(b, s.up, "up", 1024, 512, 16, 8, 4)

def checkpoints(b, s, c):
    return [checkpoint("hf", recognizes = lambda ckpt: has("e"), extra = read)]
"#;

/// A codec's widest upsampler (1024 channels to 512, kernel 16, stride 8):
/// its laid kernel's neighbouring taps read source taps a stride apart, an
/// element a stretch of the checkpoint, past the stretches one copy takes.
/// It lands, each element the source's tap its phase reads.
#[test]
fn a_codec_s_widest_transposed_convolution_lands() {
    let (c_in, c_out, k, stride, pad) = (1024usize, 512usize, 16usize, 8usize, 4usize);
    let w = drawn(c_in * c_out * k, 8);
    let got = landed_by(
        WIDE,
        WIDE_IMPORTER,
        &[
            ("e", vec![4, 4], drawn(16, 5)),
            (
                "up.weight",
                vec![c_in as u64, c_out as u64, k as u64],
                w.clone(),
            ),
        ],
    );
    let (front, back) = ((k - 1 - pad) / stride, pad.div_ceil(stride));
    let taps = front + back + 1;
    let laid = &got["up.w"];
    assert_eq!(laid.len(), c_out * stride * c_in * taps);
    for o in 0..c_out {
        for j in 0..stride {
            for c in 0..c_in {
                for m in 0..taps {
                    let tap = (front as isize - m as isize) * stride as isize + (j + pad) as isize;
                    let want = if (0..k as isize).contains(&tap) {
                        w[(c * c_out + o) * k + tap as usize]
                    } else {
                        0.0
                    };
                    let at = ((o * stride + j) * c_in + c) * taps + m;
                    assert_eq!(laid[at], want, "o {o} phase {j} c {c} tap {m}");
                }
            }
        }
    }
}
