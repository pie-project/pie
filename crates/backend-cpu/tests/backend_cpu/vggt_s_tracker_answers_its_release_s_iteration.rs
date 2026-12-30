//! One iteration of VGGT's point tracker answers its release's, written out
//! here from the release's text (`base_track_predictor.py`, `blocks.py`,
//! `modules.py`): the correlation's MLP reaches the transformer, whose tokens
//! are the points and, beside them, the virtual tracks; a block attends each
//! track over the frames, then each frame's virtual tracks its points,
//! themselves, and its points them, every block's first residual the row its
//! first norm normed; the tokens it began from are added before the last
//! norm; and the features move by what the transformer returns.
//!
//! The miniature runs its `track` reading on the host at seeded weights, two
//! scenes of different frames and points a fire.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::Knobs;
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const FEATURES: usize = 8;
const DIM: usize = 16;
const HEADS: usize = 2;
const LAYERS: usize = 2;
const CORR: usize = 10;
const TOKEN: usize = 22;
const FLOW: usize = TOKEN - 2 * FEATURES;
const VIRTUAL: usize = 3;
const EPS: f32 = 1e-5;
/// Each scene's frames and points.
const SCENES: [[usize; 2]; 2] = [[2, 3], [3, 2]];

type Rows = Vec<Vec<f32>>;

fn trace() -> Trace {
    let source =
        poem_compiler::testing::sized_source("vggt.poem").expect("the tests hold a VGGT miniature");
    let program = poem_compiler::catalog::open_spelled(&source, "vggt(size=mini)")
        .expect("the miniature's entry opens");
    let knobs = Knobs {
        compute: Some(Dtype::F32),
        ..Default::default()
    };
    program
        .trace("vggt_mini", Platform::Cuda, &knobs)
        .expect("the miniature traces")
}

fn hash(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Value `k` of `name`'s, in `[-1, 1)`.
fn noise(name: &str, k: usize) -> f32 {
    let mut x = hash(name) ^ (k as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 29;
    (x % 2001) as f32 / 1000.0 - 1.0
}

/// Weights seeded by their names, the biases small: large ones drown what
/// tells a row's keys apart, and with it which of them it reads.
fn plane(name: &str, count: usize) -> Vec<f32> {
    let by = if name.ends_with(".bias") { 0.1 } else { 1.0 };
    (0..count).map(|k| bf16(by * noise(name, k))).collect()
}

fn drawn(name: &str, rows: usize, width: usize) -> Rows {
    (plane(name, rows * width).chunks(width))
        .map(<[f32]>::to_vec)
        .collect()
}

fn linear(name: &str, x: &Rows, out: usize) -> Rows {
    let inner = x[0].len();
    let w = plane(&format!("tracker.{name}.w"), out * inner);
    let bias = plane(&format!("tracker.{name}.bias"), out);
    (x.iter())
        .map(|x| {
            (w.chunks(inner).zip(&bias))
                .map(|(w, b)| w.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b)
                .collect()
        })
        .collect()
}

fn norm(name: &str, x: &Rows) -> Rows {
    let width = x[0].len();
    let w = plane(&format!("tracker.{name}.w"), width);
    let bias = plane(&format!("tracker.{name}.bias"), width);
    (x.iter())
        .map(|x| {
            let mean = x.iter().sum::<f32>() / width as f32;
            let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / width as f32;
            (x.iter().zip(w.iter().zip(&bias)))
                .map(|(x, (w, b))| (x - mean) / (var + EPS).sqrt() * w + b)
                .collect()
        })
        .collect()
}

/// `x / 2 * (1 + erf(x / sqrt 2))`, the error function by its series.
fn gelu(x: &Rows) -> Rows {
    let erf = |x: f64| {
        if x.abs() > 5.0 {
            return x.signum();
        }
        let (mut term, mut sum) = (x, x);
        for n in 1..200 {
            term *= -x * x / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    };
    let one = |x: f32| {
        let x = f64::from(x);
        (x / 2.0 * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
    };
    (x.iter())
        .map(|x| x.iter().map(|&x| one(x)).collect())
        .collect()
}

fn add(a: &Rows, b: &Rows) -> Rows {
    (a.iter().zip(b))
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
        .collect()
}

/// Torch's multi-head attention of `q` over `kv`, all of them.
fn attention(q: &Rows, k: &Rows, v: &Rows) -> Rows {
    let head = DIM / HEADS;
    (q.iter())
        .map(|q| {
            let mut out = Vec::with_capacity(DIM);
            for h in 0..HEADS {
                let at = h * head..(h + 1) * head;
                let score: Vec<f32> = (k.iter())
                    .map(|k| {
                        let dot: f32 = (q[at.clone()].iter().zip(&k[at.clone()]))
                            .map(|(q, k)| q * k)
                            .sum();
                        dot / (head as f32).sqrt()
                    })
                    .collect();
                let top = score.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = score.iter().map(|s| (s - top).exp()).sum();
                out.extend(at.map(|c| {
                    (score.iter().zip(v))
                        .map(|(s, v)| (s - top).exp() / sum * v[c])
                        .sum::<f32>()
                }));
            }
            out
        })
        .collect()
}

fn mlp(name: &str, x: &Rows) -> Rows {
    let h = linear(
        &format!("{name}.fc1"),
        &norm(&format!("{name}.norm2"), x),
        4 * DIM,
    );
    add(x, &linear(&format!("{name}.fc2"), &gelu(&h), DIM))
}

/// `AttnBlock` over one sequence.
fn attend(name: &str, x: &Rows) -> Rows {
    let x = norm(&format!("{name}.norm1"), x);
    let qkv = linear(&format!("{name}.qkv"), &x, 3 * DIM);
    let part = |p: usize| -> Rows { qkv.iter().map(|r| r[p * DIM..][..DIM].to_vec()).collect() };
    let o = attention(&part(0), &part(1), &part(2));
    mlp(name, &add(&x, &linear(&format!("{name}.out"), &o, DIM)))
}

/// `CrossAttnBlock` of one sequence over another.
fn read(name: &str, x: &Rows, context: &Rows) -> Rows {
    let x = norm(&format!("{name}.norm1"), x);
    let context = norm(&format!("{name}.norm_ctx"), context);
    let kv = linear(&format!("{name}.kv"), &context, 2 * DIM);
    let part = |p: usize| -> Rows { kv.iter().map(|r| r[p * DIM..][..DIM].to_vec()).collect() };
    let q = linear(&format!("{name}.q"), &x, DIM);
    let o = attention(&q, &part(0), &part(1));
    mlp(name, &add(&x, &linear(&format!("{name}.out"), &o, DIM)))
}

/// What a scene's points are given, a row a frame and point.
struct Scene {
    flow: Rows,
    corr: Rows,
    features: Rows,
    place: Rows,
}

impl Scene {
    fn drawn(at: usize) -> Scene {
        let [frames, points] = SCENES[at];
        let rows = |what: &str, width| drawn(&format!("{what} {at}"), frames * points, width);
        Scene {
            flow: rows("flow", FLOW),
            corr: rows("corr", CORR),
            features: rows("features", FEATURES),
            place: rows("place", TOKEN),
        }
    }

    /// The release's iteration: each row's move, new features, visibility
    /// and confidence, a virtual track's read out as a point's of no features
    /// would be (the release drops them there).
    fn iterated(&self, [frames, points]: [usize; 2]) -> Rows {
        let corr = linear("corr_fc1", &self.corr, DIM);
        let corr = linear("corr_fc2", &gelu(&corr), FEATURES);
        let later = plane("tracker.query_ref_token", 2 * TOKEN);
        let tokens: Rows = (0..frames * points)
            .map(|r| {
                let row = [&self.flow[r][..], &corr[r], &self.features[r]].concat();
                let kind = &later[usize::from(r >= points) * TOKEN..][..TOKEN];
                (row.iter().zip(&self.place[r]).zip(kind))
                    .map(|((x, place), kind)| x + place + kind)
                    .collect()
            })
            .collect();
        let first = linear("input_transform", &norm("input_norm", &tokens), DIM);

        // `[track][frame]`, the virtual tracks after the points.
        let table = plane("tracker.virtual_tracks", VIRTUAL * DIM);
        let mut tracks: Vec<Rows> = (0..points)
            .map(|p| (0..frames).map(|f| first[f * points + p].clone()).collect())
            .chain((0..VIRTUAL).map(|v| vec![table[v * DIM..][..DIM].to_vec(); frames]))
            .collect();
        for l in 0..LAYERS {
            for track in &mut tracks {
                *track = attend(&format!("time_blocks.{l}"), track);
            }
            for f in 0..frames {
                let of = |from: usize, to: usize| -> Rows {
                    tracks[from..to].iter().map(|t| t[f].clone()).collect()
                };
                let (point, unseen) = (of(0, points), of(points, points + VIRTUAL));
                let unseen = read(&format!("v2p_blocks.{l}"), &unseen, &point);
                let unseen = attend(&format!("sv_blocks.{l}"), &unseen);
                let point = read(&format!("p2v_blocks.{l}"), &point, &unseen);
                for (t, row) in point.into_iter().chain(unseen).enumerate() {
                    tracks[t][f] = row;
                }
            }
        }
        let tokens = frames * tracks.len();
        let row = |r: usize| (r / tracks.len(), r % tracks.len());
        let last: Rows = (0..tokens)
            .map(|r| {
                let (f, t) = row(r);
                let first = match t.checked_sub(points) {
                    None => &first[f * points + t],
                    Some(v) => &table[v * DIM..][..DIM],
                };
                tracks[t][f]
                    .iter()
                    .zip(first)
                    .map(|(x, first)| x + first)
                    .collect()
            })
            .collect();
        let had: Rows = (0..tokens)
            .map(|r| match row(r) {
                (f, t) if t < points => self.features[f * points + t].clone(),
                _ => vec![0.0; FEATURES],
            })
            .collect();
        let moved = linear("flow_head", &norm("output_norm", &last), 2 + FEATURES);
        let update: Rows = moved.iter().map(|r| r[2..].to_vec()).collect();
        let update = gelu(&linear(
            "ffeat_updater",
            &norm("ffeat_norm", &update),
            FEATURES,
        ));
        let features = add(&update, &had);
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let (seen, sure) = (
            linear("vis_pred", &features, 1),
            linear("conf_pred", &features, 1),
        );
        (0..tokens)
            .map(|r| {
                [
                    &moved[r][..2],
                    &features[r],
                    &[sigmoid(seen[r][0]), sigmoid(sure[r][0])],
                ]
                .concat()
            })
            .collect()
    }
}

#[test]
fn vggt_s_tracker_answers_its_release_s_iteration() {
    let trace = trace();
    let scenes = [Scene::drawn(0), Scene::drawn(1)];
    // A clip a scene: a row a frame, its points then the virtual tracks.
    let (mut lanes, mut given) = (Vec::new(), [const { Vec::new() }; 6]);
    for (scene, [frames, points]) in scenes.iter().zip(SCENES) {
        let tracks = points + VIRTUAL;
        let request = Request::new((frames * tracks) as u32, false);
        lanes.push(StreamLane {
            word: trace.facts.word(&request.switched("reading", "track")),
            rows: frames * tracks,
            clip: Some([1, frames as u32, tracks as u32]),
        });
        for (f, t) in (0..frames).flat_map(|f| (0..tracks).map(move |t| (f, t))) {
            let drawn = [&scene.flow, &scene.corr, &scene.features, &scene.place];
            for (given, rows) in given.iter_mut().zip(drawn) {
                match t < points {
                    true => given.extend_from_slice(&rows[f * points + t]),
                    false => given.extend(vec![0.0; rows[0].len()]),
                }
            }
            given[4].push(f32::from(u8::from(f > 0)));
            given[5].push((t + 1).saturating_sub(points) as f32);
        }
    }
    let step = StreamStep {
        lanes,
        inputs: [
            "flow",
            "correlation",
            "features",
            "place",
            "later",
            "virtual",
        ]
        .into_iter()
        .zip(given)
        .collect(),
        tokens: Vec::new(),
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the miniature loads");
    let outs = forward.stream(&step).expect("the tracker runs");
    let got = match outs.iter().find(|o| o.name == "moved") {
        Some(Output {
            values: Values::F32(v),
            width,
            ..
        }) => {
            assert_eq!(*width, 2 + FEATURES + 2);
            v
        }
        _ => panic!("the tracker reads out no tracks"),
    };
    let want: Vec<f32> = (scenes.iter().zip(SCENES))
        .flat_map(|(scene, frames)| scene.iterated(frames).concat())
        .collect();
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().chain(&want).all(|x| x.is_finite()),
        "a value is no number"
    );
    let off = (got.iter().zip(&want)).fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
    let most = want.iter().fold(0f32, |most, x| most.max(x.abs()));
    assert!(
        off <= 0.02 * most,
        "{off} off its release's, of values to {most}"
    );
}
