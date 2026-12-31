#![cfg(feature = "device")]
//! `x * scale + shift` of weights one row reads over and over, their widths no
//! whole vectors of 8 but one: under rows as wide and under wider ones, in rows
//! of whole vectors and in others, the device answers backend-cpu bit for bit.

use std::collections::BTreeMap;

use crate::common::bf16_bits;
use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::Trace;

/// A weight's width, and the row's that reads it.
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
const CLIP: [u32; 3] = [2, 3, 5];

/// The columns of every case's row.
fn width() -> usize {
    WIDTHS.iter().map(|(_, n)| n).sum()
}

fn bytes(v: &[f32], dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => (v.iter())
            .flat_map(|&x| bf16_bits(x).to_le_bytes())
            .collect(),
    }
}

/// Every case's row beside the others', out of one row of `x` cut into theirs.
fn program(dtype: Dtype) -> Program {
    let name = if dtype == Dtype::F32 { "f32" } else { "bf16" };
    let entry = format!(
        r#"
WIDTHS = [{}]

def line(w):
    return struct(scale = weight([w], dtype.{name}), shift = weight([w], dtype.{name}))

def forward(s, arm):
    g = arm.grid()
    rows = [n for _, n in WIDTHS]
    x = arm.input("x", "voxel", {}, dtype.{name}, default = {CLIP:?})
    ys = []
    for l, (w, n), x in zip(s.lines, WIDTHS, ops.gather.split_cols(x, rows)):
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
        width()
    );
    Program::open(
        &Source::files([("lines.poem", entry)]).expect("one file"),
        "lines.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// The lines traced, their planes, the clip they read and the host's rows of it.
struct Lines {
    trace: Trace,
    planes: BTreeMap<String, Vec<f32>>,
    x: Vec<f32>,
    want: Vec<f32>,
}

fn lines(dtype: Dtype) -> Lines {
    let trace = (program(dtype))
        .trace("lines", Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    // (small whole numbers, a column its own: every product and sum is exact)
    let planes: BTreeMap<String, Vec<f32>> = (trace.params.iter())
        .map(|p| {
            let n = p.shape.iter().product::<u64>() as usize;
            let scale = p.name.as_str().ends_with("scale");
            let v = (0..n)
                .map(|c| {
                    if scale {
                        1.0 + (c % 2) as f32
                    } else {
                        1.0 + c as f32
                    }
                })
                .collect();
            (p.name.to_string(), v)
        })
        .collect();
    let rows = CLIP.iter().product::<u32>() as usize;
    let x: Vec<f32> = (0..rows * width()).map(|i| (i % 7) as f32 - 3.0).collect();

    let word = trace.facts.word(&poem_ir::Request::new(1, false));
    let outs = Forward::new(trace.clone(), None, &|name: &str, _: usize| {
        planes[name].clone()
    })
    .expect("the host builds")
    .stream(&StreamStep {
        lanes: vec![StreamLane {
            word,
            rows,
            clip: Some(CLIP),
        }],
        inputs: vec![("x", x.clone())],
        tokens: Vec::new(),
    })
    .expect("the host steps");
    let Values::F32(want) = &outs.iter().find(|o| o.name == "y").expect("a `y`").values else {
        panic!("`y` is a float output")
    };

    let want = want.clone();
    Lines {
        trace,
        planes,
        x,
        want,
    }
}

/// The device's rows.
fn fired(dtype: Dtype, lines: &Lines) -> Vec<f32> {
    let Lines {
        trace, planes, x, ..
    } = lines;
    let trace = trace.clone();
    let word = trace.facts.word(&poem_ir::Request::new(1, false));
    let dir = std::env::temp_dir().join(format!("pie-lines-{dtype:?}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("lines.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    let leaf = if dtype == Dtype::F32 {
        ztensor::Leaf::F32
    } else {
        ztensor::Leaf::BF16
    };
    for (name, plane) in planes {
        writer
            .add(
                name.as_str(),
                vec![plane.len() as u64],
                leaf,
                &bytes(plane, dtype),
            )
            .expect("a plane is written");
    }
    writer.finish().expect("the container closes");
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("its own contract");
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(CLIP.iter().product(), 1)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(1, 16), 64, 1)
    })
    .unwrap_or_else(|e| panic!("the lines load: {e}"));
    shell.open(0).expect("slot 0 opens");
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word,
            tokens: &[0],
        })
    }];
    let payload = bytes(x, dtype);
    let clips = [Clips {
        lane: 0,
        clips: std::slice::from_ref(&CLIP),
        payload: &payload,
        input: 0,
    }];
    let got = shell.fire_voxels(&lanes, &clips).expect("the lines fire");
    let _ = std::fs::remove_dir_all(&dir);
    got[0].0.clone()
}

#[test]
fn a_weight_of_no_whole_vectors_is_read_across_each_row() {
    // (the host's rows first: they need no device)
    let [bf16, f32] = [Dtype::Bf16, Dtype::F32].map(|dtype| (dtype, lines(dtype)));
    if !crate::common::require_device() {
        return;
    }
    let mut wrong = Vec::new();
    for (dtype, lines) in [bf16, f32] {
        let (got, want) = (fired(dtype, &lines), &lines.want);
        assert_eq!(got.len(), want.len(), "{dtype:?}: how many values");
        let mut from = 0;
        for (w, n) in WIDTHS {
            let apart: Vec<usize> = (0..n)
                .filter(|c| {
                    (from + c..got.len())
                        .step_by(width())
                        .any(|i| got[i].to_bits() != want[i].to_bits())
                })
                .collect();
            if !apart.is_empty() {
                wrong.push(format!("{dtype:?}, {w} under {n}: columns {apart:?}"));
            }
            from += n;
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
