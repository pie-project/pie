//! LTX-2.5's diffusion decoder runs what reads each cell alone over a part of
//! a clip's cells at a time (`by_parts`): each cell lands where it stood, its
//! columns together, as it does over the clip whole.

use std::path::Path;

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Platform, Request};

/// Each cell's columns, last to first.
const TURNED: &str = r#"
load("./ltx2.poem", "by_parts")

def forward(s, inputs):
    x, grid = inputs.input("x", "voxel", 4, dtype.f32), inputs.grid()
    turned = lambda x: ops.gather.concat_cols(list(reversed(ops.gather.split_cols(x, [1, 1, 1, 1]))))
    output("y", by_parts(turned, x, grid, [1, 2, 4]), grid = grid)

def model():
    return program(struct(), forward)
"#;

const CLIPS: [[u32; 3]; 2] = [[3, 4, 8], [2, 6, 4]];

#[test]
fn ltx2_s_cells_read_in_parts_answer_what_they_do_whole() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push(("turned.poem".into(), TURNED.into()));
    let source = Source::files(files).expect("the files are held");
    let trace = Program::open(&source, "turned.poem")
        .and_then(|p| p.trace("turned", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let rows = CLIPS.map(|clip| clip.iter().product::<u32>() as usize);
    let x: Vec<f32> = (0..rows.iter().sum::<usize>() * 4)
        .map(|at| at as f32)
        .collect();
    let lanes = (CLIPS.iter().zip(rows))
        .map(|(clip, rows)| StreamLane {
            word: trace.facts.word(&Request::new(rows as u32, false)),
            rows,
            clip: Some(*clip),
        })
        .collect();
    let mut forward = Forward::new(trace, None, &|_: &str, _: usize| Vec::new())
        .expect("the host forward builds");
    let outs = forward
        .stream(&StreamStep {
            lanes,
            inputs: vec![("x", x.clone())],
            tokens: vec![],
        })
        .expect("the fire runs");
    let Values::F32(got) = &outs[0].values else {
        panic!("a float output");
    };
    let want: Vec<f32> = (x.chunks(4))
        .flat_map(|cell| cell.iter().rev().copied())
        .collect();
    assert_eq!(*got, want);
}
