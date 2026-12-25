//! On the host: BigVGAN's polyphase upsampler interleaves its phases
//! (`lib/bigvgan.poem`'s `interleaved`): output frame `q · n + j` is phase
//! `j`'s frame `q`, each value moved whole, bit for bit, at bf16 and f32
//! alike, for two phases and three.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const CH: usize = 5;
const T: usize = 7;

fn program(n: usize, dt: &str) -> String {
    let phases: Vec<String> = (0..n)
        .map(|j| format!("arm.input(\"p{j}\", dtype.{dt}, \"voxel\", {CH}, rows = most(64))"))
        .collect();
    format!(
        r#"load("./lib/bigvgan.poem", "interleaved")

def forward(s, arm):
    g = arm.grid()
    y, yg = interleaved([{}], g)
    output("y", y, grid = yg)

def model():
    return program(struct(), forward)
"#,
        phases.join(", ")
    )
}

/// The library's files, and the program at `t.poem`.
fn source(text: String) -> Source {
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/lib");
    let mut files: Vec<(String, String)> = std::fs::read_dir(lib)
        .expect("the models' library")
        .map(|e| e.expect("a library entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "poem"))
        .map(|p| {
            let name = p
                .file_name()
                .expect("a name")
                .to_string_lossy()
                .into_owned();
            (
                format!("lib/{name}"),
                std::fs::read_to_string(&p).expect("a library file"),
            )
        })
        .collect();
    files.push(("t.poem".into(), text));
    Source::files(files).expect("the files")
}

/// A value of phase `j`, frame `t`, channel `c`: an integer in
/// `[-127, 127]` (exact in bf16), none repeated across the phases.
fn v(j: usize, t: usize, c: usize) -> f32 {
    let k = (j * T + t) * CH + c;
    ((k * 37) % 255) as f32 - 127.0
}

#[test]
fn phases_interleave_into_frames_every_value_moved_whole() {
    for dt in ["bf16", "f32"] {
        for n in [2usize, 3] {
            let trace = Program::open(&source(program(n, dt)), "t.poem")
                .and_then(|p| p.trace("interleave", Platform::Cuda, &Knobs::default()))
                .unwrap_or_else(|e| panic!("{e:#}"));
            let names: Vec<String> = (0..n).map(|j| format!("p{j}")).collect();
            let mut forward = Forward::new(trace, None, &|_: &str, _: usize| Vec::new())
                .expect("the host forward builds");
            let inputs = (0..n)
                .map(|j| {
                    let x = (0..T * CH).map(|i| v(j, i / CH, i % CH)).collect();
                    (names[j].as_str(), x)
                })
                .collect();
            let outs = forward
                .stream(&StreamStep {
                    lanes: vec![StreamLane {
                        word: 0,
                        rows: T,
                        clip: Some([T as u32, 1, 1]),
                    }],
                    inputs,
                    tokens: Vec::new(),
                })
                .expect("the step runs");
            let Values::F32(got) = &outs.iter().find(|o| o.name == "y").expect("a `y`").values
            else {
                panic!("`y` is a float output");
            };
            let want: Vec<f32> = (0..T * n * CH)
                .map(|i| {
                    let (frame, c) = (i / CH, i % CH);
                    v(frame % n, frame / n, c)
                })
                .collect();
            let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(got), bits(&want), "{n} phases at {dt}");
        }
    }
}
