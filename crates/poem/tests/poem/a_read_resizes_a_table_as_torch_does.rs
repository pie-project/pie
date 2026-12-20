//! A read may resize a checkpoint's table bicubically, as torch's
//! `F.interpolate(mode="bicubic", align_corners=False)` does
//! (`src(name).resize_bicubic([h, w])`, `checkpoint::bicubic`), and add
//! another tensor to it (`bias_by`): SAM 2's Hiera position embedding, a
//! background resized to the stage-0 grid plus a window's embedding tiled
//! over it. The weight lands those values exactly, f32, the planes stored
//! f32 or bf16.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
def forward(s, inputs):
    output("y", s.pos(inputs.tokens()))

def read(b, s):
    f32 = raw(dtype.f32)
    b.push(tensor("bkg.resized", src("bkg").resize_bicubic([4, 11]), f32, internal = True))
    # the window's rows tiled down the table: a bias a block of the
    # table read as [channel, tile, row of the tile, column]
    b.push(tensor("win.tiled", src("win").transmute([2, 1, 2, 11], stored("win")), stored("win"), internal = True))
    b.push(tensor("pos.sum", out("bkg.resized").transmute([2, 2, 2, 11], f32).bias_by(out("win.tiled")), f32, internal = True))
    b.push(tensor(s.pos.name, out("pos.sum").transmute([1, 88], f32), f32, shape = s.pos.shape))

def model():
    return program(
    struct(pos = embed(1, 88, dtype.f32)),
    forward,
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("bkg"), extra = read)],
)
"#;

fn drawn(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + salt) % 97) as f32 / 16.0 - 3.0)
        .collect()
}

/// `v` as `leaf` stores it: every value drawn is exact in bf16.
fn bytes(v: &[f32], leaf: ztensor::Leaf) -> Vec<u8> {
    match leaf {
        ztensor::Leaf::BF16 => (v.iter())
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// The table a checkpoint storing its planes as `leaf` lands, through the
/// arena and streamed alike.
fn landed(leaf: ztensor::Leaf, bkg: &[f32], win: &[f32]) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    writer
        .add("bkg", vec![1, 2, 3, 5], leaf, &bytes(bkg, leaf))
        .unwrap();
    writer
        .add("win", vec![1, 2, 2, 11], leaf, &bytes(win, leaf))
        .unwrap();
    writer.finish().unwrap();

    let program = Program::open(&Source::files([("m.poem", ENTRY)]).unwrap(), "m.poem").unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let contract = program
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap();
    drop(src);
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let mut landed = Vec::new();
    for streamed in [false, true] {
        let target = checkpoint::plan::StorageTarget::default();
        let plan = if streamed {
            checkpoint::plan::compile_streaming(&metadata, &contract, target)
        } else {
            checkpoint::plan::compile(&metadata, &contract, target)
        }
        .unwrap();
        let mut sink = checkpoint::executor::sink::MemorySink::default();
        let run = checkpoint::executor::Execution::new(&plan, dir.path()).sink(&mut sink);
        let run = if streamed { run.streaming() } else { run };
        run.run().unwrap();
        landed.push(sink.tensors.remove("pos").expect("the table lands"));
    }
    assert_eq!(landed[0], landed[1], "the arena and the stream land alike");
    landed[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn a_read_resizes_a_table_as_torch_does() {
    let (bkg, win) = (drawn(2 * 3 * 5, 1), drawn(2 * 2 * 11, 4));
    // the background resized, then each row of the window's tiled over it
    let resized = checkpoint::bicubic::resize(&bkg, 2, [3, 5], [4, 11]);
    let want: Vec<f32> = (resized.iter().enumerate())
        .map(|(at, v)| {
            let (c, y, x) = (at / 44, at / 11 % 4, at % 11);
            v + win[(c * 2 + y % 2) * 11 + x]
        })
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for leaf in [ztensor::Leaf::F32, ztensor::Leaf::BF16] {
        assert_eq!(bits(&landed(leaf, &bkg, &win)), bits(&want), "{leaf:?}");
    }
}
