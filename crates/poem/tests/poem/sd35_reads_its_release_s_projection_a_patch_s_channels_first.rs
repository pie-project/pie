//! SD 3.5's release writes its final projection a patch's channels last:
//! row `(p * patch + q) * channels + c` is the latent's channel `c` at the
//! patch's cell `(p, q)` (diffusers' unpatchify, `nhwpqc -> nchpwq`). The
//! program's unpatchify takes a patch's channels first, cell `p * patch + q`
//! of channel `c` at row `c * patch² + p * patch + q`, and `read_patch_out`
//! (models/lib/sd35.poem) reads the release's rows into that order, the
//! weight's and the bias's alike.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const CHANNELS: usize = 16;
const PATCH: usize = 2;
const DIM: usize = 4;

const ENTRY: &str = r#"
load("./lib/sd35.poem", "read_patch_out")
load("./lib/staged.poem", "via")

def forward(s, inputs):
    output("y", s.proj(s.embed(inputs.tokens())))

def read(reads, s):
    reads.read(s.embed, "embed.weight")
    read_patch_out(reads, s.proj, "proj_out", 16, 2)

MODEL = model(
    struct(embed = embed(8, 4), proj = linear(4, 64, bias = True)),
    forward,
    checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("proj_out.weight"), extra = via(read))],
)
"#;

/// The entry beside every file of models/lib, which it loads from.
fn source() -> Source {
    let lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/lib");
    let mut files = vec![("probe.poem".to_string(), ENTRY.to_string())];
    for f in std::fs::read_dir(&lib).expect("models/lib is listed") {
        let path = f.expect("a lib file").path();
        if path.extension().is_some_and(|e| e == "poem") {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            files.push((
                format!("lib/{name}"),
                std::fs::read_to_string(&path).expect("a lib file is read"),
            ));
        }
    }
    Source::files(files).expect("the files are held")
}

/// `v` stored bf16: every value written is a small whole number, exact.
fn bf16(v: &[f32]) -> Vec<u8> {
    (v.iter())
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// Each tensor the release's checkpoint lands, by name: its values.
fn landed() -> std::collections::BTreeMap<String, Vec<f32>> {
    let rows = PATCH * PATCH * CHANNELS;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    writer
        .add(
            "embed.weight",
            vec![8, DIM as u64],
            ztensor::Leaf::BF16,
            &bf16(&[0.0; 8 * DIM]),
        )
        .unwrap();
    // Each release row holds its own index: in the bias, and at the head
    // of the weight's row.
    let index: Vec<f32> = (0..rows).map(|r| r as f32).collect();
    writer
        .add(
            "proj_out.bias",
            vec![rows as u64],
            ztensor::Leaf::BF16,
            &bf16(&index),
        )
        .unwrap();
    let weight: Vec<f32> = (0..rows * DIM)
        .map(|i| if i % DIM == 0 { (i / DIM) as f32 } else { 0.0 })
        .collect();
    writer
        .add(
            "proj_out.weight",
            vec![rows as u64, DIM as u64],
            ztensor::Leaf::BF16,
            &bf16(&weight),
        )
        .unwrap();
    writer.finish().unwrap();

    let program = Program::open(&source(), "probe.poem").unwrap();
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
    (sink.tensors.into_iter())
        .map(|(name, bytes)| {
            let values = (bytes.as_chunks::<2>().0.iter())
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect();
            (name, values)
        })
        .collect()
}

#[test]
fn a_patch_s_channels_land_first() {
    let landed = landed();
    let cells = PATCH * PATCH;
    // The program's row `c * cells + cell` holds the release's row
    // `cell * channels + c`.
    let want: Vec<f32> = (0..cells * CHANNELS)
        .map(|row| ((row % cells) * CHANNELS + row / cells) as f32)
        .collect();
    assert_eq!(landed["proj.bias"], want);
    let heads: Vec<f32> = landed["proj.w"].iter().step_by(DIM).copied().collect();
    assert_eq!(heads, want);
}
