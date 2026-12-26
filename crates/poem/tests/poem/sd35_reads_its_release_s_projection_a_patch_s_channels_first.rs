//! SD 3.5's release writes its final projection a patch's channels last:
//! row `(p * patch + q) * channels + c` is the latent's channel `c` at the
//! patch's cell `(p, q)` (diffusers' unpatchify, `nhwpqc -> nchpwq`). The
//! program's unpatchify takes a patch's channels first, cell `p * patch + q`
//! of channel `c` at row `c * patch² + p * patch + q`, and `read_patch_out`
//! (importers/sd35.poem) reads the release's rows into that order, the
//! weight's and the bias's alike: a probe's importer reads by it.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const CHANNELS: usize = 16;
const PATCH: usize = 2;
const DIM: usize = 4;

const ENTRY: &str = r#"
def forward(s, inputs):
    output("y", s.proj(s.embed(inputs.tokens())))

def model():
    return program(
    struct(embed = embed(8, 4), proj = linear(4, 64, bias = True)),
    forward,
)
"#;

/// The probe's importer, reading its projection as SD 3.5's does.
const IMPORTER: &str = r#"
load("./sd35.poem", "read_patch_out")
load("./lib/staged.poem", "via")

def read(reads, s):
    reads.read(s.embed, "embed.weight")
    read_patch_out(reads, s.proj, "proj_out", 16, 2)

def checkpoints(b, s, m):
    return [checkpoint("hf", recognizes = lambda ckpt: has("proj_out.weight"), extra = via(read))]
"#;

/// The probe beside the shipped models, and its importer beside SD 3.5's
/// and the staging and codec it loads, under `dir`: the source and the importer.
fn source(dir: &std::path::Path) -> (Source, std::path::PathBuf) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let importers = dir.join("importers");
    std::fs::create_dir_all(importers.join("lib")).unwrap();
    for file in [
        "sd35.poem",
        "lib/staged.poem",
        "lib/codec.poem",
        "lib/stored.poem",
    ] {
        std::fs::copy(root.join("importers").join(file), importers.join(file)).unwrap();
    }
    let importer = importers.join("probe.poem");
    std::fs::write(&importer, IMPORTER).unwrap();
    let mut files = poem::star::shared_files(&root.join("models")).expect("the models read");
    files.push(("probe.poem".to_string(), ENTRY.to_string()));
    (Source::files(files).expect("the files are held"), importer)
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

    let (source, importer) = source(dir.path());
    let program =
        Program::open_with_importer(&source, "probe.poem", &poem::Args::new(), &importer).unwrap();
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
