//! A program whose import names the files of a release it reads
//! (`b.read_files([...])`) serves that release as it imports it: those files
//! alone, though another beside them names its tensors alike.
//!
//! Its own binary, not a module of `tests/runtime`: it serves the process's
//! one program, which no other test may see.

use std::path::Path;

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    b.read_files(["model.safetensors"])
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

def model():
    return program(struct(embed = embed(64, 16), head = linear(16, 64)), forward, checkpoints = checkpoints)
"#;

/// A safetensors file of `names`, each a `[64, 16]` bf16 of zeros.
fn safetensors(path: &Path, names: &[&str]) {
    let bytes = 64 * 16 * 2;
    let entries: Vec<String> = (names.iter().enumerate())
        .map(|(i, name)| {
            format!(
                r#""{name}":{{"dtype":"BF16","shape":[64,16],"data_offsets":[{},{}]}}"#,
                i * bytes,
                (i + 1) * bytes
            )
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend(std::iter::repeat_n(0u8, names.len() * bytes));
    std::fs::write(path, file).unwrap();
}

#[test]
fn a_program_serves_the_files_its_import_names() {
    let home = tempfile::tempdir().unwrap();
    let release = home.path().join("release");
    std::fs::create_dir_all(&release).unwrap();
    safetensors(
        &release.join("model.safetensors"),
        &["embed.weight", "head.weight"],
    );
    // another model of the release, its tensors named alike
    safetensors(&release.join("other.safetensors"), &["embed.weight"]);

    let lib = home.path().join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )
    .unwrap();
    let entry = home.path().join("tiny_lm.poem");
    std::fs::write(&entry, ENTRY).unwrap();
    let spec = runtime::arch::Arch::new(entry.to_str().unwrap(), poem::Args::new());

    let served = runtime::catalog::serve_program(&spec, &release, None, &[])
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "tiny_lm");
}
