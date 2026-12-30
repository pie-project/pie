//! A release's torch file read beside its safetensors where its reader names
//! it (Chatterbox's voice, `conds.pt`, its i64 token codes among f32
//! features): its tensors land under their dict paths, its i64 ids narrow to
//! the i32 or float a program states only where that width holds them
//! exactly, and a folder read names no torch file (a `.pt` beside a release
//! is as often the same weights saved the unsafe way). An import naming its
//! files reads those alone.

use std::io::Write;
use std::path::Path;

use checkpoint::codec::cast::cast_elements;
use checkpoint::types::DType;

fn safetensors(path: &Path, name: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = format!(
        "{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        values.len(),
        bytes.len()
    );
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&bytes);
    std::fs::write(path, out).unwrap();
}

fn short(p: &mut Vec<u8>, s: &str) {
    p.extend([0x8c, s.len() as u8]);
    p.extend(s.as_bytes());
}

/// `torch._utils._rebuild_tensor_v2` of storage `key` (a `kind`), one dim.
fn tensor(p: &mut Vec<u8>, kind: &str, key: &str, len: u8) {
    p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n(");
    p.push(b'(');
    short(p, "storage");
    p.extend(format!("ctorch\n{kind}\n").as_bytes());
    short(p, key);
    short(p, "cpu");
    p.extend([0x4b, len, b't', 0x51]);
    p.extend([
        0x4b, 0, 0x4b, len, 0x85, 0x4b, 1, 0x85, 0x89, b'}', b't', b'R',
    ]);
}

/// `{"t3": {"ids": i64[3]}, "gen": {"feat": f32[2]}}`, as `torch.save` zips it.
fn voice(path: &Path, ids: &[i64], feat: &[f32]) {
    let mut p = vec![0x80, 0x02, b'}'];
    short(&mut p, "t3");
    p.push(b'}');
    short(&mut p, "ids");
    tensor(&mut p, "LongStorage", "0", ids.len() as u8);
    p.push(b's');
    p.push(b's');
    short(&mut p, "gen");
    p.push(b'}');
    short(&mut p, "feat");
    tensor(&mut p, "FloatStorage", "1", feat.len() as u8);
    p.extend(*b"ss.");
    let mut z = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    z.start_file("conds/data.pkl", opts).unwrap();
    z.write_all(&p).unwrap();
    z.start_file("conds/data/0", opts).unwrap();
    z.write_all(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
    z.start_file("conds/data/1", opts).unwrap();
    z.write_all(
        &feat
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    z.finish().unwrap();
}

#[test]
fn a_torch_voice_beside_a_release_reads_as_its_own() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(
        &dir.path().join("t3_cfg.safetensors"),
        "tfmr.w",
        &[1.0, 2.0],
    );
    safetensors(&dir.path().join("s3gen.safetensors"), "flow.w", &[3.0]);
    voice(&dir.path().join("conds.pt"), &[6561, 4, 6562], &[0.5, -1.5]);
    let folder = checkpoint::file::snapshot::open(dir.path()).unwrap();
    assert_eq!(folder.names().collect::<Vec<_>>(), vec!["flow.w", "tfmr.w"]);
    // (an index stands for the shards it names)
    let index = r#"{"weight_map": {"tfmr.w": "t3_cfg.safetensors"}}"#;
    std::fs::write(dir.path().join("t.index.json"), index).unwrap();
    let files = ["t.index.json", "conds.pt"].map(|f| vec![f.to_string()]);
    let indexed = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
    assert_eq!(
        indexed.names().collect::<Vec<_>>(),
        vec!["gen.feat", "t3.ids", "tfmr.w"]
    );
    let files =
        ["t3_cfg.safetensors", "s3gen.safetensors", "conds.pt"].map(|f| vec![f.to_string()]);
    let source = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
    assert_eq!(
        source.names().collect::<Vec<_>>(),
        vec!["flow.w", "gen.feat", "t3.ids", "tfmr.w"]
    );
    let metadata = checkpoint::file::read::parse_metadata_files(dir.path(), &files).unwrap();
    assert!(
        metadata.tensors.iter().any(|t| t.name == "t3.ids"),
        "the plan reads the voice too"
    );
    let ids = source.tensor("t3.ids").unwrap();
    assert_eq!(ids.shape().to_vec(), vec![3]);
    let wide = ids.bytes().unwrap().into_owned();
    let narrow = cast_elements(&wide, DType::I64, DType::I32).unwrap();
    let narrow: Vec<i32> = (narrow.as_chunks::<4>().0.iter())
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    assert_eq!(narrow, vec![6561, 4, 6562]);
    let floats = cast_elements(&wide, DType::I64, DType::F32).unwrap();
    assert_eq!(
        floats,
        [6561f32, 4.0, 6562.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let feat = source
        .tensor("gen.feat")
        .unwrap()
        .bytes()
        .unwrap()
        .into_owned();
    assert_eq!(
        feat,
        [0.5f32, -1.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );

    let past = (i64::from(i32::MAX) + 1).to_le_bytes();
    let why = cast_elements(&past, DType::I64, DType::I32)
        .unwrap_err()
        .to_string();
    assert!(why.contains("does not fit an i32"), "{why}");
    // 257 has no bf16 (its 8 bits hold 256 exactly), 2^24 + 1 no f32
    let why = cast_elements(&257i64.to_le_bytes(), DType::I64, DType::Bf16)
        .unwrap_err()
        .to_string();
    assert!(why.contains("the i64 257 has no exact"), "{why}");
    let past = ((1i64 << 24) + 1).to_le_bytes();
    assert!(cast_elements(&past, DType::I64, DType::F32).is_err());
    assert!(cast_elements(&256i64.to_le_bytes(), DType::I64, DType::Bf16).is_ok());
}

/// A release of torch files alone is read from the one it holds, and refused
/// where it holds several and names none `pytorch_model.bin`.
#[test]
fn a_release_of_torch_files_alone_is_read_from_them() {
    let dir = tempfile::tempdir().unwrap();
    voice(&dir.path().join("voice.pth"), &[7], &[0.5]);
    let names = || {
        let source = checkpoint::file::snapshot::open(dir.path()).map_err(|e| e.to_string())?;
        let read = checkpoint::file::read::parse_metadata(dir.path()).map_err(|e| e.to_string())?;
        assert_eq!(read.tensors.len(), 2);
        Ok::<_, String>(source.names().map(String::from).collect::<Vec<_>>())
    };
    assert_eq!(names().unwrap(), ["gen.feat", "t3.ids"]);
    voice(&dir.path().join("other.pt"), &[8], &[1.5]);
    let why = names().unwrap_err();
    assert!(why.contains("`other.pt`, `voice.pth`"), "{why}");
    voice(&dir.path().join("pytorch_model.bin"), &[9], &[2.5]);
    assert_eq!(names().unwrap(), ["gen.feat", "t3.ids"]);
}

/// An import naming the files it reads opens those alone: a T3 of another
/// language beside the one named, its tensors named alike, is not read; a
/// named file the directory lacks is refused by name.
#[test]
fn a_release_read_by_its_named_files_reads_those_alone() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(
        &dir.path().join("t3_cfg.safetensors"),
        "tfmr.w",
        &[1.0, 2.0],
    );
    safetensors(
        &dir.path().join("t3_23lang.safetensors"),
        "tfmr.w",
        &[9.0, 9.0],
    );
    voice(&dir.path().join("conds.pt"), &[6561, 4, 6562], &[0.5, -1.5]);
    let files = ["t3_cfg.safetensors", "conds.pt"].map(|f| vec![f.to_string()]);

    let source = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
    assert_eq!(
        source.names().collect::<Vec<_>>(),
        vec!["gen.feat", "t3.ids", "tfmr.w"]
    );
    let w = source
        .tensor("tfmr.w")
        .unwrap()
        .bytes()
        .unwrap()
        .into_owned();
    assert_eq!(
        w,
        [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let metadata = checkpoint::file::read::parse_metadata_files(dir.path(), &files).unwrap();
    assert_eq!(metadata.files.len(), 2);

    let missing = [vec!["t3_mtl.safetensors".to_string()]];
    let why = checkpoint::file::read::parse_metadata_files(dir.path(), &missing)
        .unwrap_err()
        .to_string();
    assert!(why.contains("`t3_mtl.safetensors`"), "{why}");
}

/// A file releases hold under several names (Vocos's state, a pickle or
/// safetensors) is read by the first of them the directory holds, and refused
/// by all where it holds none.
#[test]
fn a_file_of_several_names_is_read_by_the_first_there() {
    let dir = tempfile::tempdir().unwrap();
    let names = ["model.safetensors", "pytorch_model.bin"].map(String::from);
    let files = [names.to_vec()];
    let why = checkpoint::file::snapshot::open_files(dir.path(), &files)
        .expect_err("neither is there")
        .to_string();
    assert!(
        why.contains("`model.safetensors` or `pytorch_model.bin`"),
        "{why}"
    );
    let read = || {
        let source = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
        source.names().map(str::to_string).collect::<Vec<_>>()
    };
    voice(&dir.path().join("pytorch_model.bin"), &[1, 2, 3], &[0.5]);
    assert_eq!(read(), ["gen.feat", "t3.ids"]);
    safetensors(&dir.path().join("model.safetensors"), "enc.w", &[1.0]);
    assert_eq!(read(), ["enc.w"]);
}

/// Two heads a release saves apart, each a bare `weight` (BGE-M3's), are read
/// under their files' stems, the model beside them under its own names.
#[test]
fn heads_named_alike_are_read_under_their_stems() {
    let dir = tempfile::tempdir().unwrap();
    for (file, name, value) in [
        ("model.safetensors", "enc.w", 1.0),
        ("one.safetensors", "weight", 2.0),
        ("two.safetensors", "weight", 3.0),
    ] {
        safetensors(&dir.path().join(file), name, &[value]);
    }
    let files =
        ["model.safetensors", "one.safetensors", "two.safetensors"].map(|f| vec![f.to_string()]);
    let source = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
    let names: Vec<_> = source.names().collect();
    assert_eq!(names, ["enc.w", "one.weight", "two.weight"]);
    let two = source
        .tensor("two.weight")
        .unwrap()
        .bytes()
        .unwrap()
        .into_owned();
    assert_eq!(two, 3f32.to_le_bytes());
}

/// Tensors saved alone (Kokoro's `voices/*.pt`) are each named by their file,
/// beside a state dict of parts each a dict of its own.
#[test]
fn a_tensor_saved_alone_is_named_by_its_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("voices")).unwrap();
    voice(&dir.path().join("parts.pth"), &[1], &[2.0]);
    for (name, value) in [("a", 3.0f32), ("b", 4.0)] {
        let mut p = vec![0x80, 0x02];
        tensor(&mut p, "FloatStorage", "0", 1);
        p.push(b'.');
        let at = dir.path().join(format!("voices/{name}.pt"));
        let mut z = zip::ZipWriter::new(std::fs::File::create(at).unwrap());
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        z.start_file("v/data.pkl", opts).unwrap();
        z.write_all(&p).unwrap();
        z.start_file("v/data/0", opts).unwrap();
        z.write_all(&value.to_le_bytes()).unwrap();
        z.finish().unwrap();
    }
    let files = ["parts.pth", "voices/a.pt", "voices/b.pt"].map(|f| vec![f.to_string()]);
    let source = checkpoint::file::snapshot::open_files(dir.path(), &files).unwrap();
    assert_eq!(
        source.names().collect::<Vec<_>>(),
        vec!["a", "b", "gen.feat", "t3.ids"]
    );
    let b = source.tensor("b").unwrap().bytes().unwrap().into_owned();
    assert_eq!(b, 4.0f32.to_le_bytes());
}
