use std::path::Path;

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

#[test]
fn a_release_shipping_its_weights_twice_reads_the_whole_file() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(
        &dir.path().join("model.safetensors"),
        "lm_head.weight",
        &[1.0, 2.0],
    );
    safetensors(
        &dir.path().join("model-00001-of-000001.safetensors"),
        "lm_head.weight",
        &[1.0, 2.0],
    );
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"lm_head.weight": "model-00001-of-000001.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(
        checkpoint::file::read::discover_safetensors_files(dir.path()).unwrap(),
        vec![dir.path().join("model.safetensors")]
    );
    let source = checkpoint::file::snapshot::open(dir.path()).unwrap();
    assert_eq!(source.names().collect::<Vec<_>>(), vec!["lm_head.weight"]);
}

#[test]
fn an_index_naming_the_whole_file_among_its_shards_reads_them_all() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(&dir.path().join("model.safetensors"), "a", &[1.0]);
    safetensors(&dir.path().join("more.safetensors"), "b", &[2.0]);
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"a": "model.safetensors", "b": "more.safetensors"}}"#,
    )
    .unwrap();
    let source = checkpoint::file::snapshot::open(dir.path()).unwrap();
    let mut names: Vec<_> = source.names().collect();
    names.sort();
    assert_eq!(names, vec!["a", "b"]);
    let files = checkpoint::file::read::discover_safetensors_files(dir.path()).unwrap();
    assert_eq!(files.len(), 2);
}

#[test]
fn a_stray_index_that_does_not_parse_leaves_the_whole_file_read() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(
        &dir.path().join("model.safetensors"),
        "lm_head.weight",
        &[1.0, 2.0],
    );
    std::fs::write(dir.path().join("model.safetensors.index.json"), "not json").unwrap();
    assert_eq!(
        checkpoint::file::read::discover_safetensors_files(dir.path()).unwrap(),
        vec![dir.path().join("model.safetensors")]
    );
    let source = checkpoint::file::snapshot::open(dir.path()).unwrap();
    assert_eq!(source.names().collect::<Vec<_>>(), vec!["lm_head.weight"]);
}

#[test]
fn a_policy_s_statistics_beside_a_release_are_no_part_of_it() {
    let dir = tempfile::tempdir().unwrap();
    safetensors(&dir.path().join("model.safetensors"), "w", &[1.0]);
    for side in [
        "policy_preprocessor.safetensors",
        "policy_postprocessor.safetensors",
    ] {
        safetensors(&dir.path().join(side), "action.mean", &[2.0]);
    }
    safetensors(
        &dir.path().join("engram_token_map.safetensors"),
        "w",
        &[3.0],
    );
    let source = checkpoint::file::snapshot::open(dir.path()).unwrap();
    assert_eq!(source.names().collect::<Vec<_>>(), vec!["w"]);
    let why = source.tensor("action.mean").unwrap_err().to_string();
    assert!(
        why.contains("policy_preprocessor") && why.contains("policy_postprocessor"),
        "{why}"
    );
}
