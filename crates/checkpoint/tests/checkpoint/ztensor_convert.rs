use std::collections::BTreeMap;
use std::path::PathBuf;

use checkpoint::file::read::parse_metadata;
use checkpoint::types::{DType, Encoding, QuantScheme, QuantSpec, TensorDecl, Visibility};

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zt_convert_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn bytes_at(metadata: &checkpoint::file::Metadata, name: &str) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let tensor = metadata.tensor_by_name(name).expect("tensor present");
    let file = metadata
        .files
        .iter()
        .find(|f| f.id == tensor.file_id)
        .expect("file present");
    let mut handle = std::fs::File::open(&file.path).unwrap();
    handle.seek(SeekFrom::Start(tensor.file_offset)).unwrap();
    let mut out = vec![0u8; tensor.span_bytes as usize];
    handle.read_exact(&mut out).unwrap();
    out
}

fn gguf(tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) -> Vec<u8> {
    const ALIGN: usize = 32;
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&0u64.to_le_bytes());
    let mut data = Vec::new();
    for (name, shape, type_id, payload) in tensors {
        head.extend_from_slice(&(name.len() as u64).to_le_bytes());
        head.extend_from_slice(name.as_bytes());
        head.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for dim in shape.iter().rev() {
            head.extend_from_slice(&dim.to_le_bytes());
        }
        head.extend_from_slice(&type_id.to_le_bytes());
        head.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(payload);
        while !data.len().is_multiple_of(ALIGN) {
            data.push(0);
        }
    }
    while !head.len().is_multiple_of(ALIGN) {
        head.push(0);
    }
    head.extend_from_slice(&data);
    head
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

fn type_of(source: &ztensor::Source, name: &str) -> Option<String> {
    source
        .get(name)
        .expect("the artifact holds the tensor")
        .term()
        .map(ToString::to_string)
}

#[test]
fn a_gguf_block_reaches_the_artifact_as_stored_and_says_what_it_means() {
    let dir = tmpdir("stored");
    let source = dir.join("model.gguf");

    let q4_k = pattern(144, 0x11);
    let iq2 = pattern(66, 0x77);
    let bf16s: Vec<u8> = [1.0f32, -2.0, 0.5, 384.0]
        .iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    std::fs::write(
        &source,
        gguf(&[
            ("block.q4_k", vec![256], 12, q4_k.clone()),
            ("lattice.iq2_xxs", vec![256], 16, iq2.clone()),
            ("plain.bf16", vec![4], 30, bf16s.clone()),
        ]),
    )
    .unwrap();

    let metadata = parse_metadata(&source).unwrap();
    let out = dir.join("model.zt");
    let mut writer = checkpoint::file::write::Writer::create(&out, &BTreeMap::new()).unwrap();
    for name in ["block.q4_k", "lattice.iq2_xxs", "plain.bf16"] {
        let raw = metadata.tensor_by_name(name).unwrap();
        let decl = TensorDecl {
            id: raw.id,
            name: raw.name.clone(),
            shape: raw.shape.clone(),
            encoding: raw.encoding.clone(),
            alignment: 1,
            visibility: Visibility::default(),
        };
        writer
            .add_tensor(&decl, &bytes_at(&metadata, name))
            .unwrap();
    }
    writer.finish().unwrap();

    let reader = ztensor::Source::open(&out).unwrap();
    assert_eq!(
        reader.get("block.q4_k").unwrap().layout(),
        Some("gguf.q4_k/2")
    );
    assert_eq!(
        reader.get("lattice.iq2_xxs").unwrap().layout(),
        Some("gguf.iq2_xxs/2")
    );
    assert_eq!(reader.get("plain.bf16").unwrap().layout(), None);

    let artifact = parse_metadata(&out).unwrap();
    assert_eq!(bytes_at(&artifact, "block.q4_k"), q4_k);
    assert_eq!(bytes_at(&artifact, "lattice.iq2_xxs"), iq2);
    assert_eq!(bytes_at(&artifact, "plain.bf16"), bf16s);

    match &artifact.tensor_by_name("block.q4_k").unwrap().encoding {
        Encoding::Quant(spec) => assert_eq!(spec.scheme, QuantScheme::GgufQ4K),
        other => panic!("the block read back as {other:?}"),
    }

    let q4_k = QuantSpec {
        scheme: QuantScheme::GgufQ4K,
        logical_dtype: DType::Bf16,
        bits_per_element: 0,
        group_size: 0,
        channel_axis: None,
    }
    .term()
    .expect("Q4_K has a term");
    assert_eq!(q4_k.mangle().as_str(), "g32_u4_g8_u6_f16_n_b_g8_u6_f16_n");
    assert_eq!(
        type_of(&reader, "block.q4_k").as_deref(),
        Some(q4_k.mangle().as_str())
    );

    assert_eq!(type_of(&reader, "plain.bf16").as_deref(), Some("bf16"));

    assert_eq!(
        QuantSpec {
            scheme: QuantScheme::GgufIq2Xxs,
            logical_dtype: DType::Bf16,
            bits_per_element: 0,
            group_size: 0,
            channel_axis: None,
        }
        .term(),
        None,
        "the bridge would have to name a lattice to stamp one"
    );
    assert_eq!(type_of(&reader, "lattice.iq2_xxs"), None);
    let rendered = format!(
        "{:?}",
        reader.get("lattice.iq2_xxs").unwrap().attributes().unwrap()
    );
    assert!(rendered.contains("elems_per_block"), "{rendered}");
    assert!(rendered.contains("block_bytes"), "{rendered}");

    std::fs::remove_dir_all(&dir).ok();
}
