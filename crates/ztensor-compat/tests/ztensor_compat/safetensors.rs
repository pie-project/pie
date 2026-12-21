use std::fs;
use std::path::PathBuf;
use ztensor::{Leaf, Term, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn st_bytes(tensors: &[(&str, &str, &[u64], &[u8])], meta: &[(&str, &str)]) -> Vec<u8> {
    let mut entries = Vec::new();
    if !meta.is_empty() {
        let kv: Vec<String> = meta
            .iter()
            .map(|(k, v)| format!("\"{k}\":\"{v}\""))
            .collect();
        entries.push(format!("\"__metadata__\":{{{}}}", kv.join(",")));
    }
    let mut cursor = 0usize;
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let dims: Vec<String> = shape.iter().map(u64::to_string).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            dims.join(","),
            cursor,
            cursor + bytes.len()
        ));
        cursor += bytes.len();
        data.extend_from_slice(bytes);
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    out
}

fn st_file(name: &str, tensors: &[(&str, &str, &[u64], &[u8])], meta: &[(&str, &str)]) -> PathBuf {
    let path = tmp(name);
    fs::write(&path, st_bytes(tensors, meta)).unwrap();
    path
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn safetensors_every_case() {
    open_and_read();
    convert_to_canonical_zt();
}

fn open_and_read() {
    let a = f32s(&[1.0, 2.0, 3.0, 4.0]);
    let b = vec![7u8; 8];
    let path = st_file(
        "basic.safetensors",
        &[
            ("a.weight", "F32", &[2, 2], &a),
            ("b.weight", "BF16", &[4], &b),
        ],
        &[("format", "pt")],
    );

    let st = ztensor_compat::open(&path).unwrap();
    assert_eq!(st.len(), 2);
    let obj = st.tensor("a.weight").unwrap();
    assert_eq!(obj.shape().to_vec(), vec![2, 2]);
    assert_eq!(obj.term(), Some(&Term::Leaf(Leaf::F32)));
    assert!(st.attributes().is_some());

    assert_eq!(
        st.tensor("a.weight").unwrap().bytes().unwrap().into_owned(),
        a
    );
    assert_eq!(st.tensor("b.weight").unwrap().map().unwrap(), &b[..]);

    let caps = st.tensor("a.weight").unwrap().caps();
    assert!(caps.map);
    assert!(!caps.verify);
    assert!(caps.map);
}

fn convert_to_canonical_zt() {
    let a = f32s(&[1.0, 2.0, 3.0, 4.0]);
    let b = vec![3u8; 8];
    let st_path = st_file(
        "convert.safetensors",
        &[
            ("b.weight", "BF16", &[4], &b),
            ("a.weight", "F32", &[2, 2], &a),
        ],
        &[("format", "pt")],
    );
    let st = ztensor_compat::open(&st_path).unwrap();

    let convert = |out: &PathBuf| {
        let mut w = Writer::create(out).unwrap();
        w.ingest(&st).unwrap();
        w.finish().unwrap();
    };
    let zt1 = tmp("converted1.zt");
    let zt2 = tmp("converted2.zt");
    convert(&zt1);
    convert(&zt2);

    assert_eq!(fs::read(&zt1).unwrap(), fs::read(&zt2).unwrap());

    let r = ztensor::Source::open(&zt1).unwrap();
    assert_eq!(
        r.tensor("a.weight").unwrap().bytes().unwrap().into_owned(),
        a
    );
    assert_eq!(
        r.tensor("b.weight").unwrap().bytes().unwrap().into_owned(),
        b
    );
    assert!(r.tensor("a.weight").unwrap().verify().unwrap().is_checked()); // digests added
    assert!(r.attributes().is_some());

    let caps = r.tensor("a.weight").unwrap().caps();
    assert!(caps.verify && caps.map && caps.locate);
    if ztensor::provide::page_size() <= ztensor::format::ALIGN_CANONICAL {
        assert!(caps.evict);
    }
}

/// Files joined into one source (a pipeline's components, each under its
/// prefix) each keep what they state of themselves: two stating one key
/// apart answer, for each tensor, its own file's, in either order.
#[test]
fn joined_files_each_keep_what_they_state() {
    let one = f32s(&[1.0]);
    let dit = st_file(
        "stated_dit.safetensors",
        &[("blocks.0.wq.weight", "F32", &[1], &one)],
        &[("quantized", "mxfp8")],
    );
    let te = st_file(
        "stated_te.safetensors",
        &[("layers.0.q.weight", "F32", &[1], &one)],
        &[("quantized", "none")],
    );
    let own = |src: &ztensor::Source, name: &str| {
        src.attributes_of(name)
            .and_then(|a| a.get("quantized"))
            .and_then(|v| v.as_text())
            .map(str::to_string)
    };
    for files in [[&dit, &te], [&te, &dit]] {
        let src = ztensor_compat::index_all(&files).unwrap();
        assert_eq!(own(&src, "blocks.0.wq.weight").as_deref(), Some("mxfp8"));
        assert_eq!(own(&src, "layers.0.q.weight").as_deref(), Some("none"));
        let parts = (files.iter())
            .zip(["a.", "b."])
            .map(|(file, prefix)| ztensor_compat::index(file).unwrap().under(prefix).unwrap())
            .collect();
        let joined = ztensor::Source::merge(parts).unwrap();
        let (dit_at, te_at) = if files[0] == &dit {
            ("a.", "b.")
        } else {
            ("b.", "a.")
        };
        let dit_name = format!("{dit_at}blocks.0.wq.weight");
        let te_name = format!("{te_at}layers.0.q.weight");
        assert_eq!(own(&joined, &dit_name).as_deref(), Some("mxfp8"));
        assert_eq!(own(&joined, &te_name).as_deref(), Some("none"));
    }
}
