use std::fs;
use std::path::PathBuf;

use ztensor::{Error, Leaf, Term};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(feature = "gguf")]
mod gguf {
    use super::*;

    fn gstr(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn gguf_bytes() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        gstr(&mut b, "general.name");
        b.extend(8u32.to_le_bytes());
        gstr(&mut b, "test");
        gstr(&mut b, "dense");
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        gstr(&mut b, "quant");
        b.extend(2u32.to_le_bytes());
        b.extend(64u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(64u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_start = b.len();
        b.extend(f32s(&[0.5; 8]));
        b.resize(data_start + 64, 0);
        b.extend(vec![7u8; 136]);
        b
    }

    #[test]
    fn formats_every_case() {
        open_and_read();
        an_array_across_the_first_read_s_end();
    }

    /// Unmapped, a header is read a window at a time, the first 1 MiB: a
    /// vocabulary that window cuts is read whole, whatever its count.
    fn an_array_across_the_first_read_s_end() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        gstr(&mut b, "pad");
        b.extend(8u32.to_le_bytes());
        gstr(&mut b, &"p".repeat((1 << 20) - 100));
        gstr(&mut b, "kinds");
        b.extend(9u32.to_le_bytes());
        b.extend(5u32.to_le_bytes());
        b.extend(1000u64.to_le_bytes());
        b.extend([1, 0, 0, 0].repeat(1000));
        b.resize(b.len().next_multiple_of(32), 0);
        let path = tmp("windowed.gguf");
        fs::write(&path, b).unwrap();
        let read = ztensor_compat::options().map(false).open(&path).unwrap();
        let held = read.attributes().and_then(|a| a.as_map()).unwrap();
        assert_eq!(held[1].1.as_array().map(|kinds| kinds.len()), Some(1000));
    }

    fn open_and_read() {
        let path = tmp("basic.gguf");
        fs::write(&path, gguf_bytes()).unwrap();
        let g = ztensor_compat::open(&path).unwrap();

        let dense = g.tensor("dense").unwrap();
        assert_eq!(dense.shape().to_vec(), vec![2, 4]);
        assert_eq!(dense.term(), Some(&Term::Leaf(Leaf::F32)));
        assert_eq!(
            g.tensor("dense").unwrap().bytes().unwrap().into_owned(),
            f32s(&[0.5; 8])
        );

        let quant = g.tensor("quant").unwrap();
        assert_eq!(quant.layout(), Some("gguf.q8_0/2"));
        assert_eq!(quant.term(), Some(&Term::parse("g32_i8_f16_n").unwrap()));
        assert_eq!(quant.shape().to_vec(), vec![2, 64]);
        assert_eq!(quant.nbytes(), 136);
        assert_eq!(
            quant.attributes().and_then(|a| a.as_map()).map(|m| m.len()),
            Some(2)
        );
        assert_eq!(
            g.tensor("quant").unwrap().bytes().unwrap().into_owned(),
            vec![7u8; 136]
        );

        assert!(g.attributes().is_some());
        assert!(g.tensor("dense").unwrap().caps().map);
    }
}

#[cfg(feature = "npz")]
mod npz {
    use super::*;
    use std::io::Write;

    fn npy_bytes(descr: &str, shape: &str, fortran: bool, data: &[u8]) -> Vec<u8> {
        let dict = format!(
            "{{'descr': '{descr}', 'fortran_order': {}, 'shape': {shape}, }}",
            if fortran { "True" } else { "False" }
        );
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((dict.len() as u16).to_le_bytes());
        out.extend(dict.as_bytes());
        out.extend(data);
        out
    }

    fn write_npz(name: &str, entries: &[(&str, Vec<u8>, bool)]) -> PathBuf {
        let path = tmp(name);
        let mut z = zip::ZipWriter::new(fs::File::create(&path).unwrap());
        for (entry_name, bytes, compress) in entries {
            let method = if *compress {
                zip::CompressionMethod::Deflated
            } else {
                zip::CompressionMethod::Stored
            };
            let opts = zip::write::SimpleFileOptions::default().compression_method(method);
            z.start_file(format!("{entry_name}.npy"), opts).unwrap();
            z.write_all(bytes).unwrap();
        }
        z.finish().unwrap();
        path
    }

    #[test]
    fn formats_1_every_case() {
        stored_and_deflated();
    }

    fn stored_and_deflated() {
        let a = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = vec![9u8; 4];
        let path = write_npz(
            "basic.npz",
            &[
                ("a", npy_bytes("<f4", "(2, 3)", false, &a), false),
                ("b", npy_bytes("|u1", "(4,)", false, &b), true),
            ],
        );
        let n = ztensor_compat::open(&path).unwrap();

        assert_eq!(n.tensor("a").unwrap().shape().to_vec(), vec![2, 3]);
        assert_eq!(n.tensor("a").unwrap().bytes().unwrap().into_owned(), a);
        assert!(n.tensor("a").unwrap().map().is_ok()); // stored: zero-copy
        assert!(n.tensor("a").unwrap().caps().map);

        assert_eq!(n.tensor("b").unwrap().bytes().unwrap().into_owned(), b);
        assert!(matches!(
            n.tensor("b").unwrap().map(),
            Err(Error::Unsupported(_))
        ));
        assert!(!n.tensor("b").unwrap().caps().map);
    }
}

#[cfg(feature = "onnx")]
mod onnx {
    use super::*;

    fn len_field(field: u32, body: &[u8]) -> Vec<u8> {
        let mut out = vec![(field << 3 | 2) as u8];
        assert!(body.len() < 128);
        out.push(body.len() as u8);
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn formats_3_every_case() {
        raw_data_initializer();
        external_data_refused();
    }

    fn raw_data_initializer() {
        let data = f32s(&[1.0, 2.0, 3.0, 4.0]);
        let mut tensor = vec![0x08, 2, 0x08, 2, 0x10, 1];
        tensor.extend(len_field(8, b"w"));
        tensor.extend(len_field(9, &data));
        let graph = len_field(5, &tensor);
        let model = len_field(7, &graph);
        let path = tmp("basic.onnx");
        fs::write(&path, &model).unwrap();

        let o = ztensor_compat::open(&path).unwrap();
        let obj = o.tensor("w").unwrap();
        assert_eq!(obj.shape().to_vec(), vec![2, 2]);
        assert_eq!(obj.term(), Some(&Term::Leaf(Leaf::F32)));
        assert_eq!(o.tensor("w").unwrap().bytes().unwrap().into_owned(), data);
        assert!(o.tensor("w").unwrap().caps().map);
    }

    fn external_data_refused() {
        let mut tensor = vec![0x08, 2, 0x10, 1, 0x70, 1];
        tensor.extend(len_field(8, b"x"));
        let graph = len_field(5, &tensor);
        let model = len_field(7, &graph);
        let path = tmp("external.onnx");
        fs::write(&path, &model).unwrap();
        assert!(matches!(
            ztensor_compat::open(&path),
            Err(Error::Unsupported(_))
        ));
    }
}

#[cfg(all(feature = "safetensors", feature = "gguf"))]
mod detect {
    use super::*;

    #[test]
    fn detects_zt_and_foreign() {
        let zt = tmp("detect.zt");
        let mut w = ztensor::Writer::create(&zt).unwrap();
        w.add("t", [2].to_vec(), Leaf::U8, &[1, 2]).unwrap();
        w.finish().unwrap();
        let src = ztensor_compat::open(&zt).unwrap();
        assert_eq!(
            src.tensor("t").unwrap().bytes().unwrap().into_owned(),
            vec![1, 2]
        );

        let st = tmp("detect.safetensors");
        let header = br#"{"t":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[3, 4]);
        fs::write(&st, &bytes).unwrap();
        let src = ztensor_compat::open(&st).unwrap();
        assert_eq!(
            src.tensor("t").unwrap().bytes().unwrap().into_owned(),
            vec![3, 4]
        );

        let junk = tmp("detect.junk");
        fs::write(&junk, b"not a tensor file at all").unwrap();
        assert!(matches!(
            ztensor_compat::open(&junk),
            Err(Error::Unsupported(_))
        ));
    }
}

#[cfg(feature = "pickle")]
mod pt {
    use super::*;
    use std::io::Write;

    fn state_dict_pickle(shape: &[u8], stride: &[u8]) -> Vec<u8> {
        let mut p = vec![0x80, 0x02, 0x7d];
        p.extend([0x8c, 0x01]);
        p.extend(b"w"); // key "w"
        p.push(0x63);
        p.extend(b"torch._utils\n_rebuild_tensor_v2\n");
        p.push(0x28);
        {
            p.push(0x28);
            p.extend([0x8c, 0x07]);
            p.extend(b"storage");
            p.push(0x63);
            p.extend(b"torch\nFloatStorage\n");
            p.extend([0x8c, 0x01]);
            p.extend(b"0"); // key
            p.extend([0x8c, 0x03]);
            p.extend(b"cpu");
            p.extend([0x4b, 0x04]);
            p.push(0x74);
            p.push(0x51);
        }
        p.extend([0x4b, 0x00]);
        for &d in shape {
            p.extend([0x4b, d]);
        }
        p.push(0x86);
        for &s in stride {
            p.extend([0x4b, s]);
        }
        p.push(0x86);
        p.push(0x89);
        p.push(0x7d);
        p.push(0x74);
        p.push(0x52);
        p.push(0x73);
        p.push(0x2e);
        p
    }

    fn write_pt(name: &str, pickle: &[u8], storage: &[u8]) -> PathBuf {
        let path = tmp(name);
        let mut z = zip::ZipWriter::new(fs::File::create(&path).unwrap());
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        z.start_file("archive/data.pkl", opts).unwrap();
        z.write_all(pickle).unwrap();
        z.start_file("archive/data/0", opts).unwrap();
        z.write_all(storage).unwrap();
        z.finish().unwrap();
        path
    }

    #[test]
    fn formats_4_every_case() {
        state_dict_roundtrip();
    }

    /// A tensor saved as it lies transposed (`x.t()`, strides `[1, 2]` over
    /// shape `[2, 3]`) keeps its own shape and states the order its storage
    /// lays its dims in (`vocab::LAID`), its bytes where they lie, for its
    /// reader to lay back; one whose strides lay no order densely (a
    /// broadcast's `0`) is refused.
    #[test]
    fn a_permuted_tensor_states_how_it_lies() {
        let stored = f32s(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let path = write_pt("permuted.pt", &state_dict_pickle(&[2, 3], &[1, 2]), &stored);
        let pt = ztensor_compat::open(&path).unwrap();
        let obj = pt.tensor("w").unwrap();
        assert_eq!(obj.shape().to_vec(), vec![2, 3]);
        assert_eq!(
            ztensor::vocab::laid_in(obj.attributes(), 2).unwrap(),
            Some(vec![1, 0])
        );
        assert_eq!(obj.bytes().unwrap().into_owned(), stored);
        let plain = write_pt("plain.pt", &state_dict_pickle(&[2, 3], &[3, 1]), &stored);
        let plain = ztensor_compat::open(&plain).unwrap();
        assert_eq!(
            ztensor::vocab::laid_in(plain.tensor("w").unwrap().attributes(), 2).unwrap(),
            None
        );

        let path = write_pt(
            "broadcast.pt",
            &state_dict_pickle(&[2, 2], &[0, 1]),
            &stored,
        );
        let Err(why) = ztensor_compat::open(&path) else {
            panic!("a broadcast is refused");
        };
        assert!(why.to_string().contains("not dense"), "{why}");
    }

    /// A tensor handed to a global the reader does not rebuild (here
    /// `os.system`) is refused, the global named; the reader runs no code.
    #[test]
    fn a_tensor_read_through_a_foreign_global_is_refused_by_name() {
        let plain = state_dict_pickle(&[2, 2], &[2, 1]);
        let (head, tail) = plain.split_at(plain.len() - 2);
        let mut p = head[..6].to_vec();
        p.extend(b"cos\nsystem\n(");
        p.extend(&head[6..]);
        p.extend(b"tR");
        p.extend(tail);
        let path = write_pt("foreign.pt", &p, &f32s(&[1.0, 2.0, 3.0, 4.0]));
        let Err(why) = ztensor_compat::open(&path) else {
            panic!("a tensor read through `os.system` is refused");
        };
        assert!(why.to_string().contains("`os.system`"), "{why}");
    }

    /// The pickle of `{"w": <tensor>}` cut about its tensor: what comes
    /// before it (its protocol, its dict, its key), the tensor, what after.
    fn about_a_tensor() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let plain = state_dict_pickle(&[2, 2], &[2, 1]);
        let (head, rest) = plain.split_at(6);
        let (tensor, tail) = rest.split_at(rest.len() - 2);
        (head.to_vec(), tensor.to_vec(), tail.to_vec())
    }

    fn refused(name: &str, pickle: &[u8]) -> String {
        let path = write_pt(name, pickle, &f32s(&[1.0, 2.0, 3.0, 4.0]));
        let Err(why) = ztensor_compat::open(&path) else {
            panic!("{name}: a tensor set where no container keeps it is refused");
        };
        why.to_string()
    }

    /// A tensor set into a value this reader does not rebuild as a container
    /// (a foreign global's, by SETITEM or APPEND; a list's state by BUILD)
    /// is refused, not dropped.
    #[test]
    fn a_tensor_set_where_no_container_keeps_it_is_refused() {
        let (head, tensor, tail) = about_a_tensor();
        let foreign = || [head.clone(), b"cos\nsystem\n)R".to_vec()].concat();
        let setitem = [
            foreign(),
            vec![0x8c, 0x01, b'x'],
            tensor.clone(),
            b"s".to_vec(),
            tail.clone(),
        ];
        let why = refused("setitem.pt", &setitem.concat());
        assert!(why.contains("`os.system`"), "{why}");
        let append = [foreign(), tensor.clone(), b"a".to_vec(), tail.clone()];
        let why = refused("append.pt", &append.concat());
        assert!(why.contains("`os.system`"), "{why}");
        let build = [
            head.clone(),
            b"]".to_vec(),
            tensor.clone(),
            b"b".to_vec(),
            tail.clone(),
        ];
        let why = refused("build.pt", &build.concat());
        assert!(why.contains("set into"), "{why}");
    }

    /// A tensor saved twice (a tied weight: its second mention a memo read)
    /// reads under both names.
    #[test]
    fn a_shared_tensor_reads_where_it_is_read_again() {
        let (head, tensor, _) = about_a_tensor();
        let pickle = [
            head,
            tensor,
            b"q\x00s".to_vec(),
            vec![0x8c, 0x01, b'v'],
            b"h\x00s.".to_vec(),
        ];
        let data = f32s(&[1.0, 2.0, 3.0, 4.0]);
        let path = write_pt("tied.pt", &pickle.concat(), &data);
        let pt = ztensor_compat::open(&path).unwrap();
        for name in ["w", "v"] {
            assert_eq!(
                pt.tensor(name).unwrap().bytes().unwrap().into_owned(),
                data,
                "{name}"
            );
        }
    }

    fn state_dict_roundtrip() {
        let data = f32s(&[1.0, 2.0, 3.0, 4.0]);
        let path = write_pt("basic.pt", &state_dict_pickle(&[2, 2], &[2, 1]), &data);
        let pt = ztensor_compat::open(&path).unwrap();
        let obj = pt.tensor("w").unwrap();
        assert_eq!(obj.shape().to_vec(), vec![2, 2]);
        assert_eq!(obj.term(), Some(&Term::Leaf(Leaf::F32)));
        assert_eq!(pt.tensor("w").unwrap().bytes().unwrap().into_owned(), data);
        assert!(pt.tensor("w").unwrap().map().is_ok()); // stored zip entry
        assert!(pt.tensor("w").unwrap().caps().map);
    }
}
