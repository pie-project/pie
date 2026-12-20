use std::path::Path;
use std::sync::Arc;

use ztensor::{Leaf, Source, Writer};

fn artifact_bytes(tag: &str) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("ztensor_memfs_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.zt");
    let mut writer = Writer::create(&path).unwrap();
    let a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer.add("a.weight", vec![2, 2], Leaf::F32, &a).unwrap();
    writer
        .add(
            "b.weight",
            vec![16],
            Leaf::U8,
            &(0..16u8).collect::<Vec<_>>(),
        )
        .unwrap();
    writer.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

#[test]
fn memfs_every_case() {
    a_chunked_mount_opens_like_a_file();
}

fn a_chunked_mount_opens_like_a_file() {
    let bytes = artifact_bytes("chunked");
    let fake = Path::new("/nowhere/on/this/machine/chunked.zt");
    let parts: Vec<Arc<[u8]>> = bytes.chunks(7).map(Arc::from).collect();
    ztensor::memfs::mount_chunks(fake, parts.clone());
    assert!(ztensor::memfs::get(fake).is_none(), "not one allocation");

    let source = Source::open(fake).unwrap();
    assert_eq!(source.len(), 2);
    let store = source.store(ztensor::StoreId(0));
    assert!(store.is_memory() && store.is_mapped());
    assert!(store.bytes().is_none());
    assert_eq!(store.len(), bytes.len() as u64);
    assert_eq!(store.read(0, store.len()).unwrap(), bytes);

    let b = source.tensor("b.weight").unwrap();
    assert!(!b.caps().map, "16 bytes across seven-byte pieces");
    assert!(b.caps().locate && b.caps().verify);
    let err = b.map().unwrap_err().to_string();
    assert!(err.contains("two chunks"), "{err}");
    assert_eq!(&*b.bytes().unwrap(), &(0..16u8).collect::<Vec<_>>()[..]);
    assert_eq!(b.verify().unwrap(), ztensor::Verified::Digest);
    assert!(source.tensor("a.weight").unwrap().verify().is_ok());
    assert!(ztensor::read::manifest_of(fake).unwrap().is_some());
    assert!(ztensor::read::canonical_violations(fake)
        .unwrap()
        .is_empty());

    let direct = Source::from_memory(fake, parts).unwrap();
    assert_eq!(
        &*direct.tensor("b.weight").unwrap().bytes().unwrap(),
        &(0..16u8).collect::<Vec<_>>()[..]
    );
    ztensor::memfs::unmount(fake);
}
