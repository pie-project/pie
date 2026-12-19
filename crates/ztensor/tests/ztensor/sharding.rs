use std::fs;
use std::path::PathBuf;

use ztensor::read::shard_identity;
use ztensor::{Digest, DigestAlgorithm, Error, Leaf, Rule, Shard, Source, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn digest(hex: &str) -> Digest {
    let value = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    Digest::new(DigestAlgorithm::Xxh3, value)
}

fn write_data_shard(path: &PathBuf, offset: u64, payload: &[u8]) {
    let end = offset as usize + payload.len();
    let mut bytes = vec![0u8; end];
    bytes[..8].copy_from_slice(&ztensor::format::MAGIC);
    bytes[offset as usize..end].copy_from_slice(payload);
    let mut footer = [0u8; 40];
    footer[24..28].copy_from_slice(&ztensor::format::VERSION.to_le_bytes());
    footer[32..40].copy_from_slice(&ztensor::format::MAGIC);
    bytes.extend_from_slice(&footer);
    fs::write(path, &bytes).unwrap();
}

fn open_with_shard_at(root: &PathBuf, shard_path: PathBuf) -> ztensor::Result<Source> {
    Source::options()
        .resolver(move |_name: &str, _shard: &Shard| Ok(shard_path.clone()))
        .open(root)
}

fn object_of(path: &PathBuf, name: &str) -> ztensor::Object {
    ztensor::read::manifest_of(path)
        .unwrap()
        .unwrap()
        .object(name)
        .unwrap()
        .clone()
}

#[test]
fn sharding_every_case() {
    lora_overlay();
    positional_shards();
    shard_digest_mismatch_caught_by_deep_verify();
    a_shard_name_cannot_be_a_path();
    the_digests_match_the_published_vectors();
}

fn lora_overlay() {
    let base_path = tmp("overlay-base.zt");
    let base_data: Vec<u8> = (0..1024u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let mut w = Writer::create(&base_path).unwrap();
    w.add("base.weight", [32u64, 32], Leaf::F32, &base_data)
        .unwrap();
    w.finish().unwrap();
    let base = shard_identity(&base_path, DigestAlgorithm::Xxh3).unwrap();

    let lora_path = tmp("overlay-lora.zt");
    let delta = vec![7u8; 256];
    let base_object = object_of(&base_path, "base.weight");

    let mut w = Writer::options()
        .canonical(false)
        .align(4096)
        .create(&lora_path)
        .unwrap();
    w.add_shard("base", &base).unwrap();
    w.link("base.weight", &base_object, "base").unwrap();
    w.add("base.weight.lora_a", [64u64], Leaf::F32, &delta)
        .unwrap();
    w.finish().unwrap();

    let model = open_with_shard_at(&lora_path, base_path.clone()).unwrap();

    assert_eq!(
        model.tensor("base.weight").unwrap().map().unwrap(),
        &base_data[..]
    );
    assert_eq!(
        &*model.tensor("base.weight.lora_a").unwrap().bytes().unwrap(),
        &delta[..]
    );

    let base_at = model.tensor("base.weight").unwrap().locate().unwrap();
    let lora_at = model
        .tensor("base.weight.lora_a")
        .unwrap()
        .locate()
        .unwrap();
    assert_ne!(base_at.store, lora_at.store);
    assert_eq!(model.store(base_at.store).path(), base_path);
    assert_eq!(model.store(lora_at.store).path(), lora_path);

    let caps = model.tensor("base.weight").unwrap().caps();
    assert!(caps.map && caps.locate && caps.verify);
    if ztensor::provide::page_size() <= ztensor::format::ALIGN_CANONICAL {
        assert!(caps.evict, "{caps:?}");
    }

    assert!(model
        .tensor("base.weight")
        .unwrap()
        .verify()
        .unwrap()
        .is_checked());
    model.verify_shards().unwrap();
}

fn positional_shards() {
    let shard_path = tmp("posmodel-00001.zt");
    let payload = vec![9u8; 8192];
    let offset = 4096u64;
    write_data_shard(&shard_path, offset, &payload);
    let identity = shard_identity(&shard_path, DigestAlgorithm::Xxh3).unwrap();

    assert_eq!(
        Source::open(&shard_path).unwrap().provenance(),
        ztensor::Provenance::DataShard
    );
    assert!(Source::open(&shard_path).unwrap().is_empty());

    let root_path = tmp("posmodel.zt");
    let mut w = Writer::options()
        .canonical(false)
        .align(4096)
        .create(&root_path)
        .unwrap();
    w.add_shard("00001", &identity).unwrap();
    let at = offset..offset + payload.len() as u64;
    w.object("t", |o| {
        o.shape([8192u64])
            .term(Leaf::U8)
            .digest(DigestAlgorithm::Xxh3.digest(&payload))
            .external("00001", at)
    })
    .unwrap();
    w.finish().unwrap();

    let model = Source::open(&root_path).unwrap();
    assert_eq!(&*model.tensor("t").unwrap().bytes().unwrap(), &payload[..]);
    assert!(model.tensor("t").unwrap().verify().unwrap().is_checked());
    model.verify_shards().unwrap();

    let caps = model.tensor("t").unwrap().caps();
    assert!(caps.map && caps.locate);
    assert!(
        !caps.evict,
        "a manifest-less shard cannot prove exclusivity"
    );
}

fn shard_digest_mismatch_caught_by_deep_verify() {
    let base_path = tmp("digest-base.zt");
    let mut w = Writer::create(&base_path).unwrap();
    w.add("t", [256u64], Leaf::U8, &[5u8; 256]).unwrap();
    w.finish().unwrap();
    let identity = shard_identity(&base_path, DigestAlgorithm::Xxh3).unwrap();
    let base_object = object_of(&base_path, "t");

    let mut bytes = fs::read(&base_path).unwrap();
    bytes[65536] ^= 0xff;
    let corrupted = tmp("digest-base-corrupt.zt");
    fs::write(&corrupted, &bytes).unwrap();

    let root_path = tmp("digest-root.zt");
    let mut w = Writer::options()
        .canonical(false)
        .align(4096)
        .create(&root_path)
        .unwrap();
    w.add_shard("base", &identity).unwrap();
    w.link("t", &base_object, "base").unwrap();
    w.finish().unwrap();

    let model = open_with_shard_at(&root_path, corrupted).unwrap();
    let err = model.verify_shards().unwrap_err();
    assert_eq!(err.rule(), Some(Rule::ShardIdentity), "{err}");
    assert!(model.tensor("t").unwrap().verify().is_err());
}

fn a_shard_name_cannot_be_a_path() {
    let identity = Shard {
        size: 1 << 20,
        digest: digest("0011223344556677"),
    };
    for name in [
        "../etc/passwd",
        "sub/dir",
        "",
        ".hidden",
        "a b",
        &"x".repeat(65),
    ] {
        let mut w = Writer::options()
            .canonical(false)
            .create(tmp("badname.zt"))
            .unwrap();
        let err = w.add_shard(name, &identity).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "{name:?} was accepted, or reported as {err:?}"
        );
        w.abandon();
    }
}

fn the_digests_match_the_published_vectors() {
    assert_eq!(
        DigestAlgorithm::Sha256.digest(b"").to_string(),
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        DigestAlgorithm::Sha256.digest(b"abc").to_string(),
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let long = vec![0x5au8; 1 << 20];
    let path = tmp("sha-chunked.zt");
    let mut w = Writer::create(&path).unwrap();
    w.add("t", [long.len() as u64], Leaf::U8, &long).unwrap();
    w.finish().unwrap();

    let streamed = ztensor::read::shard_identity(&path, DigestAlgorithm::Sha256).unwrap();
    let whole_file = fs::read(&path).unwrap();
    assert_eq!(
        streamed.digest,
        DigestAlgorithm::Sha256.digest(&whole_file),
        "the chunked digest must equal the one-shot digest of the same bytes"
    );
    assert!(streamed.digest.matches(&whole_file).unwrap());
    assert_eq!(streamed.size, whole_file.len() as u64);
}
