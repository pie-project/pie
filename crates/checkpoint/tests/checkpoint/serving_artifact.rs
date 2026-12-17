use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use checkpoint::error::Error;
use checkpoint::file::emit::{self, Object, Payload};
use checkpoint::file::serve::{self, Artifact};
use checkpoint::layout::Records;
use ztensor::format::cbor::{self, Value};
use ztensor::{Leaf, Term};

const BLOCK: u64 = checkpoint::stream::BLOCK_BYTES;

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie_serving_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// What the fixture states of itself: of no entry, laid out for no backend.
fn records() -> Records {
    Records::canonical()
}

fn plane(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|at| seed.wrapping_mul(31).wrapping_add(at as u8))
        .collect()
}

fn leaf<'a>(name: &'a str, bytes: &'a [u8]) -> Object<'a> {
    Object::leaf(name, vec![bytes.len() as u64], Leaf::U8, bytes)
}

fn banked<'a>(name: &'a str, codes: &'a [u8], scales: &'a [u8]) -> Object<'a> {
    Object {
        name,
        shape: vec![codes.len() as u64 * 2],
        term: Some(Term::parse("g32_e2m1_e8m0_n").unwrap()),
        layout: None,
        attributes: None,
        planes: vec![Payload::Whole(codes), Payload::Whole(scales)],
    }
}

struct Fixture {
    dir: PathBuf,
    path: PathBuf,
    embed: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<u8>,
    norm: Vec<u8>,
}

impl Fixture {
    fn write(tag: &str, align: u64) -> Fixture {
        Fixture::sized(tag, align, 4096)
    }

    fn blocked(tag: &str, align: u64) -> Fixture {
        Fixture::sized(tag, align, BLOCK / 2)
    }

    fn sized(tag: &str, align: u64, unit: u64) -> Fixture {
        let dir = tmpdir(tag);
        let path = dir.join("qwen--qwen3-30b-a3b.qwen_3.cuda-tp1.mxfp4.zt");
        let unit = unit as usize;
        let codes = plane(2, 2 * unit + 16);
        let scales = plane(3, codes.len() / 16);
        let fixture = Fixture {
            dir,
            path,
            embed: plane(1, 3 * unit + 777),
            codes,
            scales,
            norm: plane(4, 2048),
        };
        fixture.publish(align, &fixture.path);
        fixture
    }

    fn publish(&self, align: u64, path: &Path) {
        let objects = [
            leaf("embed", &self.embed),
            banked("layer.0.expert_down_bank", &self.codes, &self.scales),
            leaf("layer.0.norm", &self.norm),
            leaf("head", &self.embed),
            Object::profiled(
                ztensor::vocab::CONFIG,
                "model/config",
                b"{\"deployment\":\"qwen_3\"}",
            ),
        ];
        emit::write(
            path,
            &records(),
            &provenance(),
            align,
            &objects,
            |object, plane, _| {
                panic!("{object}/{plane} asked to be filled and this fixture hands its bytes in")
            },
        )
        .unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn provenance() -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            checkpoint::file::serve::VERSION_KEY.to_string(),
            "0.4.0".to_string(),
        ),
        (
            checkpoint::file::serve::SOURCE_KEY.to_string(),
            "qwen/qwen3-30b-a3b".to_string(),
        ),
    ])
}

fn flip(path: &Path, object: &str, at: u64) {
    use std::io::{Seek, SeekFrom, Write};
    let manifest = ztensor::read::manifest_of(path).unwrap().unwrap();
    let blob = &manifest.objects[object].blob;
    assert!(at < blob.length, "byte {at} is past {object}");
    let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.seek(SeekFrom::Start(blob.offset + at)).unwrap();
    file.write_all(&[0xa5]).unwrap();
    file.sync_all().unwrap();
}

#[test]
fn serving_artifact_every_case() {
    every_plane_reads_back_as_the_bytes_that_were_written();
    a_tied_plane_is_one_span_under_two_names();
    an_artifact_an_older_import_laid_out_is_imported_again();
    an_open_hashes_nothing_and_a_verify_is_what_finds_the_rot();
    a_flipped_byte_is_named_by_its_object_and_its_block();
    an_entry_subset_verify_reaches_only_its_own_blocks();
    a_prefix_of_the_sequence_verifies_without_reading_the_rest();
    a_file_written_at_one_alignment_verifies_under_another();
    the_header_door_and_the_mapping_door_say_the_same_thing();
    every_weight_carries_a_layout_ztensor_itself_defines();
    a_mounted_artifact_is_served_and_verified_out_of_memory();
    a_chunked_mount_is_verified_across_its_seams();
    an_artifact_states_a_programs_entry();
}

/// The arguments the program fixture is imported under.
fn args() -> checkpoint::layout::Args {
    checkpoint::layout::Args::from([("layers".to_string(), "2".to_string())])
}

fn an_artifact_states_a_programs_entry() {
    let fixture = Fixture::write("layout", 4096);
    // A package's import names no entry.
    assert_eq!(serve::source_of(&fixture.path).unwrap(), None);

    let program = fixture.dir.join("program.zt");
    let bytes = plane(9, 4096);
    emit::write(
        &program,
        &Records::canonical().with_source("tiny_lm.poem", &args(), "d1"),
        &provenance(),
        4096,
        &[leaf("embed", &bytes)],
        |object, plane, _| panic!("{object}/{plane} is handed in"),
    )
    .unwrap();
    let source = serve::source_of(&program).unwrap().unwrap();
    assert_eq!(
        source,
        checkpoint::layout::Source {
            arch: "tiny_lm.poem".to_string(),
            args: args(),
            digest: "d1".to_string(),
        }
    );
}

fn a_chunked_mount_is_verified_across_its_seams() {
    let fixture = Fixture::blocked("chunked", emit::SERVING_ALIGN);
    let bytes = std::fs::read(&fixture.path).unwrap();
    let fake = Path::new("/nowhere/on/this/machine/qwen--qwen3-30b-a3b.qwen_3.cuda-tp1.mxfp4.zt");
    let parts: Vec<std::sync::Arc<[u8]>> = bytes.chunks(100_003).map(Into::into).collect();
    assert!(parts.len() > 4, "{} chunks", parts.len());
    ztensor::memfs::mount_chunks(fake, parts);

    let artifact = Artifact::open(fake).unwrap();
    assert!(artifact.source().store(ztensor::StoreId(0)).is_memory());
    assert_eq!(artifact.mapped_len(), bytes.len() as u64);
    assert_eq!(&*artifact.object_bytes("embed").unwrap(), fixture.embed);
    assert_eq!(
        &*artifact.object_bytes("layer.0.norm").unwrap(),
        fixture.norm
    );
    let err = artifact.object("embed").unwrap_err().to_string();
    assert!(err.contains("two chunks"), "{err}");
    assert!(artifact.plane("embed").is_err());
    artifact.verify_all().unwrap();
    serve::read_head(fake).unwrap();
    assert_eq!(
        checkpoint::file::zt::artifact_identity(fake).unwrap(),
        checkpoint::file::zt::artifact_identity(&fixture.path).unwrap()
    );

    let mut rotten = bytes.clone();
    let blob = &artifact.manifest().objects["embed"].blob;
    rotten[(blob.offset + blob.length - 5) as usize] ^= 0xa5;
    let parts: Vec<std::sync::Arc<[u8]>> = rotten.chunks(100_003).map(Into::into).collect();
    ztensor::memfs::mount_chunks(fake, parts);
    let err = Artifact::open(fake)
        .unwrap()
        .verify(&["embed"])
        .unwrap_err();
    assert!(err.to_string().contains("embed"), "{err}");

    ztensor::memfs::unmount(fake);
    assert!(Artifact::open(fake).is_err());
}

fn a_mounted_artifact_is_served_and_verified_out_of_memory() {
    let fixture = Fixture::blocked("mounted", emit::SERVING_ALIGN);
    let bytes = std::fs::read(&fixture.path).unwrap();
    let fake = Path::new("/nowhere/on/this/machine/qwen--qwen3-30b-a3b.qwen_3.cuda-tp1.mxfp4.zt");
    ztensor::memfs::mount(fake, std::sync::Arc::from(bytes.as_slice()));

    let artifact = Artifact::open(fake).unwrap();
    assert!(artifact.source().store(ztensor::StoreId(0)).is_memory());
    assert_eq!(artifact.mapped_len(), bytes.len() as u64);
    assert_eq!(artifact.plane("embed").unwrap(), fixture.embed);
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank.scales").unwrap(),
        fixture.scales,
    );
    artifact.verify_all().unwrap();
    serve::read_head(fake).unwrap();
    assert_eq!(
        checkpoint::file::zt::artifact_identity(fake).unwrap(),
        checkpoint::file::zt::artifact_identity(&fixture.path).unwrap()
    );

    let mut rotten = bytes.clone();
    let blob = &artifact.manifest().objects["layer.0.norm"].blob;
    rotten[(blob.offset + 5) as usize] ^= 0xa5;
    ztensor::memfs::mount(fake, std::sync::Arc::from(rotten.as_slice()));
    let err = Artifact::open(fake)
        .unwrap()
        .verify(&["layer.0.norm"])
        .unwrap_err();
    assert!(err.to_string().contains("layer.0.norm"), "{err}");

    ztensor::memfs::unmount(fake);
    assert!(Artifact::open(fake).is_err());
}

fn every_plane_reads_back_as_the_bytes_that_were_written() {
    let fixture = Fixture::write("roundtrip", emit::SERVING_ALIGN);
    let artifact = Artifact::open(&fixture.path).unwrap();

    assert_eq!(
        artifact.sequence(),
        vec!["embed", "head", "layer.0.expert_down_bank", "layer.0.norm"],
    );
    assert_eq!(artifact.plane("embed").unwrap(), fixture.embed);
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank").unwrap(),
        fixture.codes,
    );
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank.scales").unwrap(),
        fixture.scales,
    );
    assert_eq!(artifact.plane("layer.0.norm").unwrap(), fixture.norm);
    assert_eq!(artifact.plane("head").unwrap(), fixture.embed);
    let bank = artifact.object("layer.0.expert_down_bank").unwrap();
    let align = ztensor::format::PLANE_ALIGN as usize;
    let scales_at = fixture.codes.len().div_ceil(align) * align;
    assert_eq!(&bank[..fixture.codes.len()], &fixture.codes[..]);
    assert_eq!(&bank[scales_at..], &fixture.scales[..]);

    let spans = artifact.spans();
    assert_eq!(spans.len(), 4, "four weights, one of which has two planes");
    assert_eq!(artifact.alignment(), emit::SERVING_ALIGN);
    assert!(serve::tiling_fault(&spans, artifact.alignment()).is_none());
    assert!(spans[0].offset > 0 && spans[0].end() > spans[0].offset);
    artifact.verify_all().unwrap();
}

fn a_tied_plane_is_one_span_under_two_names() {
    let fixture = Fixture::write("alias", 4096);
    let artifact = Artifact::open(&fixture.path).unwrap();
    let blob = |name: &str| {
        let blob = &artifact.manifest().objects[name].blob;
        (blob.offset, blob.length)
    };
    assert_eq!(blob("embed"), blob("head"));
    assert_eq!(artifact.plane("head").unwrap(), fixture.embed);
    artifact.verify(&["embed", "head"]).unwrap();
}

fn an_artifact_an_older_import_laid_out_is_imported_again() {
    let fixture = Fixture::write("older", 4096);
    for key in ["pie.layout/1", "pie.serving/1"] {
        let older = fixture.dir.join("older.zt");
        restate(&fixture.path, &older, |attributes| stamp(attributes, key));
        let why = Artifact::open(&older).unwrap_err();
        assert!(matches!(why, Error::Unsupported(_)), "{why}");
        let why = format!("{why}");
        assert!(
            why.contains(key) && why.contains("Import it again"),
            "{why}"
        );
        assert!(why.contains("nothing here deletes it"), "{why}");
        assert!(
            why.contains(&format!(
                "ztensor import --force {}",
                older.to_string_lossy()
            )),
            "{why}",
        );
        assert!(serve::read_head(&older).is_err());
        assert!(older.exists(), "a refusal deleted the artifact");
    }
}

fn an_open_hashes_nothing_and_a_verify_is_what_finds_the_rot() {
    let fixture = Fixture::write("split", 4096);
    flip(&fixture.path, "layer.0.norm", 3);

    let artifact = Artifact::open(&fixture.path).expect("a rotted file still opens");
    assert_eq!(artifact.sequence().len(), 4);
    assert_eq!(artifact.alignment(), 4096);

    let why = artifact.verify(&["layer.0.norm"]).unwrap_err();
    assert!(format!("{why}").contains("layer.0.norm"), "{why}");
}

fn a_flipped_byte_is_named_by_its_object_and_its_block() {
    let fixture = Fixture::blocked("flip", 4096);
    flip(&fixture.path, "layer.0.expert_down_bank", BLOCK + 5);

    let artifact = Artifact::open(&fixture.path).unwrap();
    let blocks = artifact.blocks("layer.0.expert_down_bank").unwrap();
    let blob = artifact.object("layer.0.expert_down_bank").unwrap().len() as u64;
    assert_eq!(blocks.size(), blob);
    assert_eq!(blocks.block_bytes(), BLOCK);
    assert_eq!(blocks.count(), blob.div_ceil(BLOCK));
    let second = blocks.span(1).unwrap();
    assert_eq!(second.start, BLOCK);

    let why = format!(
        "{}",
        artifact.verify(&["layer.0.expert_down_bank"]).unwrap_err()
    );
    assert!(why.contains("layer.0.expert_down_bank"), "{why}");
    assert!(why.contains("block 1 "), "{why}");
    assert!(
        why.contains(&format!("{}..{}", second.start, second.end)),
        "{why}"
    );
    assert!(why.contains("xxh3"), "{why}");

    artifact.verify(&["layer.0.norm", "embed"]).unwrap();
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank.scales").unwrap(),
        fixture.scales,
    );
}

fn an_entry_subset_verify_reaches_only_its_own_blocks() {
    let fixture = Fixture::write("subset", 4096);
    flip(&fixture.path, "layer.0.norm", 1);
    let artifact = Artifact::open(&fixture.path).unwrap();

    artifact
        .verify(&["embed", "layer.0.expert_down_bank"])
        .expect("a subset that excludes the rot is intact");
    artifact
        .verify(&["layer.0.norm"])
        .expect_err("the subset that includes it is not");
    artifact
        .verify_all()
        .expect_err("and the whole file is not");
}

fn a_prefix_of_the_sequence_verifies_without_reading_the_rest() {
    let fixture = Fixture::write("prefix", 4096);
    let sequence = Artifact::open(&fixture.path).unwrap().sequence().len();
    assert_eq!(sequence, 4);
    flip(&fixture.path, "layer.0.norm", 9);
    let artifact = Artifact::open(&fixture.path).unwrap();
    assert_eq!(*artifact.sequence().last().unwrap(), "layer.0.norm");

    let sequence = artifact.sequence();
    for upto in 0..sequence.len() {
        artifact
            .verify(&sequence[..upto])
            .unwrap_or_else(|why| panic!("prefix {upto} refused: {why}"));
    }
    artifact.verify(&sequence).unwrap_err();
}

fn a_file_written_at_one_alignment_verifies_under_another() {
    let fixture = Fixture::write("align", 4096);
    let coarse = fixture.dir.join("coarse.zt");
    fixture.publish(emit::SERVING_ALIGN, &coarse);

    let (fine, coarse) = (
        Artifact::open(&fixture.path).unwrap(),
        Artifact::open(&coarse).unwrap(),
    );
    assert_eq!(fine.alignment(), 4096);
    assert_eq!(coarse.alignment(), emit::SERVING_ALIGN);
    assert_ne!(
        fine.spans()[0].offset,
        coarse.spans()[0].offset,
        "the two placements are genuinely different",
    );

    for object in ["embed", "layer.0.expert_down_bank", "layer.0.norm"] {
        assert_eq!(
            fine.blocks(object).unwrap().iter().collect::<Vec<_>>(),
            coarse.blocks(object).unwrap().iter().collect::<Vec<_>>(),
            "{object}'s blocks moved with the alignment",
        );
    }
    fine.verify_all().unwrap();
    coarse.verify_all().unwrap();
}

fn the_header_door_and_the_mapping_door_say_the_same_thing() {
    let fixture = Fixture::write("doors", 4096);
    let manifest = serve::read_head(&fixture.path).unwrap();
    let artifact = Artifact::open(&fixture.path).unwrap();
    assert_eq!(&manifest, artifact.manifest());
    assert_eq!(serve::sequence(&manifest), artifact.sequence());
}

fn every_weight_carries_a_layout_ztensor_itself_defines() {
    let fixture = Fixture::write("layouts", 4096);
    let manifest = ztensor::read::manifest_of(&fixture.path).unwrap().unwrap();
    for (name, object) in &manifest.objects {
        let layout = object.layout.as_deref();
        assert!(
            !layout.is_some_and(|it| it.starts_with("pie.")),
            "{name} carries the pie layout {layout:?}; the file profile adds attributes and \
             not layouts, and a stripped object under a pie layout is one a generic \
             reader must refuse to interpret",
        );
        assert!(
            layout.is_none_or(|it| it.starts_with("zt.") || it.starts_with("gguf.")),
            "{name} carries the unregistered layout {layout:?}",
        );
    }
}

fn restate(from: &Path, to: &Path, edit: impl FnOnce(&mut Value)) {
    const FOOTER: usize = 40;
    let raw = std::fs::read(from).unwrap();
    let footer = &raw[raw.len() - FOOTER..];
    let at = u64::from_le_bytes(footer[0..8].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(footer[8..16].try_into().unwrap()) as usize;

    let mut manifest = cbor::decode(&raw[at..at + len]).unwrap();
    let Value::Map(entries) = &mut manifest else {
        panic!("a manifest that is not a map");
    };
    let mut edit = Some(edit);
    for (key, value) in entries.iter_mut() {
        if matches!(key, Value::Text(key) if key == "attributes")
            && let Some(edit) = edit.take()
        {
            edit(value);
        }
    }

    let encoded = cbor::encode(&manifest).unwrap();
    let mut out = raw[..at].to_vec();
    out.extend_from_slice(&encoded);
    let digest = xxhash_rust::xxh3::xxh3_64(&encoded);
    let mut footer = [0u8; FOOTER];
    footer[0..8].copy_from_slice(&(at as u64).to_le_bytes());
    footer[8..16].copy_from_slice(&(encoded.len() as u64).to_le_bytes());
    footer[16..24].copy_from_slice(&digest.to_le_bytes());
    footer[24..28].copy_from_slice(&3u32.to_le_bytes());
    footer[32..40].copy_from_slice(&[0x89, b'Z', b'T', b'2', 0x0d, 0x0a, 0x1a, 0x0a]);
    out.extend_from_slice(&footer);
    std::fs::write(to, out).unwrap();
}

fn stamp(attributes: &mut Value, key: &str) {
    if let Value::Map(entries) = attributes {
        entries.push((
            Value::Text(key.to_string()),
            Value::Map(vec![(
                Value::Text("backend".to_string()),
                Value::Text("cuda".to_string()),
            )]),
        ));
    }
}
