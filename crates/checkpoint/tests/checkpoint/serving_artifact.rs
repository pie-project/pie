use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use checkpoint::error::Error;
use checkpoint::file::emit::{self, Object, Payload};
use checkpoint::file::serve::{self, Artifact};
use checkpoint::serving::{self, Field, PROFILE, Stamp};
use ztensor::format::cbor::{self, Value};
use ztensor::{Leaf, Term};

const BLOCK: u64 = serving::BLOCK_BYTES;

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie_serving_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn stamp() -> Stamp {
    Stamp {
        serving: serving::PROFILE.to_string(),
        backend: "cuda".to_string(),
        deployment: "qwen_3".to_string(),
        layout_revision: 1,
        adapters_zeroed: true,
        package: "qwen_3".to_string(),
        package_digest: "0".repeat(64),
    }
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
            leaf("__meta__/model/descriptor", b"{\"deployment\":\"qwen_3\"}"),
        ];
        emit::write(
            path,
            &stamp(),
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
            checkpoint::file::meta::VERSION_KEY.to_string(),
            "0.4.0".to_string(),
        ),
        (
            checkpoint::file::meta::SOURCE_KEY.to_string(),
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
    the_stamp_comes_back_whole_and_a_mismatch_names_the_field();
    a_profile_version_this_build_does_not_implement_is_not_a_broken_file();
    an_open_hashes_nothing_and_a_verify_is_what_finds_the_rot();
    a_flipped_byte_is_named_by_its_object_and_its_block();
    an_entry_subset_verify_reaches_only_its_own_blocks();
    a_prefix_of_the_sequence_verifies_without_reading_the_rest();
    a_file_written_at_one_alignment_verifies_under_another();
    the_header_door_and_the_mapping_door_say_the_same_thing();
    a_deployment_built_the_same_way_accepts_the_artifact();
    an_artifact_for_another_shell_is_refused_naming_the_field();
    a_tp1_artifact_stripped_of_its_serving_key_is_an_ordinary_checkpoint();
    every_weight_carries_a_layout_ztensor_itself_defines();
    a_mounted_artifact_is_served_and_verified_out_of_memory();
    a_chunked_mount_is_verified_across_its_seams();
    an_artifact_states_its_layout_and_a_programs_entry();
}

fn an_artifact_states_its_layout_and_a_programs_entry() {
    let fixture = Fixture::write("layout", 4096);
    let layout = serve::layout_of(&fixture.path).unwrap();
    assert_eq!(layout, Some(checkpoint::layout::Layout::of("cuda")));
    // A package's import names no entry.
    assert_eq!(serve::source_of(&fixture.path).unwrap(), None);

    let program = fixture.dir.join("program.zt");
    let bytes = plane(9, 4096);
    emit::write(
        &program,
        &Stamp::of("metal", "").with_package("tiny_lm.poem", "d1"),
        &provenance(),
        4096,
        &[leaf("embed", &bytes)],
        |object, plane, _| panic!("{object}/{plane} is handed in"),
    )
    .unwrap();
    let layout = serve::layout_of(&program).unwrap().unwrap();
    assert_eq!(layout.check("metal"), Ok(()));
    assert_eq!(layout.check("cuda").unwrap_err().field, "backend");
    let source = serve::source_of(&program).unwrap().unwrap();
    assert_eq!(
        source,
        checkpoint::layout::Source {
            entry: "tiny_lm".to_string(),
            digest: "d1".to_string(),
        }
    );

    // A file of the older stamp alone is imported again.
    let older = fixture.dir.join("older.zt");
    restate(&fixture.path, &older, |attributes| {
        strip(attributes, checkpoint::layout::LAYOUT);
    });
    let why = serve::layout_of(&older).unwrap_err().to_string();
    assert!(
        why.contains("pie.serving/1") && why.contains("import it again"),
        "{why}"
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
    assert_eq!(artifact.stamp(), &stamp());
    assert_eq!(&*artifact.object_bytes("embed").unwrap(), fixture.embed);
    assert_eq!(
        &*artifact.object_bytes("layer.0.norm").unwrap(),
        fixture.norm
    );
    let err = artifact.object("embed").unwrap_err().to_string();
    assert!(err.contains("two chunks"), "{err}");
    assert!(artifact.plane("embed").is_err());
    artifact.verify_all().unwrap();
    assert_eq!(serve::stamp_of(fake).unwrap(), Some(stamp()));
    assert_eq!(serve::read_head(fake).unwrap().0, stamp());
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
    assert_eq!(artifact.stamp(), &stamp());
    assert_eq!(artifact.plane("embed").unwrap(), fixture.embed);
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank.scales").unwrap(),
        fixture.scales,
    );
    artifact.verify_all().unwrap();
    assert_eq!(serve::stamp_of(fake).unwrap(), Some(stamp()));
    assert_eq!(serve::read_head(fake).unwrap().0, stamp());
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
    assert!(serving::tiling_fault(&spans, artifact.alignment()).is_none());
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

fn the_stamp_comes_back_whole_and_a_mismatch_names_the_field() {
    let fixture = Fixture::write("stamp", 4096);
    let artifact = Artifact::open(&fixture.path).unwrap();
    assert_eq!(artifact.stamp(), &stamp());
    artifact.check(&stamp()).unwrap();

    let wants = |mutate: fn(&mut Stamp)| {
        let mut deployment = stamp();
        mutate(&mut deployment);
        artifact.check(&deployment).unwrap_err()
    };
    for (field, mismatch) in [
        (Field::Backend, wants(|it| it.backend = "metal".to_string())),
        (
            Field::Deployment,
            wants(|it| it.deployment = "qwen_3-bf16".to_string()),
        ),
        (Field::LayoutRevision, wants(|it| it.layout_revision = 2)),
    ] {
        assert_eq!(mismatch.field, field);
        let sentence = mismatch.refuse(&fixture.path.to_string_lossy());
        assert!(sentence.contains(field.key()), "{sentence}");
        assert!(sentence.contains(&mismatch.artifact), "{sentence}");
        assert!(sentence.contains(&mismatch.deployment), "{sentence}");
        assert!(sentence.contains("nothing here deletes it"), "{sentence}");
        assert!(sentence.contains("ztensor import --force"), "{sentence}");
    }
    assert!(fixture.path.exists(), "a refusal deleted the artifact");
}

fn a_profile_version_this_build_does_not_implement_is_not_a_broken_file() {
    let fixture = Fixture::write("version", 4096);
    let future = fixture.dir.join("future.zt");
    restate(&fixture.path, &future, |attributes| {
        rename(attributes, PROFILE, "pie.serving/2");
    });
    let why = Artifact::open(&future).unwrap_err();
    assert!(matches!(why, Error::Unsupported(_)), "{why}");
    assert!(format!("{why}").contains("re-import"), "{why}");
    assert!(format!("{why}").contains("pie.serving/2"), "{why}");
    let why = format!("{why}");
    assert!(why.contains("nothing here deletes it"), "{why}");
    assert!(
        why.contains(&format!(
            "ztensor import --force {}",
            future.to_string_lossy()
        )),
        "{why}",
    );
    assert!(future.exists(), "a refusal deleted the artifact");

    let plain = fixture.dir.join("plain.zt");
    strip_every_serving_key(&fixture.path, &plain);
    let why = Artifact::open(&plain).unwrap_err();
    assert!(matches!(why, Error::Checkpoint(_)), "{why}");
    assert!(format!("{why}").contains("ordinary checkpoint"), "{why}");
    assert!(
        format!("{why}").contains("nothing here deletes it"),
        "{why}"
    );
}

fn an_open_hashes_nothing_and_a_verify_is_what_finds_the_rot() {
    let fixture = Fixture::write("split", 4096);
    flip(&fixture.path, "layer.0.norm", 3);

    let artifact = Artifact::open(&fixture.path).expect("a rotted file still opens");
    assert_eq!(artifact.stamp(), &stamp());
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
    let (stated, manifest) = serve::read_head(&fixture.path).unwrap();
    let artifact = Artifact::open(&fixture.path).unwrap();
    assert_eq!(&stated, artifact.stamp());
    assert_eq!(serving::sequence(&manifest), artifact.sequence());
}

fn a_deployment_built_the_same_way_accepts_the_artifact() {
    let mine = Stamp::of("cuda", "qwen_3");
    let deployment = Stamp::of("cuda", "qwen_3");
    mine.check(&deployment)
        .expect("a deployment built from the same facts accepts it");
}

fn an_artifact_for_another_shell_is_refused_naming_the_field() {
    let artifact = Stamp::of("cuda", "qwen_3");
    let deployment = Stamp::of("metal", "qwen_3");
    let why = artifact
        .check(&deployment)
        .expect_err("a cuda artifact is not servable on metal");
    assert_eq!(why.field, serving::Field::Backend);
    let said = why.refuse("/srv/pie/q3.zt");
    for wanted in ["backend", "\"cuda\"", "\"metal\"", "ztensor import --force"] {
        assert!(
            said.contains(wanted),
            "the refusal does not say {wanted:?}: {said}"
        );
    }
    // Parallelism suffixes (`-tpN`, `-ppN`, `-epN`) are decoupled from the
    // canonical serving `.zt` stamp so local TP/PP/EP slices read directly
    // from the single artifact with zero extra disk bytes (Rev 7 §2.3).
    let sharded = Stamp::of("cuda", "qwen_3-tp2");
    assert!(artifact.check(&sharded).is_ok());
    let pp_sharded = Stamp::of("cuda", "qwen_3-pp2-tp2");
    assert!(artifact.check(&pp_sharded).is_ok());
    // The kv a config caches at names the deployment and no plane.
    let bf16 = Stamp::of("cuda", "qwen_3-bf16-kv-bf16-tp2");
    assert!(
        bf16.check(&Stamp::of("cuda", "qwen_3-bf16-kv-e4m3-tp2"))
            .is_ok()
    );
    assert_eq!(
        bf16.check(&Stamp::of("cuda", "qwen_3-u4g64-kv-bf16-tp2"))
            .unwrap_err()
            .field,
        serving::Field::Deployment,
    );
}

fn a_tp1_artifact_stripped_of_its_serving_key_is_an_ordinary_checkpoint() {
    let fixture = Fixture::write("strip", 4096);
    let before = ztensor::read::manifest_of(&fixture.path).unwrap().unwrap();
    assert!(
        !serving_keys(before.attributes.as_ref().unwrap()).is_empty(),
        "the fixture had nothing to strip",
    );
    let stripped = fixture.dir.join("stripped.zt");
    strip_every_serving_key(&fixture.path, &stripped);

    let source = ztensor::Source::open(&stripped).unwrap();
    let after = source.provenance().as_root().unwrap().clone();
    assert_eq!(
        after.objects.keys().collect::<Vec<_>>(),
        before.objects.keys().collect::<Vec<_>>(),
    );
    for (name, object) in &after.objects {
        let was = &before.objects[name];
        assert_eq!(object.shape, was.shape, "{name}'s shape moved");
        assert_eq!(object.term, was.term, "{name}'s type moved");
        assert_eq!(object.layout, was.layout, "{name}'s layout moved");
        assert_eq!(object.blob, was.blob, "{name} moved");
    }
    let servable = Artifact::open(&fixture.path).unwrap();
    for name in after.objects.keys() {
        let tensor = source.tensor(name).unwrap();
        assert_eq!(
            tensor.map().unwrap(),
            servable.object(name).unwrap(),
            "{name}'s bytes changed",
        );
        tensor.verify().unwrap();
    }
    drop(servable);
    assert!(
        after.attributes.is_none() || serving_keys(after.attributes.as_ref().unwrap()).is_empty(),
    );
    let attributes = after.attributes.as_ref().unwrap();
    assert!(attributes.get(checkpoint::file::meta::SOURCE_KEY).is_some());
    assert_eq!(
        after.objects["layer.0.expert_down_bank"]
            .term
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("g32_e2m1_e8m0_n"),
    );

    let why = Artifact::open(&stripped).unwrap_err();
    assert!(format!("{why}").contains(PROFILE), "{why}");
    assert!(format!("{why}").contains("ordinary checkpoint"), "{why}");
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

fn strip_every_serving_key(from: &Path, to: &Path) {
    restate(from, to, |attributes| {
        for key in [
            PROFILE,
            checkpoint::layout::LAYOUT,
            checkpoint::layout::SOURCE,
        ] {
            strip(attributes, key);
        }
    });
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

fn serving_keys(attributes: &Value) -> Vec<String> {
    let Value::Map(entries) = attributes else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|(key, _)| match key {
            Value::Text(key) if key.starts_with("pie.serving/") => Some(key.clone()),
            _ => None,
        })
        .collect()
}

fn strip(attributes: &mut Value, key: &str) {
    if let Value::Map(entries) = attributes {
        entries.retain(|(spelled, _)| !matches!(spelled, Value::Text(it) if it == key));
    }
}

fn rename(attributes: &mut Value, from: &str, to: &str) {
    if let Value::Map(entries) = attributes {
        for (key, _) in entries.iter_mut() {
            if matches!(key, Value::Text(it) if it == from) {
                *key = Value::Text(to.to_string());
            }
        }
    }
}

#[test]
fn a_stamp_naming_a_programs_entry_alone_states_no_deployment_to_differ_by() {
    let wanted = Stamp::of("cuda", "tiny_lm");
    let entry = Stamp::of("cuda", "").with_package("tiny_lm.poem", "");
    assert_eq!(entry.check(&wanted), Ok(()));
    // What it does state is still checked.
    let elsewhere = entry.check(&Stamp::of("metal", "tiny_lm")).unwrap_err();
    assert_eq!(elsewhere.field, Field::Backend);
    // A stamp naming neither is no program's.
    let unnamed = Stamp::of("cuda", "").check(&wanted).unwrap_err();
    assert_eq!(unnamed.field, Field::Deployment);
}
