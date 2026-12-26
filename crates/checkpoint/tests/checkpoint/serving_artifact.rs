use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use checkpoint::file::emit::{self, Object, Payload};
use checkpoint::file::serve::{self, Artifact};
use checkpoint::layout::Records;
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
    a_flipped_byte_is_named_by_its_object_and_its_block();
    a_chunked_mount_is_verified_across_its_seams();
    a_walk_checks_what_it_reads();
}

/// A walk reads planes in any order and refuses a block that is not the one
/// its artifact states; one it reads part of it does not check.
fn a_walk_checks_what_it_reads() {
    use checkpoint::contract::{Expr, ModelContract, TensorContract};
    // Planes of many windows of a browser's mount, each of many blocks.
    let window = ztensor::memfs::LAZY_WINDOW;
    let fixture = Fixture::sized("walk", 4096, 4 * window);
    let bank = "layer.0.expert_down_bank";
    let scales = format!("{bank}.scales");
    let walk = |path: &Path, names: &[&str]| {
        let metadata = checkpoint::file::zt::parse(path).unwrap();
        let read = |name: &&str| {
            let plane = metadata.tensor_by_name(name).unwrap();
            let (shape, encoding) = (plane.shape.clone(), plane.encoding.clone());
            TensorContract::new(*name, Expr::Src((*name).to_string()), shape, encoding)
        };
        let contract = ModelContract {
            alignment: 256,
            tensors: names.iter().map(read).collect(),
            ..ModelContract::default()
        };
        let target = checkpoint::plan::StorageTarget::default();
        let plan = checkpoint::plan::compile_streaming(&metadata, &contract, target).unwrap();
        let mut sink = checkpoint::executor::sink::MemorySink::default();
        checkpoint::executor::Execution::new(&plan, path.parent().unwrap())
            .streaming()
            .sink(&mut sink)
            .run()
            .map(|_| sink.tensors)
    };
    let fake = Path::new("/nowhere/on/this/machine/walk.zt");
    let mount = || {
        let file = std::fs::File::open(&fixture.path).unwrap();
        let len = file.metadata().unwrap().len();
        let fetch = move |at: u64, into: &mut [u8]| {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = &file;
            file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
            file.read_exact(into).map_err(|e| e.to_string())
        };
        ztensor::memfs::mount_lazy(fake, len, Box::new(fetch));
        len
    };
    for names in [["embed", bank, &scales], [&scales, bank, "embed"]] {
        let read = walk(&fixture.path, &names).unwrap();
        assert!(read["embed"] == fixture.embed && read[bank] == fixture.codes);
        assert_eq!(read[&scales], fixture.scales);
        // A browser's mount, which lets a window go once others are read: it
        // is asked for each byte about once, and for a run of them at a time.
        let len = mount();
        assert!(walk(fake, &names).unwrap() == read);
        let asked = ztensor::memfs::lazy_stats(fake).unwrap();
        assert!(asked.bytes < len + 4 * window, "{asked:?} of {len}");
        assert!(asked.requests < len / window / 2, "{asked:?} of {len}");
    }
    // In the block the codes end and the scales begin in.
    flip(&fixture.path, bank, 8 * window + 5);
    mount();
    walk(&fixture.path, &["embed", bank]).unwrap();
    for names in [[bank, &scales], [&scales, bank]] {
        for path in [&fixture.path, fake] {
            let why = walk(path, &names).unwrap_err().to_string();
            assert!(
                why.contains(&format!("block {} of {bank:?}", 8 * window / BLOCK)),
                "{why}"
            );
        }
    }
    ztensor::memfs::unmount(fake);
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
    let refused = artifact.verify_blocks(&[("layer.0.expert_down_bank", 1)]);
    assert_eq!(refused.unwrap_err().to_string(), why);

    // A load that reads the block whole is refused; one that takes a part of
    // it, or none, is not.
    let reads = |from: u64, upto: u64| {
        let at = artifact.manifest().objects["layer.0.expert_down_bank"]
            .blob
            .offset;
        artifact.verify_reads(&serve::Reads::of(
            std::iter::once(at + from..at + upto).collect(),
        ))
    };
    let refused = reads(0, blob).unwrap_err().to_string();
    assert_eq!(refused, why);
    assert_eq!(reads(0, BLOCK + 8192).unwrap(), 1);
    assert_eq!(reads(0, BLOCK).unwrap(), 0);

    // A row a fire reads for want of a slot checks the block it lies in; a
    // cut through the rows checks none it takes a part of.
    let bank = artifact.manifest().objects["layer.0.expert_down_bank"]
        .blob
        .offset;
    let served = Artifact::open(&fixture.path).unwrap();
    let mut first = serve::FirstReads::of(std::sync::Arc::new(served), 0);
    let mut missed = |piece| first.missed(std::iter::once(piece));
    let row = serve::Piece::rows(bank + BLOCK + 512, 16);
    missed(serve::Piece::rows(bank + 512, 16)).unwrap();
    missed(serve::Piece { cut: true, ..row }).unwrap();
    let refused = missed(row).unwrap_err();
    assert!(refused.contains(&why), "{refused}");

    artifact.verify(&["layer.0.norm", "embed"]).unwrap();
    assert_eq!(
        artifact.plane("layer.0.expert_down_bank.scales").unwrap(),
        fixture.scales,
    );
}
