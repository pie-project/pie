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
            &Default::default(),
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
    a_table_read_by_rows_is_checked_by_the_pages_its_rows_lie_in();
    an_artifact_of_another_version_is_to_be_imported_again();
}

/// A prompt's rows are read and checked by the pages they lie in, with the
/// digests of those: the bytes asked of the file are bounded by the rows.
fn a_table_read_by_rows_is_checked_by_the_pages_its_rows_lie_in() {
    const ROWS: u64 = 40_000;
    const ROW: u64 = 520;
    let dir = tmpdir("rows");
    let path = dir.join("rows.zt");
    let bytes: Vec<u8> = (0..ROWS * ROW).map(|at| (at / 7 % 251) as u8).collect();
    let mut writer =
        checkpoint::file::write::Writer::create_serving(&path, &Default::default(), records())
            .unwrap();
    writer.read_by_rows("table");
    for name in ["table", "whole"] {
        let decl = checkpoint::types::TensorDecl {
            id: checkpoint::types::TensorId(0),
            name: name.into(),
            shape: vec![ROWS as i64, ROW as i64],
            encoding: checkpoint::types::Encoding::Raw(checkpoint::types::DType::U8),
            alignment: 1,
            visibility: Default::default(),
        };
        writer.add_tensor(&decl, &bytes).unwrap();
    }
    writer.finish().unwrap();
    let reads = |path: &Path| {
        let artifact = std::sync::Arc::new(Artifact::open(path).unwrap());
        let at = artifact.manifest().objects["table"].blob.offset;
        let first = serve::FirstReads::of(artifact.clone(), 0);
        (artifact, move |rows: &[u64]| {
            first.missed(
                rows.iter()
                    .map(|row| serve::Piece::rows(at + row * ROW, ROW)),
            )
        })
    };

    let (artifact, missed) = reads(&path);
    let table = artifact.blocks("table").unwrap();
    assert_eq!(table.block_bytes(), checkpoint::ROW_BLOCK_BYTES);
    assert_eq!(artifact.blocks("whole").unwrap().block_bytes(), BLOCK);
    let prompt: Vec<u64> = (0..100).map(|token| token * 397 % ROWS).collect();
    missed(&prompt).unwrap();
    let pages = (table.count() * 8).div_ceil(ztensor::format::DIGEST_PAGE);
    assert!(pages > 2, "{pages}");
    let bound =
        prompt.len() as u64 * 2 * table.block_bytes() + pages * ztensor::format::DIGEST_PAGE;
    let asked = artifact.checked_bytes();
    assert!(
        (prompt.len() as u64 * ROW..=bound).contains(&asked),
        "{asked} of {bound}"
    );
    missed(&prompt).unwrap();
    assert_eq!(artifact.checked_bytes(), asked, "checked once");
    artifact.verify_all().unwrap();
    assert!(walk(&path, &["table"]).unwrap()["table"] == bytes);

    // A bad byte is found where a row of its block is read, each time, and
    // not before.
    let bad = 397 * ROW + 3;
    flip(&path, "table", bad);
    let (_, missed) = reads(&path);
    missed(&[0, 300, 500, ROWS - 1]).unwrap();
    for _ in 0..2 {
        let why = missed(&[300, 397]).unwrap_err();
        let block = bad / checkpoint::ROW_BLOCK_BYTES;
        assert!(
            why.contains(&format!("block {block} of \"table\"")),
            "{why}"
        );
    }
    let every = serve::Reads::of(std::iter::once(0..artifact.mapped_len()).collect());
    let why = Artifact::open(&path).unwrap().verify_reads(&every);
    assert!(why.unwrap_err().to_string().contains("of \"table\""));
    let why = walk(&path, &["table"]).unwrap_err().to_string();
    assert!(why.contains("of \"table\""), "{why}");

    // So is a bad digest.
    let blob = &artifact.manifest().objects["table"].blob;
    let digests = blob.blocks.as_ref().unwrap().digests(blob.length);
    std::fs::write(&path, {
        let mut file = std::fs::read(&path).unwrap();
        file[blob.offset as usize..][..bytes.len()].copy_from_slice(&bytes);
        file[digests.end as usize - 1] ^= 1;
        file
    })
    .unwrap();
    let (_, missed) = reads(&path);
    missed(&prompt[..2]).unwrap();
    let why = missed(&[ROWS - 1]).unwrap_err();
    assert!(
        why.contains(&format!("page {} of the block digests", pages - 1)),
        "{why}"
    );
    assert!(why.contains("\"table\""), "{why}");

    // A pass of few rows starts no thread that waits on the disk.
    std::fs::write(&path, {
        let mut file = std::fs::read(&path).unwrap();
        file[digests.end as usize - 1] ^= 1;
        file
    })
    .unwrap();
    let served = std::sync::Arc::new(Artifact::open(&path).unwrap());
    let at = blob.offset;
    let first = serve::FirstReads::of(served, 0);
    let row = |row: u64| serve::Piece::rows(at + row * ROW, ROW);
    first.missed((0..2).map(row)).unwrap();
    assert_eq!(first.lanes(), 0);

    // A page that does not read is refused by its weight's name, not by the
    // end of the process: here of a file cut short once it was opened.
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(at + (ROWS / 2 * ROW).next_multiple_of(1 << 16))
        .unwrap();
    let why = first.missed((0..ROWS).step_by(16).map(row)).unwrap_err();
    assert!(
        why.contains("\"table\" at ") && why.contains(serve::REIMPORT),
        "{why}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn an_artifact_of_another_version_is_to_be_imported_again() {
    let fixture = Fixture::write("version", 4096);
    let mut file = std::fs::read(&fixture.path).unwrap();
    let footer = file.len() - ztensor::format::FOOTER_LEN as usize;
    file[footer + 24..footer + 28].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(&fixture.path, file).unwrap();
    assert!(serve::is_artifact(&fixture.path));
    let why = Artifact::open(&fixture.path).unwrap_err().to_string();
    assert!(
        why.contains("version 3") && why.contains(serve::REIMPORT),
        "{why}"
    );
}

/// What a load reads of the planes `names` of the artifact at `path`.
fn walk(
    path: &Path,
    names: &[&str],
) -> Result<std::collections::HashMap<String, Vec<u8>>, checkpoint::error::Error> {
    use checkpoint::contract::{Expr, ModelContract, TensorContract};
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
}

/// A walk reads planes in any order and refuses a block that is not the one
/// its artifact states; one it reads part of it does not check.
fn a_walk_checks_what_it_reads() {
    // Planes of many windows of a browser's mount, each of many blocks.
    let window = ztensor::memfs::LAZY_WINDOW;
    let fixture = Fixture::sized("walk", 4096, 4 * window);
    let bank = "layer.0.expert_down_bank";
    let scales = format!("{bank}.scales");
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
    let first = serve::FirstReads::of(std::sync::Arc::new(served), 0);
    let missed = |piece| first.missed(std::iter::once(piece));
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
