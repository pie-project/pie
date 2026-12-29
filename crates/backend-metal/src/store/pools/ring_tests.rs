use super::{Buffer, Context, Fault, Handles, Pools, ShapeId};
use crate::inputs::Region;
use crate::mapping::Mapping;
use crate::store::streamed::{Cache, Plane, Shape, WEIGHTS};
use engine::chunk::WeightKind;
use std::os::unix::fs::FileExt;

struct Fixture {
    pools: Pools,
    handles: Handles,
    file: std::fs::File,
    ring_at: u64,
}

impl Fixture {
    fn new(device: &Context, planes: usize, kind: WeightKind) -> Self {
        let path =
            std::env::temp_dir().join(format!("pie-ring-read-{kind:?}-{}", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("weight file");
        std::fs::remove_file(&path).expect("unlink the owned temporary file");
        file.write_all_at(&vec![1; 24 * planes], 0)
            .expect("write weights");
        let mapping =
            Mapping::of_file(file.try_clone().expect("clone"), path).expect("serving file");
        Self::over(device, planes, kind, 8, file, mapping, 0)
    }

    /// `planes` weights of three atoms of `stride` bytes each, one after
    /// another from `at` in the file `mapping` maps.
    fn over(
        device: &Context,
        planes: usize,
        kind: WeightKind,
        stride: u64,
        file: std::fs::File,
        mapping: std::sync::Arc<Mapping>,
        at: u64,
    ) -> Self {
        let mut pools = Pools::listed_over(device, 16 << 20, 8, 8, 16 << 20, 2).expect("pool");
        let shape = Shape {
            id: ShapeId(WEIGHTS),
            kind,
            slot_bytes: stride * planes as u64,
            per_chunk: (16 << 20) / (stride as u32 * planes as u32),
            count: 3,
            floor: 1,
            floor_only: false,
            pieces: 1,
            name: "test ring".into(),
            planes: (0..planes)
                .map(|param| Plane {
                    param,
                    atom: 0,
                    entries: 3,
                    stride,
                    pieces: 1,
                    piece: stride,
                    piece_rows: 1,
                    at: stride * param as u64,
                    bytes: 3 * stride,
                    counts: param == 0,
                    share: None,
                })
                .collect(),
        };
        let ring_at = pools.table_run.0 + Cache::table_bytes_for(&shape);
        let handles = Handles::new();
        let weight = Buffer::zeroed(device, 3 * stride).expect("weight buffer");
        let handle = handles.bind(&weight, 0, 3 * stride).expect("weight handle");
        let cache = Cache::open(
            device,
            &handles,
            shape,
            |_| Some(handle),
            |p| Some((mapping.clone(), at + 3 * stride * p as u64)),
        )
        .expect("cache");
        pools
            .seat_weights(device, &handles, vec![cache], &[true])
            .expect("ring");
        Self {
            pools,
            handles,
            file,
            ring_at,
        }
    }
}

#[test]
fn a_short_ring_read_does_not_seat_the_row() {
    let device = Context::bind().expect("Metal");
    let Fixture {
        mut pools,
        file,
        ring_at,
        ..
    } = Fixture::new(&device, 1, WeightKind::Rows);
    let read = pools.ring_seat(0, &[0, 1], 1, 0).expect("two rows");
    assert_eq!(read, 16, "both rows are read from the file");
    file.set_len(17).expect("shorten third row");
    let fault = pools.ring_seat(0, &[0, 2], 2, 1).unwrap_err();
    assert!(
        matches!(fault, Fault::Mapped { step: "read", .. }),
        "{fault:?}"
    );
    file.write_all_at(&[9; 8], 0)
        .expect("change the kept row on disk");
    file.write_all_at(&[3; 8], 16).expect("restore third row");
    let read = pools
        .ring_seat(0, &[0, 2], 3, 2)
        .expect("read third row again");
    assert_eq!(read, 8, "only the third row is read: the kept row is a hit");
    let mut bytes = [0; 16];
    pools
        .pool
        .read(ring_at, &mut bytes)
        .expect("read the two slots");
    assert_eq!(&bytes[8..], &[3; 8], "the restored row must be read again");
    assert_eq!(&bytes[..8], &[1; 8], "the kept row must remain a hit");
    assert_eq!(pools.first_unseated(0, &[1]), Some(1));

    let shape = &pools.weight_caches[0].shape;
    let floor = Cache::ring_bytes_for(shape);
    let chunk = pools.chunk_bytes();
    let first = 3 * shape.per_chunk;
    let mut residency = engine::chunk::WeightResidency {
        staging: vec![(shape.id, vec![first, first + 1, first + shape.per_chunk])],
        ..Default::default()
    };
    assert_eq!(pools.private_weight_bytes(), floor);
    pools.ring_relend(&residency).unwrap();
    assert_eq!(pools.private_weight_bytes(), floor + 2 * chunk);
    residency.staging[0].1.pop();
    pools.ring_relend(&residency).unwrap();
    assert_eq!(pools.private_weight_bytes(), floor + chunk);
}

#[test]
fn the_ring_publishes_the_triggering_table_last() {
    let device = Context::bind().expect("Metal");
    let Fixture {
        mut pools,
        handles,
        ring_at,
        ..
    } = Fixture::new(&device, 3, WeightKind::Expert);
    let mut cache = pools.weight_caches.pop().expect("expert cache");
    // Overlap the three address tables so the last real write wins for each row.
    let table = Buffer::zeroed(&device, 24).expect("shared address table");
    cache
        .lay(&handles, |bytes| {
            if bytes != table.bytes() {
                return pools.run_table(&device, bytes);
            }
            let mut region = Region::unplaced(bytes, table.clone());
            region.host_at(vec![(0, bytes, table.host_span(0, bytes)?)]);
            Ok(region)
        })
        .expect("lay overlapping address tables");
    let vacant = cache.vacant_at(2).expect("last plane's vacant address");
    let no_loans = |_| panic!("fixture has no lent slots");
    for atom in 0..3u32 {
        let param = atom as usize;
        let entry = 8 * u64::from(atom);
        let landed = u64::from(atom);
        assert_eq!(
            cache
                .ring_seat(param, &[atom], landed + 1, landed, &no_loans, |fills| {
                    assert!(pools.fill_hosted(fills)?.is_empty());
                    let mut bytes = [0; 24];
                    pools.pool.read(ring_at, &mut bytes)?;
                    assert_eq!(bytes, [1; 24], "all file bytes have landed");
                    assert_eq!(table.as_slice(entry, 8)?, &vacant.to_le_bytes());
                    Ok(())
                })
                .expect("fill"),
            Ok(())
        );
        assert_eq!(
            table.as_slice(entry, 8).expect("published address"),
            &pools.pool.address(ring_at + entry).to_le_bytes(),
            "the triggering plane must be written after both companions"
        );
    }
}

/// An expert is checked against the file's digests when a slot is first
/// filled from it: a changed byte of one is refused by its weight's name and
/// seats nothing, and the experts beside it are served.
#[test]
fn a_damaged_expert_is_refused_where_a_slot_is_first_filled_from_it() {
    use checkpoint::file::emit::{self, Object};
    use checkpoint::file::serve::{Artifact, FirstReads};
    // (a digest covers 1 MiB: each expert a block of its own)
    const EXPERT: u64 = 1 << 20;
    let device = Context::bind().expect("Metal");
    let path = std::env::temp_dir().join(format!("pie-damaged-expert-{}.zt", std::process::id()));
    let bytes: Vec<u8> = (0..3 * EXPERT).map(|at| (at % 251) as u8).collect();
    emit::write(
        &path,
        &checkpoint::layout::Records::canonical(),
        &std::collections::BTreeMap::new(),
        EXPERT,
        &[Object::leaf(
            "bank",
            vec![3, EXPERT],
            ztensor::Leaf::U8,
            &bytes,
        )],
        |o, p, _| panic!("{o}/{p} is not streamed here"),
    )
    .expect("the artifact writes");
    let artifact = Artifact::open(&path).expect("the artifact opens");
    let at = artifact.manifest().objects["bank"].blob.offset;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .expect("the file opens");
    let damaged = at + EXPERT + 100;
    file.write_all_at(&[!bytes[(damaged - at) as usize]], damaged)
        .expect("change a byte of expert 1");
    let mapping = Mapping::of_file(file.try_clone().expect("clone"), path.clone()).expect("map");
    let Fixture { mut pools, .. } =
        Fixture::over(&device, 1, WeightKind::Expert, EXPERT, file, mapping, at);
    pools.check_fills(Some(FirstReads::of(std::sync::Arc::new(artifact), 0)));

    pools.ring_seat(0, &[0], 1, 0).expect("expert 0 is whole");
    for seq in [2, 3] {
        let why = pools.ring_seat(0, &[1], seq, seq - 1).unwrap_err();
        assert!(why.to_string().contains("block 1 of \"bank\""), "{why}");
        assert_eq!(pools.first_unseated(0, &[1]), Some(1), "nothing is seated");
    }
    pools.ring_seat(0, &[2], 4, 3).expect("expert 2 is whole");
    let _ = std::fs::remove_file(&path);
}
