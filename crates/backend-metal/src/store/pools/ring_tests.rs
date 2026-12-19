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
        let mut pools = Pools::listed_over(device, 16 << 20, 8, 8, 16 << 20, 2).expect("pool");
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
        let shape = Shape {
            id: ShapeId(WEIGHTS),
            kind,
            slot_bytes: 8 * planes as u64,
            per_chunk: (16 << 20) / (8 * planes as u32),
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
                    stride: 8,
                    pieces: 1,
                    piece: 8,
                    piece_rows: 1,
                    at: 8 * param as u64,
                    bytes: 24,
                    counts: param == 0,
                    share: None,
                })
                .collect(),
        };
        let ring_at = pools.table_run.0 + Cache::table_bytes_for(&shape);
        let handles = Handles::new();
        let weight = Buffer::zeroed(device, 24).expect("weight buffer");
        let handle = handles.bind(&weight, 0, 24).expect("weight handle");
        let cache = Cache::open(
            device,
            &handles,
            shape,
            |_| Some(handle),
            |p| Some((mapping.clone(), 24 * p as u64)),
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
        pools,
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
