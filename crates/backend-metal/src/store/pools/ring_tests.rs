use super::{Buffer, Context, Fault, Handles, Pools, ShapeId, Tensor};
use crate::device::Pipelines;
use crate::kernels_metal::encode::{Arg as _, Encode as _, Fire, Grid};
use crate::mapping::Mapping;
use crate::store::streamed::{Cache, FileFills, Plane, Shape, Streamed, WEIGHTS};
use engine::chunk::WeightKind;
use poem_ir::Dtype;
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
    pools.ring_seat(0, &[0, 1], 1, 0).expect("two rows");
    file.set_len(17).expect("shorten third row");
    let fault = pools.ring_seat(0, &[0, 2], 2, 1).unwrap_err();
    assert!(
        matches!(fault, Fault::Mapped { step: "read", .. }),
        "{fault:?}"
    );
    file.write_all_at(&[9; 8], 0)
        .expect("change the kept row on disk");
    file.write_all_at(&[3; 8], 16).expect("restore third row");
    pools
        .ring_seat(0, &[0, 2], 3, 2)
        .expect("read third row again");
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
fn the_gpu_waits_until_ring_codes_are_published() {
    let device = Context::bind().expect("Metal");
    let Fixture {
        pools,
        handles,
        ring_at,
        ..
    } = Fixture::new(&device, 3, WeightKind::Expert);
    let cache = pools.cache_of(0).expect("expert cache");
    let tables: Vec<_> = cache
        .tables()
        .map(|(_, table)| match table {
            Streamed::Experts(table) => table.at,
            _ => panic!("expert table"),
        })
        .collect();
    let vacant: Vec<_> = (0..3)
        .map(|param| pools.ring_vacant_at(param).expect("vacant"))
        .collect();
    let (part, local) = pools.pool.locate(ring_at);
    let table_at =
        |table: &Tensor| ring_at - local + handles.get(table.buf).expect("table binding").offset();
    let read_address = |table: &Tensor| -> crate::error::Result<[u8; 8]> {
        let mut address = [0; 8];
        pools.pool.read(table_at(table), &mut address)?;
        Ok(address)
    };
    let fill = |fills: &[FileFills]| -> crate::error::Result<()> {
        let early = tables
            .iter()
            .map(read_address)
            .collect::<crate::error::Result<Vec<_>>>()?;
        assert!(pools.fill_hosted(fills)?.is_empty());
        let mut bytes = [0; 24];
        pools.pool.read(ring_at, &mut bytes)?;
        assert_eq!(bytes, [1; 24], "all file bytes have landed");
        // Model the point after the companion addresses are published, before codes.
        for (plane, table) in tables.iter().enumerate().skip(1) {
            let mut entry = crate::inputs::Region::unplaced(8, pools.pool.part_view(part).clone());
            entry.host_at(pools.pool.host_runs(table_at(table), 8)?);
            entry.write(
                0,
                &pools.pool.address(ring_at + 8 * plane as u64).to_le_bytes(),
            )?;
        }
        let (words, filled_at, value) = device.host_filled()?;
        let landed = Tensor::new(handles.bind(words, 0, words.bytes())?, 1, 3, Dtype::U32);
        let args = [
            landed.arg(),
            landed.arg_mut(),
            value.arg(),
            landed.arg(),
            1u32.arg(),
            tables[0].arg(),
            1u32.arg(),
            3u32.arg(),
            vacant[0].arg(),
            0i32.arg(),
            1u32.arg(),
        ];
        let frame = device.frame()?;
        let pipelines = Pipelines::new();
        let sink = crate::encode::Sink::new(&device, &frame, &pipelines, &handles);
        sink.fire(
            Fire::at("tp/exchange.metal", "host_await_seated")
                .apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &args,
        )
        .expect("encode the real expert wait");
        let pending = frame.commit_async(None)?;
        std::thread::sleep(std::time::Duration::from_millis(750));
        let passed = pending.landed();
        crate::device::host_service::land_word(filled_at, value);
        pending.wait()?;
        // A late GPU start cannot hide an early codes address.
        assert!(
            !passed && early[0] == vacant[0].to_le_bytes(),
            "GPU passed while the codes address should still be vacant (finished before signal: {passed})"
        );
        assert_eq!(&handles.read(landed.buf, 12)?[4..8], &[0; 4]);
        for (seen, zero) in early.iter().zip(&vacant) {
            assert_eq!(
                seen.as_slice(),
                &zero.to_le_bytes(),
                "an address was visible at the start of the file read"
            );
        }
        Ok(())
    };
    let no_loans = |_| panic!("fixture has no lent slots");
    assert_eq!(
        cache
            .ring_seat(0, &[0], 1, 0, &no_loans, fill)
            .expect("fill"),
        Ok(())
    );
    for (plane, table) in tables.iter().enumerate() {
        assert_eq!(
            read_address(table).expect("published address"),
            pools.pool.address(ring_at + 8 * plane as u64).to_le_bytes()
        );
    }
}
