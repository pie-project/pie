//! A guest program's state lies in its instance's and its pair's places in
//! the pool (`Engine::guest_state`, `backend_gpu::guest::state`): an
//! evacuation is all or nothing, a move its
//! rebind refuses leaving every chunk as it stood.

use backend_gpu::backend::{Buffer as _, Failing};
use engine::ChannelId;
use engine::chunk::Evacuation;
use engine::program::{InstanceId, ScratchPlace};

use super::outputs::{Bound, Loaded, bound};
use crate::backend;

/// Logical chunk `chunk`'s bytes as they stand, read through the chunk
/// table.
fn read_chunk(engine: &backend::Engine, chunk: u32) -> Vec<u8> {
    let pools = engine.loaded().expect("loaded").pools();
    let mut out = vec![0u8; pools.chunk_facts().chunk_bytes as usize];
    let (buffer, at) = pools.chunk_place(chunk).expect("the chunk's place");
    buffer.read(at, &mut out).expect("the chunk reads");
    out
}

/// `Engine::evacuate` is all or nothing. Instance A's state lies in a run
/// of two whole chunks, and an evacuation moves the run's head onto the
/// chunk A's tables lie in, segment 0's last: the pool takes the move, and
/// the rebind refuses it by name (the run would cross the segment's end)
/// after the copies were recorded. Nothing moved: the chunk table and the
/// bytes of both chunks are as they stood, A fires on.
#[test]
fn an_evacuation_refused_at_its_rebind_moves_nothing() {
    let Some(mut bound) = bound("guest-state-evacuate-refused") else {
        return;
    };
    let top = bound
        .loaded
        .engine
        .loaded()
        .expect("loaded")
        .pools()
        .chunk_facts()
        .segment_chunks;
    assert!(top >= 32, "segment 0 holds the test's chunks: {top}");
    let per = bound.slots.instance.expect("an Instance shape").per_chunk;
    let (tables, head) = (top - 1, top - 24);
    let run = ScratchPlace::Chunks {
        run: 2,
        pieces: vec![head],
    };
    let (a, channels, binding) = bound.bind_at(1, Some(run));
    assert!(
        binding
            .instance_slots
            .iter()
            .all(|&slot| slot / per == tables),
        "A's tables lie in chunk {tables}: {:?}",
        binding.instance_slots
    );
    assert_eq!(
        bound.pass(a, &channels, 5).0,
        bound.argmax(5),
        "A reads its row from its run"
    );

    let Loaded { engine, .. } = &mut bound.loaded;
    let table = engine::Pool::chunk_table(engine).expect("the engine's chunk table");
    let (head_bytes, table_bytes) = (read_chunk(engine, head), read_chunk(engine, tables));
    let onto = table
        .physical(tables)
        .expect("the tables' chunk lies somewhere");
    let refused = engine::Pool::evacuate(
        engine,
        &Evacuation {
            moves: vec![(head, onto)],
        },
    )
    .expect_err("A's run would cross segment 0's end");
    assert!(
        matches!(&refused, engine::Error::Program(why) if why.contains("one segment")),
        "refused at the rebind, by the run's place: {refused}"
    );
    assert_eq!(
        engine::Pool::chunk_table(engine).expect("the chunk table"),
        table,
        "the table stands"
    );
    assert!(
        read_chunk(engine, tables) == table_bytes,
        "nothing copied over A's tables"
    );
    assert!(read_chunk(engine, head) == head_bytes, "A's run stands");
    assert_eq!(
        bound.pass(a, &channels, 2).0,
        bound.argmax(2),
        "A fires on from where it lay"
    );
    let _ = std::fs::remove_dir_all(&bound.loaded.dir);
}

/// A bound instance, the chunk its tables lie in, and an evacuation moving
/// it onto a free chunk, filled first.
struct Moving {
    bound: Bound,
    instance: InstanceId,
    channels: Vec<ChannelId>,
    evacuation: Evacuation,
}

fn moving(name: &str) -> Option<Moving> {
    let mut bound = bound(name)?;
    let (instance, channels, binding) = bound.bind(1);
    let per = bound.slots.instance.expect("an Instance shape").per_chunk;
    let tables = binding.instance_slots[0] / per;
    assert!(
        (binding.instance_slots.iter()).all(|&slot| slot / per == tables),
        "its tables lie in one chunk: {:?}",
        binding.instance_slots
    );
    assert_eq!(bound.pass(instance, &channels, 5).0, bound.argmax(5));
    let pools = bound.loaded.engine.loaded().expect("loaded").pools();
    let free = tables - 20;
    let (buffer, at) = pools.chunk_place(free).expect("the free chunk's place");
    let fill = vec![0x7f; pools.chunk_facts().chunk_bytes as usize];
    buffer.write_shared(at, &fill).expect("the chunk fills");
    let onto = pools
        .chunk_table()
        .physical(free)
        .expect("it lies somewhere");
    Some(Moving {
        bound,
        instance,
        channels,
        evacuation: Evacuation {
            moves: vec![(tables, onto)],
        },
    })
}

/// An evacuation whose copies the queue refuses, or takes and does not
/// land, leaves the chunk table and the guests' claims as they stood: what
/// was to move reads on from where it lies, and the same evacuation is taken
/// the next time.
#[test]
fn an_evacuation_that_does_not_land_leaves_the_table_as_it_stood() {
    let Some(Moving {
        mut bound,
        instance,
        channels,
        evacuation,
    }) = moving("guest-state-evacuate-unlanded")
    else {
        return;
    };
    let table =
        |bound: &Bound| engine::Pool::chunk_table(&bound.loaded.engine).expect("the chunk table");
    let stood = table(&bound);
    for (how, token) in [(Failing::Refused, 9), (Failing::Unlanded, 3)] {
        let engine = &mut bound.loaded.engine;
        (engine.loaded().expect("loaded").device()).fail_next(how);
        engine::Pool::evacuate(engine, &evacuation).expect_err("its copies do not land");
        assert_eq!(table(&bound), stood, "{how:?}: the table stands");
        assert_eq!(
            bound.pass(instance, &channels, token).0,
            bound.argmax(token),
            "{how:?}: it fires on from where it lies"
        );
    }
    engine::Pool::evacuate(&mut bound.loaded.engine, &evacuation).expect("it lands now");
    assert_ne!(table(&bound), stood);
    assert_eq!(
        bound.pass(instance, &channels, 2).0,
        bound.argmax(2),
        "it fires on from where it went"
    );
    let _ = std::fs::remove_dir_all(&bound.loaded.dir);
}
