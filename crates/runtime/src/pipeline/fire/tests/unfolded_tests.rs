use super::*;

/// At the contract's floor (a rung stating nothing holds its tokens of
/// own rows and as many carried) no rung's replay scratch holds more
/// carried rows than the largest rung's tokens: a fire carrying more is
/// refused by name, naming the bound, before anything is submitted;
/// own rows past it are another refusal's (the capacity of a fire).
#[test]
fn a_fire_carrying_past_the_largest_rung_is_refused_by_name() {
    let (_, stores) = pool_with_rungs_of(vec![(256, 2), (2048, 8)]);
    let carrying = |carried| FireRows { own: 5, carried };
    assert_eq!(replay_rung(&stores, 56, carrying(0), 0, 1, false), Ok(5));
    assert_eq!(
        replay_rung(&stores, 56, carrying(2048), 2048, 1, false),
        Ok(2048)
    );
    let host = replay_rung(&stores, 56, carrying(2049), 2049, 1, false).unwrap_err();
    assert!(
        host.contains("of 2048 tokens")
            && host.contains("2049 carried recurrent rows")
            && host.contains("fold what its lanes have written before they write more"),
        "{host}"
    );
    assert!(
        replay_rung(
            &stores,
            56,
            FireRows {
                own: 4096,
                carried: 0
            },
            0,
            1,
            false
        )
        .is_ok()
    );
}

/// [`pool_with_rungs`], with the model it is registered as.
pub(super) fn pool_with_rungs_of(
    act_chunks: Vec<(u32, u32)>,
) -> (usize, crate::store::registry::Stores) {
    pool_stating(act_chunks, Vec::new(), false)
}

pub(super) fn pool_stating(
    act_chunks: Vec<(u32, u32)>,
    act_replay: Vec<::engine::RungReplay>,
    rs_compact: bool,
) -> (usize, crate::store::registry::Stores) {
    let act_replay = if act_replay.is_empty() {
        act_chunks
            .iter()
            .map(|&(tokens, _)| crate::store::shared::rows_only(tokens))
            .collect()
    } else {
        act_replay
    };
    use ::engine::chunk::{
        ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole,
        SlotShape,
    };
    let shape = |id, kind: SlotKind, role| SlotShape {
        id: ShapeId(id),
        kind,
        slot_bytes: 1 << 20,
        slots_per_chunk: 1,
        sets_per_working_set: kind.sets_per_working_set(),
        rows: Vec::new(),
        pinned: None,
        role,
    };
    let list = |tokens| SlotKind::List {
        tokens,
        rate: 1,
        window: None,
    };
    let facts = ChunkFacts {
        chunk_bytes: 1 << 20,
        total_chunks: 16,
        segment_chunks: 16,
        segments: SegmentFacts {
            committed: 1,
            max: 1,
            growth: Growth::Fixed,
        },
        reserved: vec![ReservedRun {
            what: Reserved::Null,
            first: 0,
            chunks: 1,
        }],
        shapes: vec![
            shape(0, list(16), SlotRole::State),
            // One recurrent row an rs page, as Qwen3.5's.
            shape(1, list(1), SlotRole::RsBuffer),
            shape(2, SlotKind::Fixed { pieces: 1 }, SlotRole::State),
        ],
        act_chunks,
        act_replay,
        rs_compact,
        rs_scratch_per_fire: true,
        ring_grows: false,
        ..ChunkFacts::default()
    };
    let pool = crate::store::shared::SharedPool::new(&facts, 1024).unwrap();
    let model = crate::store::registry::register_model_with_chunks(
        16,
        &[crate::store::registry::EngineStores {
            pools: crate::store::chunks::StorePools::of(&facts).unwrap(),
            max_context: 1024,
            shared: Some(Arc::new(Mutex::new(pool))),
            tiers: crate::store::shared::Tiers::default(),
        }],
    );
    (model, crate::store::registry::get(model, 0))
}
