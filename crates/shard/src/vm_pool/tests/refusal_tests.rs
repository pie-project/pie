use super::*;

pub(crate) fn elastic_pool() -> (VmPool, MockPoolEngine, u32) {
    let (mut pool, mut driver) = init_pool(6, 1, 0, false);
    pool.segment_chunks = 3;
    pool.max_segments = 2;
    pool.facts.segments.growth = Growth::Bottom;
    driver.refused_bytes = Some(u64::from(pool.segment_chunks) * pool.facts.chunk_bytes);
    let pages = (pool.committed_phys_limit() - pool.reserved_chunks.len() as u32)
        * pool.kv_shape.unwrap().slots_per_chunk;
    (pool, driver, pages)
}

#[test]
fn commit_refusal_reclaims_an_idle_page() {
    let (mut pool, mut driver, next) = elastic_pool();
    let kind = PageKind::Kv;
    let mut events = Vec::new();
    let pages: Vec<_> = (0..next).collect();
    pool.alloc_pages(&mut driver, kind, &pages, &mut events)
        .unwrap();
    pool.unpin_pages(&mut driver, kind, &pages, UnpinMode::Droppable, &mut events)
        .unwrap();
    pool.alloc_pages(&mut driver, kind, &[next], &mut events)
        .unwrap();
    assert!(pool.translate_kv_page(next).is_ok());
    assert!(
        matches!(events.as_slice(), [ShardEvent::EvictedDroppable { pages, .. }] if pages.len() == 1)
    );
}
