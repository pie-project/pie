use super::*;
use crate::vm_pool::tests::refusal_tests::elastic_pool;

#[test]
fn commit_refusal_allows_batch_frees_and_replay() {
    let (pool, driver, next) = elastic_pool();
    let mut shard = ShardCore::new(driver);
    shard.vm_pool = pool;
    let kind = PageKind::Kv;
    let alloc = |pages| ShardMutation::AllocPages { kind, pages };
    let free = |id| ShardMutation::FreePages {
        kind,
        pages: vec![id],
    };
    shard.apply(vec![alloc((0..next).collect())]).unwrap();
    shard.apply(vec![free(0), alloc(vec![next])]).unwrap();
    let batch = || vec![free(1), alloc(vec![next + 1, next + 2])];
    for _ in 0..2 {
        assert!(matches!(shard.apply(batch()), Err(Error::Exhausted { .. })));
        assert!(shard.vm_pool.translate_kv_page(1).is_err());
        assert_eq!(shard.vm_pool.pinned_kv_pages(), next - 1);
    }
    shard.apply(vec![free(2)]).unwrap();
    shard.apply(batch()).unwrap();
    assert_eq!(shard.vm_pool.pinned_kv_pages(), next);
    for id in next..=next + 2 {
        assert!(shard.vm_pool.translate_kv_page(id).is_ok());
    }
}
