use super::*;

#[test]
fn a_crash_leaves_nothing_a_restart_keeps() {
    let root = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
    let tenant = root.join("t00");
    let pages = tenant.join(SHARED).join("domain");
    std::fs::create_dir_all(tenant.join("tmp-1").join(KV)).unwrap();
    std::fs::create_dir_all(tenant.join("s00").join(KV)).unwrap();
    std::fs::create_dir_all(&pages).unwrap();
    std::fs::write(pages.join("linked"), b"a").unwrap();
    std::fs::write(pages.join("orphan"), b"b").unwrap();
    std::fs::write(pages.join("part-x"), b"c").unwrap();
    std::fs::hard_link(pages.join("linked"), tenant.join("s00").join(KV).join("0")).unwrap();

    sweep(&root).unwrap();

    assert!(!tenant.join("tmp-1").exists());
    assert!(pages.join("linked").exists(), "a snapshot reads it");
    assert!(!pages.join("orphan").exists());
    assert!(!pages.join("part-x").exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_save_takes_back_only_what_nothing_links() {
    let root = std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4()));
    let shared = root.join(SHARED).join("domain");
    let kept = root.join("s00").join(KV);
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::create_dir_all(&kept).unwrap();
    std::fs::write(shared.join("mine"), b"a").unwrap();
    std::fs::write(shared.join("part-cut"), b"b").unwrap();
    std::fs::write(shared.join("theirs"), b"c").unwrap();
    std::fs::hard_link(shared.join("theirs"), kept.join("0")).unwrap();
    std::fs::write(shared.join("unnamed"), b"d").unwrap();

    let names = ["mine", "cut", "theirs", "never"].map(String::from);
    unlink_unread(&shared, &names).unwrap();

    assert!(!shared.join("mine").exists());
    assert!(!shared.join("part-cut").exists(), "a write cut short");
    assert!(shared.join("theirs").exists(), "a snapshot links it");
    assert!(shared.join("unnamed").exists(), "not this save's");
    std::fs::remove_dir_all(root).unwrap();
}

/// What a save keeps states the frozen length: it waits for a fold the
/// device counts, and one that failed refuses it by name, before any
/// byte of the record is read.
#[tokio::test(flavor = "current_thread")]
async fn a_save_waits_for_a_fold_the_device_counts_and_is_refused_by_its_failure() {
    use futures::FutureExt;

    use crate::handle::held::tests::{DEVICE_LOST, folding};
    configure(
        std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4())),
        u64::MAX,
    );
    let (held, stores, rs) = folding();
    let mut saving = Box::pin(save(&held, "tenant", "kept"));
    assert!(
        saving.as_mut().now_or_never().is_none(),
        "the frozen length is behind the record until the fold settles"
    );
    stores
        .rs
        .lock()
        .unwrap()
        .end_device_fold(rs, None, Some(DEVICE_LOST));
    let refused = saving.await.expect_err("its length is not known");
    assert!(
        refused.message.contains("reading recurrent state")
            && refused.message.contains(DEVICE_LOST),
        "{}",
        refused.message
    );
}

/// What a save keeps states the cursor's frozen length, and a load
/// takes it as exact: a set whose length a fold left unknown is refused
/// by name, before any byte of it is read.
#[tokio::test(flavor = "current_thread")]
async fn a_save_of_a_set_whose_frozen_length_is_not_known_is_refused_by_name() {
    use crate::handle::held::tests::unplaced;
    configure(
        std::env::temp_dir().join(format!("pie-snapshots-{}", Uuid::new_v4())),
        u64::MAX,
    );
    let held = unplaced();
    let refused = save(&held, "tenant", "bound").await;
    let refused = refused.expect_err("a bound is not kept");
    assert!(
        refused.message.contains("reading the frozen length")
            && refused
                .message
                .contains(crate::store::kv::page_table::UNPLACED),
        "{}",
        refused.message
    );
}

#[test]
fn token_hashes_read_back_as_they_were_written() {
    let page = |token_hashes| ExportedPage {
        backing: KvPageBacking::Swapped(HostKvSlotId(0)),
        key: None,
        token_hashes,
    };
    let pages = [page(vec![Some([7; 32]), None]), page(Vec::new())];
    let bytes = token_bytes(&pages);
    let back = token_hashes(&bytes, 2).unwrap();
    assert_eq!(back[0], [Some([7; 32]), None]);
    assert!(back[1].is_empty());
    assert!(token_hashes(&bytes[..bytes.len() - 5], 2).is_none());
}
