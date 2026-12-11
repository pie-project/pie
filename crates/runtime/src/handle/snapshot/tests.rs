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
    )
    .unwrap();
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
    )
    .unwrap();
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

#[test]
fn snapshot_path_depends_on_the_host_tier() {
    use super::transfer::free_slots;
    use crate::scheduler::worker::test_lane::TestLane;
    use crate::store::shared::{SharedPool, Tiers};
    use ::engine::DeviceReach;
    use ::engine::chunk::*;
    use std::sync::{Arc, Mutex};

    let engine = 0;
    let _lane = TestLane::install(engine);
    let device = MemoryDomain::Device {
        ordinal: 0,
        reach: DeviceReach::Peer,
    };
    let kind = SlotKind::List {
        tokens: 16,
        rate: 1,
        window: None,
    };
    let mut facts = ChunkFacts {
        chunk_bytes: 4096,
        total_chunks: 2,
        segment_chunks: 2,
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
        shapes: vec![SlotShape {
            id: ShapeId(0),
            kind,
            slot_bytes: 4096,
            slots_per_chunk: 1,
            sets_per_working_set: kind.sets_per_working_set(),
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::State,
        }],
        ..ChunkFacts::default()
    };
    let shared = Arc::new(Mutex::new(SharedPool::new(&facts, 16).unwrap()));
    let stores = store_registry::shared_stores(&shared, &Tiers::of(&facts).unwrap(), 16, 16);
    assert_eq!(direct_domain(engine, &stores), Some(device));

    facts.host_chunks = 1;
    let stores = store_registry::shared_stores(&shared, &Tiers::of(&facts).unwrap(), 16, 16);
    assert_eq!(direct_domain(engine, &stores), None);
    let slots = alloc_slots(&stores, 1).unwrap();
    assert_eq!(stores.kv.lock().host_swap_available(), 0);
    assert_eq!(direct_domain(engine, &stores), None);
    free_slots(&stores, slots);
}

#[tokio::test(flavor = "current_thread")]
async fn snapshot_load_refuses_when_device_room_stays_held() {
    use std::{sync::Arc, time::Duration};

    use super::load::LoadClaim;
    use crate::planner::{self, Demand, ResidencyPlanner};

    let _schedule = crate::policy::schedule::TEST_LOCK.read().await;
    let model = store_registry::register_model_with_swap(16, &[4], &[8], &[0], &[], &[0]);
    let planner = Arc::new(ResidencyPlanner::new(Arc::new(planner::RegistryPool::new(
        model, 0, false,
    ))));
    planner.arm_drain_task();
    let owner = ProcessId::new_v4();
    planner.register(owner);
    planner.note_admitted(owner);
    let demand = Demand {
        kv_pages: 4,
        ..Demand::default()
    };
    let held = planner.grant_now(owner, demand).unwrap();
    let fire = planner.fire_in_flight(owner);
    let holder = ProcessId::new_v4();
    planner.register(holder);
    let claim = LoadClaim(planner.clone(), holder);
    let result = tokio::time::timeout(Duration::from_secs(7), claim.reserve(demand)).await;
    let queue_empty = planner.diagnostics().queue.is_empty();
    drop(claim);
    let unregistered = !planner.registered(holder);
    drop(fire);
    drop(held);
    let room_returned = planner.grant_now(owner, demand).is_some();
    planner.unregister(owner);

    let error = result
        .expect("a snapshot load must not wait forever")
        .expect_err("the device has no room");
    assert_eq!(error.code, client_api::HandleErrorCode::Quota);
    assert_eq!(
        error.message,
        "snapshot load timed out waiting for device room"
    );
    assert!(queue_empty && unregistered && room_returned);
}

#[test]
fn offline_names_are_scoped_and_only_the_last_link_frees_pages() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let tenant = tenant_dir(root, "tenant");
    let domain = "domain";
    let shared = tenant.join(SHARED).join(domain);
    std::fs::create_dir_all(&shared)?;
    for page in ["shared", "first", "last"] {
        std::fs::write(shared.join(page), b"page")?;
    }
    let write = |tenant: &str, name: &str, pages: &[&str]| -> anyhow::Result<PathBuf> {
        let dir = dir_of(root, tenant, name)?;
        std::fs::create_dir_all(dir.join(KV))?;
        let manifest = Manifest {
            version: VERSION,
            name: name.into(),
            domain: domain.into(),
            page_tokens: 16,
            tokens: 16,
            bytes: 4,
            cursor: SavedCursor {
                tail: None,
                reserved: 0,
                written: 0,
                readable: 0,
                spans: Vec::new(),
            },
            page_len: 0,
            folded: 0,
            prompt_pages: 0,
            logged: Vec::new(),
            pages: Vec::new(),
            files: pages.iter().map(|p| (*p).into()).collect(),
            state: None,
            state_hash: None,
        };
        std::fs::write(dir.join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        for (i, page) in pages.iter().enumerate() {
            std::fs::hard_link(shared.join(page), dir.join(KV).join(i.to_string()))?;
        }
        Ok(dir)
    };
    let first = write("tenant", "prefix/a", &["shared", "first"])?;
    let last = write("tenant", "prefix/b", &["shared", "last"])?;
    let other = write("tenant", "other", &[])?;
    let foreign = write("foreign", "prefix/a", &[])?;
    let listed = maintenance::list_saved(root, "tenant", "prefix/")?;
    assert_eq!(listed["snapshots"].as_array().unwrap().len(), 2);
    assert_eq!(listed["snapshots"][0]["name"], "prefix/a");
    assert_eq!(listed["snapshots"][1]["name"], "prefix/b");
    assert!(listed["snapshots"][0]["last_used"].is_number());

    let worker = maintenance::lock(root, true)?;
    let other_worker = maintenance::lock(root, true)?;
    let error = maintenance::list_saved(root, "tenant", "prefix/").unwrap_err();
    assert!(error.to_string().contains("could not lock snapshot store"));
    assert!(maintenance::delete_saved(root, "tenant", "prefix/a").is_err());
    assert!(first.exists());
    drop(worker);
    assert!(maintenance::delete_saved(root, "tenant", "prefix/a").is_err());
    drop(other_worker);

    maintenance::delete_saved(root, "tenant", "prefix/a")?;
    assert!(!first.exists());
    assert!(last.exists());
    assert!(shared.join("shared").exists());
    assert!(!shared.join("first").exists());
    maintenance::delete_saved(root, "tenant", "prefix/b")?;
    assert!(!last.exists());
    assert!(!shared.join("shared").exists());
    assert!(!shared.join("last").exists());
    assert!(other.exists() && foreign.exists());
    Ok(())
}

#[test]
fn a_worker_waits_for_offline_maintenance() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let offline = maintenance::lock(temp.path(), false)?;
    let root = temp.path().to_owned();
    let (started, starting) = std::sync::mpsc::channel();
    let (held, holding) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        started.send(()).unwrap();
        held.send(maintenance::lock(&root, true)).unwrap();
    });
    starting.recv()?;
    assert!(matches!(
        holding.recv_timeout(std::time::Duration::from_millis(50)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    ));
    drop(offline);
    let _worker_lock = holding.recv_timeout(std::time::Duration::from_secs(2))??;
    worker.join().unwrap();
    Ok(())
}
