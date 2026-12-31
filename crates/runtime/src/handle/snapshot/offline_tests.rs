use super::*;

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
            logged: crate::store::kv::hash::Rows::default(),
            adapter: None,
            pages: Vec::new(),
            files: pages.iter().map(|p| (*p).into()).collect(),
            state: None,
            shards: None,
        };
        std::fs::write(dir.join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        for (i, page) in pages.iter().enumerate() {
            std::fs::hard_link(shared.join(page), dir.join(KV).join(i.to_string()))?;
        }
        Ok(dir)
    };
    let first = write("tenant", "prefix/a", &["shared", "first"])?;
    let last = write("tenant", "prefix/b", &["shared", "last"])?;
    // The old local format had a state hash; maintenance can still remove it.
    let manifest_path = last.join(MANIFEST);
    let mut old: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    old.as_object_mut().unwrap().remove("shards");
    old["state_hash"] = json!("0".repeat(64));
    std::fs::write(&manifest_path, serde_json::to_vec(&old)?)?;
    let other = write("tenant", "other", &[])?;
    let foreign = write("foreign", "prefix/a", &[])?;
    let sharded = write("tenant", "remote", &[])?;
    let mut manifest = maintenance::read_manifest(&sharded)?;
    let id = Uuid::new_v4().to_string();
    let empty_index = [0x90];
    manifest.shards = Some(SavedShards {
        id: id.clone(),
        digests: vec![blake3::hash(&empty_index).to_hex().to_string()],
    });
    std::fs::write(sharded.join(MANIFEST), serde_json::to_vec(&manifest)?)?;
    assert!(
        maintenance::delete_saved(root, "tenant", "remote")
            .unwrap_err()
            .to_string()
            .contains("running server")
    );
    assert!(sharded.exists());
    let share = shard::local_snapshot_dir(root)
        .join(space(&tenant))
        .join("shares")
        .join(&id);
    std::fs::create_dir_all(share.join("0"))?;
    std::fs::write(share.join("0").join("index"), empty_index)?;
    maintenance::delete_saved(root, "tenant", "remote")?;
    assert!(!sharded.exists() && !share.exists());
    assert!(!tenant.join(format!("{OWED}{id}")).exists());
    let unreadable = write("tenant", "unreadable", &[])?;
    std::fs::write(unreadable.join(MANIFEST), b"not a manifest")?;
    assert!(maintenance::delete_saved(root, "tenant", "unreadable").is_err());
    assert!(unreadable.exists());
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
