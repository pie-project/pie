use super::*;
use crate::planner::{self, Acquired, AllocationGrant, Demand, ResidencyPlanner};

pub(super) struct LoadClaim(
    pub(super) std::sync::Arc<ResidencyPlanner>,
    pub(super) ProcessId,
);

impl Drop for LoadClaim {
    fn drop(&mut self) {
        self.0.unregister(self.1);
    }
}

impl LoadClaim {
    pub(super) async fn reserve(&self, demand: Demand) -> Result<AllocationGrant, HandleError> {
        let acquiring = async {
            loop {
                match self.0.acquire(self.1, self.1, demand).await {
                    Ok(Acquired::Granted(grant)) => return Ok(grant),
                    Ok(Acquired::Requote) => continue,
                    Ok(Acquired::Yield) => {
                        return Err(HandleError::quota("snapshot load yielded its device room"));
                    }
                    Err(error) => return Err(HandleError::quota(error.to_string())),
                }
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), acquiring)
            .await
            .map_err(|_| HandleError::quota("snapshot load timed out waiting for device room"))?
    }
}

fn state_units(saved: &SavedState) -> RsUnits {
    let wbuf = saved.window_buffer.iter().filter(|&&page| page).count() as u32;
    RsUnits {
        slots: u32::from(saved.folded),
        pages: saved.buffer.iter().filter(|&&page| page).count() as u32 + wbuf,
        wbuf,
    }
}

/// Reads and verifies a batch in parallel, keeping its pages in order.
fn read_checked_pages(files: &[(PathBuf, String)]) -> std::io::Result<Vec<u8>> {
    let each = files.len().div_ceil(DISK_THREADS).max(1);
    std::thread::scope(|scope| {
        let threads: Vec<_> = files
            .chunks(each)
            .map(|run| {
                scope.spawn(move || {
                    run.iter()
                        .map(|(file, name)| {
                            let page = std::fs::read(file)?;
                            if content_name(&page) != *name {
                                return Err(std::io::Error::other(
                                    "snapshot page bytes do not match its name",
                                ));
                            }
                            Ok(page)
                        })
                        .collect::<std::io::Result<Vec<_>>>()
                })
            })
            .collect();
        let mut all = Vec::new();
        for thread in threads {
            for page in thread.join().expect("a page's read panicked")? {
                all.extend(page);
            }
        }
        Ok(all)
    })
}

/// A working set as `name` stands.
pub(in crate::handle) async fn load(
    holder: ProcessId,
    tenant: &str,
    name: &str,
) -> Result<Held, HandleError> {
    let dir = dir_of(&store()?.0, tenant, name)?;
    let engine = 0;
    let stores = store_registry::get(0, engine);
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    let d = dir.clone();
    let (manifest, manifest_bytes, original): (Manifest, String, _) = blocking(move || {
        let file = std::fs::File::options()
            .read(true)
            .write(true)
            .open(d.join(MANIFEST))
            .or_else(|_| std::fs::File::open(d.join(MANIFEST)))?;
        let bytes = std::io::read_to_string(&file)?;
        let manifest = serde_json::from_str(&bytes).map_err(std::io::Error::other)?;
        Ok((manifest, bytes, file))
    })
    .await?;
    if manifest.version != VERSION {
        return Err(HandleError::invalid(format!(
            "snapshot `{name}` is of version {}",
            manifest.version
        )));
    }
    if manifest.domain != hex(&store_domain(&stores)) || manifest.page_tokens != stores.kv_page_size
    {
        return Err(HandleError::invalid(format!(
            "snapshot `{name}` was kept by another model or layout"
        )));
    }
    let count = manifest.pages.len();
    if manifest.files.len() != count {
        return Err(HandleError::invalid(
            "snapshot page count does not match its files",
        ));
    }
    let state_hash = manifest
        .state_hash
        .clone()
        .ok_or_else(|| HandleError::invalid("snapshot has no state checksum"))?;
    let tier = tier_list(&stores);
    let device = direct_domain(engine, &stores);
    if device.is_some() && tier.is_none() {
        return Err(HandleError::invalid(
            "snapshot load needs a shared device pool",
        ));
    }
    let claim = if device.is_some() {
        let planner = planner::planner_for(0, engine)
            .ok_or_else(|| HandleError::invalid("no device planner for snapshot load"))?;
        planner.register(holder);
        Some(LoadClaim(planner, holder))
    } else {
        None
    };
    let mut grant = match &claim {
        Some(claim) => {
            let grant = claim
                .reserve(Demand {
                    kv_pages: u32::try_from(count)
                        .map_err(|error| failed("snapshot page count", error))?,
                    rs: manifest
                        .state
                        .as_ref()
                        .map_or(RsUnits::default(), state_units),
                })
                .await?;
            Some(grant)
        }
        None => None,
    };
    let slots: Vec<KvPageBacking> = match &mut grant {
        Some(grant) => grant
            .lend_kv()
            .iter()
            .copied()
            .map(KvPageBacking::Resident)
            .collect(),
        None => alloc_slots(&stores, count)?
            .into_iter()
            .map(|id| KvPageBacking::Swapped(HostKvSlotId(id)))
            .collect(),
    };
    let domain = device.unwrap_or(MemoryDomain::HostPinned);
    let free = |slots| {
        if device.is_none() {
            store_registry::with_kv_lock(&stores.kv, "snapshot-load", |kv| {
                kv.release_backings(slots)
            });
        }
    };
    let filled = async {
        for run in (0..count).collect::<Vec<_>>().chunks(CHUNK_PAGES) {
            let files: Vec<_> = run
                .iter()
                .map(|&at| {
                    (
                        dir.join(KV).join(at.to_string()),
                        manifest.files[at].clone(),
                    )
                })
                .collect();
            let bytes = blocking(move || read_checked_pages(&files)).await?;
            let ids: Vec<u32> = run
                .iter()
                .map(|&at| page_location(slots[at], domain).1)
                .collect();
            match tier {
                // A shared pool's host slots are host tier slots.
                Some(list) => {
                    scheduler::write_slots_at(engine, domain, vec![(list, ids)], bytes).await
                }
                None => scheduler::write_host_kv(engine, ids, bytes).await,
            }
            .map_err(|error| failed("writing snapshot pages", error))?;
        }
        Ok::<_, HandleError>(())
    }
    .await;
    if let Err(error) = filled {
        free(slots);
        return Err(error);
    }
    let (d, n) = (dir.clone(), count);
    let (hashes, state_bytes, original) = match blocking(move || {
        let hashes = std::fs::read(d.join(TOKENS))?;
        let hashes = token_hashes(&hashes, n)
            .ok_or_else(|| std::io::Error::other("its token hashes are cut short"))?;
        let state = std::fs::read(d.join(STATE))?;
        if state_checksum(&state) != state_hash {
            return Err(std::io::Error::other(
                "snapshot state checksum does not match",
            ));
        }
        let current = std::fs::File::open(d.join(MANIFEST))?;
        let bytes = std::io::read_to_string(&current)?;
        // The open original cannot have its identity reused. If neither file
        // has an identity, the bytes are all we can compare.
        let unchanged = bytes == manifest_bytes
            && links::id(&original.metadata()?, || original.try_clone()).ok()
                == links::id(&current.metadata()?, || Ok(current)).ok();
        Ok((hashes, state, unchanged, original))
    })
    .await
    {
        Ok((hashes, state, true, original)) => (hashes, state, original),
        Ok(_) => {
            free(slots);
            return Err(HandleError::new(
                client_api::HandleErrorCode::InUse,
                format!("snapshot `{name}` changed while loading"),
            ));
        }
        Err(error) => {
            free(slots);
            return Err(error);
        }
    };
    let rs = match &manifest.state {
        Some(saved) => match load_state(engine, saved, state_bytes, grant.as_mut()).await {
            Ok(rs) => Some(rs),
            Err(error) => {
                free(slots);
                return Err(error);
            }
        },
        None => None,
    };
    let Manifest {
        pages,
        cursor,
        page_len,
        folded,
        prompt_pages,
        logged,
        ..
    } = manifest;
    let exported = ExportedSet {
        pages: pages
            .into_iter()
            .zip(hashes)
            .map(|(key, token_hashes)| ExportedPage {
                backing: KvPageBacking::Swapped(HostKvSlotId(0)),
                key: key.as_deref().and_then(unhash),
                token_hashes,
            })
            .collect(),
        page_len,
        folded,
        prompt_pages,
        logged,
    };
    let id = store_registry::with_kv_lock(&stores.kv, "snapshot-load", |kv| {
        kv.import(exported, slots, tenant, holder)
    })
    .map_err(|error| failed("taking the pages in", error))?;
    if let Some(grant) = &mut grant {
        grant.lend_kv().clear();
    }
    drop(claim);
    let kv = KvWorkingSet::new(0, engine, id, stores.kv_page_size);
    let cursor = Cursor {
        tail: cursor.tail,
        reserved: cursor.reserved,
        written: cursor.written,
        readable: cursor.readable,
        untold: false,
        staged: Vec::new(),
        spans: cursor.spans,
        ..Cursor::default()
    };
    let held = Held::park(holder, kv, rs, cursor);
    if let Err(error) = blocking(move || original.set_modified(std::time::SystemTime::now())).await
    {
        tracing::warn!(%error, "snapshot: could not update last use");
    }
    Ok(held)
}

async fn load_state(
    engine: usize,
    saved: &SavedState,
    bytes: Vec<u8>,
    mut grant: Option<&mut AllocationGrant>,
) -> Result<RsWorkingSet, HandleError> {
    let stores = store_registry::get(0, engine);
    let geom = RsGeometry {
        state_size: saved.state_size,
        buffer_page_tokens: saved.buffer_page_tokens,
    };
    let caps = crate::model::model().rs_caps();
    if !caps.has_state()
        || caps.state_size != geom.state_size
        || caps.buffer_page_size != geom.buffer_page_tokens
        || caps.window_state != saved.window_state
    {
        return Err(HandleError::invalid(
            "its recurrent state is not this model's",
        ));
    }
    let units = state_units(saved);
    let slots = units.slots as usize;
    let device = direct_domain(engine, &stores);
    let rows = match grant.as_deref_mut() {
        Some(grant) => {
            let grant = grant.lend_rs();
            grant
                .slots
                .iter()
                .chain(&grant.pages)
                .chain(&grant.wpages)
                .copied()
                .collect()
        }
        None => stores
            .rs
            .lock()
            .unwrap()
            .take_host_of(
                slots,
                (units.pages - units.wbuf) as usize,
                units.wbuf as usize,
            )
            .ok_or_else(|| HandleError::quota("the host has no room for this recurrent state"))?,
    };
    let tier = {
        let store = stores.rs.lock().unwrap();
        store.is_shared().then(|| store.tier_refs(&rows))
    };
    let written = match tier {
        // A shared pool's host rows are host tier slots (CONTRACT-BC 22).
        Some(refs) => {
            scheduler::write_slots_at(
                engine,
                device.unwrap_or(MemoryDomain::HostPinned),
                refs,
                bytes,
            )
            .await
        }
        None => Err(anyhow::anyhow!(
            "a state outside a shared pool is not saved to the host"
        )),
    };
    let mut store = stores.rs.lock().unwrap();
    if let Err(error) = written {
        if grant.is_none() {
            store.give_host(rows);
        }
        return Err(failed("writing snapshot recurrent state", error));
    }
    let mut buffered = rows[slots..].iter().copied();
    let table: Vec<Option<RsSlotId>> = saved
        .buffer
        .iter()
        .map(|&page| page.then(|| buffered.next().expect("counted above")))
        .collect();
    let wbuffer: Vec<Option<RsSlotId>> = saved
        .window_buffer
        .iter()
        .map(|&page| page.then(|| buffered.next().expect("counted above")))
        .collect();
    let set = RsExport {
        folded: saved.folded.then(|| rows[0]),
        buffer: table,
        base: saved.base,
        frozen: saved.frozen,
        wbuffer,
        wbase: saved.window_base,
    };
    let id = store.import(geom, set);
    if let Some(grant) = grant {
        *grant.lend_rs() = Default::default();
    }
    Ok(RsWorkingSet::new(0, engine, id, geom))
}
