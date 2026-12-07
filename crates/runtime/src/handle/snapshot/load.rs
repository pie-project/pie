use super::*;
use crate::planner::{self, Acquired, AllocationGrant, Demand, ResidencyPlanner};

struct LoadClaim(std::sync::Arc<ResidencyPlanner>, ProcessId);

impl Drop for LoadClaim {
    fn drop(&mut self) {
        self.0.unregister(self.1);
    }
}

impl LoadClaim {
    async fn reserve(&self, demand: Demand) -> Result<AllocationGrant, HandleError> {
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

/// A working set as `name` stands.
pub(in crate::handle) async fn load(
    holder: ProcessId,
    tenant: &str,
    name: &str,
) -> Result<Held, HandleError> {
    let dir = dir_of(tenant, name)?;
    let engine = 0;
    let stores = store_registry::get(0, engine);
    if !dir.exists() {
        return Err(no_snapshot(name));
    }
    let d = dir.clone();
    let (manifest, manifest_bytes, original): (Manifest, String, _) = blocking(move || {
        let file = std::fs::File::open(d.join(MANIFEST))?;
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
            let files: Vec<PathBuf> = run
                .iter()
                .map(|at| dir.join(KV).join(at.to_string()))
                .collect();
            let bytes = blocking(move || {
                let mut all = Vec::new();
                for file in files {
                    all.extend(std::fs::read(file)?);
                }
                Ok(all)
            })
            .await?;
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
    let (hashes, state_bytes) = match blocking(move || {
        let hashes = std::fs::read(d.join(TOKENS))?;
        let hashes = token_hashes(&hashes, n)
            .ok_or_else(|| std::io::Error::other("its token hashes are cut short"))?;
        let state = std::fs::read(d.join(STATE))?;
        let current = std::fs::File::open(d.join(MANIFEST))?;
        let bytes = std::io::read_to_string(&current)?;
        // The open original cannot have its identity reused. If neither file
        // has an identity, the bytes are all we can compare.
        let unchanged = bytes == manifest_bytes
            && links::id(&original.metadata()?, || Ok(original)).ok()
                == links::id(&current.metadata()?, || Ok(current)).ok();
        Ok((hashes, state, unchanged))
    })
    .await
    {
        Ok((hashes, state, true)) => (hashes, state),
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
    Ok(Held::park(holder, kv, rs, cursor))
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

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn snapshot_load_refuses_when_device_room_stays_held() {
    use std::{sync::Arc, time::Duration};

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
