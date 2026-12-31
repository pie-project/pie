//! `working-set.hold`: what a scope holds of a sequence, mapped into a fresh
//! set ahead of any pass, and the names a clip's rows go by.

use super::*;
use crate::store::kv::hash::Hash256;

/// What one program heard a clip as, hashed: the clip as it was prepared,
/// the switches its lane was set to past their defaults, and what the
/// program says shaped its rows besides (`how`). `program` is the hash of
/// that program: no other's promise is taken for its own.
pub(crate) fn heard_name(
    program: &str,
    clip: &[u8],
    switches: &[(String, String)],
    how: &[u8],
) -> Hash256 {
    let model = crate::model::registered();
    let default = |name: &str, value: &str| {
        let declared = model.as_ref().and_then(|m| m.facts().declared(name));
        declared.is_some_and(|decl| decl.default_value() == value)
    };
    let mut set: Vec<&(String, String)> = switches
        .iter()
        .filter(|(name, value)| !default(name, value))
        .collect();
    set.sort();
    let mut h = blake3::Hasher::new_derive_key("pie clip rows v1");
    let mut part = |bytes: &[u8]| {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    part(program.as_bytes());
    part(clip);
    part(how);
    for (name, value) in set {
        part(name.as_bytes());
        part(value.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Whether the pass is one lane of rows its input feeds, each where the
/// set's own rows put it: a lane whose rows a program may state it heard.
pub(super) fn heard_rows(req: &crate::engine::FireRequest, lag: u32) -> bool {
    let [lane] = req.lanes.as_slice() else {
        return false;
    };
    !lane.inputs.is_empty()
        && !lane.kv_less
        && lane.mask.is_none()
        && req.media.is_empty()
        && req.voxels.is_empty()
        && at_its_slots(lane, lag)
}

/// Maps into `ws`, which no pass has touched, what its scope holds of the
/// sequence `rows` begins, and freezes it there. Answers how many rows: none
/// where the scope holds none of it, or the set shares nothing.
pub(crate) async fn hold_prefix<C: FireContext>(
    ctx: &mut C,
    ws: &KvWorkingSet,
    rs: Option<crate::store::rs::RsWorkingSetId>,
    cursor: &CursorCell,
    pipeline_id: uuid::Uuid,
    rows: &Rows,
) -> Anyhow<Result<u32, String>> {
    let stores = crate::store::registry::get(ws.model, ws.engine);
    let page_size = stores.kv_page_size;
    let asked = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
        let fresh = kv.unkeyed(ws.id)? && kv.mapped_len(ws.id)? == 0;
        let domain = kv.pass_domain(ws.id)?;
        Ok::<_, crate::store::kv::KvStoreError>((fresh, domain))
    });
    let (fresh, (domain, shares)) = match asked {
        Ok(asked) => asked,
        Err(error) => return Ok(Err(format!("hold: {error}"))),
    };
    if !fresh || cursor.lock().unwrap().tail != Some(0) {
        return Ok(Err(
            "hold: asked before the set's first pass, and this set has rows".to_string(),
        ));
    }
    if !shares || rows.is_empty() {
        return Ok(Ok(0));
    }
    let slots = rows.chain(&domain, None, 0, 0, rows.len());
    let attach = super::promote::attach_of(
        true,
        crate::model::registered().is_some_and(|m| m.eta_caps().pages_per_lane),
        rs.is_none(),
        rs,
    );
    if matches!(attach, Attach::No) {
        return Ok(Ok(0));
    }
    // The pass that would write them all.
    let full = crate::engine::FireRequest {
        lanes: vec![crate::engine::FireLane::from(::engine::Lane {
            tokens: vec![0; rows.len()],
            ..::engine::Lane::default()
        })],
        ..crate::engine::FireRequest::default()
    };
    let folds = rows.len() as u64;
    let tracked = crate::store::vm::tracker(ws.engine).is_some();
    let promoted = if tracked {
        super::promote::take_up(
            ctx,
            &stores,
            ws,
            &full,
            rows,
            &slots,
            attach,
            folds,
            pipeline_id,
        )
        .await
    } else {
        promote(ctx, &stores, ws, &full, rows, &slots, pipeline_id).await
    }
    .unwrap_or_else(|error| {
        tracing::debug!(%error, "hold: bringing kept pages back to the device");
        None
    });
    let held = if tracked {
        let engine = ws.engine;
        let pin = |pins| crate::scheduler::pin_vm(engine, pins);
        let held = super::promote::hold_cached(
            &stores, ws.id, &full, rows, &slots, attach, folds, page_size, pin,
        );
        Some(held.await)
    } else {
        None
    };
    let cached = held.as_ref().map(super::promote::HeldRun::found);
    let supplied = super::promote::supply_async(
        ws.engine, &stores, ws.id, &full, rows, &slots, attach, folds, page_size, cached,
    )
    .await
    .rows;
    drop(promoted);
    if supplied > 0 {
        let frozen = crate::store::registry::with_kv_lock(&stores.kv, "host-other", |kv| {
            kv.freeze(ws.id, u64::from(supplied))
        });
        if let Err(error) = frozen {
            return Ok(Err(format!("hold: {error}")));
        }
        let mut cursor = cursor.lock().unwrap();
        cursor.tail = Some(supplied);
        cursor.reserved = cursor.reserved.max(supplied);
        cursor.written = cursor.written.max(supplied);
        cursor.wrote(supplied);
    }
    ctx.note_cached(u64::from(supplied));
    crate::policy::report(crate::policy::Event::Cached(
        ctx.process_id(),
        u64::from(supplied),
    ));
    Ok(Ok(supplied))
}
