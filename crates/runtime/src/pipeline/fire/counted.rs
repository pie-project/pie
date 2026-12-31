use wasmtime::component::Resource;

use super::context::FireContext;
use super::{
    FireWs, PendingFire, Reserved, Switched, TicketReservation, admit_pass_media, advance_shadow,
    bound_rs_working_sets, every_lane, lora_program_of, open_pipeline, record_submit_failure,
    reserve, rs, settle_and_wait_resident, stamp_lane_facts, stamp_lane_words, states_stand,
};
use crate::inferlet::host::working_set::WorkingSet;
use crate::pipeline::Pipeline;
use crate::pipeline::instance::{CountedLane, ForwardPass};
use crate::store::kv::working_set::{FireLeaseError, KvWorkingSet};

type Anyhow<T> = anyhow::Result<T>;

/// Each lane's tokens, one a row: the span of `embedded` (the pass's ids and
/// the bounds that split them, a span a lane) it embeds, or, for a lane that
/// embeds nothing, a placeholder for each row its inputs state.
fn lane_tokens(
    embedded: Option<(&[u32], &[u32])>,
    lanes: &[CountedLane],
) -> Result<Vec<Vec<u32>>, String> {
    let placeholders = |lane: &CountedLane| vec![0; lane.rows as usize];
    let Some((tokens, indptr)) = embedded else {
        return Ok(lanes.iter().map(placeholders).collect());
    };
    let split = indptr.len() == lanes.len() + 1
        && indptr.first() == Some(&0)
        && indptr.last().copied() == u32::try_from(tokens.len()).ok()
        && indptr.windows(2).all(|pair| pair[0] <= pair[1]);
    if !split {
        return Err(format!(
            "pipeline: this pass's {} lane(s) embed {} tokens and its indptr is {indptr:?}; a \
             leading 0 and one ascending entry a lane, ending at the token count",
            lanes.len(),
            tokens.len()
        ));
    }
    indptr
        .windows(2)
        .zip(lanes)
        .enumerate()
        .map(|(at, (pair, lane))| match (pair[1] - pair[0], lane.rows) {
            (0, 0) => Err(format!(
                "pipeline: lane {at} embeds no tokens and no input states its rows"
            )),
            (0, _) => Ok(placeholders(lane)),
            _ => Ok(tokens[pair[0] as usize..pair[1] as usize].to_vec()),
        })
        .collect()
}

/// The rows each lane reads out, its own counted from 0: those the pass's
/// `readout` states over all its rows (`stated`), or every row where it
/// states none. `rows` is each lane's count. A row past the pass's is
/// refused, and one stated after a later lane's: the outputs land lane by
/// lane, not in that order.
fn lane_readouts(stated: Option<&[u32]>, rows: &[u32]) -> Result<Vec<Vec<u32>>, String> {
    let Some(stated) = stated else {
        return Ok(rows.iter().map(|&rows| (0..rows).collect()).collect());
    };
    let starts: Vec<u32> = rows
        .iter()
        .scan(0u32, |at, &rows| {
            let start = *at;
            *at = at.saturating_add(rows);
            Some(start)
        })
        .collect();
    let mut out = vec![Vec::new(); rows.len()];
    let mut last = 0;
    for &row in stated {
        let Some(lane) = (0..rows.len()).find(|&lane| {
            row.checked_sub(starts[lane])
                .is_some_and(|own| own < rows[lane])
        }) else {
            return Err(format!(
                "pipeline: this pass reads out row {row}, and its lanes hold {rows:?} row(s)"
            ));
        };
        if lane < last {
            return Err(format!(
                "pipeline: this pass's `readout` states row {row}, of lane {lane}, after a row \
                 of lane {last}; state each lane's rows together, in lane order"
            ));
        }
        last = lane;
        out[lane].push(row - starts[lane]);
    }
    Ok(out)
}

/// A pass whose rows the host counts: no kv; a lane reading a recurrent
/// state folds one slot of it a fire.
pub(crate) async fn fire_counted<C: FireContext>(
    ctx: &mut C,
    this: Resource<Pipeline>,
    fwd: Resource<ForwardPass>,
    frame: Option<crate::scheduler::FrameStamp>,
) -> Anyhow<Result<(), String>> {
    let (pipe_fires, pipeline_failure, pipeline_scope) =
        match open_pipeline(ctx, &this, &fwd).await? {
            Ok(opened) => opened,
            Err(error) => return Ok(Err(error)),
        };

    let on = (&pipe_fires, &pipeline_failure, &pipeline_scope);
    if let Err(refusal) = states_stand(ctx, &fwd, on).await? {
        return Ok(Err(refusal));
    }
    let (
        counted,
        embed_ids,
        stated_readout,
        lanes,
        kv_reps,
        rs_reps,
        cells,
        accesses,
        instance_id,
        scheduler,
        fwd_rep,
    ) = {
        let pass = ctx.resources().get(&fwd)?;
        if let Some(error) = &pass.failed {
            return Ok(Err(format!(
                "pipeline: forward-pass failed by an earlier fire: {error}"
            )));
        }
        let Some(counted) = pass.counted.as_ref() else {
            return Ok(Err(
                "pipeline: fire_counted on a pass bound with a sequence".to_string(),
            ));
        };
        let port_words = |port: eta_ir::registry::Port| {
            let container = &pass.instance.program.bound.container;
            let values = pass.instance.channel_values();
            container
                .ports
                .iter()
                .find(|binding| binding.port == port)
                .and_then(|binding| match &binding.source {
                    eta_ir::container::PortSource::Const { data, .. } => Some(data.clone()),
                    eta_ir::container::PortSource::Channel(chan) => {
                        values.get(*chan as usize).cloned().flatten()
                    }
                })
                .map(|bytes| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| u32::from_le_bytes(*word))
                        .collect::<Vec<u32>>()
                })
        };
        (
            counted.clone(),
            counted.embed.then(|| {
                (
                    port_words(eta_ir::registry::Port::EmbedTokens),
                    port_words(eta_ir::registry::Port::EmbedIndptr),
                )
            }),
            pass.instance
                .program
                .bound
                .container
                .ports
                .iter()
                .any(|binding| binding.port == eta_ir::registry::Port::Readout)
                .then(|| port_words(eta_ir::registry::Port::Readout)),
            pass.lanes.clone(),
            pass.kv_lanes.clone(),
            pass.rs_ws.clone(),
            pass.cells.clone(),
            pass.instance.program.channel_accesses.clone(),
            pass.bound_instance.instance_id,
            pass.scheduler.clone(),
            fwd.rep(),
        )
    };

    let mut kvs: Vec<KvWorkingSet> = Vec::new();
    let mut lane_kvs: Vec<KvWorkingSet> = Vec::with_capacity(kv_reps.len());
    for &rep in &kv_reps {
        let res: Resource<KvWorkingSet> = Resource::new_borrow(rep);
        let ws = ctx.resources().get(&res)?.clone();
        lane_kvs.push(ws.clone());
        if !kvs.iter().any(|seen| seen.id == ws.id) {
            kvs.push(ws);
        }
    }
    let (model, engine) = kvs.first().map_or((0, 0), |ws| (ws.model, ws.engine));
    let stores = crate::store::registry::get(model, engine);
    let pid = ctx.process_id();
    let quorum_pipeline_id = pipeline_scope.scheduler_id();
    for ws in &kvs {
        if let Err(refusal) = ws.claim_pipeline_scope(&pipeline_scope) {
            return Ok(Err(format!(
                "pipeline: counted lane's working set {refusal}"
            )));
        }
    }
    let mut leases = Vec::with_capacity(kvs.len());
    for ws in &kvs {
        leases.push(loop {
            match ws.fire_lease() {
                Ok(lease) => break lease,
                Err(FireLeaseError::Fenced) => {
                    if let Err(error) = settle_and_wait_resident(ctx).await {
                        return Ok(Err(error));
                    }
                }
                Err(error) => return Ok(Err(format!("pipeline: counted lane: {error}"))),
            }
        });
    }

    let embedded = match &embed_ids {
        Some((Some(tokens), Some(indptr))) => Some((tokens.as_slice(), indptr.as_slice())),
        Some(_) => {
            return Ok(Err(
                "pipeline: this pass's lanes embed tokens and its `embed` ports bind a channel \
                 with no host-known value; a cacheless encoder's ids and indptr are seeded \
                 channels'"
                    .to_string(),
            ));
        }
        None => None,
    };
    let lane_tokens = match lane_tokens(embedded, &counted.lanes) {
        Ok(tokens) => tokens,
        Err(error) => return Ok(Err(error)),
    };
    let stated_readout = match stated_readout {
        Some(None) => {
            return Ok(Err(
                "pipeline: this pass's lanes read no kv and its `readout` binds a channel with \
                 no host-known value; the rows such a pass reads out are a seeded channel's"
                    .to_string(),
            ));
        }
        Some(stated) => stated,
        None => None,
    };
    let lane_rows: Vec<u32> = lane_tokens
        .iter()
        .map(|tokens| u32::try_from(tokens.len()).unwrap_or(u32::MAX))
        .collect();
    let readouts = match lane_readouts(stated_readout.as_deref(), &lane_rows) {
        Ok(readouts) => readouts,
        Err(error) => return Ok(Err(error)),
    };

    let mut req = crate::engine::FireRequest {
        boundary_program: true,
        lanes: lane_tokens
            .into_iter()
            .zip(readouts)
            .map(|(tokens, readout)| {
                ::engine::Lane {
                    tokens,
                    readout: ::engine::Readout::Rows(readout),
                    kv_less: true,
                    ..::engine::Lane::default()
                }
                .into()
            })
            .collect(),
        // (its clips are stamped with its lanes' facts, as every pass's are)
        ..crate::engine::FireRequest::default()
    };
    // A stated mask is over each attention group's rows; a voxel lane's rows
    // are its voxels, one that embeds tokens its tokens.
    let guest_indptr: Vec<u32> = std::iter::once(0)
        .chain(
            req.lanes
                .iter()
                .enumerate()
                .scan(0u32, |at, (lane, fired)| {
                    let voxel = |lane: &&CountedLane| !lane.clips.is_empty() && lane.rows > 0;
                    let rows = match counted.lanes.get(lane).filter(voxel) {
                        Some(voxel) => voxel
                            .clips
                            .iter()
                            .map(|[t, h, w]| t * h * w)
                            .fold(0u32, u32::saturating_add),
                        None => fired.rows(),
                    };
                    *at = at.saturating_add(rows);
                    Some(*at)
                }),
        )
        .collect();
    let masks = {
        let pass = ctx.resources().get(&fwd)?;
        let bound = &pass.instance.program.bound;
        let (shadow, shadow_cells) = (&pass.host_shadow, &pass.cells);
        let mut known = |chan: u32| shadow.fire_value(bound, shadow_cells, chan);
        super::geometry::evaluate_attn_mask(bound, &mut known, &guest_indptr)
    };
    match masks {
        Ok(super::geometry::FireAttnMask::Omitted) => {}
        Ok(super::geometry::FireAttnMask::Host { masks, mask_indptr }) => {
            for (lane, fired) in req.lanes.iter_mut().enumerate() {
                let rows = &masks[mask_indptr[lane] as usize..mask_indptr[lane + 1] as usize];
                fired.mask = Some(::engine::Masking::Rows(rows.to_vec()));
            }
            req.has_user_mask = true;
        }
        Ok(super::geometry::FireAttnMask::Device) => {
            return Ok(Err(
                "pipeline: this pass's lanes read no kv and its mask is computed on the \
                 device; a mask over attention groups is host-known (a seeded or host-set \
                 channel)"
                    .to_string(),
            ));
        }
        Err(error) => return Ok(Err(format!("pipeline: fire attention mask: {error}"))),
    }
    if let Err(refusal) = stamp_lane_facts(ctx, &fwd, &mut req)? {
        return Ok(Err(refusal));
    }
    // Its clips are admitted as a sequence pass's are: one that can never
    // fit a fire is refused here, by name, not by the scheduler.
    if let Ok(spec) = crate::engine::get_spec(engine)
        && let Err(refusal) = admit_pass_media(&req, &[], &spec.limits, false)
    {
        return Ok(Err(refusal));
    }
    let switched = Switched::of(ctx.resources().get(&fwd)?);
    req.single_token_mode = false;
    // A lane binding no state touches no state row.
    let rs_ids = match kvs.first() {
        Some(_) => {
            let qo_indptr: Vec<u32> = (0..=req.lanes.len() as u32).collect();
            match bound_rs_working_sets(
                ctx,
                &fwd,
                &lane_kvs,
                &rs_reps,
                &qo_indptr,
                &pipeline_scope,
            )? {
                Ok(ids) => ids,
                Err(error) => return Ok(Err(error)),
            }
        }
        None => Vec::new(),
    };
    let plan = rs::fold_one_plan(&rs_ids);
    let (rs_prepared, epoch, unfired) = match reserve(
        ctx,
        (model, engine),
        &stores,
        quorum_pipeline_id,
        &pipeline_failure,
        &[],
        &[],
        &rs_ids,
        || Ok(plan.clone()),
    )
    .await
    {
        Ok(Reserved {
            rs, epoch, unfired, ..
        }) => (rs, epoch, unfired),
        Err(error) => return Ok(Err(error)),
    };
    // `reserve` ended by committing the fold of one slot into each recurrent
    // state: the folded length that state follows moves in the same step,
    // nothing awaited between. A fire that does not follow fails the
    // pipeline, and its sets with it, however this call ends (`unfired`).
    let ids: Vec<_> = kvs.iter().map(|ws| ws.id).collect();
    let folded = match (!rs_ids.is_empty())
        .then(|| rs::fold_one(&stores, &ids))
        .transpose()
    {
        Ok(folded) => folded.unwrap_or_default(),
        Err(error) => {
            let reason = format!("pipeline: counted lane's folded length: {error}");
            record_submit_failure(ctx, &fwd, &pipeline_failure, &reason);
            return Ok(Err(reason));
        }
    };
    for lane in &mut req.lanes {
        lane.rs_reset = ::engine::RsReset::Held;
    }
    rs_prepared.apply_to(&mut req);
    super::rs::apply_shared(
        &mut req,
        stores.shared.as_ref(),
        Some(&rs_prepared),
        &Default::default(),
    );
    if rs_prepared.copies_unstated(stores.shared.is_some(), &Default::default()) {
        record_submit_failure(ctx, &fwd, &pipeline_failure, super::rs::UNSTATED);
        return Ok(Err(super::rs::UNSTATED.to_string()));
    }
    let rstxn = super::RsTxnsGuard::new(model, engine, rs_prepared.txn);
    let lanes_of = every_lane(&req);
    stamp_lane_words(&mut req, &switched, &lanes_of, false, None);
    // (a counted lane reads no kv and holds no rows: it states no positions
    // and its engine numbers its rows from 0, its `held`)
    let served = crate::model::model();
    let classes = served.classes();
    if let Err(reason) = super::admit_pass_positions(
        &req,
        classes,
        |at| req.lanes[at].kv.held,
        |at, input| super::staged_row_value(&cells, &req.lanes[at].inputs, input),
    )
    .and_then(|()| super::admit_pass_voxels(&req, classes))
    .and_then(|()| super::admit_pass_readouts(&req, classes))
    {
        record_submit_failure(ctx, &fwd, &pipeline_failure, &reason);
        return Ok(Err(reason));
    }

    let completion = ctx
        .resources()
        .get_mut(&fwd)?
        .bound_instance
        .reserve_completion();
    let ticket_reservation = TicketReservation::new(&cells, &accesses);
    ticket_reservation.apply_to(&mut req);
    let lora_program = lora_program_of(ctx, &fwd)?;
    let submit_error = crate::scheduler::submit_prebuilt_tracked_async_on(
        &scheduler,
        req,
        instance_id,
        pid,
        quorum_pipeline_id,
        completion.clone(),
        frame,
        lora_program,
        Some(super::give_back_of(
            &stores,
            leases.iter(),
            &epoch,
            [],
            &rstxn,
        )),
    )
    .err()
    .map(|error| format!("{error:#}"));
    if let Some(error) = submit_error {
        let reason = format!("pipeline: counted lane submit failed: {error}");
        record_submit_failure(ctx, &fwd, &pipeline_failure, &reason);
        return Ok(Err(reason));
    }
    let unqueued = unfired.submitted();
    epoch.retire_on(&completion);
    let reads = super::host_reads(&cells, &accesses);
    ticket_reservation.commit();
    advance_shadow(ctx, &fwd)?;
    // Each working set ends at the slot it folded.
    let mut advanced: Vec<u32> = Vec::new();
    for (&rep, &kv_rep) in lanes.iter().zip(&kv_reps).filter(|_| !rs_ids.is_empty()) {
        if advanced.contains(&rep) {
            continue;
        }
        advanced.push(rep);
        let kv: Resource<KvWorkingSet> = Resource::new_borrow(kv_rep);
        let id = ctx.resources().get(&kv)?.id;
        let Some(folded) = ids.iter().position(|&set| set == id).map(|at| folded[at]) else {
            continue;
        };
        let folded = u32::try_from(folded).unwrap_or(u32::MAX);
        let res: Resource<WorkingSet> = Resource::new_borrow(rep);
        let cursor = ctx.resources().get(&res)?.cursor.clone();
        let mut cursor = cursor.lock().unwrap();
        cursor.tail = Some(folded);
        cursor.reserved = cursor.reserved.max(folded);
        cursor.written = cursor.written.max(folded);
    }
    unqueued.queue(
        &pipe_fires,
        PendingFire {
            completion,
            checkpoints: Vec::new(),
            kv: kvs
                .iter()
                .zip(leases)
                .map(|(ws, lease)| FireWs {
                    ws: ws.id,
                    kvtxn: super::KvTxnGuard::new(model, engine, None),
                    log: None,
                    lease,
                    fold: None,
                    reports: Vec::new(),
                    staged: None,
                })
                .collect(),
            device_geometry: false,
            rstxn,
            model,
            engine,
            fwd_rep,
            cells,
            reads,
            failure: pipeline_failure,
            retired: None,
            lane: Some(quorum_pipeline_id),
        },
    );
    Ok(Ok(()))
}

#[cfg(test)]
mod tests {
    use super::lane_readouts;

    #[test]
    fn a_pass_of_no_kv_reads_out_the_rows_it_states() {
        // Three texts of 2, 3 and 1 rows, each read at its last.
        assert_eq!(
            lane_readouts(Some(&[1, 4, 5]), &[2, 3, 1]),
            Ok(vec![vec![1], vec![2], vec![0]])
        );
        assert_eq!(
            lane_readouts(Some(&[0, 1, 4]), &[2, 3]),
            Ok(vec![vec![0, 1], vec![2]])
        );
        // None stated: every row.
        assert_eq!(lane_readouts(None, &[2, 1]), Ok(vec![vec![0, 1], vec![0]]));
        // A lane's own rows keep the order they are stated in.
        assert_eq!(
            lane_readouts(Some(&[1, 0, 4]), &[2, 3]),
            Ok(vec![vec![1, 0], vec![2]])
        );
        let why = lane_readouts(Some(&[1, 5]), &[2, 3]).unwrap_err();
        assert!(why.contains("row 5") && why.contains("[2, 3]"), "{why}");
        let why = lane_readouts(Some(&[4, 1]), &[2, 3]).unwrap_err();
        assert!(
            why.contains("row 1, of lane 0, after a row of lane 1"),
            "{why}"
        );
    }
}
