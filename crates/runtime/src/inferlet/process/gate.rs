use anyhow::{Context, Result};

use crate::inferlet::ProcessCtx;

pub(crate) async fn residency_gate(ctx: &mut ProcessCtx) -> Result<()> {
    if ctx.is_resident_fast() {
        return Ok(());
    }
    let pid = ctx.id();
    let Some(planner) = crate::planner::planner_of(pid) else {
        return Ok(());
    };
    if planner.is_resident(pid) {
        return Ok(());
    }
    settle_while_put_out(&planner, pid).await;
    planner
        .wait_resident(pid)
        .await
        .context("wait for KV residency")?;
    Ok(())
}

/// What a call that only gives back (a working set or a pipeline let go, what
/// a program says) waits for: never for its process to be on the device
/// again. A process that ends with its state off the device has nothing left
/// to run, so nothing brings it back, and what it held stayed held.
///
/// While the process is being put out, its fires on their way are settled
/// first: its guest is in this call and no one else settles them, and an
/// eviction waits for them. Only so long: a fire held for room lands no
/// sooner than its process is back.
pub(crate) async fn giving_back(ctx: &mut ProcessCtx) -> Result<()> {
    if ctx.is_resident_fast() {
        return Ok(());
    }
    let pid = ctx.id();
    let Some(planner) = crate::planner::planner_of(pid) else {
        return Ok(());
    };
    settle_while_put_out(&planner, pid).await;
    Ok(())
}

/// Settles what `pid` has on its way while it is being put out
/// ([`giving_back`]).
pub(crate) async fn settle_while_put_out(
    planner: &crate::planner::ResidencyPlanner,
    pid: crate::inferlet::ProcessId,
) {
    let pipelines = super::residency::pipelines_of(pid);
    crate::pipeline::fire::settle_fires_until(pipelines, || planner.wait_not_moving(pid)).await;
}

pub(crate) async fn drain_pending_fires(ctx: &mut ProcessCtx) -> Result<()> {
    let pipelines = ctx.residency_pipelines();
    for fires in pipelines {
        crate::pipeline::fire::finalize_all(ctx, &fires, false).await?;
    }
    Ok(())
}
