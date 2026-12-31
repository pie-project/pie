use std::sync::{Arc, Mutex};

use wasmtime::component::{Accessor, HasSelf, Resource};
use wasmtime_wasi::WasiView;

use crate::inferlet::ProcessCtx;
pub use crate::pipeline::channel::Channel;
use crate::pipeline::channel::{BoundCells, ChannelCell, ChannelError};
pub use crate::pipeline::instance::ForwardPass;
use crate::pipeline::instance::Instance;
use crate::pipeline::instance::{
    BoundForwardPass, CountedLane, CountedPass, EmbedBinding, InputBinding, LaneFacts, StateBinding,
};

use super::working_set::WorkingSet;

use eta_ir::container::{HostRole, PortSource, TraceContainer};
use eta_ir::registry::{GeometryClass, Port, PortMask};
use eta_ir::types::Dtype;

use super::pie;

/// Asked checkpoints, on a lane whose set shares nothing: refused, whichever
/// of `state` and `checkpoints` comes second.
const UNSHARED_CHECKPOINT: &str =
    "a checkpoint on a set that shares nothing can never be resumed; ask share first";

/// `final-rows` beside `parents`: a beam search keeps its rows buffered
/// (`BEAM-PAGE-LISTS.md` §11.3), and reorders them every fire.
const FINAL_BEAMS: &str = "final rows: a beam search's rows are not final; a pass binding \
     `parents` states no final rows";

/// A beam group on a model with windowed layers: its page lists name the
/// beams' full-context pages alone, and a beam's windowed rows, which its
/// parents cut, lie in a ring and buffer no list names. `None` where a pass
/// binding `parents` (or not) may bind.
const fn windowed_beams(binds_parents: bool, window_state: bool) -> Option<&'static str> {
    if binds_parents && window_state {
        return Some(
            "forward pass state binds parents on a model with windowed layers; a beam group's \
             page lists hold full-context rows alone. Give each beam a working set of its own",
        );
    }
    None
}

type Anyhow<T> = anyhow::Result<T>;

/// The rows or clip a channel bound to `input` carries, once its shape and dtype match it.
pub(crate) fn validate_input_channel(
    input: &poem_ir::InputDecl,
    shape: &[u32],
    dtype: Dtype,
) -> Result<(Option<u32>, Option<[u32; 3]>), String> {
    let name = &input.name;
    let want = match input.dtype {
        poem_ir::Dtype::I32 => Dtype::I32,
        _ => Dtype::F32,
    };
    if dtype != want {
        return Err(format!(
            "input `{name}` reads a {want:?} channel; this one is {dtype:?}"
        ));
    }
    let width = input.width;
    match (input.axis, shape) {
        (poem_ir::InputAxis::Lane, [w]) if *w == width => Ok((None, None)),
        (poem_ir::InputAxis::Lane, _) => Err(format!(
            "input `{name}` is one `[{width}]` row a lane; this channel is {shape:?}"
        )),
        (poem_ir::InputAxis::Row, [rows, _]) if matches!(input.rows, Some(poem_ir::RowCount::Exact(n)) if n != *rows) => {
            Err(format!(
                "input `{name}` takes exactly {:?} rows a lane; this channel is {shape:?}",
                input.rows
            ))
        }
        (poem_ir::InputAxis::Row, [rows, _])
            if input
                .rows
                .and_then(poem_ir::RowCount::most)
                .is_some_and(|n| *rows > n) =>
        {
            Err(format!(
                "[{}] input `{name}` takes at most {:?} rows a lane; this channel is {shape:?}",
                ::engine::REQUEST_REFUSED,
                input.rows
            ))
        }
        (poem_ir::InputAxis::Row, [rows, w]) if *w == width && *rows > 0 => Ok((Some(*rows), None)),
        (poem_ir::InputAxis::Row, _) => Err(format!(
            "input `{name}` reads `[rows, {width}]`; this channel is {shape:?}"
        )),
        (poem_ir::InputAxis::Voxel, [h, w, c]) if *c == width && *h > 0 && *w > 0 => {
            within_most(input, [1, *h, *w])
        }
        (poem_ir::InputAxis::Voxel, [t, h, w, c]) if *c == width && *t > 0 && *h > 0 && *w > 0 => {
            within_most(input, [*t, *h, *w])
        }
        (poem_ir::InputAxis::Voxel, _) => Err(format!(
            "input `{name}` reads one clip `[h, w, {width}]` (or `[t, h, w, {width}]`) on the \
             voxel axis; this channel is {shape:?}"
        )),
    }
}

/// A clip `[t, h, w]` of a voxel input, refused by the input's name where
/// its pictures are not the `[h, w]` the input states every one is (`grid`),
/// or it holds more voxels than the input states it serves (`most(n)`: not
/// its makers' largest, `made_for(n)`, which refuses nothing), or than one
/// run of a clip its release reads in runs:
/// that refusal names the run, so a guest decodes it in runs.
fn within_most(
    input: &poem_ir::InputDecl,
    clip: [u32; 3],
) -> Result<(Option<u32>, Option<[u32; 3]>), String> {
    if let Some(grid) = input.grid
        && grid != [clip[1], clip[2]]
    {
        return Err(format!(
            "[{}] input `{}` reads a picture of {grid:?} (`[h, w]`) alone; this one is {:?}",
            ::engine::REQUEST_REFUSED,
            input.name,
            [clip[1], clip[2]]
        ));
    }
    let voxels: u64 = clip.iter().map(|&n| u64::from(n)).product();
    match input.rows.and_then(poem_ir::RowCount::refused_past) {
        Some(n)
            if voxels > u64::from(n) && input.rows.and_then(poem_ir::RowCount::run).is_some() =>
        {
            Err(format!(
                "[{}] input `{}` reads a clip in runs of at most {n} voxels a lane, a run a \
                 pass; this one, {clip:?}, holds {voxels}: send it in runs of at most {n}",
                ::engine::REQUEST_REFUSED,
                input.name
            ))
        }
        Some(n) if voxels > u64::from(n) => Err(format!(
            "[{}] input `{}` serves a clip of at most {n} voxels a lane; this one, {clip:?}, \
             holds {voxels}",
            ::engine::REQUEST_REFUSED,
            input.name
        )),
        _ => Ok((None, Some(clip))),
    }
}

pub(crate) fn input_rows(inputs: &[InputBinding]) -> Result<Option<u32>, String> {
    let mut rows: Option<(u32, &str)> = None;
    for input in inputs {
        let Some(these) = input.rows else { continue };
        match rows {
            None => rows = Some((these, &input.name)),
            Some((agreed, name)) if agreed != these => {
                return Err(format!(
                    "input `{}` binds {these} rows but input `{name}` binds {agreed}; a lane's \
                     row inputs carry the same rows",
                    input.name
                ));
            }
            Some(_) => {}
        }
    }
    Ok(rows.map(|(rows, _)| rows))
}

/// Refuses a clip of another shape than one its lane binds already: a lane's
/// voxel inputs lie over one clip, each a row a voxel of it.
fn same_clip(inputs: &[InputBinding]) -> Result<(), String> {
    let mut clips = (inputs.iter()).filter_map(|input| Some((&input.name, input.clip?)));
    let Some((first, clip)) = clips.next() else {
        return Ok(());
    };
    match clips.find(|&(_, these)| these != clip) {
        None => Ok(()),
        Some((name, these)) => Err(format!(
            "input `{name}` binds a clip of {these:?} but input `{first}` binds {clip:?}; a \
             lane's voxel inputs lie over the same clip"
        )),
    }
}

/// The clip a lane of `inputs` carries ([`same_clip`]), if any.
fn lane_clips(inputs: &[InputBinding]) -> Vec<[u32; 3]> {
    (inputs.iter().find_map(|input| input.clip))
        .into_iter()
        .collect()
}

/// How many lanes a pass fires: its working sets, where it binds a `state`
/// (`stated`); without one, what the bounds of its `embed` split its tokens
/// into (`bounds`, one more than the lanes); with neither, the lanes that
/// bind anything of their own (`binding`), or one. A lane past the count
/// that binds a switch, an input, a group or media is refused.
/// What a pass reads, from what each of its lanes reads (`(reads_kv,
/// embeds)` a lane): the kv cache and tokens where any lane reads them. A
/// lane reading neither beside one that does (a decoder's memory beside its
/// tokens, one attention group) rides the pass as its kind: the guest binds
/// it a working set, geometry and embed rows (ids it never reads) like the
/// rest. A lane that reads tokens but no kv beside one reading kv is refused:
/// its rows would write a cache it never declared.
fn pass_kind(lanes: &[(bool, bool)]) -> Result<(bool, bool), String> {
    let reads_kv = lanes.iter().any(|&(kv, _)| kv);
    let embeds = lanes.iter().any(|&(_, embeds)| embeds);
    if let Some(at) = lanes
        .iter()
        .position(|&(kv, embeds)| reads_kv && embeds && !kv)
    {
        return Err(format!(
            "lane {at} embeds tokens and reads no kv cache, beside a lane that reads one; a \
             pass's lanes that embed all read kv or none"
        ));
    }
    Ok((reads_kv, embeds))
}

/// Whether the host counts a pass's rows, from what its lanes read and
/// whether it binds the geometry its rows land by (its `embed`, or its
/// state's positions, slots, lengths, fold or beams). One fact decides a
/// lane's fire: one that carries state across fires (a kv cache or a
/// recurrent state) is a sequence lane, fired by its stated sets; the
/// float fire is a stateless lane's, its rows counted by the host. A
/// sequence pass that binds no geometry has its rows counted the same way,
/// from its inputs, and each of its fires folds one slot of its state: a
/// fire is one element of the state's sequence. One reading a kv cache
/// states where its rows land, so is refused binding none.
fn rows_counted(reads_kv: bool, reads_state: bool, binds_geometry: bool) -> Result<bool, String> {
    if reads_kv && !binds_geometry {
        return Err(
            "this pass's lanes read a kv cache and it binds no geometry; a lane reading \
             a kv cache states where its rows land: bind `embed`, or its state's \
             positions or slots"
                .to_string(),
        );
    }
    let sequence = reads_kv || reads_state;
    Ok(!(sequence && binds_geometry))
}

/// Refuses the pictures of a pass whose rows the host counts: such a fire
/// carries tokens, clips and rows, and a tower would read nothing.
fn pictures_carried(
    counted: bool,
    mut pictures: impl Iterator<Item = usize>,
) -> Result<(), String> {
    let Some(at) = pictures.position(|n| n > 0).filter(|_| counted) else {
        return Ok(());
    };
    Err(format!(
        "lane {at} carries a picture, and this pass's rows are counted by the host, whose fires \
         carry none; a picture is read by a lane that keeps a kv cache, or a recurrent state with \
         `embed` or its positions bound"
    ))
}

fn lane_count(
    stated: Option<usize>,
    bounds: Option<usize>,
    binding: usize,
) -> Result<usize, String> {
    let (count, says) = match (stated, bounds) {
        (Some(sets), _) => (
            sets,
            format!("`state` binds {sets} working set(s): one a lane"),
        ),
        (None, Some(bounds)) => {
            let lanes = bounds.saturating_sub(1);
            if lanes == 0 {
                return Err(format!(
                    "the indptr channel bound to `embed` holds {bounds} element(s) and so \
                     splits its tokens into no lane; it holds a leading 0 and one ascending \
                     bound a lane"
                ));
            }
            (
                lanes,
                format!("`embed` splits its tokens into {lanes} lane(s) by its indptr"),
            )
        }
        (None, None) => return Ok(binding.max(1)),
    };
    if binding > count {
        return Err(format!(
            "lane {} binds a switch, an input, a group or media, and the pass's {says}",
            binding - 1
        ));
    }
    Ok(count)
}

/// The rows a lane of `patches` patches carries under its voxel input's
/// `stated` count, or what the input reads that the patches break.
fn clip_rows(stated: Option<poem_ir::RowCount>, patches: u32) -> Result<u32, String> {
    use poem_ir::RowCount::{
        Exact, Most, Multiple, MultipleUpTo, PatchesPlus, Sized, Tiled, Unbounded,
    };
    match stated {
        // (the clip's voxels were held to it as it was bound)
        None | Some(Most(_) | Sized { .. } | Tiled { .. } | Unbounded) => Ok(patches),
        Some(Exact(n)) if patches == n => Ok(n),
        Some(Exact(n)) => Err(format!("reads exactly {n} patches")),
        Some(Multiple(n) | MultipleUpTo { multiple: n, .. }) => patches
            .checked_next_multiple_of(n)
            .ok_or_else(|| format!("reads a multiple of {n} rows, past any count")),
        Some(PatchesPlus {
            patches: Some(n), ..
        }) if patches != n => Err(format!("reads a clip of exactly {n} patches")),
        Some(PatchesPlus { rows, .. }) => patches
            .checked_add(rows)
            .ok_or_else(|| format!("reads {rows} rows past them, past any count")),
    }
}

/// One lane's rows and clips where the host counts them, as `program`
/// counts them against `model.max-pass-rows()`: its row inputs' rows, else
/// one a patch of each clip as its voxel input states its `rows`
/// ([`clip_rows`]).
fn counted_lane_rows(
    model: &crate::model::Model,
    at: usize,
    lane: &crate::pipeline::instance::LaneBinding,
    decl: &crate::model::Lane,
) -> Result<(u32, Vec<[u32; 3]>), String> {
    let clips = lane_clips(&lane.inputs);
    // One row per patch of each clip.
    let tokens = |[pt, ph, pw]: [u32; 3]| {
        clips
            .iter()
            .map(|[t, h, w]| (t / pt.max(1)) * (h / ph.max(1)) * (w / pw.max(1)))
            .fold(0u32, u32::saturating_add)
    };
    let (stated, name) = lane
        .inputs
        .iter()
        .filter(|binding| binding.clip.is_some())
        .find_map(|binding| {
            let decl = &model.inputs()[binding.id as usize];
            decl.rows.map(|rows| (Some(rows), decl.name.as_str()))
        })
        .unwrap_or((None, ""));
    let padded = |patches: u32| clip_rows(stated, patches);
    let rows = match input_rows(&lane.inputs) {
        Ok(Some(rows)) => rows,
        Ok(None) if !clips.is_empty() => match decl.patch.map(tokens).map(padded) {
            None => 1,
            Some(Ok(rows)) => rows,
            Some(Err(why)) => {
                return Err(format!(
                    "lane {at}'s clips hold {} patches; its voxel input `{name}` {why}",
                    decl.patch.map_or(0, tokens)
                ));
            }
        },
        Ok(None) => {
            return Err(format!(
                "lane {at} embeds no tokens and binds no row input; nothing \
                 states its row count"
            ));
        }
        Err(error) => return Err(format!("lane {at}: {error}")),
    };
    Ok((rows, clips))
}

fn input_names(model: &crate::model::Model) -> String {
    if model.inputs().is_empty() {
        return "it reads none".to_string();
    }
    let mut names: Vec<String> = Vec::new();
    for input in model.inputs() {
        let name = format!("`{}`", input.name);
        if !names.contains(&name) {
            names.push(name);
        }
    }
    format!("it reads {}", names.join(", "))
}

/// After attach a pass may bind other working sets, never other channels.
fn state_rebind_diff(existing: &StateBinding, next: &StateBinding) -> Option<&'static str> {
    if existing.lanes.len() != next.lanes.len() {
        return Some("lanes (a different count)");
    }
    if existing.positions != next.positions {
        return Some("positions");
    }
    if existing.slots != next.slots {
        return Some("slots");
    }
    if existing.kv_len != next.kv_len {
        return Some("kv-len");
    }
    if existing.fold != next.fold {
        return Some("fold");
    }
    if existing.parents != next.parents {
        return Some("parents");
    }
    None
}

fn validate_descriptor_bindings(
    container: &TraceContainer,
    channel_reps: &[u32],
    expected: &[(Port, Option<u32>)],
) -> Result<(), String> {
    for &(port, expected_rep) in expected {
        let binding = container.ports.iter().find(|binding| binding.port == port);
        match (binding, expected_rep) {
            (None, None) => {}
            (None, Some(_)) => {
                return Err(format!(
                    "pipeline: attached {} channel is absent from the traced program",
                    port.name()
                ));
            }
            (Some(_), None) => {
                return Err(format!(
                    "pipeline: traced program binds {} without a resource attachment",
                    port.name()
                ));
            }
            (Some(binding), Some(expected_rep)) => {
                let PortSource::Channel(dense) = &binding.source else {
                    return Err(format!(
                        "pipeline: descriptor port {} must be channel-bound",
                        port.name()
                    ));
                };
                let actual_rep = channel_reps.get(*dense as usize).ok_or_else(|| {
                    format!(
                        "pipeline: descriptor port {} references missing channel {}",
                        port.name(),
                        dense
                    )
                })?;
                if *actual_rep != expected_rep {
                    return Err(format!(
                        "pipeline: descriptor port {} uses channel resource {}, \
                             attached resource is {}",
                        port.name(),
                        actual_rep,
                        expected_rep
                    ));
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum ChannelReadMode {
    Take,
    Read,
}

enum ChannelPoll {
    Ready(Result<Vec<u8>, String>),
    Finalize(crate::pipeline::fire::PendingOp),
    AwaitCompletion(crate::pipeline::fire::PendingFires),
    Pending {
        cell: Arc<Mutex<ChannelCell>>,
        fires: Option<crate::pipeline::fire::PendingFires>,
    },
}

/// The channel's next value, or what stands before it. A value the device has
/// written is not yet good: it is handed over once the fire that wrote it,
/// and so every fire before that one on the pipeline, is finalized. Until
/// then one that failed goes unseen, and what followed it ran on stale cells.
/// `gated`: the caller holds the pipeline's finalizer gate, and may finalize.
fn poll_channel(
    ctx: &mut ProcessCtx,
    this: &Resource<Channel>,
    mode: ChannelReadMode,
    gated: bool,
) -> Anyhow<ChannelPoll> {
    let (cell, fires) = {
        let channel = ctx.ctx().table.get(this)?;
        (channel.cell.clone(), channel.fires.clone())
    };
    if let Some(fires) = &fires {
        let (ready, index) = {
            let mut cell = cell.lock().unwrap();
            (cell.read().map(drop), cell.taken())
        };
        match ready {
            Ok(()) => {
                let gate = (!gated).then(|| fires.try_finalize_guard());
                if matches!(gate, Some(None)) || fires.owes(&cell, index) {
                    return Ok(match gated {
                        true => match crate::pipeline::fire::pop_settled(Some(fires)) {
                            Some(op) => ChannelPoll::Finalize(op),
                            None => ChannelPoll::AwaitCompletion(Arc::clone(fires)),
                        },
                        false => ChannelPoll::AwaitCompletion(Arc::clone(fires)),
                    });
                }
            }
            Err(ChannelError::Empty) => {}
            Err(error) => return Ok(ChannelPoll::Ready(Err(error.to_string()))),
        }
    }

    let value = {
        let mut cell = cell.lock().unwrap();
        match mode {
            ChannelReadMode::Take => cell.take(),
            ChannelReadMode::Read => cell.read(),
        }
    };
    match value {
        Ok(value) => return Ok(ChannelPoll::Ready(Ok(value))),
        Err(ChannelError::Empty) => {}
        Err(error) => return Ok(ChannelPoll::Ready(Err(error.to_string()))),
    }

    if gated && let Some(op) = crate::pipeline::fire::pop_settled(fires.as_ref()) {
        return Ok(ChannelPoll::Finalize(op));
    }

    Ok(ChannelPoll::Pending { cell, fires })
}

async fn materialize_channel(
    accessor: &Accessor<ProcessCtx, HasSelf<ProcessCtx>>,
    this: Resource<Channel>,
    mode: ChannelReadMode,
) -> Anyhow<Result<Vec<u8>, String>> {
    let waits = accessor.with(|mut access| access.get().guest_waits());
    loop {
        let state = accessor.with(|mut access| poll_channel(access.get(), &this, mode, false))?;
        let state = match state {
            ChannelPoll::Pending {
                fires: Some(fires), ..
            }
            | ChannelPoll::AwaitCompletion(fires) => {
                let _finalize_guard = fires.finalize_guard().await;
                let state =
                    accessor.with(|mut access| poll_channel(access.get(), &this, mode, true))?;
                match state {
                    ChannelPoll::AwaitCompletion(fires) => {
                        crate::pipeline::fire::tell_front_awaited(Some(&fires), &waits, false);
                        fires.await_front_completion().await;
                        continue;
                    }
                    ChannelPoll::Finalize(op) => {
                        let finalized = crate::pipeline::fire::finalize_op_await(op).await;
                        accessor.with(|mut access| {
                            crate::pipeline::fire::complete_finalize(access.get(), finalized);
                        });
                        continue;
                    }
                    state => state,
                }
            }
            state => state,
        };

        match state {
            ChannelPoll::Ready(value) => {
                return Ok(value);
            }
            ChannelPoll::Finalize(_) => unreachable!("finalizer gate required before FIFO pop"),
            ChannelPoll::AwaitCompletion(_) => unreachable!("completion wait holds finalizer gate"),
            ChannelPoll::Pending { cell, fires, .. } => {
                crate::pipeline::fire::tell_front_awaited(fires.as_ref(), &waits, false);
                if let Err(error) =
                    crate::pipeline::fire::await_channel_progress(&cell, fires.as_ref()).await
                {
                    return Ok(Err(error));
                }
            }
        }
    }
}

pub(crate) async fn materialize_channel_blocking(
    ctx: &mut ProcessCtx,
    this: Resource<Channel>,
    mode: ChannelReadMode,
) -> Anyhow<Result<Vec<u8>, String>> {
    loop {
        let state = poll_channel(ctx, &this, mode, false)?;
        let state = match state {
            ChannelPoll::Pending {
                fires: Some(fires), ..
            }
            | ChannelPoll::AwaitCompletion(fires) => {
                let _finalize_guard = fires.finalize_guard().await;
                let state = poll_channel(ctx, &this, mode, true)?;
                match state {
                    ChannelPoll::AwaitCompletion(fires) => {
                        crate::pipeline::fire::tell_front_awaited(
                            Some(&fires),
                            &ctx.guest_waits(),
                            true,
                        );
                        fires.await_front_completion().await;
                        continue;
                    }
                    ChannelPoll::Finalize(op) => {
                        let finalized = crate::pipeline::fire::finalize_op_await(op).await;
                        crate::pipeline::fire::complete_finalize(ctx, finalized);
                        continue;
                    }
                    state => state,
                }
            }
            state => state,
        };

        match state {
            ChannelPoll::Ready(value) => {
                return Ok(value);
            }
            ChannelPoll::Finalize(_) => unreachable!("finalizer gate required before FIFO pop"),
            ChannelPoll::AwaitCompletion(_) => unreachable!("completion wait holds finalizer gate"),
            ChannelPoll::Pending { cell, fires, .. } => {
                crate::pipeline::fire::tell_front_awaited(fires.as_ref(), &ctx.guest_waits(), true);
                if let Err(error) =
                    crate::pipeline::fire::await_channel_progress(&cell, fires.as_ref()).await
                {
                    return Ok(Err(error));
                }
            }
        }
    }
}

impl pie::inferlet::channel::Host for ProcessCtx {}

impl ProcessCtx {
    async fn core_submit(
        &mut self,
        on: Resource<crate::pipeline::Pipeline>,
        slots: Vec<Option<Resource<ForwardPass>>>,
    ) -> Anyhow<Result<(), String>> {
        let slot_reps: Vec<Option<u32>> = slots
            .iter()
            .map(|slot| slot.as_ref().map(Resource::rep))
            .collect();
        for rep in slot_reps.iter().flatten() {
            let fwd: Resource<ForwardPass> = Resource::new_borrow(*rep);
            let _ = self.ctx().table.get(&fwd)?;
        }
        crate::inferlet::process::ensure_execution_admitted(self).await;
        crate::inferlet::process::gate::residency_gate(self).await?;
        let pipeline = self.ctx().table.get(&on)?;
        if !pipeline.scope.is_closed() {
            pipeline.set_active(true);
        }
        crate::pipeline::fire::submit_frame(self, on, slot_reps).await
    }
}

impl pie::inferlet::channel::HostChannel for ProcessCtx {
    async fn new(
        &mut self,
        shape: Vec<u32>,
        dtype: pie::inferlet::types::Dtype,
        capacity: u32,
    ) -> Anyhow<Resource<Channel>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        use pie::inferlet::types::Dtype;
        let dtype = match dtype {
            Dtype::F32 => eta_ir::types::Dtype::F32,
            Dtype::I32 => eta_ir::types::Dtype::I32,
            Dtype::U32 => eta_ir::types::Dtype::U32,
            Dtype::Bool => eta_ir::types::Dtype::Bool,
        };
        let cell = Arc::new(Mutex::new(ChannelCell::new(shape, dtype, capacity)));
        Ok(self.ctx().table.push(Channel { cell, fires: None })?)
    }

    async fn put(&mut self, this: Resource<Channel>, value: Vec<u8>) -> Anyhow<Result<(), String>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        let cell = self.ctx().table.get(&this)?.cell.clone();
        loop {
            let result = cell.lock().unwrap().put_ref(&value);
            match result {
                Ok(()) => return Ok(Ok(())),
                Err(ChannelError::Full) => {}
                Err(error) => return Ok(Err(error.to_string())),
            }
            let wait = cell.lock().unwrap().writer_wait_state();
            let Some((endpoint, observed_head)) = wait else {
                return Ok(Err(ChannelError::Full.to_string()));
            };
            if let Err(error) = endpoint.wait_for_writer_change(observed_head).await {
                return Ok(Err(error.to_string()));
            }
        }
    }

    async fn set(&mut self, this: Resource<Channel>, value: Vec<u8>) -> Anyhow<Result<(), String>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        let cell = self.ctx().table.get(&this)?.cell.clone();
        let result = cell
            .lock()
            .unwrap()
            .set(value)
            .map_err(|error| error.to_string());
        Ok(result)
    }

    async fn take_blocking(&mut self, this: Resource<Channel>) -> Anyhow<Result<Vec<u8>, String>> {
        materialize_channel_blocking(self, this, ChannelReadMode::Take).await
    }

    async fn read_blocking(&mut self, this: Resource<Channel>) -> Anyhow<Result<Vec<u8>, String>> {
        materialize_channel_blocking(self, this, ChannelReadMode::Read).await
    }

    async fn drop(&mut self, this: Resource<Channel>) -> Anyhow<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::channel::HostChannelWithStore<ProcessCtx> for HasSelf<ProcessCtx> {
    async fn take(
        accessor: &Accessor<ProcessCtx, Self>,
        this: Resource<Channel>,
    ) -> Anyhow<Result<Vec<u8>, String>> {
        materialize_channel(accessor, this, ChannelReadMode::Take).await
    }

    async fn read(
        accessor: &Accessor<ProcessCtx, Self>,
        this: Resource<Channel>,
    ) -> Anyhow<Result<Vec<u8>, String>> {
        materialize_channel(accessor, this, ChannelReadMode::Read).await
    }
}

impl ProcessCtx {
    async fn core_new(&mut self) -> Anyhow<Resource<ForwardPass>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        Ok(self.ctx().table.push(ForwardPass::default())?)
    }

    async fn core_embed(
        &mut self,
        this: Resource<ForwardPass>,
        tokens: Resource<Channel>,
        indptr: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        let _ = self.ctx().table.get(&tokens)?;
        let _ = self.ctx().table.get(&indptr)?;
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        if pass.bindings.embed.is_some() {
            return Ok(Err(
                "forward pass embed binding is already attached".to_string()
            ));
        }
        pass.bindings.embed = Some(EmbedBinding {
            tokens: tokens.rep(),
            indptr: indptr.rep(),
        });
        Ok(Ok(()))
    }

    async fn core_state(
        &mut self,
        this: Resource<ForwardPass>,
        lanes: Vec<Resource<WorkingSet>>,
        geom: pie::inferlet::forward::StateGeometry,
    ) -> Anyhow<Result<(), String>> {
        let pie::inferlet::forward::StateGeometry {
            positions,
            slots,
            kv_len,
            fold,
            parents,
            parents_end,
        } = geom;
        if lanes.is_empty() {
            return Ok(Err(
                "forward pass state binding names no working set; give one per lane".to_string(),
            ));
        }
        for lane in &lanes {
            let _ = self.ctx().table.get(lane)?;
        }
        let window_state = crate::model::registered().is_some_and(|m| m.rs_caps().window_state);
        if let Some(why) = windowed_beams(parents.is_some(), window_state) {
            return Ok(Err(why.to_string()));
        }
        if parents.is_some() {
            if lanes.windows(2).any(|pair| pair[0].rep() != pair[1].rep()) {
                return Ok(Err(
                    "forward pass state binds parents and its lanes name more than one working \
                     set; a beam search's lanes share one, whose pool their page lists hold"
                        .to_string(),
                ));
            }
            if kv_len.is_some() || fold.is_some() {
                return Ok(Err(
                    "forward pass state binds parents beside kv-len or fold; a beam's rows read \
                     their own pages to their own slot and fold nothing"
                        .to_string(),
                ));
            }
            if parents_end.is_none_or(|end| end == 0) {
                return Ok(Err(
                    "forward pass state binds parents with no parents-end; a beam group states \
                     the slot past its search's last row, which its page lists are laid for"
                        .to_string(),
                ));
            }
        } else if parents_end.is_some() {
            return Ok(Err(
                "forward pass state states a parents-end with no parents; only a beam group \
                 has a search's depth"
                    .to_string(),
            ));
        }
        for channel in [&positions, &slots, &kv_len, &fold, &parents]
            .into_iter()
            .flatten()
        {
            let _ = self.ctx().table.get(channel)?;
        }
        let reps: Vec<u32> = lanes.iter().map(Resource::rep).collect();
        if !self.ctx().table.get(&this)?.bindings.checkpoints.is_empty()
            && self.shares_nothing(&reps)?
        {
            return Ok(Err(UNSHARED_CHECKPOINT.to_string()));
        }
        if parents.is_some() && self.ctx().table.get(&this)?.bindings.final_rows {
            return Ok(Err(FINAL_BEAMS.to_string()));
        }
        let binding = StateBinding {
            lanes: reps,
            positions: positions.map(|resource| resource.rep()),
            slots: slots.map(|resource| resource.rep()),
            kv_len: kv_len.map(|resource| resource.rep()),
            fold: fold.map(|resource| resource.rep()),
            parents: parents.map(|resource| resource.rep()),
            parents_end,
        };
        let pass = self.ctx().table.get(&this)?;
        if pass.is_bound() {
            let Some(existing) = pass.bindings.state.clone() else {
                return Ok(Err("forward pass program is already attached".to_string()));
            };
            if let Some(field) = state_rebind_diff(&existing, &binding) {
                return Ok(Err(format!(
                    "forward pass state binding cannot change its geometry after the program \
                     is attached (`{field}` differs); bind the same channels, or build a new \
                     pass"
                )));
            }
            let (kv_lanes, rs_ws) = self.lane_parts(&binding.lanes)?;
            let pass = self.ctx().table.get_mut(&this)?;
            let bound = match pass.bound_mut() {
                Ok(bound) => bound,
                Err(error) => return Ok(Err(error)),
            };
            if let Err(error) = bound.replace_lanes(binding.lanes.clone(), kv_lanes, rs_ws) {
                return Ok(Err(format!("pipeline: {error}")));
            }
            pass.bindings.state = Some(binding);
            return Ok(Ok(()));
        }
        if pass.bindings.state.is_some() {
            return Ok(Err(
                "forward pass state binding is already attached".to_string()
            ));
        }
        self.ctx().table.get_mut(&this)?.bindings.state = Some(binding);
        Ok(Ok(()))
    }

    fn lane_parts(&mut self, lanes: &[u32]) -> Anyhow<(Vec<u32>, Vec<u32>)> {
        let mut kv = Vec::with_capacity(lanes.len());
        let mut rs = Vec::new();
        for &rep in lanes {
            let res: Resource<WorkingSet> = Resource::new_borrow(rep);
            let ws = self.ctx().table.get(&res)?;
            kv.push(ws.kv);
            if let Some(state) = ws.rs {
                rs.push(state);
            }
        }
        Ok((kv, rs))
    }

    /// Whether some lane's working set shares nothing (`working-set.share`).
    fn shares_nothing(&mut self, lanes: &[u32]) -> Anyhow<bool> {
        let (kv_lanes, _) = self.lane_parts(lanes)?;
        for rep in kv_lanes {
            let kv = super::working_set::kv_of(self, rep)?;
            let stores = crate::store::registry::get(kv.model, kv.engine);
            if !crate::store::registry::with_kv_lock(&stores.kv, "host-forward", |s| {
                s.shares(kv.id)
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn core_checkpoints(
        &mut self,
        this: Resource<ForwardPass>,
        mut slots: Vec<u32>,
    ) -> Anyhow<Result<(), String>> {
        // A deployment that caches no prefixes keeps none: the pass runs
        // as one that asked for none.
        if !crate::policy::share::prefix_caching() {
            slots.clear();
        }
        slots.sort_unstable();
        slots.dedup();
        let lanes = self
            .ctx()
            .table
            .get(&this)?
            .bindings
            .state
            .as_ref()
            .map(|s| s.lanes.clone());
        if !slots.is_empty()
            && let Some(lanes) = lanes
            && self.shares_nothing(&lanes)?
        {
            return Ok(Err(UNSHARED_CHECKPOINT.to_string()));
        }
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        pass.bindings.checkpoints = slots;
        Ok(Ok(()))
    }

    /// The pass states its sampled rows final (`forward.wit` `final-rows`,
    /// CONTRACT-BC 25).
    async fn core_final_rows(&mut self, this: Resource<ForwardPass>) -> Anyhow<Result<(), String>> {
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        if pass
            .bindings
            .state
            .as_ref()
            .is_some_and(|state| state.parents.is_some())
        {
            return Ok(Err(FINAL_BEAMS.to_string()));
        }
        pass.bindings.final_rows = true;
        Ok(Ok(()))
    }

    async fn core_switch(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        name: String,
        value: String,
    ) -> Anyhow<Result<(), String>> {
        if let Err(error) = crate::model::model().facts().check(&name, &value) {
            return Ok(Err(error));
        }
        let lane = match lane_index(lane) {
            Ok(lane) => lane,
            Err(error) => return Ok(Err(error)),
        };
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        let switches = &mut pass.bindings.lane_mut(lane).switches;
        if switches.iter().any(|(set, _)| *set == name) {
            return Ok(Err(format!(
                "lane {lane}'s switch `{name}` is already set; a lane keeps its switches for \
                 its pass's life"
            )));
        }
        switches.push((name, value));
        Ok(Ok(()))
    }

    async fn core_input(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        name: String,
        channel: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        let lane = match lane_index(lane) {
            Ok(lane) => lane,
            Err(error) => return Ok(Err(error)),
        };
        let (shape, dtype, global_id) = {
            let resource = self.ctx().table.get(&channel)?;
            let cell = resource.cell.lock().unwrap();
            (cell.shape.clone(), cell.dtype, cell.global_id)
        };
        let pass = self.ctx().table.get(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        let model = crate::model::model();
        let switches = pass
            .bindings
            .lanes
            .get(lane)
            .map(|bound| bound.switches.clone())
            .unwrap_or_default();
        let Some((id, input)) = model.input(&name, &switches) else {
            return Ok(Err(format!(
                "this model reads no input `{name}`; {}",
                input_names(&model)
            )));
        };
        let (rows, clip) = match validate_input_channel(input, &shape, dtype) {
            Ok(carried) => carried,
            Err(error) => return Ok(Err(error)),
        };
        let binding = InputBinding {
            name: name.clone(),
            id,
            channel_rep: channel.rep(),
            channel_id: global_id,
            rows,
            clip,
        };
        let pass = self.ctx().table.get_mut(&this)?;
        let inputs = &mut pass.bindings.lane_mut(lane).inputs;
        if inputs.iter().any(|bound| bound.id == id) {
            return Ok(Err(format!(
                "input `{name}` is already bound on lane {lane}"
            )));
        }
        let mut next = inputs.clone();
        next.push(binding.clone());
        if let Err(error) = input_rows(&next).and_then(|_| same_clip(&next)) {
            return Ok(Err(format!("lane {lane}: {error}")));
        }
        inputs.push(binding);
        Ok(Ok(()))
    }

    fn core_heard(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        clip: &Resource<crate::inferlet::host::media::Audio>,
        first: u32,
        how: Vec<u8>,
    ) -> Anyhow<Result<(), String>> {
        if lane != 0 {
            return Ok(Err(format!(
                "heard: a pass of one lane states what it heard, not lane {lane} of several"
            )));
        }
        let clip = self.ctx().table.get(clip)?.digest();
        let program = self.program().unwrap_or_default().to_string();
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        let heard = &mut pass.bindings.lane_mut(0).heard;
        if heard.is_some() {
            return Ok(Err("heard: lane 0 states a clip already".to_string()));
        }
        *heard = Some(crate::pipeline::instance::HeardRows {
            program,
            clip,
            how,
            first,
        });
        Ok(Ok(()))
    }

    async fn core_group(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        id: u32,
    ) -> Anyhow<Result<(), String>> {
        let lane = match lane_index(lane) {
            Ok(lane) => lane,
            Err(error) => return Ok(Err(error)),
        };
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        let group = &mut pass.bindings.lane_mut(lane).group;
        if group.is_some() {
            return Ok(Err(format!("lane {lane}'s group is already set")));
        }
        *group = Some(id);
        Ok(Ok(()))
    }

    async fn core_mask(
        &mut self,
        this: Resource<ForwardPass>,
        rows: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        let _ = self.ctx().table.get(&rows)?;
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        if pass.bindings.mask.is_some() {
            return Ok(Err("forward pass mask is already attached".to_string()));
        }
        pass.bindings.mask = Some(rows.rep());
        Ok(Ok(()))
    }

    async fn core_readout(
        &mut self,
        this: Resource<ForwardPass>,
        indices: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        let _ = self.ctx().table.get(&indices)?;
        let pass = self.ctx().table.get_mut(&this)?;
        if pass.is_bound() {
            return Ok(Err("forward pass program is already attached".to_string()));
        }
        if pass.bindings.readout.is_some() {
            return Ok(Err(
                "forward pass readout binding is already attached".to_string()
            ));
        }
        pass.bindings.readout = Some(indices.rep());
        Ok(Ok(()))
    }

    async fn core_media(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        spans: Vec<pie::inferlet::forward::MediaAt>,
    ) -> Anyhow<Result<(), String>> {
        use crate::pipeline::media::Run;
        use pie::inferlet::forward::MediaSpan;
        let lane = match lane_index(lane) {
            Ok(lane) => lane,
            Err(error) => return Ok(Err(error)),
        };
        let mut attached = Vec::with_capacity(spans.len());
        for (index, at) in spans.iter().enumerate() {
            let run = match &at.span {
                MediaSpan::Image(image) => {
                    Run::one(crate::inferlet::host::media::still(self, image)?)
                }
                MediaSpan::Stills(run) => match crate::inferlet::host::media::stated(self, run)? {
                    Ok(run) => run,
                    Err(refusal) => return Ok(Err(format!("span {index}: {refusal}"))),
                },
                MediaSpan::Audio(_) => {
                    return Ok(Err("an audio clip is no span: its model's own readings \
                         take its log-mel, by `audio.to-channel`"
                        .to_string()));
                }
            };
            attached.push(crate::pipeline::media::Bound {
                at: at.token_offset,
                run,
            });
        }
        let pass = self.ctx().table.get_mut(&this)?;
        Ok(attach_lane_media(pass, lane, attached))
    }

    /// `forward-pass.rows`: what `core_program` counts against
    /// `model.max-pass-rows()`, before a program is attached.
    fn core_rows(
        &mut self,
        this: Resource<ForwardPass>,
    ) -> Anyhow<Result<pie::inferlet::forward::PassRows, String>> {
        let embed = self
            .ctx()
            .table
            .get(&this)?
            .bindings
            .embed
            .map(|e| e.tokens);
        let embed_ids = match embed {
            Some(rep) => {
                let resource: Resource<Channel> = Resource::new_borrow(rep);
                let cell = self.ctx().table.get(&resource)?.cell.clone();
                let ids = cell.lock().unwrap().numel();
                Some(ids)
            }
            None => None,
        };
        let pass = self.ctx().table.get(&this)?;
        let model = crate::model::model();
        let count = match &pass.bindings.state {
            Some(state) => state.lanes.len(),
            None => pass.bindings.lanes.len().max(1),
        };
        let mut lanes = pass.bindings.lanes.clone();
        lanes.resize_with(count.max(lanes.len()), Default::default);
        let (mut total, mut widest) = (0u64, 0u32);
        for (at, lane) in lanes.iter().enumerate() {
            let decl = match model.lane(&lane.switches) {
                Ok(decl) => decl,
                Err(error) => return Ok(Err(format!("lane {at}: {error}"))),
            };
            if decl.embeds || decl.reads_kv {
                return Ok(Ok(pie::inferlet::forward::PassRows {
                    total: u32::try_from(embed_ids.unwrap_or(0)).unwrap_or(u32::MAX),
                    widest_lane: None,
                }));
            }
            match counted_lane_rows(&model, at, lane, &decl) {
                Ok((rows, _)) => {
                    total += u64::from(rows);
                    widest = widest.max(rows);
                }
                Err(error) => return Ok(Err(error)),
            }
        }
        Ok(Ok(pie::inferlet::forward::PassRows {
            total: u32::try_from(total).unwrap_or(u32::MAX),
            widest_lane: Some(widest),
        }))
    }

    async fn core_program(
        &mut self,
        this: Resource<ForwardPass>,
        container_bytes: Vec<u8>,
        channels: Vec<Resource<Channel>>,
    ) -> Anyhow<Result<(), String>> {
        let (embed, state, readout, mask, facts, input_bindings, counted, readouts) = {
            // The elements of `embed`'s two channels: the ids, and the bounds
            // that split them into lanes.
            let bound = self.ctx().table.get(&this)?.bindings.embed;
            let (embed_ids, embed_bounds): (Option<usize>, Option<usize>) = match bound {
                Some(embed) => {
                    let [ids, bounds] = [embed.tokens, embed.indptr].map(|rep| {
                        let resource: Resource<Channel> = Resource::new_borrow(rep);
                        let cell = self.ctx().table.get(&resource)?.cell.clone();
                        let held = cell.lock().unwrap().numel();
                        anyhow::Ok(held)
                    });
                    (Some(ids?), Some(bounds?))
                }
                None => (None, None),
            };
            let adapter = self.adapter;
            let pass = self.ctx().table.get(&this)?;
            if pass.is_bound() {
                return Ok(Err("forward pass program is already attached".to_string()));
            }
            let model = crate::model::model();
            let stated = pass.bindings.state.as_ref().map(|state| state.lanes.len());
            let count = match lane_count(stated, embed_bounds, pass.bindings.lanes.len()) {
                Ok(count) => count,
                Err(error) => return Ok(Err(error)),
            };
            let mut lanes = pass.bindings.lanes.clone();
            lanes.resize_with(count, Default::default);
            let mut decls = Vec::with_capacity(count);
            for (at, lane) in lanes.iter().enumerate() {
                match model.lane(&lane.switches) {
                    Ok(decl) => decls.push(decl),
                    Err(error) => return Ok(Err(format!("lane {at}: {error}"))),
                }
            }
            let (reads_kv, embeds) = match pass_kind(
                &decls
                    .iter()
                    .map(|decl| (decl.reads_kv, decl.embeds))
                    .collect::<Vec<_>>(),
            ) {
                Ok(kind) => kind,
                Err(error) => return Ok(Err(error)),
            };
            let embed = match (pass.bindings.embed, embeds) {
                (Some(embed), true) => Some(embed),
                (None, true) => {
                    return Ok(Err(
                        "forward pass embed binding must be attached before program".to_string(),
                    ));
                }
                (Some(_), false) => {
                    return Ok(Err(
                        "this pass's lanes embed no tokens, but the pass bound `embed`".to_string(),
                    ));
                }
                (None, false) => None,
            };
            // A lane reading a recurrent state and no kv cache binds `state` too.
            let reads_state = !reads_kv && decls[0].reads_state;
            if let Some(at) = decls
                .iter()
                .position(|decl| !reads_kv && decl.reads_state != reads_state)
            {
                return Ok(Err(format!(
                    "lane {at} {} a recurrent state and lane 0 {}; a pass's lanes all read one \
                     or none",
                    if reads_state { "reads no" } else { "reads" },
                    if reads_state {
                        "reads one"
                    } else {
                        "reads none"
                    },
                )));
            }
            let state = match (pass.bindings.state.clone(), reads_kv || reads_state) {
                (Some(state), true) => Some(state),
                (None, true) => {
                    return Ok(Err(
                        "forward pass state binding must be attached before program".to_string(),
                    ));
                }
                (Some(_), false) => {
                    return Ok(Err(
                        "this pass's lanes read no kv cache and no recurrent state, but the pass \
                         bound `state`"
                            .to_string(),
                    ));
                }
                (None, false) => None,
            };
            for (at, (lane, decl)) in lanes.iter().zip(&decls).enumerate() {
                let reads = &decl.inputs;
                if let Some(&missing) = reads
                    .iter()
                    .find(|&&id| !lane.inputs.iter().any(|bound| bound.id == id))
                {
                    let name = &model.inputs()[missing as usize].name;
                    return Ok(Err(format!(
                        "lane {at} reads input `{name}` and the pass bound no channel to it; \
                         call `input({at}, \"{name}\", channel)` before `program`"
                    )));
                }
                if let Some(bound) = lane.inputs.iter().find(|bound| !reads.contains(&bound.id)) {
                    return Ok(Err(format!(
                        "lane {at} reads no input `{}`, but the pass bound one",
                        bound.name
                    )));
                }
            }
            let max_rows = crate::engine::get_spec(0)?.limits.max_forward_tokens;
            let binds_geometry =
                embed.is_some() || state.as_ref().is_some_and(StateBinding::states_geometry);
            let counted = match rows_counted(reads_kv, reads_state, binds_geometry) {
                Ok(counted) => counted,
                Err(error) => return Ok(Err(error)),
            };
            if let Err(error) = pictures_carried(counted, lanes.iter().map(|l| l.media.len())) {
                return Ok(Err(error));
            }
            let counted = if !counted {
                None
            } else if embeds {
                let Some(ids) = embed_ids else {
                    return Ok(Err(
                        "a cacheless encoder pass binds `embed`; this one bound none".to_string(),
                    ));
                };
                if ids == 0 || ids > max_rows {
                    return Ok(Err(format!(
                        "this pass's lanes embed tokens and the channel bound to `embed` holds \
                         {ids} of them; one fire carries 1..={max_rows}"
                    )));
                }
                // A lane that embeds nothing counts its rows from its inputs;
                // one that embeds counts its tokens, and carries its clips.
                let mut counted_lanes = Vec::with_capacity(count);
                for (at, lane) in lanes.iter().enumerate() {
                    if decls[at].embeds {
                        counted_lanes.push(CountedLane {
                            rows: 0,
                            clips: lane_clips(&lane.inputs),
                        });
                        continue;
                    }
                    match counted_lane_rows(&model, at, lane, &decls[at]) {
                        Ok((rows, clips)) => counted_lanes.push(CountedLane { rows, clips }),
                        Err(error) => return Ok(Err(error)),
                    }
                }
                Some(CountedPass {
                    lanes: counted_lanes,
                    embed: true,
                })
            } else {
                let mut counted_lanes = Vec::with_capacity(count);
                for (at, lane) in lanes.iter().enumerate() {
                    match counted_lane_rows(&model, at, lane, &decls[at]) {
                        Ok((rows, clips)) => counted_lanes.push(CountedLane { rows, clips }),
                        Err(error) => return Ok(Err(error)),
                    }
                }
                let total: u64 = counted_lanes.iter().map(|lane| u64::from(lane.rows)).sum();
                if total > max_rows as u64 {
                    return Ok(Err(format!(
                        "this pass's lanes bind {total} rows; one fire carries at most \
                         {max_rows} (`model.max-pass-rows()`)"
                    )));
                }
                Some(CountedPass {
                    lanes: counted_lanes,
                    embed: false,
                })
            };
            let facts: Vec<LaneFacts> = lanes
                .iter()
                .zip(&decls)
                .map(|(lane, decl)| LaneFacts {
                    switches: decl.switches.clone(),
                    recordless: decl.recordless,
                    pageless: decl.pageless,
                    group: lane.group,
                    inputs: lane.inputs.iter().map(InputBinding::feed).collect(),
                    clips: lane_clips(&lane.inputs),
                    patch: decl.patch,
                    // (a working set's own, where the pass binds sets)
                    adapter: adapter.filter(|_| pass.bindings.state.is_none()),
                })
                .collect();
            let readouts: Vec<Vec<eta_ir::registry::OutputDecl>> = decls
                .iter()
                .map(|decl| decl.outputs.iter().map(eta_output).collect())
                .collect();
            let input_bindings: Vec<InputBinding> =
                lanes.iter().flat_map(|lane| lane.inputs.clone()).collect();
            (
                embed,
                state,
                pass.bindings.readout,
                pass.bindings.mask,
                facts,
                input_bindings,
                counted,
                readouts,
            )
        };
        {
            let t0 = crate::rt::Instant::now();
            // A pass over the kv registers one program for every prompt
            // length: its per-row channels are declared at the rows one fire
            // binds (`model.max-pass-rows()`). A pass whose rows the host
            // counts counts them from its channels' lengths, so keeps them.
            let rows = match counted {
                Some(_) => None,
                None => Some(
                    u32::try_from(crate::engine::get_spec(0)?.limits.max_forward_tokens)
                        .unwrap_or(u32::MAX),
                ),
            };
            let prog = match crate::pipeline::program::register(
                container_bytes,
                readouts,
                Some(self.id()),
                rows,
            ) {
                Ok(p) => p,
                Err(e) => return Ok(Err(e.coded())),
            };
            let t_register = t0.elapsed();
            crate::inferlet::process::ensure_bind_admitted(self).await;

            let decls = prog.bound.container.channels.clone();
            // Each channel as this instance carries it: a row-extent channel
            // (declared at the program's row bound) at its own rows, which
            // the host resolves its ports from; the rest as declared. Its
            // engine cell is the bound wide (`ChannelRegistration` below),
            // its seed fitted to it (`program::fit_row_extent`).
            let mut attached = decls.clone();
            for (dense, ch) in channels.iter().enumerate() {
                if !prog.row_extents.get(dense).copied().unwrap_or(false) {
                    continue;
                }
                let cell = self.ctx().table.get(ch)?.cell.clone();
                let shape = cell.lock().unwrap().shape.clone();
                let [len] = shape[..] else {
                    return Ok(Err(format!(
                        "pipeline: channel {dense} binds a per-row port with shape {shape:?}, \
                         not a vector"
                    )));
                };
                if let Some(decl) = attached.get_mut(dense) {
                    decl.shape = eta_ir::types::Shape::vector(len);
                }
                cell.lock().unwrap().row_extent = true;
            }
            let extern_bindings = decls
                .iter()
                .enumerate()
                .map(|(dense, _)| {
                    prog.bound
                        .container
                        .externs
                        .iter()
                        .find(|binding| binding.chan == dense as u32)
                        .map(|binding| {
                            (
                                prog.bound.container.names[binding.name as usize].clone(),
                                binding.dir,
                            )
                        })
                })
                .collect::<Vec<_>>();
            if channels.len() != decls.len() {
                return Ok(Err(format!(
                    "pipeline: {} channel handles supplied for {} declared channels",
                    channels.len(),
                    decls.len()
                )));
            }
            // A ring past the engines' is the guest's to shorten: no
            // channel a request takes is past it (`scheduler::channel_capacity`).
            if let Some(cells) = crate::scheduler::ring_cells()
                && let Some((dense, decl)) = decls
                    .iter()
                    .enumerate()
                    .find(|(_, decl)| u64::from(decl.capacity) + 1 > u64::from(cells))
            {
                return Ok(Err(format!(
                    "pipeline: channel {dense} declares a capacity of {}, a ring of {} cells, \
                     and this engine's channel rings hold {cells}: declare at most {} \
                     (`model::channel_capacity` is {})",
                    decl.capacity,
                    u64::from(decl.capacity) + 1,
                    cells - 1,
                    crate::scheduler::channel_capacity()
                )));
            }
            let channel_reps = channels.iter().map(Resource::rep).collect::<Vec<_>>();
            let geometry = |pick: fn(&StateBinding) -> Option<u32>| state.as_ref().and_then(pick);
            let expected = [
                (Port::EmbedTokens, embed.map(|embed| embed.tokens)),
                (Port::EmbedIndptr, embed.map(|embed| embed.indptr)),
                (Port::Positions, geometry(|state| state.positions)),
                (Port::Slots, geometry(|state| state.slots)),
                (Port::KvLen, geometry(|state| state.kv_len)),
                (Port::AttnMask, mask),
                (Port::Fold, geometry(|state| state.fold)),
                (Port::Parents, geometry(|state| state.parents)),
                (Port::Readout, readout),
            ];
            if let Err(error) =
                validate_descriptor_bindings(&prog.bound.container, &channel_reps, &expected)
            {
                return Ok(Err(error));
            }
            let listed: Vec<u32> = prog
                .bound
                .container
                .inputs
                .iter()
                .filter_map(|&dense| channel_reps.get(dense as usize).copied())
                .collect();
            if let Some(input) = input_bindings
                .iter()
                .find(|input| !listed.contains(&input.channel_rep))
            {
                return Ok(Err(format!(
                    "pipeline: input `{}`'s channel is not listed as an input of this pass's program",
                    input.name
                )));
            }
            if let Some(&dense) = prog.bound.container.inputs.iter().find(|&&dense| {
                !input_bindings
                    .iter()
                    .any(|input| channel_reps.get(dense as usize) == Some(&input.channel_rep))
            }) {
                return Ok(Err(format!(
                    "pipeline: the program lists channel {dense} as an input that no `input` binds"
                )));
            }
            let writes = |dense: usize| prog.channel_accesses[dense] != (false, false);
            let mut cells: BoundCells = Vec::with_capacity(channels.len());
            for (i, ch) in channels.iter().enumerate() {
                let cell = self.ctx().table.get(ch)?.cell.clone();
                if cells.iter().any(|prev| Arc::ptr_eq(prev, &cell)) {
                    return Ok(Err(format!(
                        "pipeline: channel {i} appears twice in the handle list"
                    )));
                }
                {
                    let c = cell.lock().unwrap();
                    let extern_binding = extern_bindings[i]
                        .as_ref()
                        .map(|(name, dir)| (name.as_str(), *dir));
                    if let Err(e) = c.validate_attachment(&attached[i], writes(i), extern_binding) {
                        return Ok(Err(format!(
                            "pipeline: channel {i} (id {}): {e}",
                            c.global_id
                        )));
                    }
                    let staged = c.staged_len();
                    let staged_ok = match decls[i].host_role {
                        HostRole::Writer => true,
                        _ if decls[i].seeded => staged <= 1,
                        _ => staged == 0,
                    };
                    if !staged_ok {
                        return Ok(Err(format!(
                            "pipeline: channel {i}: {staged} staged put(s) don't fit its declared \
                             {:?}{} role",
                            decls[i].host_role,
                            if decls[i].seeded { " seeded" } else { "" }
                        )));
                    }
                }

                cells.push(cell);
            }

            let lanes: Vec<u32> = state
                .as_ref()
                .map(|state| state.lanes.clone())
                .unwrap_or_default();
            let (kv_lanes, rs_reps) = self.lane_parts(&lanes)?;
            // A seatless pass binds on its process's engine.
            let engine = match kv_lanes.first() {
                Some(&rep) => super::working_set::kv_of(self, rep)?.engine,
                None => crate::planner::engine_of(self.id()),
            };
            // The class is chosen once, here; a pass whose program is
            // host-evaluated says why, by name, and its fires are counted; one
            // whose device class the engine cannot read is refused by name
            // (`pipeline::fire::host_geometry`).
            let (devgeo, decode_envelope, geometry_class, host_geometry) = if counted.is_none() {
                use crate::pipeline::fire::{geometry as fire_geometry, host_geometry};
                let spec = crate::engine::get_spec(engine)?;
                let taint = prog.geometry_taint();
                let host_derivable = taint.host_derivable();
                let mut why = String::new();
                let program = host_geometry::ProgramGeometry {
                    host_derivable,
                    pooled: if host_derivable {
                        None
                    } else {
                        fire_geometry::detect_pooled_device_geometry(&prog.bound.container)
                    },
                    envelope: if host_derivable {
                        Ok(None)
                    } else {
                        fire_geometry::classify_decode_envelope_why(
                            &prog.bound.container,
                            taint,
                            &mut why,
                        )
                    },
                    why,
                    needs_mask_port: prog.bound.container.ports.iter().any(|binding| {
                        matches!(binding.port, eta_ir::registry::Port::AttnMask)
                            && matches!(binding.source, eta_ir::container::PortSource::Channel(_))
                    }),
                };
                let bound = match host_geometry::classify(
                    program,
                    spec.device_geometry_port_mask,
                    spec.kind,
                ) {
                    Ok(bound) => bound,
                    Err(lacks) => return Ok(Err(lacks.refusal(prog.hash))),
                };
                if let Some(qo_indptr) = &bound.devgeo {
                    tracing::info!(
                        "device-carried decode ({} lane(s), {} row(s)) re-publishes \
                         where its rows land: executes as a device-geometry pass",
                        qo_indptr.len().saturating_sub(1),
                        qo_indptr.last().copied().unwrap_or(0)
                    );
                }
                let counted = bound.host.as_ref().map(|host| {
                    tracing::info!("{}", host.bind_message(prog.hash));
                    host_geometry::counter(host_geometry::FireKey {
                        engine,
                        kind: spec.kind,
                        program: prog.hash,
                    })
                });
                (bound.devgeo, bound.decode_envelope, bound.class, counted)
            } else {
                (None, None, GeometryClass::Host, None)
            };

            // A row-extent channel's engine cell is the program's, the bound
            // wide: only the host, resolving the geometry from the
            // instance's own rows, reads them.
            if geometry_class != GeometryClass::Host && prog.row_extents.contains(&true) {
                return Ok(Err(format!(
                    "pipeline: program 0x{:016x} declares its per-row channels at the {} rows \
                     one fire binds, and binds in {geometry_class:?} geometry, which reads them \
                     on the device",
                    prog.hash, prog.row_bound
                )));
            }
            let t_geometry = t0.elapsed();
            let instance_id = crate::pipeline::instance::next_instance_id();
            for (dense, cell) in cells.iter().enumerate() {
                let extern_binding = extern_bindings[dense]
                    .as_ref()
                    .map(|(name, dir)| (name.as_str(), *dir));
                if let Err(error) = cell.lock().unwrap().attach(
                    instance_id,
                    &attached[dense],
                    writes(dense),
                    extern_binding,
                ) {
                    for attached in &cells {
                        attached.lock().unwrap().detach(instance_id);
                    }
                    return Ok(Err(format!("pipeline: channel {dense} attach: {error}")));
                }
            }
            let mut missing_dense = Vec::new();
            let mut registration_plans = Vec::new();
            for (dense, cell) in cells.iter().enumerate() {
                if cell.lock().unwrap().endpoint().is_some() {
                    continue;
                }
                let extern_binding = extern_bindings[dense].as_ref();
                missing_dense.push(dense);
                registration_plans.push(::engine::ChannelRegistration {
                    id: cell.lock().unwrap().global_id,
                    shape: decls[dense].shape.dims().to_vec(),
                    dtype: decls[dense].dtype,
                    host_role: decls[dense].host_role,
                    seeded: decls[dense].seeded,
                    extern_dir: extern_binding.map(|(_, dir)| *dir),
                    capacity: decls[dense].capacity,
                    extern_name: extern_binding
                        .map(|(name, _)| name.as_bytes().to_vec())
                        .unwrap_or_default(),
                    slots: Vec::new(),
                    chunks: None,
                });
            }
            let channel_ids: Vec<::engine::ChannelId> =
                cells.iter().map(|c| c.lock().unwrap().global_id).collect();
            let channel_reps: Vec<u32> = channels.iter().map(|c| c.rep()).collect();
            let program_registration = ::engine::ProgramRegistration {
                program_hash: prog.hash,
                launch: prog.launch().clone(),
                reference_ptir: prog.bytes.clone(),
                ..Default::default()
            };
            let t_launch = t0.elapsed();
            let pricing_rows = prog.pricing.rows;
            let mut instance_seeds = Vec::new();
            let mut seed_values = Vec::new();
            for (dense, cell) in cells.iter().enumerate() {
                let cell = cell.lock().unwrap();
                if !cell.seeded {
                    continue;
                }
                let bytes = match cell.peek_seed() {
                    Ok(bytes) => bytes,
                    Err(e) => return Ok(Err(format!("pipeline: channel {dense} seed: {e}"))),
                };
                if counted.is_some() || prog.shadow_plan().needs_channel(dense as u32) {
                    instance_seeds.push(crate::pipeline::instance::ChannelSeed {
                        channel: dense as u32,
                        data: bytes.clone(),
                    });
                }
                let wire = if cell.dtype == eta_ir::types::Dtype::Bool {
                    let mut packed = vec![0u8; bytes.len().div_ceil(8)];
                    crate::pipeline::channel::pack_bool_into(&bytes, &mut packed);
                    packed
                } else if prog.row_extents.get(dense).copied().unwrap_or(false) {
                    // The instance keeps its own rows; its engine cell is the
                    // program's row bound wide.
                    let elem = eta_ir::container::const_elem_size(cell.dtype);
                    crate::pipeline::program::fit_row_extent(bytes, elem, prog.row_bound)
                } else {
                    bytes
                };
                seed_values.push(crate::engine::ChannelValue {
                    channel: cell.global_id,
                    bytes: wire,
                });
            }
            let instance = Instance {
                program: prog,
                instance_id,
                seeds: instance_seeds,
            };
            let process_id = self.id();
            // A beam group's depth (`parents-end`): its page lists are laid
            // for it at the bind, as the most keys a lane reads.
            let beam_end = self
                .ctx()
                .table
                .get(&this)?
                .bindings
                .state
                .as_ref()
                .and_then(|state| state.parents_end);
            let (registered, bound_instance, scheduler) = match crate::inferlet::process::said(
                "bind",
                process_id,
                crate::scheduler::register_channels_bind_classified(
                    engine,
                    Some(process_id),
                    registration_plans,
                    program_registration,
                    channel_ids.clone(),
                    seed_values,
                    geometry_class,
                    ::engine::BindExtents {
                        // The rows the instance reads: a beam group's
                        // instance reads its beams' rows, one a lane.
                        sampled_rows: pricing_rows.max(1),
                        key_len: beam_end.unwrap_or(::engine::BindExtents::default().key_len),
                        ..::engine::BindExtents::default()
                    },
                    // The ports the program computes on the device: the
                    // engine's to resolve, and no others.
                    decode_envelope.unwrap_or(PortMask::NONE),
                    // A pass whose rows the host counts reads out every row it
                    // embeds, through the engine's readout landing: no store bounds its bind.
                    counted.is_some(),
                ),
            )
            .await
            {
                Ok(pair) => pair,
                Err(error) => {
                    for attached in &cells {
                        attached.lock().unwrap().detach(instance_id);
                    }
                    let mut why = format!("pipeline: register+bind: {error:#}");
                    // Refused by a device that ended: no fault of the program.
                    if ::engine::device_ended() {
                        why = ::engine::device_lost(&why);
                    }
                    return Ok(Err(crate::planner::told(why)));
                }
            };
            let t_bind = t0.elapsed();
            if registered.len() != missing_dense.len() {
                let _ = scheduler
                    .close_instance(bound_instance.instance_id, bound_instance.pacing_wait_id);
                for attached in &cells {
                    attached.lock().unwrap().detach(instance_id);
                }
                return Ok(Err(
                    "pipeline: channel registration count mismatch".to_string()
                ));
            }
            for (dense, endpoint) in missing_dense.into_iter().zip(registered) {
                if let Err(error) = cells[dense].lock().unwrap().attach_endpoint(endpoint) {
                    let _ = scheduler
                        .close_instance(bound_instance.instance_id, bound_instance.pacing_wait_id);
                    for attached in &cells {
                        attached.lock().unwrap().detach(instance_id);
                    }
                    return Ok(Err(format!("pipeline: channel {dense} endpoint: {error}")));
                }
            }
            for cell in &cells {
                let mut cell = cell.lock().unwrap();
                if cell.seeded {
                    cell.commit_seed();
                }
                if cell.role == Some(HostRole::Writer)
                    && let Err(error) = cell.flush_writer_staging()
                {
                    drop(cell);
                    let _ = scheduler
                        .close_instance(bound_instance.instance_id, bound_instance.pacing_wait_id);
                    for cell in &cells {
                        cell.lock().unwrap().detach(instance_id);
                    }
                    return Ok(Err(format!("pipeline: writer staging flush: {error}")));
                }
            }
            let host_shadow = crate::pipeline::fire::shadow::HostShadow::new(
                &instance.program.bound,
                instance.program.shadow_plan(),
                &instance.seeds,
            );
            tracing::debug!(
                target: "pie::launch",
                process = %process_id,
                program = format_args!("0x{:016x}", instance.program.hash),
                register_us = t_register.as_micros() as u64,
                geometry_us = (t_geometry - t_register).as_micros() as u64,
                launch_us = (t_launch - t_geometry).as_micros() as u64,
                bind_us = (t_bind - t_launch).as_micros() as u64,
                shadow_us = (t0.elapsed() - t_bind).as_micros() as u64,
                "pass bound"
            );
            let bound = BoundForwardPass {
                instance,
                bound_instance,
                scheduler,
                cells,
                channel_reps,
                fires: None,
                lanes,
                kv_lanes,
                rs_ws: rs_reps,
                failed: None,
                devgeo,
                decode_envelope,
                host_geometry,
                host_shadow,
                facts,
                counted,
                closed: false,
            };
            if let Err(error) = self.ctx().table.get_mut(&this)?.attach_bound(bound) {
                return Ok(Err(format!("pipeline: {error}")));
            }
            Ok(Ok(()))
        }
    }

    async fn core_drop(&mut self, this: Resource<ForwardPass>) -> Anyhow<()> {
        let rep = this.rep();
        let Some(bound) = self.ctx().table.delete(this)?.take_bound() else {
            return Ok(());
        };
        if let Some(mut bound) = crate::pipeline::fire::retire_pass(rep, bound) {
            bound.close_native();
        }
        Ok(())
    }
}

impl pie::inferlet::forward::Host for ProcessCtx {
    async fn submit(
        &mut self,
        on: Resource<crate::pipeline::Pipeline>,
        slots: Vec<Option<Resource<ForwardPass>>>,
    ) -> Anyhow<Result<(), String>> {
        self.core_submit(on, slots).await
    }

    async fn park(&mut self, on: Resource<crate::pipeline::Pipeline>) -> Anyhow<()> {
        crate::pipeline::fire::park_frame(self, on)
    }

    async fn adapter(&mut self, name: Option<String>) -> Anyhow<Result<(), String>> {
        self.adapter = match name {
            Some(name) => {
                let served = artifact::adapters::served();
                let Some(id) = served.iter().position(|adapter| adapter.name == name) else {
                    return Ok(Err(format!("no adapter `{name}` is served")));
                };
                Some(id as u32)
            }
            None => None,
        };
        Ok(Ok(()))
    }
}

impl ProcessCtx {
    /// A beam search's finish (`forward.wit` `adopt-beam`,
    /// `BEAM-PAGE-LISTS.md` §6.6): beam `beam`'s page list read from the
    /// pass's instance (behind its fires, on the engine's lane), then its
    /// working set's pages past `f0` re-listed to it, kv and (on a hybrid)
    /// recurrent rows alike, up to slot `end`.
    async fn core_adopt_beam(
        &mut self,
        this: Resource<ForwardPass>,
        beam: u32,
        end: u32,
    ) -> Anyhow<Result<(), String>> {
        let (instance, scheduler, kv_rep, rs_rep) = {
            let pass = self.ctx().table.get(&this)?;
            if pass
                .bindings
                .state
                .as_ref()
                .and_then(|state| state.parents)
                .is_none()
            {
                return Ok(Err(
                    "adopt-beam: the pass binds no parents (it runs no beam group)".to_string(),
                ));
            }
            let bound = match pass.bound() {
                Ok(bound) => bound,
                Err(error) => return Ok(Err(format!("adopt-beam: {error}"))),
            };
            (
                bound.bound_instance.instance_id,
                bound.scheduler.clone(),
                bound.kv_lanes.first().copied(),
                bound.rs_ws.first().copied(),
            )
        };
        let Some(kv_rep) = kv_rep else {
            return Ok(Err(
                "adopt-beam: the pass's lanes name no working set".to_string()
            ));
        };
        let kv: crate::store::kv::working_set::KvWorkingSet = self
            .ctx()
            .table
            .get(&Resource::<crate::store::kv::working_set::KvWorkingSet>::new_borrow(kv_rep))?
            .clone();
        let bytes = match scheduler
            .host_kv(crate::scheduler::worker::HostKvOp::BeamList(instance, beam))
            .await
        {
            Ok(bytes) => bytes,
            Err(error) => return Ok(Err(format!("adopt-beam: beam {beam}'s page list: {error}"))),
        };
        let list: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        let stores = crate::store::registry::get(kv.model, kv.engine);
        let page = stores.kv_page_size.max(1);
        let folded =
            match crate::store::registry::with_kv_lock(&stores.kv, "host-working-set", |s| {
                s.folded(kv.id)
            }) {
                Ok(folded) => u32::try_from(folded).unwrap_or(u32::MAX),
                Err(error) => return Ok(Err(format!("adopt-beam: {error}"))),
            };
        let f0 = folded / page;
        if end <= f0 * page {
            return Ok(Err(format!(
                "adopt-beam: the search ends at slot {end}, below its first page's {}",
                f0 * page
            )));
        }
        let columns = ((end - 1) / page - f0 + 1) as usize;
        let Some(order) = list.get(..columns) else {
            return Ok(Err(format!(
                "adopt-beam: the search's {columns} column(s) pass beam {beam}'s list of {}",
                list.len()
            )));
        };
        let order = order.to_vec();
        if let Err(error) = crate::pipeline::fire::relist_beam(
            self,
            kv.model,
            kv.engine,
            kv.id,
            Some(kv.suspend_handle()),
            u64::from(f0),
            &order,
        )
        .await
        {
            return Ok(Err(format!("adopt-beam: kv: {error}")));
        }
        if let Some(rs_rep) = rs_rep {
            let rs: crate::store::rs::working_set::RsWorkingSet = self
                .ctx()
                .table
                .get(&Resource::<crate::store::rs::working_set::RsWorkingSet>::new_borrow(rs_rep))?
                .clone();
            if let Err(error) = stores
                .rs
                .lock()
                .unwrap()
                .relist_beam(rs.id, f0, page, &order, end)
            {
                return Ok(Err(format!("adopt-beam: recurrent rows: {error}")));
            }
        }
        Ok(Ok(()))
    }
}

impl pie::inferlet::forward::HostForwardPass for ProcessCtx {
    async fn new(&mut self) -> Anyhow<Resource<ForwardPass>> {
        self.core_new().await
    }

    async fn state(
        &mut self,
        this: Resource<ForwardPass>,
        lanes: Vec<Resource<WorkingSet>>,
        geom: pie::inferlet::forward::StateGeometry,
    ) -> Anyhow<Result<(), String>> {
        self.core_state(this, lanes, geom).await
    }

    async fn checkpoints(
        &mut self,
        this: Resource<ForwardPass>,
        slots: Vec<u32>,
    ) -> Anyhow<Result<(), String>> {
        self.core_checkpoints(this, slots).await
    }

    async fn final_rows(&mut self, this: Resource<ForwardPass>) -> Anyhow<Result<(), String>> {
        self.core_final_rows(this).await
    }

    async fn media(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        spans: Vec<pie::inferlet::forward::MediaAt>,
    ) -> Anyhow<Result<(), String>> {
        self.core_media(this, lane, spans).await
    }

    async fn embed(
        &mut self,
        this: Resource<ForwardPass>,
        tokens: Resource<Channel>,
        indptr: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        self.core_embed(this, tokens, indptr).await
    }

    async fn readout(
        &mut self,
        this: Resource<ForwardPass>,
        indices: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        self.core_readout(this, indices).await
    }

    async fn program(
        &mut self,
        this: Resource<ForwardPass>,
        container_bytes: Vec<u8>,
        channels: Vec<Resource<Channel>>,
    ) -> Anyhow<Result<(), String>> {
        self.core_program(this, container_bytes, channels).await
    }

    async fn drop(&mut self, this: Resource<ForwardPass>) -> Anyhow<()> {
        self.core_drop(this).await
    }

    async fn rows(
        &mut self,
        this: Resource<ForwardPass>,
    ) -> Anyhow<Result<pie::inferlet::forward::PassRows, String>> {
        self.core_rows(this)
    }

    async fn switch(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        name: String,
        value: String,
    ) -> Anyhow<Result<(), String>> {
        self.core_switch(this, lane, name, value).await
    }

    async fn input(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        name: String,
        ch: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        self.core_input(this, lane, name, ch).await
    }

    async fn heard(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        clip: Resource<crate::inferlet::host::media::Audio>,
        first: u32,
        how: Vec<u8>,
    ) -> Anyhow<Result<(), String>> {
        self.core_heard(this, lane, &clip, first, how)
    }

    async fn group(
        &mut self,
        this: Resource<ForwardPass>,
        lane: u32,
        id: u32,
    ) -> Anyhow<Result<(), String>> {
        self.core_group(this, lane, id).await
    }

    async fn adopt_beam(
        &mut self,
        this: Resource<ForwardPass>,
        beam: u32,
        end: u32,
    ) -> Anyhow<Result<(), String>> {
        self.core_adopt_beam(this, beam, end).await
    }

    async fn mask(
        &mut self,
        this: Resource<ForwardPass>,
        rows: Resource<Channel>,
    ) -> Anyhow<Result<(), String>> {
        self.core_mask(this, rows).await
    }
}

/// Attaches encoded media spans to `lane` of `pass` without performing a
/// pre-admission fire-row check; [`crate::pipeline::fire::admit_pass_media`]
/// is the single admission refusal path at submission time.
fn attach_lane_media(
    pass: &mut ForwardPass,
    lane: usize,
    attached: Vec<crate::pipeline::media::Bound>,
) -> Result<(), String> {
    if pass.is_bound() {
        return Err("forward pass program is already attached".to_string());
    }
    let media = &mut pass.bindings.lane_mut(lane).media;
    if !media.is_empty() {
        return Err(format!("lane {lane}'s media spans are already attached"));
    }
    *media = attached;
    Ok(())
}

fn lane_index(lane: u32) -> Result<usize, String> {
    let max = crate::engine::get_spec(0)
        .map_err(|error| error.to_string())?
        .limits
        .max_forward_requests;
    match usize::try_from(lane) {
        Ok(lane) if lane < max => Ok(lane),
        _ => Err(format!(
            "lane {lane} is past the {max} lanes one fire carries"
        )),
    }
}

/// An output as a program reads it: an i32 output as i32, any float one f32.
pub(crate) fn eta_output(output: &poem_ir::OutputDecl) -> eta_ir::registry::OutputDecl {
    use eta_ir::registry::Axis;
    eta_ir::registry::OutputDecl {
        name: output.name.clone(),
        axis: match output.axis {
            poem_ir::InputAxis::Lane => Axis::Lane,
            poem_ir::InputAxis::Row => Axis::Row,
            poem_ir::InputAxis::Voxel => Axis::Voxel,
        },
        width: output.width,
        dtype: match output.dtype {
            poem_ir::Dtype::I32 => eta_ir::Dtype::I32,
            _ => eta_ir::Dtype::F32,
        },
        layers: output.layers,
        readout: output.readout,
    }
}

#[cfg(test)]
mod tests {
    use super::{clip_rows, validate_input_channel};
    use eta_ir::types::Dtype;

    fn input(
        name: &'static str,
        axis: poem_ir::InputAxis,
        width: u32,
        dtype: poem_ir::Dtype,
    ) -> poem_ir::InputDecl {
        poem_ir::InputDecl {
            name: name.to_string(),
            axis,
            width,
            dtype,
            rows: None,
            grid: None,
            mask: 0,
            readers: Vec::new(),
        }
    }

    /// A wan2 VAE lane (a recurrent frame cache, its clips' rows, no
    /// geometry) is counted by the host, one slot a fire, as before a state
    /// made a lane a sequence lane; mimi's transformer lane (kv, its frames
    /// a row input, positions and slots bound) and a one-GDN LM (a state,
    /// its tokens embedded) place their rows by what they bind.
    #[test]
    fn a_lane_binding_no_geometry_has_its_rows_counted_by_the_host() {
        use super::rows_counted;
        // A stateless pass: the float fire.
        assert_eq!(rows_counted(false, false, false), Ok(true));
        assert_eq!(rows_counted(false, false, true), Ok(true));
        // wan2's VAE lane.
        assert_eq!(rows_counted(false, true, false), Ok(true));
        // mimi's transformer lane.
        assert_eq!(rows_counted(true, false, true), Ok(false));
        // The one-GDN LM.
        assert_eq!(rows_counted(false, true, true), Ok(false));
        let why = rows_counted(true, false, false).unwrap_err();
        assert!(why.contains("binds no geometry"), "{why}");
    }

    #[test]
    fn a_picture_no_fire_would_carry_is_refused_by_its_lane() {
        use super::pictures_carried;
        assert_eq!(pictures_carried(false, [1, 0].into_iter()), Ok(()));
        assert_eq!(pictures_carried(true, [0, 0].into_iter()), Ok(()));
        let why = pictures_carried(true, [0, 1].into_iter()).unwrap_err();
        assert!(why.contains("lane 1 carries a picture"), "{why}");
    }

    #[test]
    fn an_input_channel_is_validated_against_its_declaration() {
        use poem_ir::InputAxis::{Lane, Row, Voxel};
        let latents = input("latents", Row, 64, poem_ir::Dtype::Bf16);
        assert_eq!(
            validate_input_channel(&latents, &[256, 64], Dtype::F32),
            Ok((Some(256), None))
        );
        assert!(
            validate_input_channel(&latents, &[256, 32], Dtype::F32)
                .unwrap_err()
                .contains("`latents`")
        );
        assert!(validate_input_channel(&latents, &[256 * 64], Dtype::F32).is_err());
        assert!(validate_input_channel(&latents, &[0, 64], Dtype::F32).is_err());
        assert!(
            validate_input_channel(&latents, &[256, 64], Dtype::I32)
                .unwrap_err()
                .contains("F32")
        );

        let timestep = input("timestep", Lane, 1, poem_ir::Dtype::F32);
        assert_eq!(
            validate_input_channel(&timestep, &[1], Dtype::F32),
            Ok((None, None))
        );
        assert!(validate_input_channel(&timestep, &[1, 1], Dtype::F32).is_err());
        assert!(validate_input_channel(&timestep, &[2], Dtype::F32).is_err());

        // A row input stating its count takes exactly that many rows.
        let patches = poem_ir::InputDecl {
            rows: Some(poem_ir::RowCount::Exact(5)),
            ..input("patches", Row, 8, poem_ir::Dtype::Bf16)
        };
        assert_eq!(
            validate_input_channel(&patches, &[5, 8], Dtype::F32),
            Ok((Some(5), None))
        );
        assert!(
            validate_input_channel(&patches, &[4, 8], Dtype::F32)
                .unwrap_err()
                .contains("`patches` takes exactly")
        );

        let ids = input("self_cond_ids", Row, 4, poem_ir::Dtype::I32);
        assert_eq!(
            validate_input_channel(&ids, &[16, 4], Dtype::I32),
            Ok((Some(16), None))
        );
        assert!(validate_input_channel(&ids, &[16, 4], Dtype::F32).is_err());

        let latent = input("latent", Voxel, 16, poem_ir::Dtype::Bf16);
        assert_eq!(
            validate_input_channel(&latent, &[3, 4, 16], Dtype::F32),
            Ok((None, Some([1, 3, 4])))
        );
        assert_eq!(
            validate_input_channel(&latent, &[2, 3, 4, 16], Dtype::F32),
            Ok((None, Some([2, 3, 4])))
        );
    }

    /// A voxel input stating its grid takes a picture of that size alone: one
    /// of as many voxels in another shape is refused by the input's name.
    #[test]
    fn a_picture_off_its_inputs_grid_is_refused_by_name() {
        let mut pixels = input("pixels", poem_ir::InputAxis::Voxel, 3, poem_ir::Dtype::Bf16);
        pixels.grid = Some([8, 8]);
        assert_eq!(
            validate_input_channel(&pixels, &[8, 8, 3], Dtype::F32),
            Ok((None, Some([1, 8, 8])))
        );
        for shape in [[16, 4, 3], [4, 16, 3], [8, 4, 3]] {
            let refused = validate_input_channel(&pixels, &shape, Dtype::F32)
                .expect_err("a picture off the input's grid");
            assert!(
                refused.contains("`pixels`") && refused.contains("[8, 8]"),
                "{refused}"
            );
        }
    }

    /// A lane's voxel inputs lie over one clip, which it carries once however
    /// many it binds; one of another shape is refused by both names.
    #[test]
    fn a_lane_s_voxel_inputs_lie_over_one_clip() {
        let bound = |name: &str, clip| super::InputBinding {
            name: name.to_string(),
            id: 0,
            channel_rep: 0,
            channel_id: ::engine::ChannelId(0),
            rows: None,
            clip: Some(clip),
        };
        let frames = [
            bound("mel", [9, 1, 1]),
            bound("mu", [9, 1, 1]),
            bound("time", [9, 1, 1]),
        ];
        assert_eq!(super::same_clip(&frames), Ok(()));
        assert_eq!(super::lane_clips(&frames), [[9, 1, 1]]);
        let refused = super::same_clip(&[bound("mel", [9, 1, 1]), bound("mu", [8, 1, 1])]);
        let refused = refused.expect_err("two clips on one lane");
        assert!(
            refused.contains("`mel`") && refused.contains("`mu`"),
            "{refused}"
        );
    }

    /// A voxel input stating `most(n)` takes a clip of up to `n` voxels and
    /// refuses a larger one by the input's name.
    #[test]
    fn a_clip_past_its_inputs_most_is_refused_by_name() {
        use poem_ir::InputAxis::Voxel;
        let mut latents = input("latents", Voxel, 16, poem_ir::Dtype::Bf16);
        latents.rows = Some(poem_ir::RowCount::Most(24));
        assert_eq!(
            validate_input_channel(&latents, &[2, 3, 4, 16], Dtype::F32),
            Ok((None, Some([2, 3, 4])))
        );
        let refused = validate_input_channel(&latents, &[5, 5, 16], Dtype::F32)
            .expect_err("25 voxels is past the most the input serves");
        assert!(refused.contains("`latents`"), "{refused}");

        // A row input's `most(n)`: up to `n` rows a lane.
        let mut rows = input("rows", poem_ir::InputAxis::Row, 16, poem_ir::Dtype::Bf16);
        rows.rows = Some(poem_ir::RowCount::Most(24));
        assert_eq!(
            validate_input_channel(&rows, &[24, 16], Dtype::F32),
            Ok((Some(24), None))
        );
        let refused = validate_input_channel(&rows, &[25, 16], Dtype::F32)
            .expect_err("25 rows is past the most the input serves");
        assert!(refused.contains("`rows`"), "{refused}");
    }

    /// A voxel input stating one run of a clip read in runs binds a pass of up to one run and refuses one past it by
    /// the input's name and the run, so a guest decodes it in runs: a run of
    /// 17 latent frames of 32x32 is 17408 latents.
    #[test]
    fn a_pass_past_one_run_is_refused_naming_the_run() {
        use poem_ir::InputAxis::Voxel;
        let mut latents = input("latents", Voxel, 16, poem_ir::Dtype::Bf16);
        latents.rows = Some(poem_ir::RowCount::Sized {
            most: 17408,
            of: Some(475_200),
        });
        assert_eq!(
            validate_input_channel(&latents, &[17, 32, 32, 16], Dtype::F32),
            Ok((None, Some([17, 32, 32])))
        );
        let refused = validate_input_channel(&latents, &[33, 32, 32, 16], Dtype::F32)
            .expect_err("33 latent frames of 32x32 is past one run");
        assert!(
            refused.contains(
                "input `latents` reads a clip in runs of at most 17408 voxels a lane, a run a \
                 pass; this one, [33, 32, 32], holds 33792: send it in runs of at most 17408"
            ),
            "{refused}"
        );
    }

    /// A voxel input stating its makers' largest, `made_for(n)`, refuses no
    /// clip past `n`: sdxl's 1280x1280 picture, 160x160 latents (25600), is
    /// bound past its 1024x1024's 16384, as `most(16384)` refuses it.
    #[test]
    fn a_clip_past_its_makers_largest_is_bound_where_most_refuses_it() {
        use poem_ir::InputAxis::Voxel;
        let mut latents = input("latents", Voxel, 4, poem_ir::Dtype::Bf16);
        latents.rows = Some(poem_ir::RowCount::Sized {
            most: 16384,
            of: None,
        });
        assert_eq!(
            validate_input_channel(&latents, &[160, 160, 4], Dtype::F32),
            Ok((None, Some([1, 160, 160])))
        );
        latents.rows = Some(poem_ir::RowCount::MultipleUpTo {
            multiple: 32,
            most: 16384,
            sized: true,
        });
        assert_eq!(
            validate_input_channel(&latents, &[160, 160, 4], Dtype::F32),
            Ok((None, Some([1, 160, 160])))
        );
        latents.rows = Some(poem_ir::RowCount::Most(16384));
        let refused = validate_input_channel(&latents, &[160, 160, 4], Dtype::F32)
            .expect_err("25600 voxels is past the most the release's code reads");
        assert!(refused.contains("`latents`"), "{refused}");
    }

    /// A voxel lane carries its clips' patches, padded or extended as its
    /// input states: its patches and the `k` rows it lays past them,
    /// and a clip of other patches than it states exactly is refused.
    #[test]
    fn a_clip_lane_carries_its_patches_and_the_rows_its_input_states() {
        use poem_ir::RowCount::{Exact, Multiple, PatchesPlus};
        assert_eq!(clip_rows(None, 256), Ok(256));
        assert_eq!(clip_rows(Some(Exact(256)), 256), Ok(256));
        assert!(clip_rows(Some(Exact(256)), 384).is_err());
        assert_eq!(clip_rows(Some(Multiple(32)), 260), Ok(288));
        let past = |rows, patches| Some(PatchesPlus { rows, patches });
        assert_eq!(clip_rows(past(5, None), 384), Ok(389));
        assert_eq!(clip_rows(past(1, Some(3600)), 3600), Ok(3601));
        // A clip of other patches than a fixed table's is refused, by count.
        assert_eq!(
            clip_rows(past(1, Some(3600)), 900),
            Err("reads a clip of exactly 3600 patches".to_string())
        );
        assert!(clip_rows(past(1, None), u32::MAX).is_err());
    }

    /// An asked checkpoint on a set that shares nothing is refused by name,
    /// whichever of `state` and `checkpoints` comes second; on a set that
    /// shares it is taken, and asking none is no fault.
    #[tokio::test(flavor = "current_thread")]
    async fn a_checkpoint_on_a_set_that_shares_nothing_is_refused() -> anyhow::Result<()> {
        use super::*;
        use crate::store::kv::working_set::KvWorkingSet;
        let model = crate::store::registry::register_model(16, &[8], &[1]);
        let stores = crate::store::registry::get(model, 0);
        let mut context = ProcessCtx::new(
            uuid::Uuid::new_v4(),
            crate::inferlet::process::OutputMode::Discard,
            &crate::inferlet::sandbox::InstancePolicy::deny_all(),
            None,
        )
        .await?;
        let lane = |context: &mut ProcessCtx, shared: bool| -> anyhow::Result<u32> {
            let id = {
                let mut kv = stores.kv.lock();
                let id = kv.create_working_set();
                if shared {
                    kv.share(id, crate::policy::share::test_tenant())
                        .map_err(anyhow::Error::msg)?;
                }
                id
            };
            let kv = context
                .ctx()
                .table
                .push(KvWorkingSet::new(model, 0, id, 16))?
                .rep();
            Ok(context
                .ctx()
                .table
                .push(WorkingSet {
                    kv,
                    rs: None,
                    cursor: Default::default(),
                })?
                .rep())
        };
        let geom = || pie::inferlet::forward::StateGeometry {
            positions: None,
            slots: None,
            kv_len: None,
            fold: None,
            parents: None,
            parents_end: None,
        };
        let refused = Err(UNSHARED_CHECKPOINT.to_string());
        let bind = |context: &mut ProcessCtx, pass: u32, ws: u32| -> anyhow::Result<()> {
            let pass: Resource<ForwardPass> = Resource::new_borrow(pass);
            context.ctx().table.get_mut(&pass)?.bindings.state = Some(StateBinding {
                lanes: vec![ws],
                positions: None,
                slots: None,
                kv_len: None,
                fold: None,
                parents: None,
                parents_end: None,
            });
            Ok(())
        };
        for shared in [false, true] {
            let want = if shared { Ok(()) } else { refused.clone() };
            // The state first, then the ask.
            let ws = lane(&mut context, shared)?;
            let pass = context.ctx().table.push(ForwardPass::default())?.rep();
            bind(&mut context, pass, ws)?;
            let none = context
                .core_checkpoints(Resource::new_borrow(pass), Vec::new())
                .await?;
            assert_eq!(none, Ok(()), "asking none is no fault");
            let asked = context
                .core_checkpoints(Resource::new_borrow(pass), vec![16])
                .await?;
            assert_eq!(asked, want, "shared: {shared}");
        }
        // The ask first, then the state: refused at the state.
        let ws = lane(&mut context, false)?;
        let pass = context.ctx().table.push(ForwardPass::default())?.rep();
        let asked = context
            .core_checkpoints(Resource::new_borrow(pass), vec![16])
            .await?;
        assert_eq!(asked, Ok(()), "no lane bound yet");
        let bound = context
            .core_state(
                Resource::new_borrow(pass),
                vec![Resource::new_borrow(ws)],
                geom(),
            )
            .await?;
        assert_eq!(bound, refused);
        Ok(())
    }

    /// A pass states its rows final only by `final-rows` (CONTRACT-BC 25):
    /// the SDKs send it on every pass not declared retractable, so a default
    /// pass reaches the fire final and a retractable one (which sends
    /// nothing) lagged; the runtime infers nothing from the pass. Refused
    /// once the program is attached, and on a pass binding `parents` (a
    /// beam) by name.
    #[tokio::test(flavor = "current_thread")]
    async fn a_pass_is_final_only_by_its_statement() -> anyhow::Result<()> {
        use super::*;
        let mut context = ProcessCtx::new(
            uuid::Uuid::new_v4(),
            crate::inferlet::process::OutputMode::Discard,
            &crate::inferlet::sandbox::InstancePolicy::deny_all(),
            None,
        )
        .await?;
        let final_of = |context: &mut ProcessCtx, pass: u32| -> anyhow::Result<bool> {
            let pass: Resource<ForwardPass> = Resource::new_borrow(pass);
            Ok(context.ctx().table.get(&pass)?.bindings.final_rows)
        };
        // The SDK's default: stated, so final.
        let stated = context.ctx().table.push(ForwardPass::default())?.rep();
        assert_eq!(
            context
                .core_final_rows(Resource::new_borrow(stated))
                .await?,
            Ok(())
        );
        assert!(final_of(&mut context, stated)?, "a default pass is final");
        // `retractable`: nothing sent, so lagged.
        let retractable = context.ctx().table.push(ForwardPass::default())?.rep();
        assert!(
            !final_of(&mut context, retractable)?,
            "a retractable pass is not"
        );
        // A beam's pass binds `parents`: refused by name, left lagged.
        let beam = context.ctx().table.push(ForwardPass::default())?.rep();
        {
            let pass: Resource<ForwardPass> = Resource::new_borrow(beam);
            context.ctx().table.get_mut(&pass)?.bindings.state = Some(StateBinding {
                lanes: Vec::new(),
                positions: None,
                slots: None,
                kv_len: None,
                fold: None,
                parents: Some(1),
                parents_end: None,
            });
        }
        assert_eq!(
            context.core_final_rows(Resource::new_borrow(beam)).await?,
            Err(FINAL_BEAMS.to_string())
        );
        assert!(!final_of(&mut context, beam)?);
        Ok(())
    }

    /// A host-read channel whose first value, 7, the device has written.
    fn written() -> (
        super::Arc<super::Mutex<super::ChannelCell>>,
        super::Arc<dyn engine::channel::MirrorMemory>,
    ) {
        let mirror = crate::engine::channel::HostRing::new(4, 1)
            .binding(engine::ChannelId(0))
            .memory;
        crate::engine::channel::Cells::of(&*mirror).store(0, &7i32.to_ne_bytes());
        mirror.words()[1].store(1, std::sync::atomic::Ordering::Release);
        let mut cell = super::ChannelCell::new(vec![1], super::Dtype::I32, 1);
        cell.role = Some(super::HostRole::Reader);
        cell.attach_reader_mirror(0, super::Arc::clone(&mirror), 4, 1, 0, 0, 1, 2, 3)
            .expect("a reader's mirror");
        (super::Arc::new(super::Mutex::new(cell)), mirror)
    }

    /// Three fires, then the one that writes the value read, then one more,
    /// all landed and none finalized: the value is the guest's only where
    /// none before its writer failed, whether those bind its channel (a
    /// prompt's pieces) or not (a sampler's steps before the decode). One
    /// that failed after it is the next value's.
    #[tokio::test(flavor = "current_thread")]
    async fn a_value_behind_a_failed_fire_is_an_error() -> anyhow::Result<()> {
        use super::*;
        use crate::pipeline::fire::lifecycle_tests::{
            pending_fire_fixture, queue_around, resolve_test_completion,
        };
        for mode in [ChannelReadMode::Take, ChannelReadMode::Read] {
            for (failed, binding) in [
                (None, true),
                (Some(0), true),
                (Some(1), true),
                (Some(1), false),
                (Some(2), true),
                (Some(3), false),
            ] {
                let (cell, _mirror) = written();
                let cells = vec![cell.clone()];
                let (fires, last, ws, _stores, failure) = pending_fire_fixture(cells.clone());
                let bound = if binding { cells } else { Vec::new() };
                let pieces = queue_around(&fires, &bound, &failure);
                for (at, piece) in pieces.iter().enumerate() {
                    resolve_test_completion(piece, failed == Some(at));
                }
                resolve_test_completion(&last, false);
                let mut context = ProcessCtx::new(
                    uuid::Uuid::new_v4(),
                    crate::inferlet::process::OutputMode::Discard,
                    &crate::inferlet::sandbox::InstancePolicy::deny_all(),
                    None,
                )
                .await?;
                context.ctx().table.push(ws)?;
                let channel = context.ctx().table.push(Channel {
                    cell,
                    fires: Some(fires.clone()),
                })?;
                let got = materialize_channel_blocking(&mut context, channel, mode).await?;
                match failed {
                    None | Some(3) => assert_eq!(got, Ok(7i32.to_ne_bytes().to_vec())),
                    Some(at) => {
                        let why = got.expect_err("the value of a pipeline that failed");
                        assert!(why.contains("test callback failure"), "piece {at}: {why}");
                    }
                }
            }
        }
        Ok(())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_ready_take_keeps_pending_kv_for_teardown() -> anyhow::Result<()> {
        use super::*;
        use crate::pipeline::fire::lifecycle_tests::{
            pending_fire_fixture, resolve_test_completion,
        };
        use std::future::Future;
        use std::sync::atomic::Ordering;

        for failed in [false, true] {
            // The channel is visible before the native completion: a
            // cancelled ready-Take keeps the unresolved fire.
            let (cell, mirror) = written();
            let words = mirror.words();
            assert_eq!(
                cell.lock().expect("test channel").read(),
                Ok(7i32.to_ne_bytes().to_vec())
            );
            let (fires, completion, ws, stores, failure) = pending_fire_fixture(vec![cell.clone()]);
            let mut context = ProcessCtx::new(
                uuid::Uuid::new_v4(),
                crate::inferlet::process::OutputMode::Discard,
                &crate::inferlet::sandbox::InstancePolicy::deny_all(),
                None,
            )
            .await?;
            context.ctx().table.push(ws)?;
            let channel = context.ctx().table.push(Channel {
                cell: cell.clone(),
                fires: Some(fires.clone()),
            })?;
            {
                let mut take = std::pin::pin!(materialize_channel_blocking(
                    &mut context,
                    channel,
                    ChannelReadMode::Take,
                ));
                let mut task = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(take.as_mut().poll(&mut task).is_pending());
            }
            assert_eq!(
                fires.lock().expect("test FIFO").len(),
                1,
                "cancelled ready Take must not remove an unresolved fire"
            );
            assert_eq!(
                words[0].load(Ordering::Acquire),
                0,
                "the visible channel must not be consumed before finalization"
            );
            *context.ctx().table = wasmtime::component::ResourceTable::new();
            assert_eq!(stores.kv.lock().available_pages(), 0);
            resolve_test_completion(&completion, failed);
            crate::pipeline::fire::finalize_all(&mut context, &fires, true).await?;
            assert!(fires.lock().expect("test FIFO").is_empty());
            assert_eq!(
                stores.kv.lock().available_pages(),
                1,
                "the original submitted page must be reclaimed after teardown"
            );
            assert_eq!(failure.lock().expect("test failure").is_some(), failed);
            let value = cell.lock().expect("test channel").read();
            if failed {
                assert!(
                    matches!(value, Err(ChannelError::Poisoned(_))),
                    "a failed callback must still poison its reader"
                );
            } else {
                assert_eq!(value, Ok(7i32.to_ne_bytes().to_vec()));
            }
        }
        Ok(())
    }

    /// `core_media` (`attach_lane_media`) attaches spans without an early
    /// fire-row rejection so `admit_pass_media` at submission is the sole
    /// admission refusal path (ensuring oversized indivisible spans return
    /// a named `"can never fit"` error that maps to HTTP 400).
    #[test]
    fn core_media_defers_size_refusal_to_submission_admission() {
        use super::{Arc, ForwardPass, attach_lane_media};

        let mut pass = ForwardPass::default();
        let huge = Arc::new(media::front::EncodedSpan {
            token_count: 1024,
            position_span: 32,
            grid: media::front::Grid::still(32, 32),
            patch_grid: media::front::Grid::still(64, 64),
            uses_mrope: true,
            payload: vec![0u8; 4096],
            rows: 4096,
            positions: Vec::new(),
            ..Default::default()
        });
        assert_eq!(
            attach_lane_media(
                &mut pass,
                0,
                vec![crate::pipeline::media::Bound {
                    at: 4,
                    run: crate::pipeline::media::Run::one(Arc::clone(&huge))
                }]
            ),
            Ok(()),
            "core_media must attach the span so admit_pass_media owns refusal"
        );
        assert_eq!(pass.bindings.lanes[0].media.len(), 1);

        let limits = crate::engine::SchedulerLimits {
            max_forward_requests: 8,
            max_forward_tokens: 512,
            max_page_refs: 64,
            max_context: 4096,
            prefill_rows: 512,
            beside_rows: 0,
            prefill_lanes: 4,
            max_readouts: 8,
            readout_store: 8,
            max_plane_readouts: 0,
            max_replayed_rows: 0,
            max_images: 16,
            max_patch_rows: 4096,
            max_clips: 0,
            max_mask_bits: 0,
            shapes: None,
        };
        let req = crate::engine::FireRequest::one(crate::engine::fire::lane_of(
            0,
            vec![1; 1040],
            0,
            vec![0],
        ));
        let matched = vec![crate::pipeline::media::BoundRun {
            lane: 0,
            anchor: 4,
            rows: 1024,
            run: crate::pipeline::media::Run::one(Arc::clone(&huge)),
        }];
        let err =
            crate::pipeline::fire::admit_pass_media(&req, &matched, &limits, false).unwrap_err();
        assert!(
            err.starts_with("[never_fits] ")
                && err.contains("indivisible media span")
                && err.contains("1024")
                && err.contains("512")
                && err.contains("can never fit"),
            "{err}"
        );

        // Cut by still, each still need only fit a fire; with a still laid
        // at no row the run is no cut's, and its stills count together.
        let run = |placed: bool| {
            use crate::pipeline::media::{Laid, Lay, Run, Strided};
            let lay = |i: u32| match (placed && i == 1, i) {
                (true, _) => Lay::Placed { row: 0, col: 0 },
                (false, i) => Lay::At(Strided {
                    offset: 512 * i,
                    stride: 32,
                }),
            };
            vec![crate::pipeline::media::BoundRun {
                lane: 0,
                anchor: 4,
                rows: 1024,
                run: Arc::new(Run {
                    rows: 1024,
                    stills: (0..2)
                        .map(|i| Laid {
                            span: Arc::clone(&huge),
                            lay: lay(i),
                            time: 0,
                        })
                        .collect(),
                    marks: Vec::new(),
                    text: Vec::new(),
                }),
            }]
        };
        crate::pipeline::fire::admit_pass_media(&req, &run(false), &limits, true)
            .expect("each still fits a fire");
        let err =
            crate::pipeline::fire::admit_pass_media(&req, &run(true), &limits, true).unwrap_err();
        assert!(err.contains("8192") && err.contains("4096"), "{err}");

        // Runs of their own (a page's tiles) are cut between: more stills
        // in all than a fire holds, none of them more than one fire's.
        let tiles: Vec<_> = (0..20)
            .map(|i| crate::pipeline::media::BoundRun {
                lane: 0,
                anchor: 4 + 32 * i,
                rows: 32,
                run: crate::pipeline::media::Run::one(Arc::clone(&huge)),
            })
            .collect();
        crate::pipeline::fire::admit_pass_media(&req, &tiles, &limits, false)
            .expect("each tile fits a fire");
        let mut two = req.clone();
        two.lanes.push(two.lanes[0].clone());
        let err =
            crate::pipeline::fire::admit_pass_media(&two, &tiles, &limits, false).unwrap_err();
        assert!(err.contains("20 images"), "{err}");
    }

    /// A decoder's memory lane (no kv, no tokens) rides a pass whose other
    /// lane reads kv and embeds: the pass is of that kind. Lanes alike are
    /// as before, and a lane embedding beside a kv lane without reading kv
    /// is refused by its lane.
    #[test]
    fn a_memory_lane_rides_a_decode_pass() {
        use super::pass_kind;
        assert_eq!(pass_kind(&[(true, true), (false, false)]), Ok((true, true)));
        assert_eq!(pass_kind(&[(false, false), (true, true)]), Ok((true, true)));
        assert_eq!(pass_kind(&[(true, true), (true, true)]), Ok((true, true)));
        assert_eq!(
            pass_kind(&[(false, true), (false, false)]),
            Ok((false, true))
        );
        assert_eq!(pass_kind(&[(false, false)]), Ok((false, false)));
        let why = pass_kind(&[(true, true), (false, true)]).unwrap_err();
        assert!(why.starts_with("lane 1 "), "{why}");
    }
}
