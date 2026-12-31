#![allow(unsafe_code)]
mod room;
mod stages;
use self::room::*;
mod staged;
pub use self::staged::*;
mod measure;
use self::measure::*;
mod beside;
mod net;
use self::beside::*;
use poem_compiler::arena::{LiveSlot, Peak};
use poem_compiler::{Budget, Budgets, CompiledModel, DeviceProfile};

use crate::arena::Arena;
use crate::device::Context;
use crate::error::{Fault, Result};
use crate::exports::{
    Exports, Feeds, corrected_classes, decoding_of, group_masked_classes, landing_requests,
    masked_classes, media_classes, one_direction_per_mask, plain_of, read_only_by_decoders,
    regions_lane_shifting, regions_launching_schedules, regions_shifting, schedule_streams,
    wide_classes,
};
use crate::inputs::Inputs;
use crate::program::Plane as ProgramPlane;
use crate::record::Bodies as GraphCache;
use crate::store::kv::{self, Paging};
use crate::store::rs::Buffers;
use crate::store::{KvSize, Pools, StatedKv};
use crate::weights::Weights;

use super::{Boot, Golden, Released, Shell};

/// The most rows one fire may take, as `engine.fire_rows` ranges.
const MOST_FIRE_ROWS: u32 = 1 << 16;

/// The most rows a voxel load's rungs run to: [`MOST_FIRE_ROWS`], or what one
/// lane of the program's default size fires where that is more (a clip's
/// patches, texts and sound, which no context chunks).
fn most_voxel_rows(facts: &poem_ir::Facts) -> u32 {
    let default = facts.default_fire.map_or(0, |fire| fire.lane());
    MOST_FIRE_ROWS.max(default)
}

/// The least `max_forward_tokens` is served at when the card is short: one
/// prefill chunk a frame, which serves, and under it the halving stops.
const TOKENS_FLOOR: u32 = 1024;

/// Where the kernels' compiled code lands under the cache directory.
#[cfg(not(feature = "rocm"))]
const CODE_DIR: &str = crate::disk::CUBINS;
#[cfg(feature = "rocm")]
const CODE_DIR: &str = crate::disk::CODE_OBJECTS;

/// What of `device` the voxel fit's ledger sizes its kernels' scratch by
/// ([`room::Kernels`]): its products' workspace, and the walk a chunked
/// gated-delta fire takes on it (ROCm's one walk reads none of it).
fn kernels_of(device: &crate::device::Context, anchor_run: u64) -> room::Kernels {
    #[cfg(not(feature = "rocm"))]
    let gdn = crate::kernels_cuda::ssm::gdn_device(device.ctx());
    #[cfg(feature = "rocm")]
    let gdn = crate::kernels_cuda::ssm_walk::GdnDevice::default();
    room::Kernels {
        workspace_mb: device.ctx().tuning().gemm_workspace_mb(),
        anchor_run,
        gdn,
    }
}

/// What the load serves of an opened trace: its regime splits desugared,
/// its kernels and synthesized regions annotated (`trace` in place), and the
/// profile the compile lays its plan under. A check compiles what is served
/// by calling it (`chip` is the card's, `num_sm` its multiprocessors).
pub(crate) fn shape(
    trace: &mut poem_ir::Trace,
    chip: &::profile::Profile,
    num_sm: u32,
    grouped: bool,
    knobs: &crate::Knobs,
) -> Result<Shaped> {
    let grouped: &[&str] = if grouped { &crate::GROUPED } else { &[] };
    let mut profile = DeviceProfile::of(chip, num_sm, &crate::EXCLUSIVE, grouped);
    let no_kernels = knobs.no_kernels || poem_compiler::kernels::reference_floor_enabled();
    if no_kernels && !knobs.disable_synth_regions {
        // `--no-kernels` Reference Floor always keeps `poem-loop` auto-fusion
        // active so pure-math primitives (`cast`, `binary`, `unary`, `reduce`)
        // synthesize automatically with 0 custom `Binding::Pack` covers.
        profile.synth_regions = true;
    } else if knobs.disable_synth_regions {
        profile.synth_regions = false;
        profile.synth_anchors = false;
    }
    let mut catalog = if no_kernels {
        poem_compiler::kernels::empty_catalog()
    } else {
        crate::rules(chip)
    };
    if !no_kernels && !knobs.diagnostics.fuse_chains {
        // Keep single-op pure-math leaf lowerings (both unconditional `Pre`
        // leaves such as `gate_sigmoid_mul`/`hc_*`/`modulate` and `PostChain`
        // leaves) so `fuse-chains=off` with `synth_regions=false` executes
        // without multi-op fusion chains.
        catalog = catalog.filtered(|spec| {
            spec.unconditional
                || (spec.stage == poem_ir::KernelStage::PostChain && !spec.may_decline)
        });
    }
    let had_single_token = trace
        .facts
        .table
        .contains(&poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken));
    let had_lane_tokens_axis = trace
        .facts
        .scalar_axes
        .iter()
        .any(|a| a.field == poem_ir::ScalarField::LaneTokens);
    let rep = poem_compiler::regime::desugar_with_defaults(trace, &[])?;
    let desugared_single_token = (!had_single_token)
        .then(|| {
            trace
                .facts
                .table
                .iter()
                .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken))
                .map(|bit| bit as u8)
        })
        .flatten();
    let desugared_lane_tokens = !had_lane_tokens_axis
        && trace
            .facts
            .scalar_axes
            .iter()
            .any(|a| a.field == poem_ir::ScalarField::LaneTokens);
    if rep.expanded_nodes > 0 {
        tracing::info!(
            expanded_nodes = rep.expanded_nodes,
            arm_nodes = rep.arm_nodes_created,
            merges = rep.merges_created,
            prepares = rep.prepares.len(),
            "desugared RegimeSplits to Guard + Def::Merge"
        );
    }
    // An arm's own copy of the unguarded chain it shares with its twin,
    // over the desugared arms (`split_arm::ARM_CLONES`).
    #[cfg(feature = "rocm")]
    if crate::split_arm::ARM_CLONES {
        *trace = crate::split_arm::clone_shared_into_arms(trace.clone());
    }
    let locked_benefits = std::collections::BTreeMap::new();
    *trace = poem_compiler::fuse::select::annotate_specs_where(
        trace.clone(),
        &catalog,
        |spec| spec.stage == poem_ir::KernelStage::Pre,
        &locked_benefits,
    );
    #[cfg(not(feature = "rocm"))]
    {
        let tuning = crate::kernels_cuda::tuning::Tuning::of(chip);
        *trace = crate::narrow::gdn_out_bf16(trace.clone(), || tuning.ssm_gdn_out_bf16());
    }
    // The sole readers, before a join's branches are laid side by side: a
    // branch moved between a floored attention and the pool it merges with
    // would leave the floored span without its reader.
    *trace = poem_compiler::fuse::select::annotate_specs_where(
        trace.clone(),
        &catalog,
        crate::sole_reader,
        &locked_benefits,
    );
    // A join's independent branches side by side, where the profile forks
    // them onto side streams (`compiler.branches`).
    if profile.branches {
        *trace = poem_compiler::branch::split(trace.clone());
    }
    // `compiler.synth_anchors`: each matmul and the pointwise ops over its
    // product annotated as one `Binding::SynthAnchored` cover, before the
    // chains annotate, so a product's epilogue is its contraction skeleton's.
    #[cfg(not(feature = "rocm"))]
    let anchored = if profile.synth_anchors {
        let skinny = !profile.synth_regions
            || crate::kernels_cuda::tuning::Tuning::of(chip).gemm_skinny_rows() > 0;
        let (annotated, anchored) = crate::synth::annotate_anchors_with(trace.clone(), skinny);
        *trace = annotated;
        anchored
    } else {
        std::collections::BTreeMap::new()
    };
    // ROCm holds no contraction skeletons: a profile that asks for anchored
    // regions there is refused, not served without them.
    #[cfg(feature = "rocm")]
    let anchored = if profile.synth_anchors {
        return Err(Fault::Unsupported(
            "`compiler.synth_anchors` folds a product's epilogue into its contraction \
             skeleton, which ROCm does not hold; serve it with the knob off"
                .to_owned(),
        ));
    } else {
        std::collections::BTreeMap::new()
    };
    profile.synth_anchors = false;
    {
        let synth_regions = profile.synth_regions;
        *trace = poem_compiler::fuse::select::annotate_specs_where(
            trace.clone(),
            &catalog,
            |spec| crate::annotates_post_anchor(spec, synth_regions),
            &locked_benefits,
        );
    }
    // `compiler.synth_regions`: each chain of elementwise and row ops the row
    // skeleton serves annotated as one `Binding::SynthRegion` cover while
    // keeping every primitive op intact in `trace.nodes`.
    // In normal mode (`!no_kernels`), first annotate vectorized `row_skeleton`
    // regions (`width <= MAX_WIDTH`, multiple of 8), drop any 1:1 standalone
    // `SynthRegion` that matches an unconditional `PostChain` hand leaf kernel
    // verbatim (avoiding extra JIT compiles and matching `main`'s hand-tuned
    // standalone `rmsnorm`/`residual_add`/`glu`), let `PostChain` hand leaf
    // kernels claim those spans, and finally allow the Universal Loop Floor
    // (`serves_region`) to cover any remaining uncovered pure-math ops.
    let mut regions = if profile.synth_regions {
        let (mut annotated, regions) = if no_kernels {
            poem_compiler::fuse::cover::annotate_chains(trace.clone(), &crate::synth::serves_region)
        } else {
            poem_compiler::fuse::cover::annotate_chains(
                trace.clone(),
                &crate::synth::serves_region_fast,
            )
        };
        if !no_kernels {
            let probe = poem_compiler::fuse::select::annotate_specs_where(
                trace.clone(),
                &catalog,
                |spec| spec.stage == poem_ir::KernelStage::PostChain && spec.unconditional,
                &locked_benefits,
            );
            let leaf_spans: std::collections::BTreeSet<(u32, u32)> = probe
                .covers
                .iter()
                .filter(|c| !trace.covers.iter().any(|old| old.span == c.span))
                .map(|c| (c.span.start, c.span.end))
                .collect();
            if !leaf_spans.is_empty() {
                annotated.covers.retain(|c| {
                    let is_synth = c
                        .candidates
                        .iter()
                        .all(|cand| matches!(cand.binding, poem_ir::Binding::SynthRegion(_)));
                    !(is_synth && leaf_spans.contains(&(c.span.start, c.span.end)))
                });
            }
        }
        *trace = annotated;
        regions
    } else {
        std::collections::BTreeMap::new()
    };
    // Attach post-chain leaf algebraic fallbacks AFTER synth_anchors and
    // vectorized synth_regions so larger synthesized regions/epilogues claim
    // them first while every remaining standalone op gets an Unconditional
    // fast kernel with 0 B F32 intermediates.
    *trace = poem_compiler::fuse::select::annotate_specs_where(
        trace.clone(),
        &catalog,
        |spec| spec.stage == poem_ir::KernelStage::PostChain,
        &locked_benefits,
    );
    if profile.synth_regions && !no_kernels {
        let (annotated, extra) = poem_compiler::fuse::cover::annotate_chains(
            trace.clone(),
            &crate::synth::serves_region,
        );
        *trace = annotated;
        regions.extend(extra);
    }
    profile.synth_regions = false;
    Ok(Shaped {
        profile,
        catalog,
        regions,
        anchored,
        desugared_single_token,
        desugared_lane_tokens,
    })
}

/// What a fit seats of the clips a program that draws nothing is given.
#[derive(Debug, Default)]
pub(super) struct Clips {
    /// Each input seated short of its stated most: what a refusal says of it,
    /// that most, its seat and the least it is served
    /// ([`poem_exec::feeds::least_seat`]), in voxels a lane.
    seats: Vec<(String, u32, u32, u64)>,
    /// The bytes the whole of them lacks of the card beside one sequence.
    lacks: u64,
    /// What a refusal says they are under ([`poem_exec::feeds::least_said`]),
    /// and the bytes the least of them lacks of the card, its weights streamed.
    under: &'static str,
    short: u64,
    room_line: String,
}

impl Clips {
    /// The least share of its most any of them is seated.
    fn share(&self) -> f64 {
        (self.seats.iter())
            .map(|&(_, most, seat, _)| f64::from(seat) / f64::from(most.max(1)))
            .fold(1.0, f64::min)
    }

    fn said(&self) -> String {
        let each: Vec<&str> = self.seats.iter().map(|(said, ..)| said.as_str()).collect();
        each.join(", ")
    }

    /// Adds what the plan `seats` ([`poem_exec::feeds::voxel_seats`]) of the
    /// `inputs` as their program states them, where the fit `gave` one no share
    /// of its own: it has what the others leave.
    fn left(
        &mut self,
        facts: &poem_ir::Facts,
        inputs: &[poem_ir::GuestInput],
        seats: &[(u32, u64)],
        gave: &[usize],
    ) {
        for (id, most, seat) in poem_exec::feeds::short_clips(facts, inputs, seats) {
            if !gave.contains(&(id as usize)) {
                let seat = u32::try_from(seat).unwrap_or(u32::MAX);
                self.seats.push(clip_seat(facts, inputs, id, most, seat));
            }
        }
    }

    /// Refuses a seat no clip worth taking fits.
    fn admit(&self, context: u32, declared: bool) -> Result<()> {
        if (self.seats.iter()).all(|&(.., seat, least)| u64::from(seat) >= least) {
            return Ok(());
        }
        let stated = match declared {
            true => String::new(),
            false => format!(" beside one sequence at the stated {context}-token context"),
        };
        // (no figure where the fires alone left it no room to be fitted in)
        let more = match self.short.div_ceil(1 << 20) {
            0 => "more".to_owned(),
            mib => format!("{mib} MiB more"),
        };
        Err(Fault::Card(format!(
            "{}: this load would seat {}, under {}{stated}; {more} of `[engine.memory] \
             budget_device` seats it",
            self.room_line,
            self.said(),
            self.under,
        )))
    }
}

/// The voxel inputs of [`Clips`] `seated` short of what they state. None of a
/// program that draws ([`poem_ir::Facts::draws`]) or an input stating a
/// default size: a smaller picture is still one.
fn clip_seats(
    trace: &poem_ir::Trace,
    seated: &[(usize, poem_ir::RowCount, poem_ir::RowCount)],
) -> Vec<(String, u32, u32, u64)> {
    use poem_ir::{Def, InputAxis, RuntimeInput};
    let voxel = |at: usize| {
        (trace.values.iter()).any(|value| {
            matches!(value.def, Def::Input(RuntimeInput::Guest { id, axis: InputAxis::Voxel, .. })
                if id as usize == at)
        })
    };
    if trace.facts.draws {
        return Vec::new();
    }
    (seated.iter())
        .filter_map(|&(id, _, seat)| {
            let input = trace
                .inputs
                .get(id)
                .filter(|input| input.default.is_none())?;
            let (most, seat) = (poem_exec::feeds::clip_most(input)?, seat.most()?);
            let at = u32::try_from(id).unwrap_or(u32::MAX);
            (seat < most && voxel(id))
                .then(|| clip_seat(&trace.facts, &trace.inputs, at, most, seat))
        })
        .collect()
}

/// Input `id` of [`Clips`], seated `seat` of its `most`.
fn clip_seat(
    facts: &poem_ir::Facts,
    inputs: &[poem_ir::GuestInput],
    id: u32,
    most: u32,
    seat: u32,
) -> (String, u32, u32, u64) {
    let said = |voxels: u32| poem_exec::feeds::clip_said(facts, inputs, id, u64::from(voxels));
    let said = format!(
        "`{}` {} a lane of the {} its program states",
        inputs[id as usize].name,
        said(seat),
        said(most)
    );
    let least = poem_exec::feeds::least_seat(facts, id, most);
    (said, most, seat, least)
}

/// [`bake`], laid again where a clip its program takes is seated short: what
/// a load can take goes before what makes it faster. The weights the cache
/// would hold for the load's life are streamed for it first, where that
/// seats more (or anything), then a context the model alone declares is cut
/// by what the clip lacks.
fn baked(boot: &mut Boot<'_>, again: Option<&Again>, claims_decode: bool) -> Result<Baked> {
    let alone = boot.world.size == 1 && boot.expert.size <= 1;
    let asked = boot.clone();
    let mut laid = bake(boot, again, claims_decode);
    let held = match &laid {
        Ok(laid) => laid.banks_beside.then(|| laid.clips.share()),
        // (a refusal says no figure: it is weighed as a seat of nothing)
        Err(Fault::Card(_)) => Some(0.0),
        Err(_) => None,
    };
    if alone
        && !asked.residency.streams_cached()
        && !asked.knobs.weights_stay
        && room::caches(&asked)
        && let Some(held) = held.filter(|&held| held < 1.0)
    {
        tracing::warn!(
            "the load is fitted a second time, as long again: with its weights held on the card \
             {}",
            match &laid {
                Ok(laid) => format!("it seats {}", laid.clips.said()),
                Err(why) => format!("it is refused ({why})"),
            }
        );
        let why = laid.err();
        let mut streamed = asked.clone();
        streamed.residency.stream_cached();
        laid = match bake(&mut streamed, again, claims_decode) {
            Ok(laid) if why.is_some() || laid.clips.share() > held => {
                tracing::warn!(
                    "the weights are held in what the clips and one sequence leave, or stream"
                );
                *boot = streamed;
                Ok(laid)
            }
            _ => match why {
                Some(why) => Err(why),
                None => {
                    tracing::info!("streamed weights seat no more: fitted with them held");
                    *boot = asked.clone();
                    bake(boot, again, claims_decode)
                }
            },
        };
    }
    let mut laid = laid?;
    if alone && asked.context_declared && laid.clips.share() < 1.0 && laid.clips.lacks > 0 {
        let paging = Paging::of(boot.page_size, boot.context, boot.slots, 1)?
            .held(crate::store::window_of(&boot.trace)?);
        let sequence = crate::store::least_sequence_bytes(&boot.trace, paging)?;
        let context = crate::store::declared_context_within(
            &boot.trace,
            boot.page_size,
            boot.context,
            sequence.saturating_sub(laid.clips.lacks).saturating_mul(2),
        )?
        .max(poem_exec::feeds::LEAST_CONTEXT.min(boot.context));
        if context < boot.context {
            tracing::warn!(
                "the load is fitted once more, as long again: it seats {}; the context its model \
                 declares is cut from {} to {context} tokens for the rest",
                laid.clips.said(),
                boot.context,
            );
            let mut cut = asked.clone();
            if boot.residency.streams_cached() {
                cut.residency.stream_cached();
            }
            cut.context = context;
            drop(laid);
            laid = bake(&mut cut, again, claims_decode)?;
            *boot = cut;
        }
    }
    laid.clips.admit(boot.context, asked.context_declared)?;
    Ok(laid)
}

/// [`shape`]'s answer.
pub(crate) struct Shaped {
    pub(crate) profile: DeviceProfile,
    pub(crate) catalog: poem_compiler::fuse::select::CompiledCatalog,
    pub(crate) regions: std::collections::BTreeMap<u64, poem_loop::Region>,
    pub(crate) anchored: std::collections::BTreeMap<u64, poem_loop::Anchored>,
    pub(crate) desugared_single_token: Option<u8>,
    pub(crate) desugared_lane_tokens: bool,
}

/// The snapshot rows a lane of `trace` lands in a fire on `device`
/// ([`crate::store::rs::snapshots`]): what the recurrent pool reserves for
/// and the voxel fit prices the scans' chunk slots at.
fn snapshots_of(trace: &poem_ir::Trace, device: &crate::device::Context) -> u32 {
    crate::store::rs::snapshots(trace, |k_dim| {
        #[cfg(not(feature = "rocm"))]
        {
            crate::kernels_cuda::ssm::gdn_lands_snapshots(device.ctx(), k_dim)
        }
        #[cfg(feature = "rocm")]
        {
            let _ = (device, k_dim);
            true
        }
    })
}

/// `claims_decode`: whether the room of the default request's decode is
/// claimed beside its decoder's record ([`Shell::stage`]).
pub(super) fn bake(
    boot: &mut Boot<'_>,
    again: Option<&Again>,
    claims_decode: bool,
) -> Result<Baked> {
    // A load lays its own buffers from its first, whatever this thread
    // served before: a second load on a thread that served (a worker
    // loading another model) measures its rates (`rates::ensure`) and binds
    // its context before anything else it lays.
    crate::device::alloc::loading_from_here();
    super::diag::publish(&boot.knobs.diagnostics);
    if let Some(guard) = super::diag::on().sync_guard {
        crate::device::guard::arm()?;
        if guard == super::diag::SyncGuard::Report {
            crate::device::guard::speak();
        }
    }
    // SAFETY: the boot's communicator is held by the engine for the life of
    // the shell it loads.
    let mut device = Context::bind(boot.ordinal, unsafe { boot.comm.as_ref() })?;
    if boot.world.size > 1 && boot.comm.is_null() {
        device.set_rank(boot.world.rank);
    }
    // A stated reservation of the local memory kernels spill to is laid
    // for every thread before the ceiling below reads the card's room;
    // without one, each kernel reserves what it reports as it loads
    // (`Regions::load`, before the pool reads the room it sizes in).
    #[cfg(not(feature = "rocm"))]
    if let Some(bytes) = boot.knobs.spill_per_thread {
        crate::program::compile::reserve_spill("[engine] spill_per_thread", bytes)?;
    }
    // What the card may hold while this load runs, resolved here before the
    // load takes anything: every later reading of its room is under it.
    let ceiling = crate::store::load_ceiling(boot.allowance, true)?;
    let (major, minor) = device.capability();
    let measured = crate::chip::facts(
        u32::try_from(major).unwrap_or(0),
        u32::try_from(minor).unwrap_or(0),
        device.device().num_sm,
    );
    let keys = crate::stored::Keys::of(boot.ordinal, device.name());
    let (resolved, report) = crate::chip::resolve_keyed(
        device.name(),
        &measured,
        boot.knobs.profiles.as_deref(),
        &keys,
    );
    let chip = match boot.knobs.chip.clone() {
        // A pinned profile pins decisions, not the device: the rates it
        // leaves unstated are this device's, as its own profile states them.
        Some(chip) => {
            let mut tuned = resolved.tuned().clone();
            tuned.lay(chip.tuned());
            chip.with_tuned(tuned)
        }
        None => {
            crate::chip::SHELF.tell_untuned(device.name(), &report);
            resolved
        }
    };
    // A device whose profile lacks the roofline's constants measures them
    // here, before ready, and keeps them in the user's profile.
    let room = {
        let (free, total) = crate::store::device_memory()?;
        crate::device::elastic::room_under(ceiling, free, total)
    };
    // (a load fitted again measures no more where the first could not)
    let measuring = again.map_or(boot.knobs.measuring, |again| again.measuring);
    let (chip, measuring) = crate::rates::ensure(
        chip,
        boot.ordinal,
        device.name(),
        &keys,
        boot.knobs.profiles.as_deref(),
        boot.cache_dir,
        room,
        measuring,
    )
    .map_err(Fault::Card)?;
    boot.knobs.measuring = measuring;
    // What the rates step timed (none where every rate was stated).
    let timed_at_open = chip.tuned().timed.clone();
    device.set_tuning(crate::kernels_cuda::tuning::Tuning::of(&chip));
    stages::done("the card's rates");
    // The product times the device's profile holds choose between the
    // kernels that can serve a decode product; arming notes the shapes it
    // lacks, measured once it has armed (`Staged::finish`).
    let products = chip.rates().product_ns.clone().unwrap_or_default();
    // The product times stored under a stale key (a kernel's code changed)
    // answer what the matching ones lack: a fair estimate, served (and said,
    // `say_stale_banks`) until `pie-tune` or a re-export times them
    // again; never timed before ready.
    let estimates = chip
        .rates()
        .stale
        .as_ref()
        .and_then(|stale| stale.product_ns.clone())
        .unwrap_or_default();
    // How the device's profile says this machine lands weights, under a
    // matching key: a load that finds it measures nothing of it.
    let landing = chip.rates().landing;
    device.set_routes(std::sync::Arc::new(
        crate::kernels_cuda::linear::routes::Routes::estimating(&products, &estimates),
    ));
    let engine = crate::chip::Engine::of(&chip);
    // The most rows one prompt lays: its context, where the model keeps a
    // lane's rows (kv or recurrent state); a model that keeps none (a
    // diffusion transformer's plan) bounds a lane's rows by nothing the
    // context sizes, only by the rows the load states. A fire the model's
    // guests cannot cut (`Facts::fire_rows`) may run past it. Every rung of the
    // lattice to it is a candidate: the fire top (`engine::load::fire_top`)
    // is chosen among them below, that bound and memory its only bounds. A
    // check's load sized for one kind of its fires lays the rungs to their
    // rows. A load that seats a voxel axis (a diffusion transformer beside
    // its text encoder's cache) fires a clip's patches and the lanes grouped
    // with them in one pass, which no context chunks: stating no rows, its
    // rungs run to the most a fire may take (`engine.fire_rows`' range), the
    // estimate and memory choosing among them.
    let prompt_rows = if boot.trace.caches.is_empty() && boot.budget.max_tokens > 0 {
        boot.budget.max_tokens
    } else if boot.voxels.is_some() && boot.budget.max_tokens == 0 {
        boot.context.max(most_voxel_rows(&boot.trace.facts))
    } else {
        boot.context
            .max(boot.trace.facts.fire_rows.unwrap_or(0))
            .max(1)
    };
    let lattice_top = match boot.knobs.every_rung {
        Some(super::EveryRung::To(rows)) => rows,
        _ => prompt_rows,
    };
    // A serving load on a device whose profile states its fire top
    // (`engine.fire_rows`, from a measured sweep) takes it; else the rule
    // weighs it below. A check's load lays its rungs as it asks.
    //
    // The profile's top is a throughput preference measured on prompt
    // fires, which chunk; a load that seats a voxel axis fires a clip's
    // patches in one pass, which nothing chunks. For it the profile's top is
    // a floor, not a cap: the widest rung the room holds, up to the most a
    // fire may take (`MOST_FIRE_ROWS`).
    //
    // So a voxel load is never weighed: the estimate prices prompt rows a
    // chunk at a time, and may pick a rung narrower than the lanes one
    // clip's fire groups (a pooling model's two clips at rung 1). Its top is
    // the widest rung the room holds, whatever rows the load states.
    let voxel_floor = boot.voxels.is_some();
    let stated_top = (boot.knobs.every_rung.is_none()
        && (voxel_floor || (boot.budget.max_tokens == 0 && engine.fire_rows > 0)))
        .then(|| {
            if voxel_floor {
                (engine.fire_rows).max(most_voxel_rows(&boot.trace.facts))
            } else {
                engine.fire_rows
            }
        });
    if boot.budget.max_tokens == 0 {
        boot.budget.max_tokens = lattice_top;
        // only where it at least halves the fire: a trunk of few value heads seats enough lanes that the
        // wide fire feeds its experts better (Qwen3.6-35B-A3B pf64 lost 4% at 5120 rows of 8192)
        if let Some(fit) = walk_fire_fit(&boot.trace, engine.walk_fire_rows, device.device().num_sm)
            && fit * 2 <= boot.budget.max_tokens
        {
            tracing::info!(
                "fires of {fit} rows where {} were asked: the chunked gated delta \
                 walk's blocks fit one wave (engine.walk_fire_rows)",
                boot.budget.max_tokens
            );
            boot.budget.max_tokens = fit;
        }
        if engine.fire_rows > 0 && engine.fire_rows < boot.budget.max_tokens && !voxel_floor {
            boot.budget.max_tokens = engine.fire_rows;
        }
    }
    // The routed banks this engine streams an expert at a time.
    if !boot.knobs.dense_experts() {
        let banks = crate::store::layout::streamed_experts(&boot.trace);
        match host_copy(boot, &banks)? {
            HostCopy::Filed => {
                boot.residency
                    .file_weights(&boot.trace, &banks, true, false)?;
            }
            HostCopy::Mapped => {
                boot.residency
                    .file_weights(&boot.trace, &banks, true, true)?;
            }
            HostCopy::Pinned => {
                boot.residency.host_experts(&boot.trace, &banks)?;
            }
        }
    }
    // Unstated, a seat a lane: every lane a fire batches has a slot to land
    // in, so the lattice's widest decode is the fire limit's, not a fixed
    // count's.
    boot.slots = poem_compiler::state_slots(boot.slots, &boot.trace, boot.budget.max_lanes.max(1));

    crate::disk::install(boot.cache_dir);

    let stated_buckets = std::mem::take(&mut boot.budget.buckets);
    // Unstated, a load's fires are rungs of the lattice its rates were timed
    // at: asked other tokens (the walk fit, `engine.fire_rows`, a stated
    // `max_forward_tokens`), its top is the rung at or below them.
    if stated_buckets.is_empty() {
        boot.budget.max_tokens =
            crate::api::on_lattice(&engine, lattice_top, boot.budget.max_tokens);
    }
    // A fire carries a row a lane at least: lanes past its rows are fired as
    // waves of as many as it has rows for.
    boot.budget.max_lanes = boot.budget.max_lanes.min(boot.budget.max_tokens);
    boot.budget.buckets = crate::api::lattice(
        stated_buckets.clone(),
        boot.budget.max_tokens,
        engine.lattice_steps,
        engine.prefill_lattice_from,
        engine.prefill_lattice_steps,
    );

    let Shaped {
        profile,
        catalog,
        regions,
        anchored,
        desugared_single_token,
        desugared_lane_tokens,
    } = shape(
        &mut boot.trace,
        &chip,
        device.device().num_sm,
        engine.grouped,
        &boot.knobs,
    )?;
    let no_kernels = boot.knobs.no_kernels || poem_compiler::kernels::reference_floor_enabled();
    let specs = catalog.specs;
    let mut pack_specs = specs.clone();
    // Always keep built-in Tier-1 primitive `.poem` specs (non-`fused.*`)
    // loaded in `LoadedPacks` — even under `--no-kernels`, `fuse_chains=off`,
    // or stripped chip profiles — so direct primitive dispatch always finds
    // them, while `specs` / `Binding::Pack` covers remain governed strictly
    // by `catalog`.
    for builtin in crate::specs() {
        if !builtin.symbol.starts_with("fused.")
            && matches!(builtin.impl_, poem_ir::KernelImpl::PoemConfigure(_))
            && !pack_specs.iter().any(|s| s.symbol == builtin.symbol)
        {
            pack_specs.push(builtin.clone());
        }
    }
    let rates = chip.rates();
    let packs = crate::plugins::LoadedPacks::load_with_rates_and_overlays(
        &device,
        &boot.trace,
        &catalog.patterns,
        &pack_specs,
        rates.launch_ns.and_then(|ns| u32::try_from(ns).ok()),
        rates.cached_gbps,
        !no_kernels,
    )?;
    // Zero-Cliff Weight Materialization Gate (Poem v3.5 §5.2).
    let zc = poem_compiler::zero_cliff::enforce_zero_cliff(
        &boot.trace,
        poem_compiler::zero_cliff::ZeroCliffPolicy::default(),
    )?;
    if !zc.load_time_evals.is_empty() {
        tracing::info!(
            load_time_evals = zc.load_time_evals.len(),
            covered_weight_nodes = zc.covered_weight_nodes,
            "zero-cliff weight gate complete"
        );
    }
    // The tables the weight cache streams by their rows keep their copy on
    // the pinned host tier: a row not cached is read from it in place. Told
    // of the trace as the load runs it: a table whose gather a rewrite
    // above folded into another op is read whole, and stays on the device.
    if !boot.knobs.dense_weights() {
        let streamed = crate::store::layout::streamed_rows(&boot.trace);
        for at in crate::store::layout::rows_kept_whole(&boot.trace) {
            let param = &boot.trace.params[at];
            tracing::info!(
                "table {} stays on the device, {} bytes: a table of as many rows is read whole",
                param.name,
                poem_compiler::chunk::weights::plane_bytes(param)
            );
        }
        match host_copy(boot, &streamed)? {
            HostCopy::Filed => {
                boot.residency
                    .file_weights(&boot.trace, &streamed, false, false)?;
            }
            HostCopy::Mapped => {
                boot.residency
                    .file_weights(&boot.trace, &streamed, false, true)?;
            }
            HostCopy::Pinned => {
                boot.residency.host_rows(&boot.trace, &streamed)?;
            }
        }
    }
    // And the hashed tables the card has no room for, read where they lie on
    // the host ([`Shell::stage`]).
    for table in boot.residency.host_hashed(&boot.trace)? {
        tracing::info!(
            "hashed table {} lies in pinned host memory, {:.1} GiB: the card has no room for it \
             beside this load's weights and cache, and reads its rows across the bus",
            boot.trace.params[table.param].name,
            table.bytes as f64 / f64::from(1u32 << 30)
        );
    }
    for table in boot.residency.hashed_tables(&boot.trace)? {
        tracing::info!(
            "hashed table {} lies on the device, {:.1} GiB",
            boot.trace.params[table.param].name,
            table.bytes as f64 / f64::from(1u32 << 30)
        );
    }
    if boot.knobs.diagnostics.trace_census {
        let mut census: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        for node in &boot.trace.nodes {
            *census.entry(poem_ir::Operands::name(&node.op)).or_insert(0) += 1;
        }
        eprintln!(
            "[trace-census] {} nodes: {census:?}",
            boot.trace.nodes.len()
        );
    }
    stages::done("the program's rewrites and packs");
    // Every generated kernel compiled and loaded now, before a fire can
    // ask for one; each grows the context's spill reservation to what it
    // reports, so the room the fit reads below is what is left after the most
    // any of them spills.
    let generated =
        crate::synth::Regions::load(&boot.trace, &regions, &anchored, &device.ctx().tuning())?;
    // The guest code every serving load runs, loaded now for the same
    // reason: the card has no room for it once the pool and the bodies
    // fill what this reads.
    let mut programs = ProgramPlane::new(crate::program::compile::Disk::rooted(
        boot.cache_dir.map(|dir| dir.join(CODE_DIR)),
    ));
    programs.open_fan()?;
    if let Some(guest_code) = boot.knobs.guest_code {
        let guests = guest_code(&boot.trace, boot.page_size, crate::api::CODEGEN)
            .map_err(|why| Fault::Unbound { what: why })?;
        programs.warm(&device, &guests)?;
    }
    // And the streams a voxel load's plan runs on (counted on a plan at its
    // least rows; one served that forks wider opens the rest), megabytes
    // each: its fit is by this one reading of the card, and what lands after
    // it is short in the pool. (A token load's fit is cut again with its
    // weights down, `refit`.)
    if let Some(ladder) = &boot.voxels {
        let budgets = Budgets {
            tokens: boot.budget.clone(),
            patches: boot.patches.clone(),
            voxels: Some(match ladder.max_voxels {
                0 => ladder.clone().at(ladder.max_clips),
                _ => ladder.clone(),
            }),
        };
        // (a plan refused here is refused by the fit, which says why)
        if let Ok(compiled) = poem_compiler::compile_axes(&boot.trace, &budgets, &profile) {
            open_streams(&mut device, &compiled)?;
        }
    }
    stages::done("generated and guests' kernels");
    // The activation arena and the attention workspaces are sized from
    // `max_forward_tokens`, and on a wide model at a long envelope they are
    // gigabytes before a sequence seats. The card's share after the weight
    // tier is what they must fit in, half of it, so the cache rows, the
    // bodies and the guests' programs have the other half; the token budget
    // halves toward its floor until they do, and the lattice follows.
    let (free, total) = crate::store::device_memory()?;
    let weight_tier = crate::store::weight_tier_bytes(
        &boot.trace,
        boot.residency.resident_bytes(&boot.trace)?,
        0,
    )?
    // (the store is one allocation, in the driver's pages)
    .next_multiple_of(crate::device::elastic::LOGICAL_PAGE_BYTES);
    let room = crate::device::elastic::room_under(ceiling, free, total);
    // (`Shell::stage` asked so before the kernels above took their part, and
    // of the trace before its rewrites)
    crate::store::weights_lie(weight_tier, room, boot.allowance.budget, free)?;
    let after_weights = room - weight_tier;
    // (less what a fit before this one came to be short of, [`Shell::stage`])
    let after_weights = after_weights.saturating_sub(again.map_or(0, |again| again.short));
    // Each byte charged once: what the card holds now (this process's
    // context and kernel modules among it; no weight has landed yet), the
    // weight tier to come, and the driver's floor.
    let room_line = room_line(
        boot.allowance,
        ceiling,
        total - free,
        weight_tier,
        after_weights,
    );
    tracing::info!("{room_line}");
    let past_tier = after_weights;
    let (banks, banks_said) = room::beside(boot, after_weights)?;
    let after_weights = after_weights - banks;
    let room_line = format!("{room_line}{banks_said}");
    // A declared context is the model's, not the operator's: it is served at
    // the longest one sequence of which takes half the room this line leaves
    // (this process's context and modules already out of it), and the fit
    // shortens it further where the load does not seat it
    // (`Pools::declare_context`); a card that seats none is refused by name.
    if boot.context_declared {
        let fits = crate::store::declared_context_within(
            &boot.trace,
            boot.page_size,
            boot.context,
            after_weights,
        )?;
        if fits < boot.context {
            crate::store::say_context_cut(
                boot.context,
                fits,
                "one sequence at it takes more than half of the room the load has past the \
                 weights",
            );
            boot.context = fits;
        }
    }
    let facts = kv::probe(&boot.trace)?;
    let derive_voxels = boot
        .voxels
        .as_ref()
        .is_some_and(|ladder| ladder.max_voxels == 0);
    let least_voxels = |ladder: &poem_compiler::VoxelLadder| {
        let clips = ladder.max_clips;
        ladder.clone().at(clips)
    };
    let voxels = boot.voxels.as_ref().map(|ladder| {
        if derive_voxels {
            least_voxels(ladder)
        } else {
            ladder.clone()
        }
    });
    let budgets_at = |budget: &Budget, voxels: &Option<poem_compiler::VoxelLadder>| Budgets {
        tokens: budget.clone(),
        patches: boot.patches.clone(),
        voxels: voxels.clone(),
    };
    // A rung's fire carries a row a lane at least: its lanes are the asked
    // lanes it has rows for, as the refit's rungs are.
    let budget_at = |tokens: u32| {
        let mut budget = boot.budget.clone();
        budget.max_lanes = budget.max_lanes.min(tokens);
        budget.max_tokens = tokens;
        let mut buckets: Vec<u32> = stated_buckets
            .iter()
            .copied()
            .filter(|bucket| *bucket < tokens)
            .collect();
        if !stated_buckets.is_empty() {
            buckets.push(tokens);
        }
        budget.buckets = crate::api::lattice(
            buckets,
            tokens,
            engine.lattice_steps,
            engine.prefill_lattice_from,
            engine.prefill_lattice_steps,
        );
        budget
    };
    let asked_tokens = boot.budget.max_tokens;
    let asked = boot.budget.clone();
    let window = crate::store::window_of(&boot.trace)?;
    // A fire of `tokens`' working set (the activation arena, the attention
    // workspaces, one fire's windowed kv rows and the scratch its kernels
    // over voxel clips state at its voxel rung) and the launches its
    // compiled plan issues; the compile's error where it does not compile.
    let (device_info, toggles) = (device.device(), device.toggles());
    // The run the unfused leg's products are laid at a stream: the full
    // (`gemm::UNFUSED_BYTES`), halved toward `gemm::ANCHOR_WORKING_BYTES`
    // only where the stated plan would otherwise refuse the card.
    let most_run = crate::kernels_cuda::linear::gemm::UNFUSED_BYTES as u64;
    let anchor_run = std::sync::atomic::AtomicU64::new(most_run);
    let kernels = kernels_of(&device, most_run);
    let kernels_at = || room::Kernels {
        anchor_run: anchor_run.load(std::sync::atomic::Ordering::Relaxed),
        ..kernels
    };
    let snapshots = snapshots_of(&boot.trace, &device);
    // (`net`: the scratch the uniform fit counts, [`net::voxel_scratch`]).
    // The fit asks one fire's
    // working set many times over at the same tokens and class rows (the
    // floor, the rungs, the share, the room left, the uniform fit's): each is
    // laid once, remembered by what it is laid of; each pack call its
    // ledger asks, once at each rows it is asked at; and the side streams'
    // arena, the same at each top past their rows, once at each rows.
    let stated_asks = room::Asked::default();
    let carves = poem_compiler::Carves::default();
    // The slot shapes of a pool at a context: laid once each, a fire's rows
    // moving none ([`crate::store::Shapes`]).
    type ShapesAt = std::collections::HashMap<u32, std::sync::Arc<crate::store::Shapes>>;
    let shapes_memo: std::sync::Mutex<ShapesAt> = std::sync::Mutex::default();
    let shapes_at = |context: u32| -> Result<std::sync::Arc<crate::store::Shapes>> {
        if let Some(shapes) = (shapes_memo.lock().ok()).and_then(|memo| memo.get(&context).cloned())
        {
            return Ok(shapes);
        }
        let shapes = std::sync::Arc::new(crate::store::Shapes::of(
            &boot.trace,
            pool_paging(
                (boot.page_size, context, boot.slots, 1),
                window,
                asked_tokens,
                boot.budget.max_lanes,
                engine.window_spare,
            )?,
            &budgets_at(&budget_at(asked_tokens), &voxels),
            boot.knobs.diagnostics.chunk_bytes,
            if boot.knobs.weight_pin() == super::WeightPin::UntabledExperts {
                &[]
            } else {
                boot.residency.cached_experts()
            },
            !boot.knobs.dense_weights(),
        )?);
        if let Ok(mut memo) = shapes_memo.lock() {
            memo.insert(context, shapes.clone());
        }
        Ok(shapes)
    };
    // What the load lays in the span beside the working set of a fire of
    // `budget`, `counted` of it counted there: the inputs as the load
    // reserves them, their pool's tables those of a pool of this room; the
    // bytes of that pool's chunks; and a fire's own rows, past what its
    // lanes' windows hold.
    type Beside = (u64, u64, u64);
    let staged_at = |budget: &Budget, plan: &CompiledModel, counted: u64| -> Result<Beside> {
        let paging = pool_paging(
            (boot.page_size, boot.context, boot.slots, 1),
            window,
            budget.max_tokens,
            budget.max_lanes,
            engine.window_spare,
        )?;
        let tables = crate::store::pool_tables(
            &boot.trace,
            &*shapes_at(boot.context)?,
            paging,
            budget.max_tokens,
            after_weights,
        )?;
        let staged = StagedOf::of(&boot.trace, plan);
        let inputs = Inputs::laid(staged.asks(
            budget,
            engine.fire_lanes_of(budget.max_lanes),
            paging,
            &facts,
            (device_info, toggles),
            boot.runahead,
            patch_seat(&boot.trace, boot.patches.as_ref()),
            tables,
            mask_allowance(&boot.knobs),
        ))?;
        let predicates = crate::store::rs::Predicate::reserve(
            budget.max_lanes,
            snapshots > 0,
            tables.ids_a_lane,
        )?;
        let units = device_info.num_sm;
        let arenas = crate::program::launch::Arenas::bytes_for(flight_of(units), units);
        Ok((
            staged_beside(inputs.bytes(), counted, predicates.bytes(), arenas),
            tables.chunk_bytes,
            tables.own_rows,
        ))
    };
    let lay = |tokens: u32,
               voxels: &Option<poem_compiler::VoxelLadder>,
               net: bool|
     -> std::result::Result<(u64, u32, u64, u64), String> {
        let budget = budget_at(tokens);
        let budgets = budgets_at(&budget, voxels);
        let compiled =
            poem_compiler::compile_axes_remembering(&boot.trace, &budgets, &profile, &carves)
                .map_err(|e| e.to_string())?;
        let arena = compiled.arena_bytes();
        let scratch = if net {
            net::voxel_scratch(&boot.trace, &compiled, &budgets, &packs)
        } else {
            voxel_scratch(
                &boot.trace,
                &compiled,
                &budgets,
                &packs,
                kernels_at(),
                snapshots,
                &stated_asks,
            )
        };
        let attention = crate::inputs::attention_workspace_bytes(
            &budget,
            engine.fire_lanes_of(budget.max_lanes),
            boot.page_size,
            &facts,
            &device_info,
            toggles,
            &crate::exports::schedule_streams(&boot.trace, &compiled),
        )
        .map_err(|e| e.to_string())?;
        let (staged, chunk, windowed) =
            staged_at(&budget, &compiled, attention).map_err(|e| e.to_string())?;
        let scores = crate::inputs::index_scores_bytes(&boot.trace, tokens, boot.context);
        let bytes = arena
            .saturating_add(scratch)
            .saturating_add(attention)
            .saturating_add(scores)
            .saturating_add(windowed);
        // What else a fire of the voxel fit's plans takes once the weights
        // are down and arming has fired them, counted alike in both plans:
        // the planes its dense gemms decode (bounded by their stated
        // formats), the readout's indices (eight bytes a lane and row), the
        // recurrences' extended run (`store::rs::extended_run_bytes`), and
        // the staged runs beside them ([`staged_beside`]: the inputs' slab
        // and the lane arenas, a few hundred MiB). The graph bodies are not
        // counted: both plans arm the same bodies, out of the same room.
        // The stated plan is sized beside them; the uniform plan keeps its
        // working set, and only what it is compared by drops by them. A
        // token load's tops count the staged runs alone.
        let extras = if derive_voxels {
            fit_extras(&boot.trace, &compiled, budget.max_lanes, tokens)
                .map_err(|e| e.to_string())?
                .saturating_add(staged)
        } else {
            staged
        };
        let seat = (voxels.as_ref()).map_or(0, |ladder| seat_bytes(&boot.trace, &compiled, ladder));
        // (and beside it what a guest that uses the longest clip seated holds: the
        // seat gives way to it)
        let seat = match derive_voxels {
            true => seat.saturating_add(
                guest_chunks(
                    &boot.trace,
                    (boot.context, boot.page_size),
                    &compiled,
                    chunk,
                )?
                .0 * chunk,
            ),
            false => seat,
        };
        // (and the map units it is backed in)
        let extras = if derive_voxels {
            let span = bytes.saturating_add(extras).saturating_add(seat);
            let units = map_units(boot.ordinal, after_weights).map_err(|e| e.to_string())?;
            extras
                .saturating_add(crate::store::span_backed(span, chunk, units).saturating_sub(span))
        } else {
            extras
        };
        let bytes = if net {
            bytes
        } else {
            bytes.saturating_add(extras)
        };
        let launches = u32::try_from(compiled.template().len()).unwrap_or(u32::MAX);
        if boot.knobs.diagnostics.arm_trace && derive_voxels {
            eprintln!(
                "[arm-trace] fit term at {tokens} tokens ({}, {} rows): arena {} MiB, scratch {} \
                 MiB, attention {} MiB, index scores {} MiB, windowed {} MiB, extras {} MiB, \
                 seat {} MiB",
                if net { "uniform" } else { "stated" },
                voxels.as_ref().map_or(0, |ladder| ladder.max_voxels),
                arena >> 20,
                scratch >> 20,
                attention >> 20,
                scores >> 20,
                windowed >> 20,
                extras >> 20,
                seat >> 20,
            );
        }
        Ok((bytes, launches, seat, extras))
    };
    type Laid = std::result::Result<(u64, u32, u64, u64), String>;
    let laid_memo: std::sync::Mutex<std::collections::HashMap<LaidKey, Laid>> =
        std::sync::Mutex::default();
    let laid_by = |tokens: u32, voxels: &Option<poem_compiler::VoxelLadder>, net: bool| -> Laid {
        let key = LaidKey::of(
            tokens,
            voxels,
            net,
            anchor_run.load(std::sync::atomic::Ordering::Relaxed),
        );
        if let Some(laid) = laid_memo
            .lock()
            .ok()
            .and_then(|memo| memo.get(&key).cloned())
        {
            return laid;
        }
        let laid = lay(tokens, voxels, net);
        // (counted as past every room, so said)
        if let Err(why) = &laid {
            tracing::warn!("a fire of {tokens} rows is no candidate, whatever room it has: {why}");
        }
        if let Ok(mut memo) = laid_memo.lock() {
            memo.insert(key, laid.clone());
        }
        laid
    };
    let laid =
        |tokens: u32, voxels: &Option<poem_compiler::VoxelLadder>| laid_by(tokens, voxels, false);
    let working = |tokens: u32, voxels: &Option<poem_compiler::VoxelLadder>| -> u64 {
        laid(tokens, voxels).map_or(u64::MAX, |(bytes, ..)| bytes)
    };
    // The voxel inputs' rows a fire of `tokens` at `voxels` lays.
    let seat_of = |tokens: u32, voxels: &Option<poem_compiler::VoxelLadder>| -> u64 {
        laid(tokens, voxels).map_or(u64::MAX, |(_, _, seat, _)| seat)
    };
    let net_working = |tokens: u32, voxels: &Option<poem_compiler::VoxelLadder>| -> u64 {
        laid_by(tokens, voxels, true).map_or(u64::MAX, |(bytes, ..)| bytes)
    };
    // The fire top, the ruling's (`crate::top`, `engine::load::fire_top`):
    // of every bucket of the asked lattice (to the context), each spanning
    // its fire's working set and needing one sequence beside it, over the
    // room the card has after the weight tier. The bodies are priced when
    // they arm, ahead of the cache rows' fill (`store::holds`), and a card
    // that holds none of them past the rung is refused there by name.
    // (`net`: the uniform fit's top, beside the scratch it counts)
    // A derived rung fits each class reading voxels to its own cost: its
    // values carve at rows of its own (`VoxelLadder::class_rows`, its widest
    // voxel value's), so a class whose rows cost little (a VAE's decode, a
    // few channels a pixel) is not held to the rows of one whose rows cost
    // much (a diffusion transformer's), nor that one sized to the other's.
    // Each is seated for what its program states a fire of it reads
    // (`poem_exec::feeds::voxel_needs`: the patches the fire's tokens are,
    // the rows its voxel input states, or what a class it reads from or
    // feeds needs), grown; one that states nothing is fitted from what they
    // leave, its floor a voxel a clip, grown ([`clip_floor`]).
    // (and the length each pass its program reads whole states, where it
    // states one: a picture's texts)
    // (and the bytes the staged inputs' seats take a row and a lane)
    // (and the token classes firing a pass whole, [`whole_passes`])
    // (and the text a picture's denoiser reads beside its patches,
    // [`denoiser_text`])
    type ClassesAt = (
        Vec<VoxelClass>,
        u32,
        Vec<Option<u32>>,
        (u64, u64),
        Vec<WholePass>,
        Option<Option<u32>>,
        Vec<u32>,
    );
    let classes_compiled = |tokens: u32| -> Result<ClassesAt> {
        Ok(match voxels.as_ref() {
            Some(ladder) if derive_voxels => {
                let budgets = budgets_at(&budget_at(tokens), &voxels);
                let plan = poem_compiler::compile_axes_remembering(
                    &boot.trace,
                    &budgets,
                    &profile,
                    &carves,
                )?;
                let needs = poem_exec::feeds::voxel_needs(&boot.trace, &plan);
                let classes = poem_exec::feeds::lane_classes(&boot.trace, &plan, &[]);
                let uncut = uncut_tokens(&classes, boot.context);
                let lengths: Vec<Option<u32>> = (classes.classes.iter())
                    .filter(|class| class.voxel_rows.is_none() && class.whole)
                    .map(|class| class.length().map(|rows| rows.min(boot.context)))
                    .collect();
                let fitted = classes
                    .classes
                    .iter()
                    .enumerate()
                    .filter(|(_, class)| class.voxel_rows.is_some())
                    .map(|(class, _)| {
                        let (n, d) = plan.voxel_growth.get(class).copied().unwrap_or((1, 1));
                        let stated = needs.iter().find(|need| need.class == class);
                        let need = stated.and_then(|need| need.need);
                        VoxelClass {
                            class,
                            growth: (n, d),
                            floor: clip_floor(ladder.max_clips, (n, d), need.is_some()),
                            need,
                            input: stated.map_or_else(String::new, |need| need.input.clone()),
                            read: stated.map_or_else(Vec::new, |need| {
                                need.read.iter().map(|&id| id as usize).collect()
                            }),
                            readings: poem_exec::feeds::readings_of(
                                &boot.trace.facts,
                                &classes.classes[class].words,
                            ),
                        }
                    })
                    .collect::<Vec<VoxelClass>>();
                let seats = Feeds::of(&boot.trace, &plan).seats();
                let staged = seats.iter().fold((0u64, 0u64), |(rows, lanes), seat| {
                    if seat.per_lane() {
                        (rows, lanes + seat.row_bytes())
                    } else {
                        (rows + seat.row_bytes(), lanes)
                    }
                });
                let silent = whole_passes(&boot.trace, &plan, &classes);
                let text = denoiser_text(&boot.trace, &plan, &classes);
                let bounds = class_bounds(&boot.trace, (&plan, &budgets), &classes, &packs);
                (fitted, uncut, lengths, staged, silent, text, bounds)
            }
            _ => (
                Vec::new(),
                0,
                Vec::new(),
                (0, 0),
                Vec::new(),
                None,
                Vec::new(),
            ),
        })
    };
    // (each top's classes compiled once: a fit asks them at a top again
    // at each run it weighs, and nothing but the top makes them)
    let classes_memo: std::sync::Mutex<std::collections::HashMap<u32, ClassesAt>> =
        std::sync::Mutex::default();
    let classes_at = |tokens: u32| -> Result<ClassesAt> {
        if let Some(at) = (classes_memo.lock().ok()).and_then(|memo| memo.get(&tokens).cloned()) {
            return Ok(at);
        }
        let at = classes_compiled(tokens)?;
        if let Ok(mut memo) = classes_memo.lock() {
            memo.insert(tokens, at.clone());
        }
        Ok(at)
    };
    let texts = |lengths: &[Option<u32>]| -> Option<Vec<u32>> {
        (!lengths.is_empty()).then(|| {
            (lengths.iter())
                .map(|length| length.unwrap_or(boot.context))
                .collect()
        })
    };
    // The floor a load holds the room for where it can: what the default
    // size of each input stating one (`GuestInput::default`, a tiled
    // input's one tile) takes, as one uniform rung of rows `R` at least
    // each class reading one carries it at, and the token rows its patches
    // and the text riding beside them take. Each reading's own: the rows
    // are the most any class takes, not the sum. `None` where no input
    // states a default, or the load derives no voxels. Priced only where
    // the fits laid without it do not seat the default (`price_floor`): a
    // floor the room holds anyway costs the load nothing.
    // (a plan fitted again takes less than the one whose pool came short:
    // of its voxel rows, where its top gives nothing back)
    let under = |room: u64| again.map_or(room, |again| room.min(again.most));
    let default_fire = boot.trace.facts.default_fire;
    let states_floor = derive_voxels
        && boot
            .trace
            .inputs
            .iter()
            .any(|input| input.default.is_some());
    // (a group of ranks prices it from the first pass: a rank laying its fits
    // again where another does not would leave the group's agreement on the
    // top, a collective, waiting)
    let price_floor =
        std::cell::Cell::new(states_floor && (boot.world.size > 1 || boot.expert.size > 1));
    // (the floor's rows and patches a lane, its rungs' bounds, and the
    // classes it was read of: read once, at the first pass that prices it)
    type DefaultFloor = (u32, u32, Vec<u32>, Vec<VoxelClass>);
    let floor_of: std::cell::OnceCell<Option<DefaultFloor>> = std::cell::OnceCell::new();
    let default_floor = || -> Option<&DefaultFloor> {
        if !states_floor || !price_floor.get() {
            return None;
        }
        floor_of
            .get_or_init(|| {
                let (classes, _, lengths, _, passes, text, bounds) =
                    classes_at(asked_tokens).ok()?;
                let (mut rows, mut patches) = (0u64, 0u64);
                for class in &classes {
                    for input in (class.read.iter()).filter_map(|&id| boot.trace.inputs.get(id)) {
                        let Some(default) = input.default else {
                            continue;
                        };
                        let default = u64::from(match input.rows {
                            Some(poem_ir::RowCount::Tiled { tile, .. }) => default.min(tile),
                            _ => default,
                        });
                        let (n, d) = class.growth;
                        rows = rows.max((default * u64::from(n)).div_ceil(u64::from(d.max(1))));
                        if let Some(poem_exec::feeds::VoxelNeed::PerToken(n, d)) = class.need {
                            patches =
                                patches.max((default * u64::from(d)).div_ceil(u64::from(n.max(1))));
                        }
                    }
                }
                let text = match patches {
                    0 => 0,
                    _ => beside_patches(
                        lane_text(texts(&lengths).as_deref(), &passes, text, boot.context),
                        default_fire,
                    ),
                };
                Some((
                    u32::try_from(rows).unwrap_or(u32::MAX),
                    u32::try_from(patches + text).unwrap_or(u32::MAX),
                    bounds,
                    classes,
                ))
            })
            .as_ref()
    };
    // A voxel load whose tokens a fire may cut (one keeping a kv or state
    // cache, its prompt fired over as many fires as it takes) gains little
    // from a top past what its lanes prefill together, and every row of it
    // costs the arena, the scratch and twice the recurrences' replay. Its
    // stated plan takes the top a token load of the same profile and model
    // gets (the profile's fire top, else the estimate) where that already
    // holds every voxel class's lane whole as its program states it, the
    // pass no fire cuts beside them, and no voxel input is seated from what
    // the top or the room leaves: such an input's seat is
    // the top's, and a narrower top seats less of it. Every other load, and
    // one keeping no cache (each request fired whole), keeps the widest
    // rung the room holds, as the uniform plan does.
    // What the smallest body of each class takes, of a load that records any:
    // the nodes each class runs, a launch each.
    let bodies_memo = std::sync::OnceLock::new();
    let bodies_floor = || -> u64 {
        *bodies_memo.get_or_init(|| {
            if !boot.knobs.modes().1.bodies() {
                return 0;
            }
            let least = budget_at(TOKENS_FLOOR.min(asked_tokens));
            poem_compiler::compile_axes_remembering(
                &boot.trace,
                &budgets_at(&least, &voxels),
                &profile,
                &carves,
            )
            .map_or(0, |plan| least_bodies(&plan))
        })
    };
    let top_of = |net: bool,
                  cut: bool|
     -> Result<(u32, Option<crate::top::Weighed>, u64, u64, String)> {
        let (mut after_weights, mut banks, mut room_line) =
            (after_weights, banks, room_line.clone());
        // (the uniform fit's lines said under its span, apart from the stated fit's)
        let _net = net.then(|| tracing::info_span!("uniform").entered());
        let weighed;
        let tokens = {
            let paging = Paging::of(boot.page_size, boot.context, boot.slots, 1)?;
            let mut candidates = Vec::new();
            // Each rung's plan compiles apart from every other's: a lattice to
            // a long context is dozens of them, laid side by side.
            let asked_rungs = budget_at(asked_tokens).buckets;
            let plans = side_by_side(&asked_rungs, |&rung| {
                laid_by(rung, &voxels, net).map(|(bytes, launches, ..)| (bytes, launches))
            });
            // (and each rung's lay at the default size's floor, side by side as
            // its plans are: [`default_floor`])
            let default_floor = default_floor();
            let floor_at = default_floor.and_then(|(rows, _, bounds, classes)| {
                let ladder = voxels.as_ref()?;
                Some(bounded(ladder.clone().at(*rows), bounds, classes))
            });
            let floor_lays = match &floor_at {
                Some(at) => {
                    let at = Some(at.clone());
                    side_by_side(&asked_rungs, |&rung| laid_by(rung, &at, net).ok())
                }
                None => Vec::new(),
            };
            // (each rung priced with the default size's floor beside it too,
            // its rows seated and the arena its rows take past the span the
            // plan holds already: `None` where the rung's tokens hold no
            // default picture with its text, or its plan does not compile)
            let mut floored = Vec::new();
            for (at, (rung, plan)) in asked_rungs.into_iter().zip(plans).enumerate() {
                let plan = plan.map_err(|why| crate::top::no_plan(&why));
                let sequence =
                    crate::store::least_sequence_bytes(&boot.trace, paging.windowed(window, rung))?;
                let held = default_floor.and_then(|(_, tokens, ..)| {
                    let (span, _) = plan.ok().filter(|_| rung >= *tokens)?;
                    let (bytes, _, seat, _) = floor_lays.get(at).cloned().flatten()?;
                    Some(
                        sequence
                            .saturating_add(seat)
                            .saturating_add(bytes.saturating_sub(span)),
                    )
                });
                floored.push(held.map(|beside| crate::top::Candidate {
                    tokens: rung,
                    plan,
                    beside,
                }));
                candidates.push(crate::top::Candidate {
                    tokens: rung,
                    plan,
                    beside: sequence,
                });
            }
            // A rung is a candidate where it holds the default size's floor
            // beside it; where none does, every rung is, priced without it,
            // and the load says so (a load that holds no floor is served
            // what its room holds, not refused).
            // (whether the rungs are priced with it: the banks' line says so)
            let mut floor_priced = false;
            if default_floor.is_some() {
                let floored: Vec<crate::top::Candidate> = floored.into_iter().flatten().collect();
                let holds = |candidates: &[crate::top::Candidate], live: u64| {
                    candidates.iter().any(|candidate| {
                        candidate
                            .plan
                            .is_ok_and(|(span, _)| span.saturating_add(candidate.beside) <= live)
                    })
                };
                if holds(&floored, after_weights + banks) {
                    candidates = floored;
                    floor_priced = true;
                } else {
                    tracing::warn!(
                        "no rung of the {} fit holds this program's default size beside it: its \
                         rungs are priced without it, and a request naming no size is drawn at \
                         the largest size the room seats",
                        if net { "uniform" } else { "stated" }
                    );
                }
            }
            // (and the smallest body of each class: a top that leaves them no
            // room saves a long prompt fires, and costs every fire its body.
            // Where no rung leaves it, they are priced without)
            let bodies = bodies_floor();
            if bodies > 0 {
                let beside: Vec<crate::top::Candidate> = (candidates.iter())
                    .map(|candidate| crate::top::Candidate {
                        beside: candidate.beside.saturating_add(bodies),
                        ..*candidate
                    })
                    .collect();
                if beside.iter().any(|candidate| {
                    (candidate.plan).is_ok_and(|(span, _)| {
                        span.saturating_add(candidate.beside) <= after_weights
                    })
                }) {
                    candidates = beside;
                }
            }
            // Banks held beside the fires that leave no rung room for one
            // sequence are streamed instead: the fires are sized in the room
            // as it is, and the banks take what the pool has past them.
            let fits = |live: u64| {
                candidates.iter().any(|candidate| {
                    candidate
                        .plan
                        .is_ok_and(|(span, _)| span.saturating_add(candidate.beside) <= live)
                })
            };
            let streams = !boot.knobs.weights_stay;
            if banks > 0 && streams && !fits(after_weights) && fits(after_weights + banks) {
                tracing::info!(
                    "the weight cache streams its weights ({} MiB): held beside the fires, \
                 they would leave no rung room for one sequence{}",
                    banks >> 20,
                    if floor_priced {
                        " and the default size's floor"
                    } else {
                        ""
                    }
                );
                after_weights += banks;
                banks = 0;
                room_line = room_line.replace(&banks_said, "");
            }
            // The lanes one fire carries (`Shell::fire_lanes`): the runtime
            // fires a wider wave as fires of this many, and a rung's check fire
            // (`RungFacts::check_fire`) lays its rows over them.
            let fire_lanes = engine.fire_lanes_of(boot.budget.max_lanes);
            let rungs = crate::top::rung_facts(
                &candidates,
                boot.budget.max_lanes,
                fire_lanes,
                after_weights,
                |rows| rows,
            );
            let counts = crate::top::counts(&boot.trace)?;
            // A card on which no rung fits beside one sequence is refused by
            // name, with the room it had: too small for this load as stated.
            let refused = |fault| match fault {
                Fault::Card(why) => Fault::Card(format!(
                    "{room_line}; one sequence at {} tokens takes {} MiB beside a fire: {why}",
                    boot.context,
                    candidates.first().map_or(0, |c| c.beside) >> 20,
                )),
                fault => fault,
            };
            let choice = crate::top::choose(
                &rungs,
                after_weights,
                prompt_rows,
                &chip.rates(),
                crate::top::shape(&chip)?,
                device.name(),
                &counts,
            );
            // (the stated plan of a load whose tokens a fire may
            // cut takes its top as a token load does, where it holds
            // its lanes whole: [`takes_token_top`])
            let stated_top = if cut {
                (engine.fire_rows > 0).then_some(engine.fire_rows)
            } else {
                stated_top
            };
            let top_tokens = if let Some(asked) = stated_top {
                let top = crate::top::stated(&rungs, asked).map_err(refused)?;
                if voxel_floor && !cut {
                    tracing::info!(
                        "top rung {top}: a voxel load fires a clip's patches in one pass, so the \
                     profile's fire top of {} rows (`engine.fire_rows`) is its floor; the \
                     widest rung the room holds up to {asked}; the estimate is not weighed",
                        engine.fire_rows
                    );
                } else {
                    tracing::info!(
                        "top rung {top}: the device's profile states a fire top of {asked} rows \
                     (`engine.fire_rows`); the estimate is not weighed"
                    );
                }
                weighed = choice.ok().map(|(_, estimate)| crate::top::Weighed {
                    rungs: rungs.clone(),
                    estimate,
                    live: after_weights,
                    fire_top: top,
                });
                top
            } else {
                match choice {
                    // A load that skips measuring (`[engine] measure = false`), or
                    // whose measuring failed (`crate::rates::ensure`), on a
                    // card whose layers state no rate this model is weighed by: its
                    // fire top is the widest rung that leaves one working set
                    // beside its span, its recurrences' extended run and its
                    // readout's indices (a derived voxel plan's span counts
                    // these); said by name.
                    Err(engine::load::Refused::NoRates { key, .. })
                        if boot.knobs.measuring == engine::rates::Measuring::Skip =>
                    {
                        let lanes = boot.budget.max_lanes;
                        let laid = crate::top::beside_all(&candidates, |tokens| {
                            if derive_voxels {
                                return Ok(0);
                            }
                            let run = crate::store::rs::extended_run_bytes(&boot.trace, tokens)?;
                            Ok(run.saturating_add(readout_indices(lanes.min(tokens), tokens)))
                        })?;
                        let laid = crate::top::rung_facts(
                            &laid,
                            lanes,
                            fire_lanes,
                            after_weights,
                            |rows| rows,
                        );
                        let rung = crate::top::widest_of(&laid).map_err(refused)?;
                        tracing::info!(
                            "skipped: the roofline `[rates] {key}` (nothing measured, no layer \
                         states it): the fire top is {rung}, the widest rung that leaves one \
                         working set"
                        );
                        weighed = None;
                        rung
                    }
                    Err(why) => return Err(refused(Fault::Card(why.to_string()))),
                    Ok((top, estimate)) => {
                        // Which pricing the estimate gave the dense matmuls, said
                        // once: the waves of the kernels hipBLASLt states, or the
                        // measured curve as timed and why its solutions went unread.
                        #[cfg(feature = "rocm")]
                        tracing::info!(
                            "the matmuls weighed by {}",
                            crate::kernels_cuda::hip::lt_kernel::pricing()
                        );
                        tracing::info!(
                            "{}",
                            engine::load::line_of(
                                &top,
                                top.tokens,
                                top.span_bytes,
                                after_weights,
                                chip.tuned()
                            )
                        );
                        weighed = Some(crate::top::Weighed {
                            rungs: rungs.clone(),
                            estimate,
                            live: after_weights,
                            fire_top: top.tokens,
                        });
                        top.tokens
                    }
                }
            };
            let facts = &boot.trace.facts;
            let held = engine::load::holding(&rungs, top_tokens, facts)
                .map_err(|why| refused(Fault::Card(why)))?;
            if held != top_tokens {
                tracing::info!(
                    "top rung {held}, not {top_tokens}: the model runs {} rows in one fire",
                    facts.picture_rows.max(facts.fire_rows).unwrap_or(0)
                );
            }
            let top_tokens = held;
            let widest = crate::top::widest(&rungs).unwrap_or(top_tokens);
            match boot.knobs.every_rung {
                None => top_tokens,
                // Past the top (`engine::load::check::laid_top`), so a top set
                // too low shows in the check.
                Some(super::EveryRung::PastTop) => {
                    let lattice: Vec<u32> = rungs.iter().map(|r| r.tokens).collect();
                    engine::load::check::laid_top(&lattice, top_tokens).min(widest)
                }
                Some(super::EveryRung::To(_)) => widest,
            }
        };
        Ok((tokens, weighed, after_weights, banks, room_line))
    };
    // Every rank of a tensor-parallel group fires one sequence of steps over
    // one lattice: ranks that each measured their own device can choose
    // different tops, so all take the least.
    let agree = |tokens: u32| -> Result<u32> {
        // SAFETY: the boot's communicator is held by the engine for the life
        // of the shell it loads.
        match unsafe { boot.comm.as_ref() }.and_then(crate::comm::Comm::quiet) {
            Some(quiet) => {
                let agreed = quiet.least(tokens)?;
                if agreed != tokens {
                    tracing::info!(
                        "the group's ranks agree on a fire top of {agreed}: this rank's own was \
                         {tokens}"
                    );
                }
                Ok(agreed)
            }
            None => Ok(tokens),
        }
    };
    // The uniform fit ([`net`]): its top beside the scratch it counts and
    // every voxel class at the one rung of rows `R` that fits beside it. A load whose stated fit serves less
    // on anything a request can be refused on, or refuses, is served this.
    // (the tops weigh their fires on the card, so they are weighed in turn;
    // the fits below are the host's alone, side by side: [`beside`])
    let tried = (derive_voxels && !boot.trace.caches.is_empty()).then(|| top_of(false, true));
    let cut = {
        match &tried {
            Some(Ok((tokens, ..))) => {
                let tokens = *tokens;
                let (classes, uncut, stated_lengths, _, passes, text, _) =
                    classes_at(asked_tokens)?;
                let riding = beside_patches(
                    lane_text(
                        texts(&stated_lengths).as_deref(),
                        &passes,
                        text,
                        boot.context,
                    ),
                    default_fire,
                );
                let patches = lane_tokens(&classes, &boot.trace.inputs, LANE_SCALE);
                let floor =
                    seats_floor(asked_tokens, boot.budget.max_lanes, uncut, patches, riding).max(
                        whole_rows(&boot.trace.facts, &passes, patches, asked_tokens),
                    );
                let takes = takes_token_top(tokens, floor, &boot.trace.inputs);
                if takes {
                    tracing::info!(
                        "top rung {tokens}: the token rule's, as this load's tokens a fire may \
                         cut: it holds the {floor} rows no fire of it cuts (a lane of its \
                         picture or clip with its text, a row a lane, the pass no fire cuts)"
                    );
                } else {
                    tracing::info!(
                        "top rung: not the token rule's {tokens}, as this load's tokens a fire \
                         may cut: it holds less than the {floor} rows no fire of it cuts, or a \
                         voxel input is seated from what the top leaves; the widest rung the \
                         room holds is taken"
                    );
                }
                takes
            }
            // (no rung at or under the token rule's top holds, as where every
            // rung holding the default size's floor is wider: said, the
            // widest rung the room holds taken)
            Some(Err(why)) => {
                tracing::info!(
                    "top rung: not the token rule's, as this load's tokens a fire may cut: no rung \
                     at or under its top holds ({why}); the widest rung the room holds is taken"
                );
                false
            }
            None => false,
        }
    };
    // A stated size the stated plan would lose at the full run (it refuses the
    // card) is kept, where it can be, at the widest narrower run that holds
    // it, no narrower than the least (`gemm::ANCHOR_WORKING_BYTES`).
    let at_run = |mut own_top: Result<_>, cut: bool| {
        anchor_run.store(most_run, std::sync::atomic::Ordering::Relaxed);
        if derive_voxels {
            let least = crate::kernels_cuda::linear::gemm::ANCHOR_WORKING_BYTES;
            let mut run = most_run;
            while matches!(own_top, Err(Fault::Card(_))) && run > least {
                run = (run / 2).max(least);
                anchor_run.store(run, std::sync::atomic::Ordering::Relaxed);
                own_top = top_of(false, cut);
            }
            match &own_top {
                Ok(_) if run < most_run => tracing::info!(
                    "the unfused products are laid in runs of {} MiB a stream, not {} MiB: the \
                     stated fit refuses the card at any wider run",
                    run >> 20,
                    most_run >> 20,
                ),
                Ok(_) => {}
                Err(_) => anchor_run.store(most_run, std::sync::atomic::Ordering::Relaxed),
            }
        }
        own_top
    };
    // (each pass of the fits timed from its first lay: [`Passes`])
    let mut laid_at = std::time::Instant::now();
    let net_top_of = || derive_voxels.then(|| top_of(true, false));
    let net_top = net_top_of();
    let mut own_top = at_run(
        match tried {
            Some(top) if cut => top,
            _ => top_of(false, false),
        },
        cut,
    );
    let mut passes = Passes::new(cut, price_floor.get());
    let mut cut = cut;
    let agreed = |net_top: Option<Result<_>>| -> Result<_> {
        Ok(match net_top {
            Some(top) => {
                let (tokens, weighed, after_weights, banks, room_line) = top?;
                Some((agree(tokens)?, weighed, after_weights, banks, room_line))
            }
            None => None,
        })
    };
    let mut net_top = agreed(net_top)?;
    // The token rule's top is a candidate, not a decision: where the stated
    // fit at it is not taken (the uniform fit serves more, or it refuses
    // the card), the stated fit at the widest rung the room holds is fitted
    // and compared as a load keeping no cache is; only that losing serves
    // the uniform fit.
    // (the stated fit at the token rule's top missing its default size, while
    // the widest rung is fitted, and the floor priced where the fits laid
    // without it do not seat it: [`Passes`])
    let (tokens, voxels, slots, seated, net_taken, text, weighed, banks, clip) = loop {
        let pass = (|| -> Result<Pass<_>> {
            // (the stated fit refusing where the uniform fit fits: why, said with it)
            let mut refused_own: Option<String> = None;
            let (tokens, weighed, after_weights, banks, room_line) = match (own_top, &net_top) {
                (Ok(top), _) => top,
                (Err(Fault::Card(why)), Some(net)) => {
                    refused_own = Some(why);
                    net.clone()
                }
                (Err(fault), _) => return Err(fault),
            };
            // One working set as the pool counts it ([`Pools::working_set`]): its
            // whole chunks, backed in the map units the state pool's range takes,
            // at a fit's top and rows ([`crate::store::least_sequence_backed`]).
            // A fit is a candidate where the server starts on it ([`net::seats`]).
            let units = map_units(boot.ordinal, after_weights)?;
            let unit = units.1;
            let one_set_at = |tokens: u32, context: u32| {
                // (as the pool lays it: its windowed rows read through their
                // window, a fire of the top's rows past it, the lanes seated)
                let paging = pool_paging(
                    (boot.page_size, context, boot.slots, 1),
                    window,
                    tokens,
                    boot.budget.max_lanes,
                    engine.window_spare,
                )?;
                crate::store::least_sequence_backed(
                    &boot.trace,
                    &*shapes_at(context)?,
                    paging,
                    units,
                    after_weights,
                    default_fire
                        .and_then(|fire| fire.decode)
                        .filter(|_| claims_decode),
                )
            };
            // The derived voxel rung's room is still the configured share of the
            // card past the weights (`engine.working_set_percent`), less one
            // sequence's cache: what the pool takes of it to start, its chunks
            // whole, so a fit filling this room leaves a server that starts.
            // (a picture's lane short of its whole grows a fit's room from it,
            // from the cache, by what it misses; see the split)
            let kept_at = |tokens: u32| -> Result<u64> {
                let paging = Paging::of(boot.page_size, boot.context, boot.slots, 1)?.held(window);
                let rows = crate::store::least_sequence_bytes(&boot.trace, paging)?;
                Ok(one_set_at(tokens, boot.context)?.bytes.max(rows))
            };
            let kept = kept_at(tokens)?;
            let configured_room = |after_weights: u64| {
                under(crate::store::voxel_room(
                    after_weights,
                    engine.working_set_percent,
                    kept,
                ))
            };
            // One sequence of `tokens`' cache, and a picture's prompts: its texts'
            // sequences summed (none where it reads no text whole), each at its
            // stated length, else the served context, past which no text encoder's
            // sequence runs (`texts`).
            let sequence = |tokens: u32| -> Result<u64> {
                let paging = Paging::of(boot.page_size, tokens, boot.slots, 1)?.held(window);
                crate::store::least_sequence_bytes(&boot.trace, paging)
            };
            let picture_of = |lengths: Option<&[u32]>| -> Result<Option<u64>> {
                lengths
                    .map(|lengths| lengths.iter().map(|&length| sequence(length)).sum())
                    .transpose()
            };
            // (the text the stated fit's whole lane rides at, once it is fitted)
            let own_riding = std::sync::atomic::AtomicU64::new(0);
            // (what the whole of a clip lacks of the room it is fitted in, and
            // what the least of it served needs beside one sequence: [`Clips`])
            let clip_lacks = std::sync::atomic::AtomicU64::new(0);
            let clip_needs = std::sync::atomic::AtomicU64::new(0);
            let own_fit = |after_weights: u64| -> Result<(
                u32,
                Option<poem_compiler::VoxelLadder>,
                Vec<VoxelClass>,
                Vec<_>,
            )> {
                if let Some(why) = &refused_own {
                    return Err(Fault::Card(why.clone()));
                }
                // (each fit starts from the configured share, whatever a fit at
                // another run grew it to: the room a run is given is its own)
                let configured_room = configured_room(after_weights);
                let voxel_room = std::sync::atomic::AtomicU64::new(configured_room);
                let voxels_room = || voxel_room.load(std::sync::atomic::Ordering::Relaxed);
                let (fitted_classes, uncut, stated_lengths, staged, passes, text, bounds) =
                    classes_at(tokens)?;
                let lengths = texts(&stated_lengths);
                // The uniform seat (`uniform_seat`): every class at the one rung of rows they
                // all fit together beside the asked top. It ranks right after the hard
                // floor: each class is held to it, a stated one to its need where that
                // is less, before any share or wider top takes the room, so nothing a
                // load served before the classes' own fits is lost through any class.
                let fitted_classes = match voxels.as_ref() {
                    Some(ladder) if derive_voxels && !fitted_classes.is_empty() => {
                        let seat = uniform_seat(voxels_room(), ladder, |at| {
                            let at = Some(at.clone());
                            working(tokens, &at).saturating_add(seat_of(tokens, &at))
                        });
                        tracing::info!(
                            "voxel fit: each class holds at least {seat} rows (its need where less), the \
                 rung every class fits at together beside the {tokens}-token top"
                        );
                        held_to(&fitted_classes, seat, tokens, &bounds)
                    }
                    _ => fitted_classes,
                };
                // A class's rows at the fire top `tokens`: what one lane of it needs,
                // grown, where it states a need; else its floor. A lane's is what every
                // class is seated for before any grows: a fire of more lanes than its
                // rows hold is one of fewer lanes, more fires. Past it a class grows to
                // what a fire of every lane (`clips`) needs, as the room holds.
                let clips = voxels.as_ref().map_or(1, |ladder| ladder.max_clips);
                let rows_of = |classes: &[VoxelClass], tokens: u32| -> Vec<u32> {
                    let count = classes.iter().map(|c| c.class + 1).max().unwrap_or(0);
                    let mut rows = vec![0; count];
                    for c in classes {
                        rows[c.class] = (c.rows_needed(tokens, 1).unwrap_or(c.floor))
                            .min(bound(&bounds, c.class));
                    }
                    rows
                };
                // A class whose need is a lane's own (a picture's or a clip's,
                // `VoxelNeed::PerLane`) is seated at one share `k / LANE_SCALE` of what
                // its program states, every such class at the same one (one picture,
                // one clip: each reads of the same one), and the token top with it: a
                // lane of that share is the tokens of each class attending its patches
                // (`VoxelNeed::PerToken`) over the input of that name, so the share is
                // the widest whose own lane's tokens and its classes fit the room
                // together, and the top the widest rung beside it. A class reading a
                // tiled input (`VoxelNeed::Tiled`, a VAE read a tile a fire) is seated
                // for a tile in that fit, whatever the share, and the top is then the
                // rung a lane of the share needs, not wider: what the room leaves
                // beside them seats one fire of it, so a lane within that is read in one
                // fire, as untiled, and one past it a tile a fire. Where the program
                // bounds no lane's tokens (no input a token class reads states its
                // most: a denoiser of a clip of any size), the top is the widest
                // rung, as untiled, and a tiled class is seated as an untiled one.
                let per_lane = fitted_classes.iter().any(|c| {
                    matches!(
                        c.need,
                        Some(
                            poem_exec::feeds::VoxelNeed::PerLane(..)
                                | poem_exec::feeds::VoxelNeed::Tiled { .. }
                        )
                    )
                });
                let tiled = (fitted_classes.iter())
                    .any(|c| matches!(c.need, Some(poem_exec::feeds::VoxelNeed::Tiled { .. })));
                // (`kept`: the inputs seated whole whatever the share, [`kept_whole`])
                let seated_with = |kept: &[usize], k: u64, fire: u64| -> Vec<VoxelClass> {
                    (fitted_classes.iter())
                        .map(|c| {
                            if !c.read.is_empty() && c.read.iter().all(|id| kept.contains(id)) {
                                c.clone()
                            } else {
                                c.lane_scaled(k, fire, LANE_SCALE, u64::from(uncut))
                            }
                        })
                        .collect()
                };
                let seated_at = |k: u64, fire: u64| seated_with(&[], k, fire);
                // (a text stating no length rides at the context, else at what the
                // top leaves of it beside a whole lane's patches: [`riding_beside`]; a
                // text its denoiser reads beside its patches as well, [`lane_text`])
                let unstated = ((stated_lengths.iter()).any(Option::is_none)
                    && !(passes.iter()).any(|pass| pass.rows && pass.stated.is_some()))
                    || text == Some(None);
                let riding = std::sync::atomic::AtomicU64::new(beside_patches(
                    lane_text(lengths.as_deref(), &passes, text, boot.context),
                    default_fire,
                ));
                let patches_of = |k: u64| lane_tokens(&fitted_classes, &boot.trace.inputs, k);
                let lane_tokens = |k: u64| match patches_of(k) {
                    0 => 0,
                    patches => patches + riding.load(std::sync::atomic::Ordering::Relaxed),
                };
                let voxel_bytes =
                    |tokens: u32, ladder: &poem_compiler::VoxelLadder, rows: &[u32]| {
                        let at = Some(ladder.clone().with_class_rows(rows.to_vec()));
                        working(tokens, &at).saturating_add(seat_of(tokens, &at))
                    };
                // The most rows `class` holds beside a fire of `tokens`, every other
                // class at what it needs (or its floor); 0 where the room holds not
                // even its own.
                let fit_class = |classes: &[VoxelClass],
                                 tokens: u32,
                                 ladder: &poem_compiler::VoxelLadder,
                                 class: &VoxelClass| {
                    let floors = rows_of(classes, tokens);
                    let least = floors[class.class];
                    let rows_with = |rows: u32| {
                        let mut at = floors.clone();
                        at[class.class] = rows;
                        at
                    };
                    let fitted = poem_compiler::voxels_within(voxels_room(), least, |rows| {
                        voxel_bytes(tokens, ladder, &rows_with(rows))
                    });
                    let exhausted = fitted <= least
                        && voxel_bytes(tokens, ladder, &rows_with(fitted)) > voxels_room();
                    if exhausted { 0 } else { fitted }
                };
                // Where the program bounds no lane's tokens, the top is what bounds a
                // lane, and a tiled class is seated as an untiled one is, one fire of
                // it a lane's share: a lane past that is read a tile a fire.
                let bounded = lane_tokens(LANE_SCALE) > 0;
                let tiled = tiled && bounded;
                let at_share = |k: u64| seated_at(k, if tiled { 0 } else { k });
                // The token top splits the room with the voxel classes in one fit: it
                // is the widest rung whose fire leaves every class what it needs at it,
                // all together; a card that holds that at no rung is refused by name.
                let split = match voxels.as_ref() {
                    Some(ladder)
                        if derive_voxels && fitted_classes.iter().any(|c| c.need.is_some()) =>
                    {
                        // The top never trades its hard floor ([`fire_floor`]): a row
                        // for each lane the load admits, and the widest token pass no
                        // fire cuts ([`uncut_tokens`]); a narrower one would refuse what
                        // the load served before the voxels' share.
                        let least = fire_floor(tokens, boot.budget.max_lanes, uncut);
                        tracing::info!(
                            "the fire top holds at least {least} tokens: a row for each of its {} lanes, \
                 and the {uncut}-token pass no fire cuts (a token pass its program states whole, \
                 up to its context or position table)",
                            boot.budget.max_lanes,
                        );
                        let mut rungs: Vec<u32> = (budget_at(tokens).buckets.into_iter())
                            .chain([tokens])
                            .filter(|&rung| rung >= least)
                            .collect();
                        rungs.sort_unstable();
                        rungs.dedup();
                        // A pass of rows a lane reads whole goes before what a clip is
                        // seated past its least: a narrower top would refuse every
                        // request, a smaller clip those that need more of it. The room
                        // grows to it from the cache, which keeps one sequence.
                        let facts = &boot.trace.facts;
                        let pass = whole_rows(facts, &passes, patches_of(LANE_SCALE), u32::MAX);
                        if pass > least {
                            let holding = rungs.iter().copied().find(|&rung| rung >= pass);
                            let seats = holding.map(|rung| -> Result<_> {
                                let needs = voxel_bytes(rung, ladder, &rows_of(&at_share(1), rung));
                                let left = under(after_weights.saturating_sub(kept_at(rung)?));
                                Ok((rung, needs, needs <= voxels_room().max(left)))
                            });
                            match seats.transpose()? {
                                Some((rung, needs, true)) => {
                                    voxel_room
                                        .fetch_max(needs, std::sync::atomic::Ordering::Relaxed);
                                    rungs.retain(|&at| at >= rung);
                                }
                                _ => tracing::warn!(
                                    "voxel fit: no fire top this card holds takes the {pass} rows a lane of \
                         this program reads whole at its default size: a request of them is \
                         refused",
                                ),
                            }
                        }
                        // A program that draws nothing takes clips it is given: the most
                        // of each it states goes before what the cache keeps past one
                        // sequence, as far as the card holds it.
                        if per_lane
                            && !boot.trace.facts.draws
                            && let Some(&rung) = (rungs.iter())
                                .find(|&&rung| u64::from(rung) >= lane_tokens(LANE_SCALE))
                                .or(rungs.last())
                        {
                            let kept = kept_at(rung)?;
                            let left = under(after_weights.saturating_sub(kept));
                            let least = rows_of(
                                &at_share(poem_exec::feeds::least_share(
                                    &boot.trace.facts,
                                    &boot.trace.inputs,
                                    LANE_SCALE,
                                )),
                                rung,
                            );
                            let whole = rows_of(&at_share(LANE_SCALE), rung);
                            let whole = voxel_bytes(rung, ladder, &whole);
                            clip_lacks.store(
                                whole.saturating_sub(left),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            clip_needs.store(
                                voxel_bytes(rung, ladder, &least).saturating_add(kept),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            voxel_room
                                .fetch_max(whole.min(left), std::sync::atomic::Ordering::Relaxed);
                        }
                        // A picture's lane of the stated most not seated whole in the
                        // configured share grows the room by what it misses, no more,
                        // from the cache, which keeps at least the pages its fire's
                        // prompts take ([`net::pages_bar`]) and its staged inputs'
                        // seats at that rung, and one sequence at the served context;
                        // where nothing is missing, nothing moves.
                        // (A lane whose tokens its program does not bound has no whole
                        // to seat: its top and share are not tied.)
                        let whole_at = |rung: u32| {
                            voxel_bytes(rung, ladder, &rows_of(&at_share(LANE_SCALE), rung))
                        };
                        let lanes = u64::from(crate::window::lane_capacity(boot.budget.max_lanes));
                        // (never under one sequence at the served context, which the
                        // configured room keeps too: a long prompt within it is served)
                        let floor_at = |picture: u64, rung: u32, lane: u64| -> Result<u64> {
                            Ok(
                                net::pages_bar(Some(picture), ladder.max_clips, rung, lane, 0)
                                    .saturating_add(u64::from(rung) * staged.0 + lanes * staged.1)
                                    .max(sequence(boot.context)?),
                            )
                        };
                        let picture = picture_of(
                            picture_prompts(lengths.clone(), text, boot.context).as_deref(),
                        )?;
                        // A text stating no length rides at the context where a whole
                        // lane seats beside it, else at what the widest rung seating a
                        // whole lane's patches leaves beside them.
                        if let Some(picture) = picture
                            && per_lane
                            && bounded
                            && unstated
                        {
                            let context = riding.load(std::sync::atomic::Ordering::Relaxed);
                            let patches = patches_of(LANE_SCALE);
                            let rides = riding_beside(patches, context, &rungs, |rung| {
                                let whole = whole_at(rung);
                                Ok(whole <= voxels_room()
                                    || grown_room(
                                        voxels_room(),
                                        whole,
                                        after_weights,
                                        floor_at(picture, rung, patches + context)?,
                                    )
                                    .is_some())
                            })?;
                            if rides < context {
                                tracing::info!(
                                    "voxel fit: a picture's text states no length, and a whole lane of \
                         its {patches} patches and the {context} rows the context holds of it \
                         is seated at no rung: its text keeps {rides} rows, and its largest \
                         picture is what seats beside them"
                                );
                            }
                            riding.store(rides, std::sync::atomic::Ordering::Relaxed);
                        }
                        if per_lane
                            && bounded
                            && let Some(picture) = picture
                            && let Some(&rung) = (rungs.iter())
                                .find(|&&rung| u64::from(rung) >= lane_tokens(LANE_SCALE))
                        {
                            let whole = whole_at(rung);
                            let floor = floor_at(picture, rung, lane_tokens(LANE_SCALE))?;
                            if let Some(grown) =
                                grown_room(configured_room, whole, after_weights, floor)
                                && grown == under(grown)
                            {
                                tracing::info!(
                                    "voxel fit: a lane of the stated most is seated whole beside a {rung} \
                         token fire in {} MiB, {} MiB past the configured share: the room grows \
                         by that from the cache, which keeps {} MiB (its fire's prompts and its \
                         staged inputs)",
                                    whole >> 20,
                                    (grown - configured_room) >> 20,
                                    floor >> 20,
                                );
                                voxel_room.store(grown, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        // The default size of what the program draws is seated before
                        // anything grows: a lane of it fires whole (its patches, its
                        // texts and its sound together), a guided one beside its
                        // negative's where the card holds the pair, each class at the
                        // default's rows, or a tile. Where the configured share misses
                        // that, the room grows to it from the cache, which keeps one
                        // sequence as the pool backs it and what its fire's prompts take.
                        if let Some(fire) = default_fire
                            && let Some(share) =
                                default_share(&fitted_classes, &boot.trace.inputs, fire)
                        {
                            let lane = u64::from(fire.patches)
                                + riding.load(std::sync::atomic::Ordering::Relaxed);
                            let mut seated = false;
                            // (of every rung, not those under the top chosen so far: a
                            // token rule's top may hold one lane of a pair)
                            let every = budget_at(asked_tokens).buckets;
                            for lanes in (1..=u64::from(fire.lanes.max(1))).rev() {
                                let rows = lane * lanes;
                                let Some(rung) = rung_of(&rungs, &every, rows) else {
                                    continue;
                                };
                                let needs =
                                    voxel_bytes(rung, ladder, &rows_of(&at_share(share), rung));
                                let kept =
                                    floor_at(picture.unwrap_or(0), rung, rows)?.max(kept_at(rung)?);
                                if needs > voxels_room()
                                    && needs > under(after_weights.saturating_sub(kept))
                                {
                                    continue;
                                }
                                tracing::info!(
                                    "voxel fit: the program's default size is seated first: {lanes} of its \
                         {} lanes fire together, {rows} rows beside a {rung}-token top, in {} \
                         MiB; {} MiB are left the cache",
                                    fire.lanes,
                                    needs >> 20,
                                    after_weights.saturating_sub(needs) >> 20,
                                );
                                if needs > voxels_room() {
                                    voxel_room.store(needs, std::sync::atomic::Ordering::Relaxed);
                                }
                                rungs.retain(|&at| at > rung);
                                rungs.insert(0, rung);
                                seated = true;
                                break;
                            }
                            if !seated {
                                tracing::warn!(
                                    "voxel fit: this card does not seat the program's default size, {lane} \
                         rows a lane: of the {} MiB past the weights one sequence keeps {} MiB",
                                    after_weights >> 20,
                                    kept_at(tokens)? >> 20,
                                );
                            }
                        }
                        let (share, top) =
                            share_and_top(&rungs, per_lane, &lane_tokens, |rung, k| {
                                voxel_bytes(rung, ladder, &rows_of(&at_share(k), rung))
                                    <= voxels_room()
                            });
                        let beside_top = at_share(share);
                        let rows_at = |tokens: u32| rows_of(&beside_top, tokens);
                        let holds =
                            |rung: u32| voxel_bytes(rung, ladder, &rows_at(rung)) <= voxels_room();
                        // (a tiled load whose program bounds a lane's tokens has the
                        // rung its share's lane needs for its top: the room past it
                        // seats one fire of its tiled classes)
                        let needed =
                            (rungs.iter()).find(|&&rung| u64::from(rung) >= lane_tokens(share));
                        let top = match needed {
                            Some(&needed) if tiled && per_lane && holds(needed) => Some(needed),
                            _ => top,
                        };
                        if let Some(&least) = rungs.first()
                            && top == Some(least)
                            && !holds(least)
                        {
                            return Err(Fault::Card(format!(
                                "{room_line}: the voxel classes' rows at the narrowest fire top, {least} \
                     tokens, take {} MiB of the {} MiB voxel room ({}); this card cannot seat \
                     them",
                                voxel_bytes(least, ladder, &rows_at(least)) >> 20,
                                voxels_room() >> 20,
                                VoxelClass::said(&beside_top, &rows_at(least)),
                            )));
                        }
                        top.inspect(|&top| {
                if top != tokens {
                    tracing::info!(
                        "top rung {top} of {tokens}: the {} whose fire leaves every voxel \
                         class what it needs ({}), a lane's own seated at {share}/{LANE_SCALE} \
                         of what its program states ({} tokens a lane of it)",
                        if tiled {
                            "narrowest a lane of it needs"
                        } else {
                            "widest"
                        },
                        VoxelClass::said(&beside_top, &rows_at(top)),
                        lane_tokens(share),
                    );
                }
            })
                    }
                    _ => None,
                };
                let tokens = agree(split.unwrap_or(tokens))?;
                // Each class whose need is a lane's own is seated from the room the top
                // leaves: all at the widest share `k / LANE_SCALE` of what their program
                // states that the room holds beside the top (one picture, one clip:
                // every such class reads of the same one). Below the whole of it, the
                // deployment's bound on each voxel input stating `most(n)` is that
                // share of it, said and stated on the load's inputs, so a lane past it
                // is refused by its input's name with the deployment's figure.
                let lane_share = match voxels.as_ref() {
                    Some(ladder) if derive_voxels && per_lane => widest_lane_share(|k| {
                        lane_tokens(k) <= u64::from(tokens)
                            && voxel_bytes(tokens, ladder, &rows_of(&at_share(k), tokens))
                                <= voxels_room()
                    }),
                    _ => LANE_SCALE,
                };
                if lane_share == 0 && lane_tokens(LANE_SCALE) > 0 {
                    return Err(Fault::Card(format!(
                        "{room_line}: beside a {tokens}-token top, the {} MiB voxel room seats no share of \
             a lane its program states ({}); this card cannot serve one",
                        voxels_room() >> 20,
                        VoxelClass::said(&fitted_classes, &rows_of(&fitted_classes, tokens)),
                    )));
                }
                // A tiled input's one fire is seated from what the room leaves beside
                // the top and the lane's share: at least a tile, at most the share (a
                // lane within it is read in one fire, as an untiled one is).
                let fire_share = match voxels.as_ref() {
                    Some(ladder) if derive_voxels && tiled => widest_lane_share(|d| {
                        d <= lane_share
                            && voxel_bytes(
                                tokens,
                                ladder,
                                &rows_of(&seated_at(lane_share, d), tokens),
                            ) <= voxels_room()
                    }),
                    _ => lane_share,
                };
                // (each as its program states it, for what the boot says of it)
                let stated_classes = fitted_classes.clone();
                // An input a class of its own reads (a clip's sound beside its picture)
                // takes the share only where the room does not hold it whole beside the
                // rest at theirs.
                let kept = match voxels.as_ref() {
                    Some(ladder) if derive_voxels && lane_share < LANE_SCALE => {
                        kept_whole(&fitted_classes, &boot.trace.inputs, |kept| {
                            let classes = seated_with(kept, lane_share, fire_share);
                            voxel_bytes(tokens, ladder, &rows_of(&classes, tokens)) <= voxels_room()
                        })
                    }
                    _ => Vec::new(),
                };
                let fitted_classes = seated_with(&kept, lane_share, fire_share);
                let seated = seated_inputs(
                    &boot.trace.inputs,
                    &kept,
                    lane_share,
                    fire_share,
                    u64::from(uncut),
                );
                if per_lane {
                    tracing::info!(
                        "voxel fit: a lane seated at s = {lane_share}/{LANE_SCALE} ({:.1}%) of what its \
             program states, beside a {tokens}-token top; one lane of it fires {} tokens",
                        lane_share as f64 * 100.0 / LANE_SCALE as f64,
                        lane_tokens(lane_share),
                    );
                    if lane_share < LANE_SCALE {
                        tracing::warn!(
                            "voxel fit: a lane's stated needs are seated short of the whole: the fire top's \
                 hard floor of {} tokens (a row for each of its {} lanes, and the passes no \
                 fire cuts) and the lanes it serves take the rest of the room{}",
                            fire_floor(tokens, boot.budget.max_lanes, uncut),
                            boot.budget.max_lanes,
                            if lane_share == 0 {
                                "; no share of one is seated, each voxel input is held to what the classes \
                     leave"
                            } else {
                                ""
                            },
                        );
                    }
                }
                for (id, stated, seated) in &seated {
                    let name = &boot.trace.inputs[*id].name;
                    match (stated, seated) {
                        (
                            poem_ir::RowCount::Tiled { most: n, .. },
                            poem_ir::RowCount::Tiled { most, tile },
                        ) => {
                            tracing::info!(
                                "voxel input `{name}`: one fire of it seats {most} voxels a lane of the {n} its \
                 program states, what the room leaves beside the {tokens}-token top; a lane past \
                 it is read a tile of at most {tile} a fire, to the {} the lane's share seats",
                                u64::from(*n) * lane_share / LANE_SCALE
                            )
                        }
                        _ => tracing::info!(
                            "voxel input `{name}`: this deployment seats {} voxels a lane of the {} its \
                 program states, what the room leaves beside the {tokens}-token top",
                            seated.most().unwrap_or(0),
                            stated.most().unwrap_or(0),
                        ),
                    }
                }
                let voxels = match voxels.clone() {
                    Some(ladder) if derive_voxels => {
                        // A class that states what a fire of it reads carries no more:
                        // rows past it are room no fire of it fills, left to the classes
                        // that can.
                        let fitted = side_by_side(&fitted_classes, |class| {
                            fit_class(&fitted_classes, tokens, &ladder, class)
                        });
                        let floors = rows_of(&fitted_classes, tokens);
                        let mut rows = floors.clone();
                        for (class, fitted) in fitted_classes.iter().zip(fitted) {
                            let most = bound(&bounds, class.class);
                            if class.floor > most {
                                return Err(Fault::Card(format!(
                                    "{room_line}: voxel class {} (`{}`) is held to {} rows, past the {most} \
                         its kernels take in one fire",
                                    class.class, class.input, class.floor,
                                )));
                            }
                            if fitted == 0 {
                                return Err(Fault::Card(format!(
                                    "{room_line}: voxel class {} (`{}`) is left no room for its least \
                         rows, {}, beside the others' ({}); this card cannot seat it",
                                    class.class,
                                    class.input,
                                    floors[class.class],
                                    VoxelClass::said(&fitted_classes, &floors),
                                )));
                            }
                            let need = class.rows_needed(tokens, clips).unwrap_or(u32::MAX);
                            if let Some(lane) = class.rows_needed(tokens, 1)
                                && most < lane
                            {
                                tracing::warn!(
                                    "voxel class {} (`{}`) is seated at most {most} rows, what its kernels \
                         take in one fire, under the {lane} a lane of its program states: a \
                         clip past them is refused",
                                    class.class,
                                    class.input,
                                );
                            }
                            rows[class.class] = fitted.min(need).min(most).max(floors[class.class]);
                        }
                        for class in fitted_classes.iter().filter(|c| c.need.is_none()) {
                            let stated = (stated_classes.iter())
                                .find(|c| c.class == class.class)
                                .and_then(|c| c.need);
                            match stated {
                                // (a stated need seated at no share of a lane)
                                Some(need) => tracing::warn!(
                                    "voxel class {} (`{}`) is seated at no share of the {} voxels a lane \
                         its program states: the room beside the {tokens}-token top leaves \
                         it what the other classes leave, {} rows, and a clip past them is \
                         refused",
                                    class.class,
                                    class.input,
                                    need.voxels(tokens, 1),
                                    rows[class.class]
                                ),
                                None => tracing::warn!(
                                    "voxel class {} (`{}`) states no rows a fire of it reads: it is sized \
                         from what the classes that do leave, {} rows, and a clip past them is \
                         refused; its program should state `most` on that input",
                                    class.class,
                                    class.input,
                                    rows[class.class]
                                ),
                            }
                        }
                        // Each fitted beside the others' needs: where together they
                        // pass the room, all take the widest common scale that fits
                        // (`scale_within`), each at least what it needs.
                        let scaled = |s: f64| {
                            let mut at = rows.clone();
                            for c in &fitted_classes {
                                at[c.class] =
                                    ((f64::from(rows[c.class]) * s) as u32).max(floors[c.class]);
                            }
                            at
                        };
                        let s = scale_within(voxels_room(), |s| {
                            voxel_bytes(tokens, &ladder, &scaled(s))
                        });
                        if s < 1.0 {
                            tracing::info!(
                                "the voxel classes fitted apart pass the room together: each takes {s:.4} \
                     of its rows past what it needs"
                            );
                            rows = scaled(s);
                        }
                        tracing::info!(
                            "the voxel rows derived, each class's widest voxel value beside {tokens} \
                 tokens: {}",
                            VoxelClass::said(&fitted_classes, &rows)
                        );
                        Some(ladder.with_class_rows(rows))
                    }
                    voxels => voxels,
                };
                own_riding.store(
                    riding.load(std::sync::atomic::Ordering::Relaxed),
                    std::sync::atomic::Ordering::Relaxed,
                );
                Ok((tokens, voxels, stated_classes, seated))
            };
            // A fit as the load serves it: the cache room it leaves, the sequences
            // it seats and the clips a fire carries (fitted to that room where the
            // profile states no slots), and what a request can be refused on under
            // it ([`net::Served`]).
            type Seated = Vec<(usize, poem_ir::RowCount, poem_ir::RowCount)>;
            let served_of = |tokens: u32,
                             mut voxels: Option<poem_compiler::VoxelLadder>,
                             working: &dyn Fn(u32, &Option<poem_compiler::VoxelLadder>) -> u64,
                             after_weights: u64,
                             classes: &[VoxelClass],
                             seated: &Seated,
                             text: u64| {
                let room = {
                    let seat = voxels.as_ref().map_or(0, |_| seat_of(tokens, &voxels));
                    after_weights
                        .saturating_sub(working(tokens, &voxels))
                        .saturating_sub(seat)
                };
                let slots = if boot.slots == 0 {
                    poem_compiler::fit_frame_slots(
                        &boot.trace,
                        voxels.as_mut(),
                        room,
                        engine::fit::least_state_slots(1),
                        boot.runahead.frames_in_flight,
                    )
                } else {
                    boot.slots
                };
                let rows: Vec<u32> = voxels.as_ref().map_or_else(Vec::new, |ladder| {
                    let count = classes.iter().map(|c| c.class + 1).max().unwrap_or(0);
                    (0..count)
                        .map(|class| {
                            (ladder.class_rows.get(class).copied())
                                .filter(|&rows| rows > 0)
                                .unwrap_or(ladder.max_voxels)
                        })
                        .collect()
                });
                let lanes =
                    net::lane_carries(classes, &rows, tokens, &boot.trace.inputs, seated, text);
                let floors =
                    net::floors(classes, &lanes, &boot.trace.inputs, boot.trace.facts.draws);
                let served = net::Served {
                    readings: net::readings(
                        classes,
                        &lanes,
                        &boot.trace.inputs,
                        tokens,
                        match lane_tokens(classes, &boot.trace.inputs, LANE_SCALE) {
                            0 => 0,
                            patches => patches + text,
                        },
                    ),
                    lanes,
                    slots,
                    clips: voxels.as_ref().map_or(0, |ladder| ladder.max_clips),
                    context: boot.context,
                    room,
                    floors,
                };
                (voxels, slots, served)
            };
            // The uniform fit: every voxel class at the one rung of rows `R`
            // that fits beside the uniform top, its working set at the scratch it
            // counts, no input seated past what its program states.
            let net_fit = |(tokens, after_weights): (&u32, &u64)| -> Result<_> {
                {
                    let _net = tracing::info_span!("uniform").entered();
                    let (classes, _, lengths, _, silent_passes, text, bounds) =
                        classes_at(*tokens)?;
                    let lengths = texts(&lengths);
                    let room = under(crate::store::voxel_room(
                        *after_weights,
                        engine.working_set_percent,
                        kept_at(*tokens)?,
                    ));
                    let ladder = voxels.clone().ok_or_else(|| {
                        Fault::program("serve::load", "a derived voxel fit states no ladder")
                    })?;
                    let rows = poem_compiler::voxels_within(room, ladder.max_clips, |rows| {
                        let at = Some(bounded(ladder.clone().at(rows), &bounds, &classes));
                        net_working(*tokens, &at).saturating_add(seat_of(*tokens, &at))
                    })
                    .min(
                        (bounds.iter().copied().filter(|&b| b < u32::MAX).max())
                            .unwrap_or(u32::MAX),
                    );
                    // (what the uniform plan's fire lays of its scratch, counted or not: the
                    // load's ledger at the uniform top and rows)
                    let at = Some(bounded(ladder.at(rows), &bounds, &classes));
                    let counted = net_working(*tokens, &at);
                    // (and the extras both plans take once armed, which the uniform fit's
                    // working set does not count: what it is compared by is what
                    // the uniform plan really leaves, its bodies held 0)
                    let extras = laid_by(*tokens, &at, true).map_or(0, |(.., extras)| extras);
                    let laid = match working(*tokens, &at) {
                        u64::MAX => counted.saturating_add(extras),
                        laid => laid,
                    };
                    // (the uniform plan's lane carries its text whole beside its patches: the
                    // most its denoiser's input states, else the context)
                    let text_rows = beside_patches(
                        lane_text(lengths.as_deref(), &silent_passes, text, boot.context),
                        default_fire,
                    );
                    let (voxels, slots, mut served) = served_of(
                        *tokens,
                        at,
                        &net_working,
                        *after_weights,
                        &classes,
                        &Vec::new(),
                        text_rows,
                    );
                    // (what the pool takes of the uniform plan: its claim, as the uniform fit's
                    // own pool step sees it, before the scratch it leaves uncounted)
                    let claimed = served.room.saturating_sub(extras);
                    served.room = net::left_by_uniform(served.room, laid, counted);
                    let stated: Vec<(String, u32)> = (silent_passes.iter())
                        .filter_map(|pass| pass.stated.clone())
                        .collect();
                    served
                        .readings
                        .extend(net::whole_readings(&stated, *tokens));
                    // What fewer pages could turn away ([`net::pages_bar`]): a
                    // picture's prompts, its texts' lengths summed (each stated, or
                    // the context), a clip; else the uniform plan's sequences at the context.
                    // (the longest text a lane reads, which a plan cut short of it
                    // holds no request of: its prompts, each stated or the context)
                    let prompt = (picture_prompts(lengths.clone(), text, boot.context))
                        .and_then(|prompts| prompts.into_iter().max())
                        .unwrap_or(boot.context);
                    let picture =
                        picture_of(picture_prompts(lengths, text, boot.context).as_deref())?;
                    let sequences = sequence(boot.context)?.saturating_mul(u64::from(slots));
                    // (what the uniform plan seats a lane of each stated input, told its
                    // drivers where the uniform fit is taken, as the stated plan is)
                    let class_rows: Vec<u32> = voxels.as_ref().map_or_else(Vec::new, |ladder| {
                        let count = classes.iter().map(|c| c.class + 1).max().unwrap_or(0);
                        (0..count)
                            .map(|class| {
                                (ladder.class_rows.get(class).copied())
                                    .filter(|&rows| rows > 0)
                                    .unwrap_or(ladder.max_voxels)
                            })
                            .collect()
                    });
                    let seated = net::uniform_seated(
                        &classes,
                        &class_rows,
                        *tokens,
                        &boot.trace.inputs,
                        text_rows,
                    );
                    Ok((
                        rows,
                        voxels,
                        slots,
                        served,
                        picture,
                        sequences,
                        silent_passes,
                        stated,
                        seated,
                        claimed,
                        prompt,
                        text_rows,
                    ))
                }
            };
            let (net_at, own_at) = (&net_fit, &own_fit);
            let (net_fit, mut own) = beside(
                (net_top.as_ref())
                    .map(|(tokens, _, after_weights, ..)| || net_at((tokens, after_weights))),
                || own_at(after_weights),
            );
            // An input stating its largest (`most`, `made_for`) the stated plan does
            // not seat whole at the full run is seated whole, where a narrower run
            // does it, at the widest that does; where none does, the run stays
            // full (a size not reached either way costs no runs). The top stays.
            // A tiled input is served a tile at a time, its whole never at once:
            // fewer of its rows seated is fewer tiles a fire, not a size refused.
            if derive_voxels && refused_own.is_none() {
                let cut = |own: &Result<(
                    u32,
                    Option<poem_compiler::VoxelLadder>,
                    Vec<VoxelClass>,
                    Seated,
                )>| {
                    match own {
                        Ok((.., seated)) => (seated.iter())
                            .find(|(_, stated, at)| {
                                !matches!(stated, poem_ir::RowCount::Tiled { .. })
                                    && (stated.most())
                                        .is_some_and(|most| at.most().is_none_or(|at| at < most))
                            })
                            .and_then(|&(id, ..)| boot.trace.inputs.get(id))
                            .map(|input| input.name.clone()),
                        Err(_) => None,
                    }
                };
                if let Some(input) = cut(&own) {
                    use std::sync::atomic::Ordering::Relaxed;
                    let most_run = anchor_run.load(Relaxed);
                    // (what a fit leaves beside its plan, the text its lane
                    // rides at and what a clip lacks, restored with the fit the
                    // search keeps)
                    let beside_it = || {
                        [&own_riding, &clip_lacks, &clip_needs].map(|figure| figure.load(Relaxed))
                    };
                    let mut kept = (most_run, beside_it());
                    let seating = widest_seating(
                        most_run,
                        crate::kernels_cuda::linear::gemm::ANCHOR_WORKING_BYTES,
                        |run| {
                            anchor_run.store(run, Relaxed);
                            let refit = own_at(after_weights);
                            let whole = refit.is_ok() && cut(&refit).is_none();
                            if whole {
                                own = refit;
                                kept = (run, beside_it());
                            }
                            whole
                        },
                    );
                    let (run, [rides, lacks, needs]) = kept;
                    anchor_run.store(run, Relaxed);
                    own_riding.store(rides, Relaxed);
                    clip_lacks.store(lacks, Relaxed);
                    clip_needs.store(needs, Relaxed);
                    // (where none seats it, the fit at the full run stands, as fitted)
                    if let Some(run) = seating {
                        tracing::info!(
                            "the unfused products are laid in runs of {} MiB a stream, not {} MiB: at {} \
                         MiB the largest `{input}` this program states is not seated whole",
                            run >> 20,
                            most_run >> 20,
                            most_run >> 20,
                        );
                    }
                }
            }
            let net_fit = net_fit.transpose()?;
            let net_tokens = net_top.as_ref().map_or(0, |top| top.0);
            let riding = own_riding.load(std::sync::atomic::Ordering::Relaxed);
            // (this fit's own, carried with it: a fit laid after it, and refused,
            // leaves it to be served by them)
            let clip = [&clip_lacks, &clip_needs]
                .map(|figure| figure.load(std::sync::atomic::Ordering::Relaxed));
            // The context a plan leaving the pool `room` holds one sequence at, as
            // the pool seats it ([`net::held_context`]): the load's, or one the
            // model declares cut to what the room holds, down to one page (the
            // window's and a page, where the rows are read through one). 0 where
            // the server does not start on it.
            let pages = u64::from(boot.context.div_ceil(boot.page_size.max(1)));
            let shortest = if boot.context_declared {
                crate::store::window_of(&boot.trace)?.map_or(1, |window| {
                    u64::from(window.tokens / boot.page_size.max(1)) + 1
                })
            } else {
                pages
            };
            let held = |tokens: u32, room: u64| {
                // (a sequence is admitted for no more than the context, its last
                // page part empty where that is no whole number of pages:
                // `Paging::admits`)
                net::held_context(room, pages, shortest, boot.page_size, |at| {
                    let context = u32::try_from(at * u64::from(boot.page_size)).unwrap_or(u32::MAX);
                    Ok(one_set_at(tokens, context.min(boot.context))?.bytes)
                })
                .map(|held| held.min(boot.context))
            };
            // (one working set at the shortest context the server may start at)
            let least = |tokens: u32| {
                let context =
                    u32::try_from(shortest * u64::from(boot.page_size)).unwrap_or(u32::MAX);
                one_set_at(tokens, context.min(boot.context))
                    .map(|set| (context.min(boot.context), set))
            };
            let mib = |bytes: u64| bytes >> 20;
            // What a load neither fit starts on is told: the budget one of them
            // starts on, each laid again on that much more of the card (a fit
            // takes a wider room for wider rows, so what either is short of now
            // is not what it needs). Its laying says nothing.
            let holding = || {
                let starts = |more: u64| -> Result<bool> {
                    if let Some((tokens, _, after_weights, ..)) = net_top.as_ref()
                        && let Ok((.., claimed, _, _)) =
                            net_at((tokens, &after_weights.saturating_add(more)))
                        && held(*tokens, claimed)? > 0
                    {
                        return Ok(true);
                    }
                    let after_weights = after_weights.saturating_add(more);
                    let Ok((tokens, voxels, classes, seated)) = own_at(after_weights) else {
                        return Ok(false);
                    };
                    let riding = own_riding.load(std::sync::atomic::Ordering::Relaxed);
                    let (_, _, served) = served_of(
                        tokens,
                        voxels,
                        &working,
                        after_weights,
                        &classes,
                        &seated,
                        riding,
                    );
                    Ok(held(tokens, served.room)? > 0)
                };
                let more = tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    || net::least_more(unit, total.saturating_sub(after_weights), starts),
                )?;
                Ok::<_, Fault>(net::holding(
                    boot.allowance.budget,
                    more,
                    boot.context_declared,
                ))
            };
            // (and the text a seated lane rides at beside its patches)
            // Each rank fits by its own room, and the ranks of a group agree on
            // no choice between the fits: a group's ranks take the uniform fit
            // without comparing, each by its own room, as a token load's ranks do.
            let across = boot.world.size > 1 || boot.expert.size > 1;
            // (what the fit taken misses of its program's default size, where it
            // misses some: said once it is taken; and whether the stated fit
            // taken misses it, which fits it again at the widest rung)
            let mut taken_short: Option<String> = None;
            let taken_floors: Vec<net::Floor>;
            let mut stated_short = false;
            let (tokens, voxels, slots, seated, net_taken, text) = match (own, net_fit) {
                (_, Some((r, net_voxels, net_slots, uniform, .., net_seated, _, _, net_text)))
                    if across =>
                {
                    taken_floors = uniform.floors.clone();
                    taken_short = net::floor_short(&taken_floors);
                    tracing::info!(
                        "a group of {} tensor and {} expert ranks takes the uniform fit, every voxel \
                 class at {r} rows beside a {net_tokens} token top: its ranks agree on no \
                 choice between the fits",
                        boot.world.size,
                        boot.expert.size,
                    );
                    (
                        net_tokens, net_voxels, net_slots, net_seated, true, net_text,
                    )
                }
                (
                    Ok((tokens, voxels, classes, seated)),
                    Some((
                        r,
                        net_voxels,
                        net_slots,
                        uniform,
                        picture,
                        sequences,
                        silent_passes,
                        stated,
                        net_seated,
                        claimed,
                        prompt,
                        net_text,
                    )),
                ) => {
                    let (voxels, slots, mut ours) = served_of(
                        tokens,
                        voxels,
                        &working,
                        after_weights,
                        &classes,
                        &seated,
                        riding,
                    );
                    ours.readings.extend(net::whole_readings(&stated, tokens));
                    let lane = match lane_tokens(&classes, &boot.trace.inputs, LANE_SCALE) {
                        0 => 0,
                        patches => patches + riding,
                    };
                    let bar = net::pages_bar(picture, ours.clips, tokens, lane, sequences);
                    tracing::info!(
                        "the stated fit serves {ours:?}; the uniform fit ({r} rows a class) {uniform:?}; \
                 the cache room's bar {} MiB",
                        bar >> 20
                    );
                    let own_held = held(tokens, ours.room)?;
                    // (beside a stated fit the server starts on, the uniform
                    // fit is one only with its whole scratch laid: its walk
                    // lays some of it, which the claim counts none of)
                    let claimed = net::uniform_seated_in(own_held, claimed, uniform.room);
                    let uniform_held = held(net_tokens, claimed)?;
                    let seats = net::seats(Some(own_held), uniform_held, prompt);
                    // (why the other fit lost: it starts no server, or holds less of
                    // the prompt)
                    let short = |held: u32, room: u64, of: u32| -> Result<String> {
                        Ok(if held == 0 {
                            let (context, set) = least(of)?;
                            format!(
                                "it leaves the pool {} MiB, under the {} MiB one working set at a \
                         {context}-token context takes of it to start ({} chunks, in {} MiB map \
                         units)",
                                mib(room),
                                mib(set.bytes),
                                set.chunks,
                                mib(unit),
                            )
                        } else {
                            format!(
                                "it holds one sequence at a {held}-token context, under the {prompt} \
                         tokens its prompts take"
                            )
                        })
                    };
                    // (of two fits that both start, the one seating the program's
                    // default size goes first: [`net::by_floor`])
                    let by_floor = net::by_floor(&ours.floors, &uniform.floors);
                    // (the token passes fired whole that state neither their lanes
                    // nor their length, which a stated top under the uniform fit's
                    // could refuse a prompt of: their guard goes before a stated
                    // fit that misses the default too, and is said where one
                    // seating it is taken over it)
                    let silent_classes: Vec<String> = (silent_passes.iter())
                        .filter(|pass| pass.stated.is_none())
                        .map(|pass| format!("class {}", pass.class))
                        .collect();
                    let silent_guard = !silent_classes.is_empty()
                        && silent_pass_nets(tokens, net_tokens, boot.context);
                    if seats == net::Seats::Uniform {
                        taken_floors = uniform.floors.clone();
                        taken_short = net::floor_short(&taken_floors);
                        tracing::warn!(
                            "the stated fit is not taken: {}; this load is served the uniform fit, \
                     every voxel class at {r} rows beside a {net_tokens} token top, one sequence \
                     at a {uniform_held}-token context",
                            short(own_held, ours.room, tokens)?,
                        );
                        (
                            net_tokens, net_voxels, net_slots, net_seated, true, net_text,
                        )
                    } else if seats == net::Seats::Stated {
                        taken_floors = ours.floors.clone();
                        taken_short = net::floor_short(&taken_floors);
                        stated_short = taken_short.is_some();
                        tracing::warn!(
                            "the uniform fit is no candidate: {}; this load is served the stated fit, \
                     one sequence at a {own_held}-token context",
                            short(uniform_held, claimed, net_tokens)?,
                        );
                        (tokens, voxels, slots, seated, false, riding)
                    } else if seats == net::Seats::Neither {
                        let (context, set) = least(tokens)?;
                        return Err(Fault::Card(format!(
                            "{room_line}: neither fit leaves the pool what one working set takes of it \
                     to start: one sequence at a {context}-token context takes {} MiB ({} \
                     chunks, in {} MiB map units), and the stated fit leaves {} MiB beside \
                     its {tokens}-token top, the uniform fit's {} MiB. {}",
                            mib(set.bytes),
                            set.chunks,
                            mib(unit),
                            mib(ours.room),
                            mib(claimed),
                            holding()?,
                        )));
                    } else if let net::ByFloor::Stated { short } | net::ByFloor::Uniform { short } =
                        by_floor
                        && floor_goes_first(by_floor, silent_guard)
                    {
                        let uniform_taken = matches!(by_floor, net::ByFloor::Uniform { .. });
                        let (taken, other) = match uniform_taken {
                            true => (&uniform.floors, &ours.floors),
                            false => (&ours.floors, &uniform.floors),
                        };
                        let which = |taken: bool| if taken { "uniform" } else { "stated" };
                        stated_short = short && !uniform_taken;
                        taken_floors = taken.clone();
                        if short {
                            tracing::warn!(
                                "neither fit seats this program's default size: the {} fit {}; the {} \
                             fit {}; this load is served the {} fit, which seats more of it, and \
                             a request naming no size is drawn at the largest size it seats",
                                which(uniform_taken),
                                net::floor_short(taken).unwrap_or_default(),
                                which(!uniform_taken),
                                net::floor_short(other).unwrap_or_default(),
                                which(uniform_taken),
                            );
                        } else {
                            tracing::info!(
                                "the {} fit is not taken: {}; this load is served the {} fit, which \
                             seats this program's default size",
                                which(!uniform_taken),
                                net::floor_short(other).unwrap_or_default(),
                                which(uniform_taken),
                            );
                        }
                        if silent_guard && !uniform_taken {
                            tracing::warn!(
                                "{} fire a token pass whole stating neither its lanes nor its \
                                 length: under the stated fit's {tokens}-token top, narrower than \
                                 the uniform fit's {net_tokens}, a prompt the uniform fit serves \
                                 may be refused there; the stated fit is served for seating this \
                                 program's default size",
                                silent_classes.join(", ")
                            );
                        }
                        if uniform_taken {
                            (
                                net_tokens, net_voxels, net_slots, net_seated, true, net_text,
                            )
                        } else {
                            (tokens, voxels, slots, seated, false, riding)
                        }
                    } else {
                        let lower = if silent_guard {
                            Some(format!(
                                "{} fire a pass whole stating no length, which its {tokens} token top, \
                     under the uniform fit's {net_tokens}, could refuse",
                                silent_classes.join(", ")
                            ))
                        } else {
                            net::worse(&ours, &uniform, bar).map(|lower| {
                                format!("it serves less than the uniform fit: {lower}")
                            })
                        };
                        match lower {
                            None => {
                                taken_floors = ours.floors.clone();
                                taken_short = net::floor_short(&taken_floors);
                                stated_short = taken_short.is_some();
                                (tokens, voxels, slots, seated, false, riding)
                            }
                            Some(lower) => {
                                taken_floors = uniform.floors.clone();
                                taken_short = net::floor_short(&taken_floors);
                                tracing::warn!(
                                    "the stated fit is not taken: {lower}; this load is served the uniform fit, \
                         every voxel class at {r} rows beside a {} token top",
                                    net_tokens
                                );
                                (
                                    net_tokens, net_voxels, net_slots, net_seated, true, net_text,
                                )
                            }
                        }
                    }
                }
                (
                    Err(Fault::Card(why)),
                    Some((r, net_voxels, net_slots, uniform, .., net_seated, claimed, _, net_text)),
                ) => {
                    let uniform_held = held(net_tokens, claimed)?;
                    if net::seats(None, uniform_held, boot.context) == net::Seats::Neither {
                        let (context, set) = least(net_tokens)?;
                        return Err(Fault::Card(format!(
                            "{why}; and the uniform fit leaves the pool {} MiB, under the {} MiB \
                     one sequence at a {context}-token context takes of it to start ({} chunks, \
                     in {} MiB map units). {}",
                            mib(claimed),
                            mib(set.bytes),
                            set.chunks,
                            mib(unit),
                            holding()?,
                        )));
                    }
                    taken_floors = uniform.floors.clone();
                    taken_short = net::floor_short(&taken_floors);
                    tracing::warn!(
                        "the stated fit refuses this card where the uniform fit fits ({why}); this load is \
                 served the uniform fit, every voxel class at {r} rows beside a {} \
                 token top",
                        net_tokens
                    );
                    (
                        net_tokens, net_voxels, net_slots, net_seated, true, net_text,
                    )
                }
                (Ok((tokens, voxels, classes, seated)), None) => {
                    let (voxels, slots, served) = served_of(
                        tokens,
                        voxels,
                        &working,
                        after_weights,
                        &classes,
                        &seated,
                        riding,
                    );
                    taken_floors = served.floors.clone();
                    taken_short = net::floor_short(&taken_floors);
                    stated_short = taken_short.is_some();
                    (tokens, voxels, slots, seated, false, riding)
                }
                (Err(fault), _) => return Err(fault),
            };
            // (the uniform fit taken carries its own estimate and banks: a fit
            // held past a later pass is served with what it was laid with)
            let (weighed, banks) = match &net_top {
                Some((_, weighed, _, banks, _)) if net_taken => (weighed.clone(), *banks),
                _ => (weighed, banks),
            };
            // (a stated fit missing its default size at the token rule's top is
            // fitted again at the widest rung, as one serving less is)
            if refits_at_widest(cut, net_taken, stated_short) {
                tracing::warn!(
                    "the stated fit at the token rule's top of {tokens} is not taken (the uniform fit \
             serves more, or it refuses the card, or it misses the program's default size): the \
             stated fit at the widest rung the room holds is fitted and compared"
                );
                return Ok(Pass::Refit {
                    fit: (
                        tokens, voxels, slots, seated, net_taken, text, weighed, banks, clip,
                    ),
                    floors: taken_floors,
                });
            }
            if !net_taken && derive_voxels && !boot.trace.caches.is_empty() {
                tracing::info!(
                    "the stated fit is taken at a {tokens}-token top, {}",
                    if cut {
                        "the token rule's"
                    } else {
                        "the widest rung the room holds"
                    }
                );
            }
            Ok(Pass::Done {
                fit: (
                    tokens, voxels, slots, seated, net_taken, text, weighed, banks, clip,
                ),
                floors: taken_floors,
                short: taken_short,
            })
        })();
        let run = anchor_run.load(std::sync::atomic::Ordering::Relaxed);
        let took = laid_at.elapsed();
        match passes.after(pass, run, took, states_floor)? {
            Then::Serve { fit, run } => {
                anchor_run.store(run, std::sync::atomic::Ordering::Relaxed);
                tracing::info!("{}", passes.said(states_floor));
                break fit;
            }
            Then::Again { reprice } => {
                laid_at = std::time::Instant::now();
                cut = passes.cut;
                if reprice {
                    tracing::info!(
                        "the fits laid without this program's default size do not seat it: \
                         each rung is priced with it beside it, and the fits are laid again"
                    );
                    price_floor.set(true);
                    net_top = agreed(net_top_of())?;
                }
                own_top = at_run(top_of(false, cut), cut);
            }
        }
    };
    let plan = Again {
        short: again.map_or(0, |again| again.short),
        laid: None,
        measuring: boot.knobs.measuring,
        most: if net_taken {
            net_working(tokens, &voxels)
        } else {
            working(tokens, &voxels)
        }
        .saturating_add(voxels.as_ref().map_or(0, |_| seat_of(tokens, &voxels))),
    };
    let mut weighed = weighed;
    if let Some(weighed) = weighed.as_mut() {
        weighed.fire_top = weighed.fire_top.min(tokens);
    }
    // (the classes a seated lane is read by, and the pass no fire cuts:
    // the floor the refit keeps the top to, below)
    // (none where the uniform fit is taken: it is cut as a token load is)
    let read_by = if derive_voxels && voxels.is_some() && !net_taken {
        let (classes, uncut, _, _, passes, ..) = classes_at(tokens)?;
        Some((classes, uncut, passes))
    } else {
        None
    };
    // (what a request naming only its prompt fires, under the fit taken)
    if let Some(fire) = default_fire {
        let (lane, lanes) = (fire.lane(), default_lanes(fire, tokens, &seated));
        if lanes == 0 {
            tracing::warn!(
                "a request at the program's default size does not fire whole: {lane} rows a lane, \
                 {} voxels of picture, past the {tokens}-token top or what a lane is seated; it is \
                 cut to what fits, or refused by name",
                fire.voxels,
            );
        } else {
            tracing::info!(
                "a request at the program's default size is drawn whole, {lanes} of its {} lanes \
                 together: {} rows of the {tokens}-token top",
                fire.lanes,
                lane * lanes,
            );
        }
    }
    if tokens != asked_tokens {
        boot.budget = budget_at(tokens);
    }
    boot.voxels = voxels;
    boot.slots = slots;
    let gave: Vec<usize> = seated.iter().map(|&(id, ..)| id).collect();
    let stated = boot.trace.inputs.clone();
    let mut clips = Clips {
        seats: clip_seats(&boot.trace, &seated),
        lacks: clip[0],
        under: poem_exec::feeds::least_said(&boot.trace.facts),
        short: clip[1].saturating_sub(past_tier),
        room_line: room_line.clone(),
    };
    for (id, stated, seated) in seated {
        // (a seat under one lane of what the program states: the largest
        // request it carries, said once at boot)
        if let (Some(lane), Some(most)) = (stated.most(), seated.most())
            && most < lane
            && !matches!(seated, poem_ir::RowCount::Tiled { .. })
        {
            let said = |voxels: u32| {
                let (facts, inputs) = (&boot.trace.facts, &boot.trace.inputs);
                let id = u32::try_from(id).unwrap_or(u32::MAX);
                poem_exec::feeds::clip_said(facts, inputs, id, u64::from(voxels))
            };
            tracing::warn!(
                "input `{}` is seated {most} voxels a lane, under the {lane} one lane of its \
                 program states: the largest request it carries is {}, and one past it is refused",
                boot.trace.inputs[id].name,
                said(most),
            );
        }
        boot.trace.inputs[id].rows = Some(seated);
    }
    // The fewest rows the top keeps where the refit cuts it once the
    // weights are down: what a lane of the inputs as seated fires (its
    // patches and the text riding beside them), a row for each lane, the
    // pass no fire cuts; the seats are of this top, so a top cut under it
    // would fire none of what they state.
    let least = read_by.map_or(0, |(classes, uncut, passes)| {
        let patches = lane_tokens(&classes, &boot.trace.inputs, LANE_SCALE);
        seats_floor(tokens, boot.budget.max_lanes, uncut, patches, text).max(whole_rows(
            &boot.trace.facts,
            &passes,
            patches,
            tokens,
        ))
    });
    let budgets = Budgets {
        tokens: boot.budget.clone(),
        patches: boot.patches.clone(),
        voxels: boot.voxels.clone(),
    };
    let compiled = if boot.knobs.force_identity_order {
        poem_compiler::compile_axes_with_order(
            &boot.trace,
            &budgets,
            &profile,
            Some(&poem_compiler::ClassOrder::Identity),
        )?
    } else {
        poem_compiler::compile_axes_remembering(&boot.trace, &budgets, &profile, &carves)?
    };
    if derive_voxels && boot.voxels.is_some() {
        let feeds = poem_exec::feeds::Feeds::of(&boot.trace, &compiled);
        let seats = poem_exec::feeds::voxel_seats(&boot.trace, &compiled, &feeds);
        clips.left(&boot.trace.facts, &stated, &seats, &gave);
    }
    if boot.voxels.is_some() {
        let rows: Vec<String> = poem_exec::feeds::lane_classes(&boot.trace, &compiled, &[])
            .classes
            .iter()
            .enumerate()
            .filter_map(|(class, lane)| {
                lane.voxel_rows.map(|rows| format!("class {class}: {rows}"))
            })
            .collect();
        tracing::info!(
            "each voxel class's rows a fire carries at the rung of {}: {}",
            compiled.max_voxels,
            rows.join(", ")
        );
    }
    if boot.knobs.diagnostics.arm_trace {
        let mut streams: std::collections::BTreeMap<u32, Vec<String>> =
            std::collections::BTreeMap::new();
        for (at, region) in compiled.template().iter().enumerate() {
            let op = boot
                .trace
                .nodes
                .get(region.nodes.start as usize)
                .map_or("?", |node| poem_ir::Operands::name(&node.op));
            if op.starts_with("attn.") || op.starts_with("ssm.") {
                streams.entry(region.stream).or_default().push(format!(
                    "r{at}:{}:{:?}",
                    op.trim_start_matches("attn."),
                    region.mask.iter().collect::<Vec<_>>()
                ));
            }
        }
        for (stream, regions) in &streams {
            eprintln!(
                "[arm-trace] attention regions on stream {stream}: {}",
                regions.join(" ")
            );
        }
        let Peak { at, slots } = compiled.arena.peak();
        eprintln!(
            "[arm-trace] budget: max_tokens {} max_lanes {} buckets {:?}",
            boot.budget.max_tokens, boot.budget.max_lanes, boot.budget.buckets
        );
        eprintln!(
            "[arm-trace] arena prefix for {} readouts: {} MiB",
            boot.budget.max_lanes,
            compiled.arena.prefix_for(u64::from(boot.budget.max_lanes)) >> 20
        );
        eprintln!(
            "[arm-trace] arena reserved {} MiB (live bound {} MiB), peak at node {at}: {} slots, {} MiB",
            compiled.arena.bytes >> 20,
            compiled.arena.live_bound() >> 20,
            slots.len(),
            slots.iter().map(|slot| slot.bytes).sum::<u64>() >> 20
        );
        for LiveSlot {
            value,
            span,
            offset,
            bytes,
        } in slots.iter().take(16)
        {
            let what = match &boot.trace.values[value.0 as usize].def {
                poem_ir::Def::Op(node) => {
                    poem_ir::Operands::name(&boot.trace.nodes[*node as usize].op).to_string()
                }
                other => format!("{other:?}").chars().take(20).collect(),
            };
            let rows = match &compiled.arena.placements[value.0 as usize] {
                poem_compiler::arena::Placement::Arena {
                    rows, width, dtype, ..
                } => format!("{rows:?} x {width} {dtype:?}"),
                _ => String::new(),
            };
            eprintln!(
                "[arm-trace]   value {} {what}: {} MiB at {} MiB, live nodes {}..{} [{rows}]",
                value.0,
                bytes >> 20,
                offset >> 20,
                span.first,
                span.last
            );
        }
    }
    Ok(Baked {
        plan,
        generated,
        programs,
        anchor_run: anchor_run.load(std::sync::atomic::Ordering::Relaxed),
        least,
        netted: net_taken,
        clips,
        banks_beside: banks > 0,
        device,
        engine,
        compiled,
        budgets,
        profile,
        specs,
        packs,
        keys,
        products,
        landing,
        asked,
        ceiling,
        weighed,
        timed_at_open,
        desugared_single_token,
        desugared_lane_tokens,
    })
}

/// A plan a load was fitted, and what its pool came short of the card by with
/// those before it: what the next one is fitted under ([`Shell::stage`]).
#[derive(Debug, Clone)]
pub(super) struct Again {
    short: u64,
    /// The plan before, as it was laid and what its pool lacked: this one
    /// takes less than that by as much ([`room::narrowed`]).
    laid: Option<room::Laid>,
    /// The most the next plan may take: what the fit counted of this one,
    /// less what its pool came short of.
    most: u64,
    /// Whether the card was measured, or could not be.
    measuring: engine::rates::Measuring,
}

impl Again {
    /// Whether the plan before came short of holding its weights alone: this
    /// one is to hold them, or the load streams them.
    fn holding(&self) -> bool {
        self.laid.as_ref().is_some_and(|laid| laid.holding)
    }
}

/// How often a load is fitted again where its pool comes short of the card
/// ([`Shell::stage`]).
const REFITS: usize = 3;

/// The narrowest and the widest unit the pool's range may be mapped in, of a
/// card with `room` past the weights: a 256th of the range, which is the
/// state's chunks and the activation's, up to the pool's handle.
fn map_units(ordinal: i32, room: u64) -> Result<(u64, u64)> {
    let on = |range| crate::device::elastic::map_unit_on(ordinal, range);
    Ok((on(room / 2)?, on(u64::from(u32::MAX) * 256)?))
}

/// Opens the streams `compiled` runs on beside the main one, and the stream
/// and setters of its conditionals; what is open stays.
fn open_streams(device: &mut Context, compiled: &CompiledModel) -> Result<()> {
    device.open_lanes(
        compiled.streams.streams.saturating_sub(1),
        compiled.streams.events,
    )?;
    let mut wants_if = false;
    let mut wants_switch = false;
    for region in &compiled.regions {
        match region.lowering {
            poem_compiler::Lowering::AlwaysLaunch => {}
            poem_compiler::Lowering::If => wants_if = true,
            poem_compiler::Lowering::Switch { .. } => wants_switch = true,
        }
    }
    if wants_if || wants_switch {
        device.open_conditional()?;
        let warmed = |what: &str, outcome: core::result::Result<(), crate::kernels_cuda::Error>| {
            outcome.map_err(|why| Fault::Unbound {
                what: format!(
                    "the {what} this artifact's baked conditional needs, which \
                     answered {why}"
                ),
            })
        };
        if wants_if {
            warmed(
                "conditional setter",
                crate::kernels_cuda::runtime::graph::set_conditional(
                    device.ctx(),
                    0,
                    0,
                    0,
                    false,
                    crate::kernels_cuda::runtime::graph::Arm::Warm,
                    0,
                ),
            )?;
        }
        if wants_switch {
            warmed(
                "switch setter",
                crate::kernels_cuda::runtime::graph::set_switch(
                    device.ctx(),
                    0,
                    0,
                    0,
                    0,
                    crate::kernels_cuda::runtime::graph::Arm::Warm,
                    0,
                ),
            )?;
        }
        crate::device::ctx::sync(device.stream())?;
    }
    Ok(())
}

impl Shell {
    pub fn load(boot: Boot<'_>) -> Result<Shell> {
        Self::stage(boot)?.finish()
    }

    /// A load up to its bodies: weights, arena, inputs and cache rows down,
    /// nothing fired. [`Staged::finish`] arms the bodies; an expert-parallel
    /// group wires its ranks between the two, since arming fires their
    /// collectives.
    ///
    /// A voxel load's rungs are weighed by what the pool will ask, so one
    /// taken starts; where the card came to hold less all the same, or a
    /// token load's top left its pool short of one working set, the load
    /// is fitted again to what it was short of, a rung down, and says so. A
    /// group of ranks is not: each would fit apart.
    ///
    /// Where a decoder keeps a record, or makes a clip in one pass, the room
    /// its default request's decode
    /// takes is claimed beside it; a card that holds no plan with that is
    /// served without, and says at its end what it decodes
    /// ([`crate::store::Pools::say_decode`]).
    ///
    /// Hashed n-gram tables lie on the device where the load fits with them
    /// there, else in pinned host memory: the widest first, as many as the
    /// weights alone ask for ([`room::tables_off`]), then one more each time
    /// no plan fits beside the rest. A group's ranks go by the weights alone.
    pub fn stage(mut boot: Boot<'_>) -> Result<Staged> {
        stages::begin();
        if !boot.knobs.walked && crate::exports::head_unrecorded(&boot.trace) {
            boot.knobs.walked = true;
            tracing::info!("draft head over latents: steps are launched one by one");
        }
        let alone = boot.world.size == 1 && boot.expert.size <= 1;
        let (tables, asked) = room::tables_off(&boot)?;
        let mut off = asked.max(boot.residency.tables_left()).min(tables.len());
        loop {
            let host: u64 = tables[..off].iter().map(|table| table.bytes).sum();
            crate::store::stays(boot.knobs.weights_stay, host, 0)?;
            room::admit_tables(&boot, &tables[..off])?;
            let mut boot = boot.clone();
            boot.residency.leave_tables(off);
            room::admit_weights(&boot)?;
            match Self::claimed(boot) {
                Err(why @ (Fault::Residency(_) | Fault::Card(_)))
                    if alone && off < tables.len() =>
                {
                    tracing::warn!(
                        "no plan fits with {} of {} hashed tables on the device ({why}): the \
                         load is fitted with one fewer",
                        tables.len() - off,
                        tables.len()
                    );
                    off += 1;
                }
                staged => return staged,
            }
        }
    }

    /// [`Shell::stage`] with its hashed tables placed.
    fn claimed(boot: Boot<'_>) -> Result<Staged> {
        let alone = boot.world.size == 1 && boot.expert.size <= 1;
        let keeps = |row: &poem_ir::CacheRow| matches!(row, poem_ir::CacheRow::State { .. });
        let decode = (boot.trace.facts.default_fire).and_then(|fire| fire.decode);
        let claims = decode
            .is_some_and(|decode| decode.in_one_pass() || boot.trace.caches.iter().any(keeps));
        if !(alone && claims) {
            return Self::fitted(boot, false);
        }
        match Self::fitted(boot.clone(), true) {
            Err(why @ (Fault::Residency(_) | Fault::Card(_))) => {
                tracing::warn!(
                    "no plan leaves the pool the room a request at the program's default size is \
                     decoded in ({why}): the load is fitted without it"
                );
                Self::fitted(boot, false)
            }
            staged => staged,
        }
    }

    /// [`Shell::stage`], fitted again where its pool comes short.
    fn fitted(boot: Boot<'_>, claims_decode: bool) -> Result<Staged> {
        let alone = boot.world.size == 1 && boot.expert.size <= 1;
        let voxels = boot.voxels.is_some();
        let mut again: Option<Again> = None;
        // (what the first plan was refused for: a token load no narrower plan
        // starts is refused by that)
        let mut first: Option<Fault> = None;
        for _ in 0..REFITS {
            if !alone {
                break;
            }
            let mut came: Option<Again> = None;
            match (
                Self::staged(boot.clone(), again.as_ref(), &mut came, claims_decode),
                came,
            ) {
                (Err(why @ (Fault::Residency(_) | Fault::Card(_))), Some(next)) => {
                    tracing::warn!(
                        "the plan the fit took came short of the card once laid ({why}): the \
                         load is fitted again to {} MiB less, its weights landed again",
                        next.short.div_ceil(1 << 20),
                    );
                    first = first.or(Some(why));
                    again = Some(next);
                }
                (Err(_), _) if again.as_ref().is_some_and(Again::holding) => break,
                (Err(why), _) => return Err(first.filter(|_| !voxels).unwrap_or(why)),
                (staged, _) => return staged,
            }
        }
        let mut came: Option<Again> = None;
        let last = Self::staged(boot.clone(), again.as_ref(), &mut came, claims_decode);
        let holding = [&again, &came].into_iter().flatten().any(Again::holding);
        match last {
            // No narrower plan holds the weights: they stream, and the fires
            // are as wide as the card holds them beside that.
            Err(why @ (Fault::Residency(_) | Fault::Card(_)))
                if holding && boot.knobs.weights_stay =>
            {
                tracing::warn!("no plan holds the weights: {why}");
                let laid = [came.as_ref(), again.as_ref()].into_iter().flatten();
                let short = laid.filter_map(|at| Some(at.laid.as_ref()?.short)).next();
                // (none laid: what refused the plan is all there is to say)
                Err(short
                    .and_then(|short| crate::store::stays(true, short, 0).err())
                    .unwrap_or(why))
            }
            Err(Fault::Residency(why) | Fault::Card(why)) if holding => {
                tracing::warn!(
                    "no plan leaves the pool the room to hold the weights ({why}): the load is \
                     fitted with them streamed"
                );
                let mut boot = boot;
                boot.residency.stream_cached();
                Self::staged(boot, None, &mut None, claims_decode)
            }
            last => last.map_err(|why| first.filter(|_| !voxels).unwrap_or(why)),
        }
    }

    /// [`Shell::stage`] once, its plan smaller than the one before (`again`);
    /// `came` is this one's, with what its pool lacked of the card (or to hold
    /// its weights), where that refused it.
    fn staged(
        boot: Boot<'_>,
        again: Option<&Again>,
        came: &mut Option<Again>,
        claims_decode: bool,
    ) -> Result<Staged> {
        let mut boot = boot;
        let derives_voxels = (boot.voxels.as_ref()).is_some_and(|ladder| ladder.max_voxels == 0);
        let rules = boot.steps.clone();
        let expert_ranks = boot.expert.size;
        crate::program::launch::state_queue_masks(&boot.knobs.queue_masks);
        let Baked {
            plan,
            generated: regions,
            mut programs,
            anchor_run,
            least,
            netted,
            clips: _,
            banks_beside,
            mut device,
            engine,
            compiled,
            budgets,
            profile,
            specs,
            packs,
            keys,
            products,
            landing,
            asked,
            ceiling,
            weighed,
            timed_at_open,
            desugared_single_token,
            desugared_lane_tokens,
        } = baked(&mut boot, again, claims_decode)?;
        // A plan that was to hold its weights is not laid without.
        if again.is_some_and(Again::holding) && !banks_beside {
            return Err(Fault::Card(
                "the weights leave no room for a fire beside them".to_owned(),
            ));
        }
        stages::done("the fit");
        // What shapes this deployment's bodies, beside the engine build
        // the record's key carries ([`super::measured`]).
        let bodies_shape = super::measured::bodies_shape(
            &super::measured::checkpoint_identity(boot.checkpoint),
            &boot.trace.name,
            &profile,
            (boot.page_size, boot.context, boot.slots),
            &boot.kv_budget,
            boot.knobs.weight_pin(),
            boot.knobs.weights_held,
        );
        let (free_before, device_total) = crate::store::device_memory()?;
        crate::device::held::heap_mark();
        // The pool's address space is reserved for every page its bytes
        // could hold, the stated budget or the card's room before the
        // weights land; `Pools::fit_the_card` sizes it within that.
        // Stated tokens are the pages they fill; else every page the stated
        // bytes, or the card's room before the weights land, could hold.
        let pages = match boot.kv_budget {
            Some(KvSize::Tokens(tokens)) => {
                let pages = StatedKv::pages_for(tokens, boot.page_size);
                let sequence = u64::from(boot.context.div_ceil(boot.page_size.max(1)));
                if pages < sequence {
                    return Err(Fault::Residency(format!(
                        "`[engine.memory] kv_device_tokens = {tokens}` fills {pages} kv pages \
                         of {} tokens, and one sequence at the {}-token context takes \
                         {sequence}; state at least {} tokens or a shorter `[engine] \
                         max_context`",
                        boot.page_size,
                        boot.context,
                        sequence * u64::from(boot.page_size),
                    )));
                }
                pages
            }
            stated => crate::store::page_ceiling(
                &boot.trace,
                boot.page_size,
                boot.context,
                match stated {
                    Some(KvSize::Bytes(bytes)) => bytes,
                    _ => crate::device::elastic::room_under(ceiling, free_before, device_total),
                },
            )?,
        };
        let paging = pool_paging(
            (boot.page_size, boot.context, boot.slots, pages),
            crate::store::window_of(&boot.trace)?,
            boot.budget.max_tokens,
            boot.budget.max_lanes,
            engine.window_spare,
        )?;
        let decode_dense = decodes_dense(&boot.trace, &compiled);
        let decoded_dense = if decode_dense {
            crate::weights::decoded_dense_bytes(&boot.trace)
        } else {
            0
        };
        let accounting = crate::store::admit_the_card(
            boot.allowance,
            boot.residency.resident_bytes(&boot.trace)?,
            decoded_dense,
            &boot.trace,
            paging,
            match boot.kv_budget {
                Some(KvSize::Bytes(bytes)) => Some(bytes),
                _ => None,
            },
        )?;

        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB before weights",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        // Rewritten in place by the CUDA build's load-time copies.
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut weights = Weights::resident(
            &boot.trace,
            boot.contract,
            boot.checkpoint,
            boot.residency.clone(),
            device.stream(),
            checkpoint::plan::StorageTarget {
                ep_rank: boot.expert.rank,
                ..checkpoint::plan::StorageTarget::for_backend(
                    checkpoint::types::BackendKind::Cuda,
                    boot.world.rank,
                    boot.world.size,
                )
            },
            decode_dense,
            // A load told its weights are held seats every bank before a
            // fire: its banks' host copy is pageable (`Tier::open`).
            boot.knobs.weights_held,
            landing,
        )?;
        let adapters = &boot.knobs.adapters;
        for adapter in adapters
            .shares(&boot.trace, boot.world.rank, boot.world.size)
            .map_err(|why| Fault::Residency(why.to_string()))?
        {
            let planes: Vec<_> = (adapter.planes.iter())
                .map(|plane| crate::AdapterPlane {
                    bank: &plane.bank,
                    bytes: &plane.bytes,
                })
                .collect();
            weights.register_adapter(device.stream(), adapter.id, &planes)?;
        }
        if let Some(measured) = weights.landing() {
            match crate::rates::save_landing(
                boot.knobs.profiles.as_deref(),
                device.name(),
                &keys,
                measured,
            ) {
                Ok(Some(path)) => {
                    tracing::info!("how this machine lands weights, measured, saved to {path}")
                }
                Ok(None) => {}
                Err(why) => tracing::warn!("the landing's rates were not saved: {why}"),
            }
        }
        // `kernel.gemm.fp8_o_down`: grouped projections on fp8b128, as vLLM
        // reads DeepSeek-V4's `wo_a` (the wide fires on tcgen05).
        #[cfg(feature = "cuda")]
        if device.ctx().tuning().fp8_o_down()
            && crate::kernels_cuda::linear::gemm_sm100::supported()
        {
            weights.requantize_grouped(&boot.trace, device.stream())?;
        }
        // `kernel.gemm.fp8_shadow`: block-FP8 dense planes keep a bf16 copy;
        // without it, where the FP8 MMA reads 128x128 blocks, the planes whose
        // rows carry their own exponents do.
        #[cfg(feature = "cuda")]
        if !crate::kernels_cuda::linear::gemm_sm100::supported()
            && (device.ctx().tuning().gemm_fp8_shadow()
                || crate::kernels_cuda::linear::moe::fp8_w8a8_capable())
        {
            let mixed = !device.ctx().tuning().gemm_fp8_shadow();
            weights.shadow_fp8_dense(&boot.trace, device.stream(), mixed)?;
        }
        // `kernel.gemm.fp8_mx`: block-FP8 dense planes keep 1x32 exponents.
        #[cfg(feature = "cuda")]
        if device.ctx().tuning().gemm_fp8_mx()
            && !crate::kernels_cuda::linear::gemm_sm100::supported()
        {
            weights.spread_fp8_dense(&boot.trace, device.stream())?;
        }
        // A load with no MXFP4 bank asks nothing of the copies below.
        #[cfg(feature = "cuda")]
        let mxfp4 = boot
            .trace
            .params
            .iter()
            .any(|param| param.dtype == poem_ir::Dtype::Mxfp4);
        // `kernel.moe.mxfp4_fp8_from`: MXFP4 banks keep a block-FP8 copy.
        #[cfg(feature = "cuda")]
        if mxfp4
            && !crate::kernels_cuda::linear::gemm_sm100::supported()
            && crate::kernels_cuda::linear::moe::fp8_w8a8_capable()
            && device.ctx().tuning().mxfp4_fp8_from() > 0
        {
            weights.shadow_mxfp4_banks(&boot.trace, device.stream())?;
        }
        // `kernel.moe.mxfp4_bf16_from`: MXFP4 banks keep a bf16 copy on Hopper.
        #[cfg(feature = "cuda")]
        if mxfp4
            && crate::kernels_cuda::jit::cache::arch() == Some("sm_90")
            && device.ctx().tuning().mxfp4_bf16_from() > 0
        {
            weights.copy_mxfp4_banks_bf16(
                &boot.trace,
                device.stream(),
                device.ctx().tuning().mxfp4_bf16_down(),
                device.ctx().tuning().mxfp4_bf16_keep(),
            )?;
        }
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB after weights resident",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        stages::done("the weights");
        let (graphs, recording) = boot.knobs.modes();
        let (compiled, budgets, tiles) = refit(
            &mut boot,
            &device,
            compiled,
            budgets,
            &profile,
            paging,
            weights.table(),
            engine,
            &asked,
            ceiling,
            banks_beside,
            least,
            again.map_or(0, |again| again.short),
            again.and_then(|again| again.laid.as_ref()),
        )?;
        let paging = paging
            .windowed(
                crate::store::window_of(&boot.trace)?,
                boot.budget.max_tokens,
            )
            .seated(boot.budget.max_lanes)
            .spare(engine.window_spare);
        open_streams(&mut device, &compiled)?;

        let mut facts = kv::probe(&boot.trace)?;
        crate::window::no_schedule_straddles_its_readers(&boot.trace, &compiled)?;
        crate::window::no_grouped_window_is_also_a_prepare_window(&compiled)?;
        one_direction_per_mask(&boot.trace, &compiled)?;
        let masked = masked_classes(&boot.trace, &compiled);
        let mask_read = crate::exports::mask_reading_classes(&boot.trace, &compiled);
        let group_masked = group_masked_classes(&boot.trace, &compiled);
        let wide = wide_classes(&boot.trace, &compiled);
        let corrected = corrected_classes(&boot.trace, &compiled);
        let landing = landing_requests(&boot.trace.facts, &compiled.classes);
        let decoding = decoding_of(&landing);
        // A schedule only decoding classes read sees a row a lane: its
        // partials are sized for the lanes, not the widest fire's rows.
        facts.mark_rows_a_lane(&read_only_by_decoders(&boot.trace, &compiled, &decoding));
        let feeds = Feeds::of(&boot.trace, &compiled);
        let stated_feeds = crate::exports::stated_feeds(&boot.trace, &feeds.ragged);
        let media = media_classes(&boot.trace, &compiled);
        let grouped = crate::exports::grouped_classes(&boot.trace, &compiled);
        let tiers = crate::record::Tiers::of(
            &boot.trace,
            plain_of(
                &landing,
                &Exports::of(&boot.trace, &compiled, boot.context, boot.page_size)?.outputs,
                &media,
            ),
            &grouped,
        );
        // Pure adapted classes (`adapter_only`) live in `tiers.plain` and are
        // graph-captured alongside plain classes. Only compound adapted classes
        // outside `tiers.plain` (e.g., adapted+media or adapted+scored) stay eager.
        let eager_classes = poem_ir::ClassSet::of(
            crate::exports::adapted_of(&landing)
                .iter()
                .filter(|&class| !tiers.plain.contains(class)),
        );
        if !eager_classes.is_empty() {
            let named: Vec<String> = eager_classes
                .iter()
                .map(|class| format!("class {class} (compound adapter)"))
                .collect();
            tracing::info!(
                classes = named.len(),
                eager = ?named,
                "compound adapted request classes outside plain tiers run eager, stated at load"
            );
        }
        if !media.is_empty() {
            let named: Vec<String> = media
                .iter()
                .map(|class| format!("class {class} (non-standalone/multi-image/buffered media)"))
                .collect();
            tracing::info!(
                classes = named.len(),
                media = ?named,
                "mixed, buffered, multi-image, multi-lane, or overshoot media fires run eager, \
                 stated at load (standalone 1-image folded plain media fires replay armed tower \
                 bodies)"
            );
        }
        if !grouped.is_empty() {
            let named: Vec<String> = grouped
                .iter()
                .map(|class| format!("class {class}"))
                .collect();
            tracing::info!(
                classes = named.len(),
                grouped = ?named,
                "fires of two or more classes one attention group joins run eager, stated at \
                 load (a recorded body holds each class window at the split it recorded; a \
                 fire of one of them alone replays its armed body)"
            );
        }
        let shifted = regions_shifting(&boot.trace, &compiled, boot.knobs.told());
        let lane_shifted = regions_lane_shifting(&boot.trace, &compiled);
        let staging = crate::exports::regions_staging(&boot.trace, &compiled);
        let voxel_regions = crate::exports::regions_reading_voxels(&boot.trace, &compiled);
        for (region_idx, region) in compiled.template().iter().enumerate() {
            if region.eager_only {
                let symbols: Vec<&str> = boot
                    .trace
                    .covers
                    .iter()
                    .filter(|c| {
                        c.span.start >= region.nodes.start && c.span.end <= region.nodes.end
                    })
                    .flat_map(|c| c.candidates.iter())
                    .filter_map(|cand| match cand.binding {
                        poem_ir::Binding::Pack(_) => cand.call.as_ref().map(|c| c.symbol.as_str()),
                        _ => None,
                    })
                    .collect();
                tracing::info!(
                    region = region_idx,
                    nodes = ?region.nodes,
                    eager_bindings = ?symbols,
                    "region marked eager-only by capability-typed ABI (Axiom 4.1); excluded from graph capture"
                );
            }
        }
        let schedule_readers = regions_launching_schedules(&boot.trace, &compiled);
        crate::voxels::relabel_conv_weights(&device, &boot.trace, weights.table())?;
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB after weights",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        // The fires that run the side streams carve their own arena
        // (`CompiledModel::arena_forked`): the larger of the two is what the
        // pool keeps under its end for a fire's activation, as the fits
        // above priced it (`CompiledModel::arena_bytes`).
        let arena_bytes = compiled.arena_bytes();
        // What allocates on the device beside the pools allocates before
        // they read the card: the guests' fan streams, and on ROCm what the
        // runtime and its libraries take at their first use. A flat range
        // is sized to what the card then has free, and nothing allocates
        // beside it after but arming, which the bodies record holds.
        #[cfg(feature = "rocm")]
        crate::kernels_cuda::hip::open().map_err(|why| Fault::Unbound {
            what: format!("the HIP runtime's first use: {why}"),
        })?;
        // The streams a serving load copies on: synchronous copies on the
        // null stream (the weights' upload among them), fires and read-backs
        // on the device's, taps on its tap stream, tier moves on its swap.
        #[cfg(feature = "rocm")]
        crate::kernels_cuda::hip::warm_copies(&[
            core::ptr::null_mut(),
            device.stream().cast(),
            device.tap_stream().cast(),
            device.swap_stream().cast(),
        ])
        .map_err(|why| Fault::Unbound {
            what: format!("a copying stream's first copy: {why}"),
        })?;
        let pools = Pools::reserve(
            device.ordinal(),
            ceiling,
            &boot.trace,
            paging,
            boot.kv_budget,
            &facts,
            &budgets,
            arena_bytes,
            boot.knobs.diagnostics.chunk_bytes,
            // A test's untabled experts: the banks stay on the host tier
            // with no shape, so no table reads them.
            if boot.knobs.weight_pin() == super::WeightPin::UntabledExperts {
                &[]
            } else {
                boot.residency.cached_experts()
            },
            !boot.knobs.dense_weights(),
            boot.budget.max_tokens,
        )?;
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB after pools",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        let mut pools = pools;
        if boot.context_declared {
            pools.declare_context();
        }
        let decode = (boot.trace.facts.default_fire).and_then(|fire| fire.decode);
        pools.claim_decode(decode, claims_decode);
        if derives_voxels {
            let (chunks, run) = guest_chunks(
                &boot.trace,
                (boot.context, boot.page_size),
                &compiled,
                pools.chunk(),
            )
            .map_err(|why| Fault::program("serve::load", why))?;
            pools.claim_guest(chunks, run);
        }
        let buffers = Buffers::reserve(&boot.trace, budgets.tokens.max_tokens, &pools)?;
        // Each row-streamed table's cache opens over its host copy.
        let hosts: Vec<(u32, u64)> = pools
            .row_params()
            .into_iter()
            .filter_map(|param| match weights.table().0.get(param as usize) {
                Some(Some(crate::run::WeightRow::Dense(table))) => Some((param, table.ptr)),
                Some(Some(crate::run::WeightRow::Planes { codes, .. })) => Some((param, codes.ptr)),
                _ => None,
            })
            .collect();
        pools.seat_rows(&hosts)?;
        // And each expert shape's, over its banks' host copies.
        let hosts: Vec<(u32, u64)> = pools
            .expert_params()
            .into_iter()
            .filter_map(|param| match weights.table().0.get(param as usize) {
                Some(Some(crate::run::WeightRow::Dense(bank))) => Some((param, bank.ptr)),
                Some(Some(crate::run::WeightRow::Planes { codes, .. })) => Some((param, codes.ptr)),
                _ => None,
            })
            .collect();
        // A packed bank's planes share its codes' table.
        let groups: Vec<(u32, Vec<Option<u32>>)> = pools
            .expert_params()
            .into_iter()
            .filter_map(|param| {
                let planes = crate::store::layout::packed_planes(&boot.trace, param as usize);
                (!planes.is_empty()).then_some((param, planes))
            })
            .collect();
        pools.seat_experts(&hosts, &groups)?;
        // The banks laid in lane order, which a slot filled from the file
        // (or a copy pinned from it) is laid in once filled.
        pools.lane_banks(
            pools
                .expert_params()
                .into_iter()
                .filter(|&param| crate::store::layout::lane_ordered(&boot.trace, param as usize))
                .filter_map(|param| {
                    let planes = crate::store::layout::packed_planes(&boot.trace, param as usize);
                    let scales = (*planes.get(1)?)?;
                    let shape = &boot.trace.params[param as usize].shape;
                    Some(crate::store::LaneBank {
                        codes: param,
                        scales,
                        rows: shape[1],
                        k: 2 * shape[2..].iter().product::<u64>(),
                    })
                })
                .collect(),
        );
        // The fp8 banks put in the FP8 matrix core's order, which a slot
        // filled from the file (or a copy pinned from it) is put in once
        // filled.
        pools.fp8_banks(
            pools
                .expert_params()
                .into_iter()
                .filter(|&param| crate::store::layout::fp8_ordered(&boot.trace, param as usize))
                .filter_map(|param| {
                    let shape = &boot.trace.params[param as usize].shape;
                    Some(crate::store::Fp8Bank {
                        codes: param,
                        rows: *shape.get(1)?,
                        k: shape[2..].iter().product::<u64>(),
                    })
                })
                .collect(),
        );
        // The FP8 banks CUDA lays for its kernels, where the load left them
        // in the file: laid alike once filled.
        let stored = crate::weights::plane_bytes(&boot.trace)?;
        pools.tile_banks(
            (crate::weights::laid_planes(&boot.trace).into_iter())
                .filter(|laid| boot.residency.filed(laid.codes))
                .map(|laid| crate::store::TileBank {
                    factors: stored[laid.scales] / laid.leads,
                    laid,
                })
                .collect(),
        );
        // The activation rungs a pool may drop to (SPEC decision 6), each a
        // bucket's carve laid at the reservation's end.
        let rungs = activation_rungs(&boot.trace, &budgets, &compiled)?;
        // The own-row pages of a load that keeps rings lie at the span's
        // top, above every carve (`store::OwnRows`).
        let own_rows = pools.own_rows_bytes();
        let arena_bytes = arena_bytes + own_rows;
        // What a large arena is of: its widest values, where it is fullest.
        if arena_bytes > 1 << 30 {
            let peak = compiled.arena.peak();
            let mut slots: Vec<&LiveSlot> = peak.slots.iter().collect();
            slots.sort_unstable_by_key(|slot| core::cmp::Reverse(slot.bytes));
            let widest: Vec<String> = (slots.iter().take(6))
                .map(|slot| {
                    let at = slot.value.0 as usize;
                    let what = match &boot.trace.values[at].def {
                        poem_ir::Def::Op(node) => {
                            poem_ir::Operands::name(&boot.trace.nodes[*node as usize].op)
                                .to_string()
                        }
                        other => format!("{other:?}").chars().take(24).collect(),
                    };
                    let rows = match &compiled.arena.placements[at] {
                        poem_compiler::arena::Placement::Arena {
                            rows, width, dtype, ..
                        } => format!(" ({rows:?} x {width} {dtype:?})"),
                        _ => String::new(),
                    };
                    format!("{what} {} MiB{rows}", slot.bytes >> 20)
                })
                .collect();
            tracing::info!(
                "the activation arena is {} MiB at {} rows and {} lanes: {} MiB of it the rows a \
                 fire writes of a windowed cache past what its lanes' windows hold, the rest its \
                 plan's, {} values live at its fullest; the widest: {}",
                arena_bytes >> 20,
                budgets.tokens.max_tokens,
                budgets.tokens.max_lanes,
                own_rows >> 20,
                slots.len(),
                widest.join(", ")
            );
        }
        tracing::info!(
            "activation rungs {:?} under an arena of {arena_bytes} bytes",
            rungs
                .iter()
                .map(|(tokens, map)| (*tokens, map.bytes))
                .collect::<Vec<_>>(),
        );
        let mut arena = Arena::reserve(arena_bytes)
            .keeping_top(own_rows)
            .with_rungs(rungs);
        // The arena is backed here, at load, whole, out of the elastic pool
        // the allowance leaves past the weights: every carve a fire lays,
        // wherever in the span, and a fire reading out past one row a lane
        // (a verify reads every row), so no fire grows it. One the pool
        // does not hold refuses the load by name.
        arena
            .ensure(&mut pools, arena_bytes)
            .map_err(|why| match why {
                Fault::Ceiling { need, have, .. } | Fault::OutOfMemory { need, have } => {
                    Fault::Residency(format!(
                        "the card does not hold this deployment's activation arena: it backs \
                         {need} bytes at load, and under the load's allowance (`[engine.memory] \
                         budget_device`, or the whole card) the elastic pool past the weights \
                         holds {have}. Raise `[engine.memory] budget_device`, or serve fewer \
                         `max_forward_tokens`."
                    ))
                }
                other => other,
            })?;
        if arena.has_rungs() {
            pools.fit_range_whole();
        }
        let predicate = crate::store::rs::Predicate::reserve(
            boot.budget.max_lanes,
            snapshots_of(&boot.trace, &device) > 0,
            pools.ids_a_lane(),
        )?;
        pools.seat_tables(
            crate::window::lane_capacity(boot.budget.max_lanes),
            boot.budget
                .max_lanes
                .saturating_mul(crate::store::rs::SNAPSHOTS),
        );
        // A page table a kv shape: the full rows' and the windowed rows'.
        let page_tables = pools.geometries();
        let patch_seat = patch_seat(&boot.trace, boot.patches.as_ref());
        let mrope_seat = boot.trace.values.iter().any(|decl| {
            matches!(
                decl.def,
                poem_ir::Def::Input(poem_ir::RuntimeInput::MropePositions)
            )
        });
        let marks_seat = boot.trace.values.iter().any(|decl| {
            matches!(
                decl.def,
                poem_ir::Def::Input(poem_ir::RuntimeInput::ImageMarks)
            )
        });
        let ends_seat = boot.trace.values.iter().any(|decl| {
            matches!(
                decl.def,
                poem_ir::Def::Input(poem_ir::RuntimeInput::PictureEnds)
            )
        });
        let patch_fold = patch_fold(&boot.trace);
        let voxels = match boot.voxels.as_ref() {
            Some(ladder) if compiled.order_for(poem_ir::RowAxis::Voxels).is_some() => {
                Some(crate::voxels::Store::reserve(crate::voxels::Seat::laid(
                    &boot.trace,
                    &compiled,
                    ladder,
                ))?)
            }
            _ => None,
        };
        let drops_patch_rows = boot.trace.nodes.iter().any(|node| {
            matches!(
                node.op,
                poem_ir::Operation::Gather(poem_ir::Gather::ScatterLiveRows { .. })
            )
        });
        if let Some(value) = feeds.unlanded.first() {
            return Err(Fault::Unbound {
                what: format!(
                    "value {}, a merge over a runtime input this shell cannot land: only a \
                     lane or row guest input under a conjunction of facts is landed in a \
                     merged column before the walk",
                    value.0
                ),
            });
        }
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB after buffers",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        let tables = pools.tables(buffers.as_ref())?;
        // (a debug build holds the fit's reading of a pool not yet reserved to
        // the pool: one read apart would miscount the slab again)
        debug_assert_eq!(
            tables,
            crate::store::PoolTables {
                seatable: tables.seatable,
                ..crate::store::pool_tables(
                    &boot.trace,
                    &crate::store::Shapes::of(
                        &boot.trace,
                        paging,
                        &budgets,
                        boot.knobs.diagnostics.chunk_bytes,
                        if boot.knobs.weight_pin() == super::WeightPin::UntabledExperts {
                            &[]
                        } else {
                            boot.residency.cached_experts()
                        },
                        !boot.knobs.dense_weights(),
                    )?,
                    paging,
                    boot.budget.max_tokens,
                    ceiling,
                )?
            },
            "the pool's tables, as the fit reads them"
        );
        let staged_of = StagedOf::of(&boot.trace, &compiled);
        let inputs = Inputs::reserve(staged_of.asks(
            &boot.budget,
            engine.fire_lanes_of(boot.budget.max_lanes),
            paging,
            &facts,
            (device.device(), device.toggles()),
            boot.runahead,
            patch_seat,
            tables,
            mask_allowance(&boot.knobs),
        ))?;

        let exports = Exports::of(&boot.trace, &compiled, boot.context, boot.page_size)?;
        // A capturing lane's rows are its reader's; the fire stages only
        // their addresses, one a lane of the widest window it lays.
        let capture = crate::scores::CaptureLayout::of(
            &exports,
            &boot.trace,
            &compiled,
            boot.context,
            boot.page_size,
            crate::window::lane_capacity(boot.budget.max_lanes),
        )?;
        if let Some(layout) = &capture
            && !layout.is_intermediate()
        {
            programs.set_score_bytes(layout.row_bytes());
        }
        // A beam group's page lists count in kv pages to its bind's depth,
        // and a page it frees waits out the frames in flight.
        // A beam group's width is bound by the shared memory its step lays
        // its tables in (`channel::beam_max_lanes`): a wider bind is refused
        // by name.
        programs.set_beam_bounds(
            boot.page_size,
            u32::from(boot.runahead.frames_in_flight),
            crate::kernels_cuda::runtime::channel::beam_max_lanes(device.ctx()),
        );

        let airborne = crate::settle::Airborne::new();
        let mut pools = pools;
        pools.watch(airborne.clone());
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] device free {} MiB after inputs",
                crate::device::free_bytes().unwrap_or(0) >> 20
            );
        }
        // A run of the activation's span, laid with the staged inputs.
        let readout_rows = crate::device::Buffer::lent(
            (boot.budget.max_lanes as usize)
                .saturating_mul(boot.budget.max_tokens as usize)
                .saturating_mul(size_of::<u64>()),
        );
        // A routed bank on the host that no table of the weight cache reads
        // is staged by its fire: the most experts one fire routes to, laid
        // here with the staged inputs. A lane of it for each stream whose
        // regions run such a select.
        let expert_staging = {
            let mut streams = vec![0u32; boot.trace.nodes.len()];
            for region in compiled.template() {
                for node in region.nodes.clone() {
                    if let Some(stream) = streams.get_mut(node as usize) {
                        *stream = region.stream;
                    }
                }
            }
            crate::experts::staging::Staging::bound(
                &crate::experts::staging::Staging::selects(
                    &boot.trace,
                    weights.table(),
                    &pools.expert_params(),
                    crate::device::alloc::is_host_pointer,
                    |node| streams[node],
                )?,
                budgets.tokens.max_tokens,
            )
        };
        // It is a staged run of the activation's span: the fit seats it or
        // refuses the load, naming it (`Staging::short`).
        if let Some(fact) = expert_staging.fact() {
            tracing::info!("{fact}");
        }
        let adapter_seats = weights.adapter_seats();
        let served_adapters = boot.knobs.adapters.served.len() as u32;
        let adapter_fact = adapter_fact(&compiled.classes, &corrected);
        let compiled_towered = compiled.order_for(poem_ir::RowAxis::Patches).is_some();
        // A tensor-parallel rank holds its band of every page's heads, not
        // the page: it reads nothing out.
        let kv_taps = (boot.world.size <= 1)
            .then(|| pools.tap_groups(&crate::tap::row_last_nodes(&boot.trace)))
            .flatten();
        let ring_runs = pools
            .ring()
            .map(|(_, ring)| ring.pages)
            .map(|pages| {
                let lanes = engine.fire_lanes_of(boot.budget.max_lanes);
                crate::serve::ring_table::RingTable::new(
                    crate::serve::ring_table::fold_runs(lanes, pages, pools.ring_planes().len()),
                    usize::from(boot.runahead.frames_in_flight),
                )
            })
            .transpose()?;
        if let Some(table) = &ring_runs {
            tracing::info!(
                "ring runs: a {} KiB table laid at load, staged from {} KiB of pinned host memory",
                table.bytes() >> 10,
                table.host_bytes() >> 10
            );
        }
        let readout_rowed = crate::run::readout_rowed(&boot.trace, &compiled.arena);
        let packing_rowed = poem_ir::packing_rowed(&boot.trace);
        let patch_folds = boot.trace.patch_folds();
        let clip_rows = poem_exec::fire::clips::ClipRows::of(&boot.trace, &compiled.classes);
        let grid_makers = crate::voxels::grid_makers(&boot.trace);
        let mut shell = Shell {
            ring_runs,
            ring_seen: crate::serve::RingSeen::default(),
            weighed,
            device,
            accounting,
            vocab: engine::ports::token_rows(&boot.trace),
            trace: boot.trace,
            compiled,
            regions,
            specs,
            packs,
            ep: None,
            host_comm: None,
            gpu_comm: None,
            overlay_root: 0,
            skip_next_prologues: false,
            prologues: poem_exec::prologue::Held::default(),
            keys,
            products,
            routes_measuring: boot.knobs.measuring,
            measured: timed_at_open,
            forced_bucket: None,
            budget: budgets.tokens.clone(),
            budgets,
            patch_seat,
            mrope_seat,
            marks_seat,
            ends_seat,
            drops_patch_rows,
            towered: compiled_towered,
            patch_fold,
            runahead: boot.runahead,
            voxels,
            voxel_blocks: crate::voxels::Blocks::default(),
            grid_makers,
            weights,
            arena,
            pools,
            buffers,
            predicate,
            inputs,
            facts,
            page_tables,
            masked,
            mask_read,
            group_masked,
            stated_feeds,
            wide,
            feeds,
            adapter_fact,
            eager_classes,
            grouped,
            corrected,
            decoding,
            desugared_single_token,
            desugared_lane_tokens,
            tiers,
            landing,
            armed: None,
            media,
            shifted,
            lane_shifted,
            staging,
            host_comm_regions: Vec::new(),
            voxel_regions,
            schedule_readers,
            adapters: crate::blob::Adapters::new(adapter_seats, served_adapters),
            landings: std::collections::BTreeMap::new(),
            active_landings: std::collections::BTreeMap::new(),
            held_landing: std::collections::BTreeMap::new(),
            next_landing: 1,
            adapter_tick: 0,
            held: vec![0; boot.slots as usize],
            readout_rows,
            readout_rowed,
            packing_rowed,
            patch_folds,
            clip_rows,
            held_rows: std::collections::BTreeSet::new(),
            capture,
            // Lent at the stand-in span until laid, as the readout rows
            // are: the size-only walk stages into it and copies nothing.
            expert_staged: expert_staging.at(crate::sizing::STAND_IN),
            expert_staging,
            exports,
            graphs,
            copies: engine.copies,
            prefill_lanes: engine.prefill_lanes,
            beside_rows: 0,
            period_us: boot.steps.period_us,
            fire_lanes: engine.fire_lanes,
            pad: recording.pad(),
            golden_arm: Golden::Off,
            bodies: recording.bodies(),
            bodies_mem: 0,
            #[cfg(feature = "test-pins")]
            bodies_belt: boot.knobs.bodies_belt,
            bodies_record: None,
            bodies_from_record: false,
            arming_at_load: false,
            rearming: false,
            arm_only: None,
            timing_held: std::collections::HashMap::new(),
            walked_launches: std::collections::HashMap::new(),
            steps: engine::StepShapes::default(),
            walked: std::collections::HashMap::new(),
            bodies_took: 0,
            measuring: false,
            workspace: None,
            inputs_at: 0,
            decoded_tiles: Vec::new(),
            arming: false,
            armed_body: None,
            arm_cold: false,
            size_force_eager: false,
            size_bypass_packs: false,
            arm_rs: crate::record::RsBody::Folds,
            arm_deferred: false,
            preseated_as: None,
            card: (0, 0),
            held_for_fires: 0,
            live: engine::live::Live::armed(),
            segments: std::collections::HashMap::new(),
            windows_memo: Vec::new(),
            laid_whole: None,
            cache: {
                let mut cache = GraphCache::new();
                cache.watch(airborne.clone());
                #[cfg(feature = "test-pins")]
                if boot.knobs.records_served {
                    cache.keep_open();
                }
                cache
            },
            programs,
            settlement: crate::settle::Settlement::open(boot.runahead.staging_depth())?,
            taps: Vec::new(),
            kv_taps,
            tap_sink: None,
            airborne,
            owed: super::Owed::new(),
            guest_faults: Vec::new(),
            spare_events: Vec::new(),
            rs_ahead: std::collections::HashMap::new(),
            written: engine::extent::Written::default(),
            _released: Released,
        };
        if !shell.graphs.records() || !shell.bodies {
            tracing::info!(
                "a test's pinned modes ({:?}, {recording:?}): every fire \
                 walks eagerly (~470 kernel launches of host time per decode step) with \
                 nothing captured",
                shell.graphs
            );
        }
        // The cache rows are declared last, from what the card has left: once
        // with the bodies' allowance held ahead of them so arming is not
        // starved, and again after arming, when the bodies have taken what
        // they take and the rest is the rows' to declare. What the guests'
        // programs will take at the admitted lane count is held through both,
        // since they arrive after the pool is declared and the fires that
        // bring them are past static admission by then.
        // A guest program's epilogue launches a block a lane, so a flight
        // past the card's SMs runs in waves anyway: a wider group flies in
        // several, and its scratch is held at this width, not at the lanes.
        let flight = flight_of(shell.device.device().num_sm);
        shell.programs.set_flight(flight);
        shell.programs.set_fire_lanes(shell.fire_lanes());
        let voxel_rows = shell.voxels.as_ref().map_or(0, |store| store.seat().rows);
        shell.programs.set_fire_readouts(
            u32::try_from(u64::from(shell.budget.max_tokens).max(voxel_rows)).unwrap_or(u32::MAX),
        );
        let layout = shell.pools.layout();
        shell
            .programs
            .set_run_bytes(u64::from(layout.segment_chunks) * layout.chunk_bytes);
        // A fire that replays a recorded body carves for the body's lane
        // capacity, not its own lanes: the rungs stated to the runtime
        // follow that carve, so state is never lent under a carve a fire
        // cut to the rung still lays.
        if shell.records_bodies() {
            shell
                .arena
                .reach_lanes(crate::window::lane_capacity(shell.budget.max_lanes));
        }
        // A program's fires lay their tables and scratch in its pairs'
        // state, which the runtime takes in `Instance` slots at bind
        // (`Shell::guest_state`): nothing is held for them here.
        let programs = 0u64;
        // A plane stored as codes and scales is decoded to bf16 before a
        // prefill's dense gemm, into one tile a stream: a scratch slab like
        // any other, laid with the kernels' workspaces once the lattice is
        // walked.
        shell.decoded_tiles = tiles
            .iter()
            .map(|plane| crate::store::decoded_weight_reserve(*plane, 1))
            .collect();
        shell.held_for_fires = programs;
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] decoded-weight tiles over {} stream(s) ({})",
                tiles.len(),
                tiles
                    .iter()
                    .map(|plane| format!("{}", plane >> 20))
                    .collect::<Vec<String>>()
                    .join("/"),
            );
        }
        let footprint = |shell: &Shell| footprint(shell, device_total, free_before);
        // The bodies are held what they took when this deployment last
        // armed whole, where it is recorded; with no record, everything the
        // card has past one working set, and the cache rows fill what they
        // leave once they are captured. One number: arming's allowance is
        // the hold, a load fact like the span, and no figure is chosen.
        let mut recorded = false;
        if shell.records_bodies()
            && let Some(dir) = boot.cache_dir
        {
            // A record measured with the device's copy queues is not this
            // process's when they are off (each holds memory of its own).
            #[cfg(feature = "rocm")]
            let copies = format!("|{:?}", crate::kernels_cuda::hip::sys::copy_queues());
            #[cfg(not(feature = "rocm"))]
            let copies = String::new();
            // A rank of a group holds what its own card's bodies took, beside
            // its peers' (each writing the same file, the last rename wins).
            let rank = if boot.world.size > 1 {
                format!("|rank {}", boot.world.rank)
            } else {
                String::new()
            };
            let record = super::measured::path(
                dir,
                &format!("{bodies_shape}|{:?}{copies}{rank}", shell.budget),
            );
            // A record past what the card or the load's ceiling holds is no
            // measurement of this deployment here (one taken while another
            // process moved the card's free memory across a capture): it is
            // discarded by name, and the load measures.
            let room = crate::device::elastic::room_under(ceiling, free_before, device_total);
            if let Some(measured) =
                super::measured::read_judged(&record, device_total, ceiling, room)
            {
                recorded = true;
                let held = usize::try_from(measured.hold()).unwrap_or(usize::MAX);
                if boot.knobs.diagnostics.arm_trace {
                    eprintln!(
                        "[arm-trace] bodies held {} MiB: {} bodies took {} MiB, their captures {} \
                         MiB, when this deployment last armed whole",
                        held >> 20,
                        measured.bodies,
                        measured.bytes >> 20,
                        measured.captured >> 20,
                    );
                }
                shell.bodies_from_record = true;
                shell.bodies_mem = held;
            }
            shell.bodies_record = Some(record);
        }
        // A flat range cannot grow after its bodies name it, so a load that
        // has no record of what they take measures it: no estimate stands
        // in for the figure.
        shell.measuring =
            shell.records_bodies() && !crate::device::elastic::mapped_on_demand() && !recorded;
        let bodies = shell.bodies_hold();
        // What the kernels' scratch slabs take, walked size-only through
        // the compositions the lattice fires before the range is first
        // backed: every slab is laid in the activation's span, past its
        // arenas, at the size the walk asked of it. A take answers its
        // place, and nothing is allocated for it. The fit comes after, so
        // the cache rows take what the walk leaves.
        // The staged inputs' slab is a run of that span as well, past the
        // workspaces: one address every body names, under no rung's carve.
        // The step compositions the runtime's builder forms over this load:
        // what the size-only walk and arming take their
        // targets from.
        // Expert parallelism seats its buffers in the arena laid at the
        // span's start: no smaller rung, for the set, the walk and serving.
        if expert_ranks > 1 {
            shell.drop_rungs();
        }
        shell.walk_steps(&rules);
        stages::done("the pool and inputs laid");
        let walked = if shell.pools.fresh() {
            shell.size_arming()?
        } else {
            None
        };
        stages::done("the size-only walk");
        // Pre-compile every lazy kernel discovered during `size_arming` in one
        // parallel chunked NVRTC batch and validate every recorded call's ABI
        // arity/widths before `arm_bodies` starts.
        #[cfg(not(feature = "rocm"))]
        if let Some(ref fp) = walked
            && (!fp.kernels.is_empty() || !fp.calls.is_empty())
        {
            let t_pre = std::time::Instant::now();
            crate::kernels_cuda::sizing::validate_footprint(fp)?;
            crate::kernels_cuda::sizing::reserve_local(fp, false)?;
            tracing::info!(
                kernels = fp.kernels.len(),
                calls = fp.calls.len(),
                ms = t_pre.elapsed().as_secs_f64() * 1e3,
                "pre-warmed and ABI-verified size-walk lazy kernels via chunked batch JIT"
            );
        }
        stages::done("the walk's kernels");
        // A voxel load's fit counted the slabs its walk lays, by name. Where
        // the walk asks more of one than the fit's ledger counted (or asks
        // one the fit never priced), the slab is laid at the larger and the
        // boot says so once, naming both: the cache rows the fit left take
        // the difference, and the card's fit refuses only where they cannot.
        let mut past_ledger: Vec<(&'static str, u64, u64)> = Vec::new();
        if boot.voxels.is_some()
            && let Some(walked) = &walked
        {
            let ledger = voxel_ledger(
                &shell.trace,
                &shell.compiled,
                &shell.budgets,
                &shell.packs,
                kernels_of(&shell.device, anchor_run),
                shell.rs_snapshots(),
                &room::Asked::default(),
            );
            past_ledger = walk_past_ledger(&walked.slabs, &ledger);
            let unpriced = unpriced_slabs(&walked.slabs, &counted_slabs(&shell.trace));
            for &(name, laid, counted) in &past_ledger {
                if unpriced.contains(&name) {
                    tracing::warn!(
                        "slab `{name}`: the size-only walk laid {laid} bytes, which the voxel \
                         fit does not count: its dispatch states no scratch \
                         (`crate::dispatch::stated_scratch`); laid at what the walk asked"
                    );
                } else {
                    tracing::warn!(
                        "slab `{name}`: the size-only walk laid {laid} bytes, the voxel fit's \
                         ledger counted {counted}; laid at the larger"
                    );
                }
            }
            for (name, laid, counted) in walk_short_of_ledger(&walked.slabs, &ledger) {
                tracing::info!(
                    "slab `{name}`: the size-only walk laid {laid} bytes of the {counted} the \
                     voxel fit's ledger counts at the fit's ceilings ({:.3}x)",
                    laid as f64 / counted.max(1) as f64,
                );
            }
            tracing::info!(
                "the voxel fit's ledger counts {} MiB of scratch; the walk laid {} MiB of it",
                ledger.values().sum::<u64>() >> 20,
                walked
                    .slabs
                    .iter()
                    .map(|(_, bytes)| *bytes as u64)
                    .sum::<u64>()
                    >> 20,
            );
        }
        let placed = walked.as_ref().map(crate::sizing::Footprint::placed);
        // (a host build lays no slab: which fit is taken changes nothing there)
        #[cfg(not(feature = "device"))]
        let _ = netted;
        // A voxel load lays each slab at what its fit's ledger counts of it,
        // not at what the walk's synthetic fires asked: the fit admits fires
        // past them, up to its ceilings, and each finds its scratch laid.
        #[cfg(feature = "device")]
        let placed = match placed {
            Some(placed) if boot.voxels.is_some() && !netted => {
                let slabs = voxel_slabs(
                    &shell.trace,
                    &shell.compiled,
                    &shell.budgets,
                    &shell.packs,
                    kernels_of(&shell.device, anchor_run),
                    shell.rs_snapshots(),
                    &room::Asked::default(),
                );
                let streams: Vec<usize> = std::iter::once(shell.device.stream())
                    .chain(shell.device.side_streams())
                    .map(<*mut core::ffi::c_void>::addr)
                    .collect();
                let walked_bytes: usize = placed.iter().map(|(_, bytes)| bytes).sum();
                let strays: std::collections::BTreeSet<(&str, usize)> = (placed.iter())
                    .filter(|(key, _)| {
                        key.region == crate::kernels_cuda::jit::ctx::NO_REGION
                            && !streams.contains(&key.scope)
                    })
                    .map(|(key, _)| (key.name, key.scope))
                    .collect();
                if !strays.is_empty() {
                    tracing::warn!(
                        "stream slab(s) walked on a stream the load does not name \
                         (name, stream): {strays:x?}; streams {streams:x?}"
                    );
                }
                let walked_slabs = placed.clone();
                let arena = shell.device.ctx().slabs().id();
                let laid = placed_at_ledger(placed, &slabs, arena, &streams);
                // (a slab its kernel runs in pieces of is laid at its count,
                // short of what the walk's fires asked: the only slab laid
                // below its walk)
                let short: Vec<(&str, usize, usize, usize)> = (walked_slabs.iter().zip(&laid))
                    .filter(|((key, walked), (_, laid))| {
                        crate::kernels_cuda::linear::gemm::ADAPTIVE.contains(&key.name)
                            && laid < walked
                    })
                    .map(|((key, walked), (_, laid))| (key.name, key.scope, *laid, *walked))
                    .collect();
                // (each by name: what is laid, what the walk asked, and the
                // most pieces a product the walk ran in one runs in)
                for &(name, stream, laid, asked) in &short {
                    tracing::info!(
                        "slab `{name}` on stream {stream:#x}: laid {laid} bytes, the walk asked \
                         {asked}; a product the walk ran in one runs in up to {} pieces",
                        asked.div_ceil(laid.max(1)),
                    );
                }
                let in_pieces: usize = (short.iter())
                    .map(|&(_, _, laid, asked)| asked - laid)
                    .sum();
                tracing::info!(
                    "the voxel fit's slabs laid at its ledger: {} MiB, the walk asked {} MiB, \
                     of which {} MiB run in pieces past what is laid",
                    laid.iter().map(|(_, bytes)| bytes).sum::<usize>() >> 20,
                    walked_bytes >> 20,
                    in_pieces >> 20,
                );
                let against = laid_against_ledger(&laid, &slabs);
                for &(name, laid, counted) in &against {
                    if !past_ledger.iter().any(|&(past, ..)| past == name) {
                        tracing::warn!(
                            "slab `{name}`: laid {laid} bytes, the voxel fit's ledger counts \
                             {counted}"
                        );
                    }
                }
                // (a debug build holds the walk to the ledger where the
                // ledger prices a slab: one laid apart from its count is a
                // miscount, never served quietly; one it prices none of is
                // warned of above, and `counted_slabs` holds CUDA's to it)
                let miscounted = room::priced_miscounts(&against);
                debug_assert!(
                    miscounted.is_empty(),
                    "slab(s) laid apart from what the voxel fit's ledger counts of them \
                     (name, laid, counted): {miscounted:?}; laid {:x?}, streams {streams:x?}, \
                     counted {slabs:?}",
                    (laid.iter())
                        .filter(|(key, _)| miscounted.iter().any(|&(name, ..)| name == key.name))
                        .collect::<Vec<_>>()
                );
                Some(laid)
            }
            placed => placed,
        };
        let workspace = placed.as_ref().map_or(0, |placed| {
            crate::kernels_cuda::jit::Slabs::placed_bytes(placed) as u64
        });
        if placed.is_some()
            && let Some(buffers) = shell.buffers.as_mut()
        {
            buffers.lay_reach(&mut shell.pools, true)?;
        }
        let staged = workspace.next_multiple_of(INPUTS_ALIGN);
        let runs: u64 = shell.staged_runs().iter().sum();
        let at = shell.pools.widen_activation(staged.saturating_add(runs))?;
        shell.inputs_at = at + staged;
        tracing::info!(
            "laid beside the weights: activation arena {} MiB, the kernels' workspaces {} MiB in {} \
             slab(s) as a size-only walk asked them{}, staged inputs {} MiB",
            shell.arena.bytes() >> 20,
            workspace >> 20,
            placed.as_ref().map_or(0, Vec::len),
            walked.as_ref().map_or_else(String::new, |walked| {
                let widest = (walked.slabs.iter().take(8))
                    .map(|(name, bytes)| format!("{name}={}", bytes >> 20))
                    .collect::<Vec<String>>();
                format!(" ({})", widest.join(" "))
            }),
            shell.inputs.bytes() >> 20,
        );
        shell.workspace = placed.map(|slabs| Workspace {
            at,
            bytes: workspace,
            slabs,
        });
        // A load that walked nothing lays the rs scratch for the most any
        // fire may ask.
        if shell.workspace.is_none()
            && let Some(buffers) = shell.buffers.as_mut()
        {
            buffers.lay_reach(&mut shell.pools, false)?;
        }
        let resident = footprint(&shell);
        // (a capture is taken where the pool leaves a map unit and the next
        // body's price beside it, `Shell::seats_capture`)
        let floor = match shell.bodies_floor() {
            0 => 0,
            bodies => bodies.saturating_add(2 * shell.pools.map_unit_bytes()),
        };
        shell.pools.floor_bodies(floor);
        // What a plan after this one goes by. (a chunk more than it lacked, the
        // least a pool is seated in; a second plan short, twice that)
        let (seated, pictures) = (boot.voxels.clone(), boot.patches.clone());
        let laid = |shell: &Shell, lacked: u64, holding: bool| room::Laid {
            lanes: shell.budget.max_lanes,
            tokens: shell.budget.max_tokens,
            voxels: seated.clone(),
            patches: pictures.clone(),
            short: lacked,
            halved: (again.and_then(|again| again.laid.as_ref())).is_some_and(|before| {
                before.halved || shell.budget.max_tokens.saturating_mul(2) <= before.tokens
            }),
            lacked: (lacked.saturating_add(shell.pools.chunk()))
                .saturating_mul(1 + u64::from(again.is_some_and(|again| again.laid.is_some()))),
            holding,
        };
        let fitted = match shell
            .pools
            .fit_the_card(bodies, shell.held_for_fires, false, &resident)
        {
            // A record's bodies no longer fit beside one working set (the
            // card or the budget is tighter than when it was taken): the
            // load measures again, arming what fits and stating the rest
            // eager, as a load with no record does.
            // A declared context's shortfall is a `Card` fault, a stated
            // one's a `Residency` fault: either way the record, not the
            // card, is what refused.
            Err(Fault::Residency(why) | Fault::Card(why)) if shell.bodies_from_record => {
                tracing::warn!(
                    "the bodies' record no longer fits ({why}); this load measures \
                     them again"
                );
                shell.bodies_from_record = false;
                shell.measuring = !crate::device::elastic::mapped_on_demand();
                let bodies = shell.bodies_hold();
                shell
                    .pools
                    .fit_the_card(bodies, shell.held_for_fires, false, &resident)
            }
            fitted => fitted,
        }
        .inspect_err(|_| {
            *came = Some(shell.pools.short())
                .filter(|&lacked| lacked > 0)
                .filter(|_| shell.budget.max_tokens > 1)
                .map(|lacked| Again {
                    short: plan.short.saturating_add(lacked),
                    most: plan.most.saturating_sub(lacked),
                    laid: Some(laid(&shell, lacked, false)),
                    ..plan.clone()
                });
        })
        .map_err(|why| shell.expert_staging.short(why))
        .map_err(|why| {
            // (what the walk laid past the voxel fit's ledger is part of
            // what the card fell short by)
            let past: u64 = past_ledger
                .iter()
                .map(|&(_, laid, counted)| laid - counted)
                .sum();
            let named = |why: String| {
                format!(
                    "{why}; of it, {past} bytes the size-only walk laid past the voxel fit's \
                     ledger (name, laid, counted): {past_ledger:?}"
                )
            };
            match why {
                Fault::Residency(why) if past > 0 => Fault::Residency(named(why)),
                Fault::Card(why) if past > 0 => Fault::Card(named(why)),
                why => why,
            }
        })?;
        // The fit made room to hold the weights and the pool, once the
        // workspaces and the staged inputs were laid, has too little: fires of
        // fewer rows and lanes give it back, before the weights stream.
        let unheld = shell.pools.unheld();
        if banks_beside && unheld > 0 && boot.world.size == 1 && boot.expert.size <= 1 {
            *came = Some(Again {
                short: plan.short.saturating_add(unheld),
                most: plan.most.saturating_sub(unheld),
                laid: Some(laid(&shell, unheld, true)),
                ..plan.clone()
            });
            return Err(Fault::Card(format!(
                "{resident}; the pool lacks {} MiB to hold the weights beside the fires as laid",
                unheld.div_ceil(1 << 20)
            )));
        }
        // (ranks that must lay alike take no narrower plan)
        crate::store::stays(boot.knobs.weights_stay, unheld, 0)?;
        shell.pools.hold_weights(boot.knobs.weights_stay);
        // Arming measures what the bodies take where no record (the home's
        // or a committed one) held it.
        if shell.records_bodies() && !shell.bodies_from_record {
            shell.measured.push("bodies".to_string());
        }
        if boot.knobs.diagnostics.arm_trace {
            eprintln!(
                "[arm-trace] claim before arming: {} pages, {} chunks, room {} MiB (fresh {})",
                fitted.fit,
                fitted.chunks,
                fitted.room >> 20,
                shell.pools.fresh()
            );
        }
        shell.lay_workspace()?;
        // Arming is allowed what the fit held the bodies: a record's figure,
        // or all the card has past the least range.
        shell.bodies_mem = usize::try_from(fitted.bodies).unwrap_or(usize::MAX);
        Ok(Staged {
            shell,
            rank: boot.world.rank,
            arm_trace: boot.knobs.diagnostics.arm_trace,
            weights_held: boot.knobs.weights_held,
            device_total,
            free_before,
            profiles: boot.knobs.profiles.clone(),
        })
    }
}

/// What a buffer the device allocates is aligned to, kept for the staged
/// inputs' slab in the span.
const INPUTS_ALIGN: u64 = 4096;

/// The kernels' workspaces, laid in the activation's span past its arenas:
/// the slabs a size-only walk of the lattice asked for, each at the most it
/// asked.
#[derive(Debug)]
pub(crate) struct Workspace {
    /// Where it starts in the activation's span.
    at: u64,
    bytes: u64,
    slabs: Vec<(crate::kernels_cuda::jit::SlabKey, usize)>,
}

impl Shell {
    /// The runs of the activation's span a fire stages into and reads out
    /// of, in the order they lie from `inputs_at`: the staged inputs' slab,
    /// the readout rows' table, the voxel store, the rs fold predicates and
    /// the host-resident experts' staging, the guests' samplers' lane
    /// arenas, the capture rows' tables and a windowed load's ring runs,
    /// each to [`INPUTS_ALIGN`].
    fn staged_runs(&self) -> [u64; 8] {
        [
            self.inputs.bytes(),
            self.readout_rows.bytes() as u64,
            self.voxels.as_ref().map_or(0, crate::voxels::Store::bytes),
            self.predicate.bytes(),
            self.expert_staging.bytes(),
            self.lane_arenas_bytes(),
            self.capture
                .as_ref()
                .map_or(0, |layout| layout.table_bytes() as u64),
            self.ring_runs
                .as_ref()
                .map_or(0, super::ring_table::RingTable::bytes),
        ]
        .map(|bytes| bytes.next_multiple_of(INPUTS_ALIGN))
    }

    /// Where a guest's sampler meets across its blocks: the most lanes'
    /// spans one of its launches lays, at the plane's flight on this device.
    fn lane_arenas_bytes(&self) -> u64 {
        crate::program::launch::Arenas::bytes_for(
            self.programs.flight(),
            self.device.device().num_sm,
        )
    }

    /// Backs the workspaces where the range now lies, zeroes them, and has
    /// every take of their slabs answer its place there.
    fn lay_workspace(&mut self) -> Result<()> {
        if let Some(buffers) = &self.buffers {
            buffers.lay_scratch(&mut self.pools)?;
        }
        let [
            inputs,
            readouts,
            voxels,
            predicates,
            experts,
            arenas,
            scores,
            rings,
        ] = self.staged_runs();
        let staged = inputs + readouts + voxels + predicates + experts + arenas + scores + rings;
        self.pools
            .hold_activation_at(self.inputs_at, staged, false)?;
        let base = self.pools.activation_base() + self.inputs_at;
        crate::device::zero_span(base, usize::try_from(staged).unwrap_or(0))?;
        self.inputs.lay(base);
        self.readout_rows.lay(base + inputs);
        if let Some(store) = self.voxels.as_mut() {
            store.lay(base + inputs + readouts);
        }
        self.predicate.lay(base + inputs + readouts + voxels)?;
        self.expert_staged = self
            .expert_staging
            .at(base + inputs + readouts + voxels + predicates);
        self.programs.set_arenas(crate::program::launch::Arenas {
            at: base + inputs + readouts + voxels + predicates + experts,
            bytes: arenas,
        });
        if let Some(layout) = self.capture.as_mut() {
            layout.lay(base + inputs + readouts + voxels + predicates + experts + arenas);
        }
        if let Some(table) = self.ring_runs.as_mut() {
            table.lay(base + inputs + readouts + voxels + predicates + experts + arenas + scores);
        }
        // The kernels a guest's wave fires are the engine's, not the
        // program's: loaded here, before ready, so no first fire builds them.
        crate::kernels_cuda::runtime::channel::load_wave_kernels()?;
        crate::kernels_cuda::runtime::channel::load_gather_kernels()?;
        // A load of guest inputs (or voxels) casts their cells ahead of a body.
        if !self.inputs().is_empty() || self.voxels.is_some() {
            crate::kernels_cuda::linear::cast::load_input_casts()?;
        }
        // A load of windowed layers moves ring rows around its fires' bodies.
        if !self.windowed_layers().is_empty() {
            crate::kernels_cuda::runtime::channel::load_ring_kernels()?;
        }
        tracing::info!(
            "guests' samplers meet in {} KiB of lane arenas laid at load ({} \
             lanes a flight on {} units), no lane's",
            arenas >> 10,
            self.programs.flight(),
            self.device.device().num_sm,
        );
        let Some(workspace) = &self.workspace else {
            return Ok(());
        };
        self.pools
            .hold_activation_at(workspace.at, workspace.bytes, false)?;
        let base = self.pools.activation_base() + workspace.at;
        crate::device::zero_span(base, usize::try_from(workspace.bytes).unwrap_or(0))?;
        // SAFETY: `base` starts the span just held backed and zeroed, of the
        // bytes these slabs take; it stays held as long as the pools do, and
        // the shell drops its contexts' slabs with them.
        unsafe {
            crate::kernels_cuda::jit::Slabs::place(
                base as *mut core::ffi::c_void,
                &workspace.slabs,
            );
        }
        Ok(())
    }
}

impl Shell {
    /// The staging a fire lays a host-resident bank's experts in, as the
    /// load bounded it (`experts::staging`).
    #[must_use]
    pub fn expert_staging(&self) -> &crate::experts::staging::Staging {
        &self.expert_staging
    }

    /// What the fit holds the bodies ahead of the cache rows' fill: none on
    /// a load that records none; what they took when this deployment last
    /// armed whole, where that is recorded; else everything past one working
    /// set ([`crate::store::MEASURING`]).
    fn bodies_hold(&self) -> u64 {
        hold_of(
            self.records_bodies(),
            self.bodies_from_record.then_some(self.bodies_mem as u64),
            false,
        )
    }

    /// What a fit the bodies arm after holds them, where a later fit
    /// settles it ([`Shell::settle_fit`]).
    fn late_bodies_hold(&self) -> u64 {
        hold_of(self.records_bodies(), Some(self.bodies_mem as u64), true)
    }

    /// The device's memory as this load holds it now ([`ledger`]).
    #[must_use]
    pub fn ledger(&self) -> engine::memory::Ledger {
        ledger(self, self.card.0, self.card.1)
    }
}

/// The hold for bodies a load `records`: what they took when last armed
/// whole (`recorded`), else everything past the claim. `late`, armed after
/// the pool is backed, everything whatever is recorded: a record counts the
/// captures alone, and such an arming also takes what its warm fires load
/// for the process and the activation they back. The fit that settles it
/// gives the pool what they leave.
const fn hold_of(records: bool, recorded: Option<u64>, late: bool) -> u64 {
    match recorded {
        _ if !records => 0,
        Some(recorded) if !late => recorded,
        _ => crate::store::MEASURING,
    }
}

/// The lanes a guest program's launches fly at once on `units`.
const fn flight_of(units: u32) -> u32 {
    let units = if units == 0 { 1 } else { units };
    1 << units.ilog2()
}

fn patch_fold(trace: &poem_ir::Trace) -> u32 {
    trace.patch_fold()
}

fn adapter_fact(classes: &poem_ir::ClassTable, corrected: &poem_ir::ClassSet) -> Option<u32> {
    classes.adapter_fact(corrected)
}

pub(super) struct Baked {
    /// The plan fitted, for a fit after it.
    pub(super) plan: Again,
    /// The run the unfused leg's products are laid at a stream
    /// ([`room::Kernels::anchor_run`]).
    pub(super) anchor_run: u64,
    /// The fewest rows the refit keeps the top to ([`seats_floor`]): what
    /// the inputs as seated fire a lane; 0 for a load seating none.
    pub(super) least: u32,
    /// The load is served the uniform fit: its slabs are laid as its walk
    /// asks.
    pub(super) netted: bool,
    /// What it seats of the clips its program takes.
    pub(super) clips: Clips,
    /// Whether the routed banks the weight cache takes are held beside the
    /// fires ([`room::beside`]), or streamed, the fires sized in the room
    /// as it is.
    pub(super) banks_beside: bool,
    pub(super) device: Context,
    pub(super) engine: crate::chip::Engine,
    pub(super) compiled: CompiledModel,
    pub(super) budgets: Budgets,
    pub(super) profile: DeviceProfile,
    /// The generated kernels the trace's regions fire, loaded.
    pub(super) generated: crate::synth::Regions,
    /// The guests' code, loaded.
    pub(super) programs: ProgramPlane,
    /// The active [`poem_ir::KernelSpec`] table on this shard.
    pub(super) specs: Vec<poem_ir::KernelSpec>,
    /// Loaded Layer-1 binaries and Layer-2 `.so`/static plugins.
    pub(super) packs: crate::plugins::LoadedPacks,
    /// The budget asked before the card cut its tokens at the asked lanes.
    /// What this load's stored measurements are keyed by.
    pub(super) keys: crate::stored::Keys,
    /// The decode products' times the device's profile states under a
    /// matching key, which a measurement of more joins.
    pub(super) products: Vec<profile::rates::ProductTime>,
    /// How the device's profile says this machine lands weights.
    pub(super) landing: Option<profile::rates::Landing>,
    pub(super) asked: Budget,
    /// What the card may hold in all under the load's allowance, resolved
    /// before the load took anything (`elastic::ceiling_of`).
    pub(super) ceiling: u64,
    /// The rungs the top was weighed of, and the estimate that weighed them.
    pub(super) weighed: Option<crate::top::Weighed>,
    /// What the rates step timed at open (none where every rate was stated).
    pub(super) timed_at_open: Vec<String>,
    pub(super) desugared_single_token: Option<u8>,
    pub(super) desugared_lane_tokens: bool,
}

/// The widest run under `most`, halving from `most / 2` to no narrower
/// than `least`, at which `seats` holds; `None` where none does. A
/// narrower run never seats less: its slab takes less of the room the
/// classes are seated from. So `least` is asked first, and where it does
/// not seat, none does, and nothing wider is asked; where it does, the
/// widest from `most / 2` down that seats is found.
fn widest_seating(most: u64, least: u64, mut seats: impl FnMut(u64) -> bool) -> Option<u64> {
    if most <= least || !seats(least) {
        return None;
    }
    let mut run = most;
    while run > least.saturating_mul(2) {
        run = (run / 2).max(least);
        if seats(run) {
            return Some(run);
        }
    }
    Some(least)
}

/// A class a derived voxel rung fits to its own cost: its growth (its
/// widest voxel value over its input), its floor ([`clip_floor`], raised
/// to the uniform seat by [`held_to`]) and,
/// where its tokens are patches of its voxels, its patch volume.
#[derive(Clone, Debug)]
struct VoxelClass {
    class: usize,
    growth: (u32, u32),
    floor: u32,
    /// What a fire of it reads, as its program states it.
    need: Option<poem_exec::feeds::VoxelNeed>,
    /// The voxel input it reads, by name.
    input: String,
    /// The voxel inputs it reads, by id (the program's `inputs`): a
    /// reading stating an input of the same name otherwise reads another.
    read: Vec<usize>,
    /// The readings it is of ([`poem_exec::feeds::readings_of`]).
    readings: Vec<u64>,
}

/// The chunks of `chunk` bytes one guest holds of the pool in a pass as long as
/// `compiled` seats, past those every working set counts, and the most of them
/// in one run ([`poem_exec::feeds::guest_passes`]).
fn guest_chunks(
    trace: &poem_ir::Trace,
    (context, page_size): (u32, u32),
    compiled: &CompiledModel,
    chunk: u64,
) -> std::result::Result<(u64, u64), String> {
    let passes = poem_exec::feeds::guest_passes(trace, compiled, context, page_size)?;
    let of = |count: fn(&poem_exec::feeds::GuestPass, u64, u64) -> u64| {
        (passes.iter())
            .map(|pass| count(pass, chunk, crate::program::launch::ROW_BYTES))
            .max()
            .unwrap_or(0)
    };
    Ok((
        of(poem_exec::feeds::GuestPass::chunks),
        of(poem_exec::feeds::GuestPass::run),
    ))
}

/// The whole of a lane's stated need, as a share's denominator.
const LANE_SCALE: u64 = 1 << 16;

/// The fewest tokens a voxel load's fire top holds of a profile's `tokens`,
/// never traded for a voxel's room: a row for each of the `lanes` it
/// admits (a kv cache's prefill is cut to them, every lane stepping at
/// once), and the token pass no fire cuts (`uncut`, [`uncut_tokens`]).
fn fire_floor(tokens: u32, lanes: u32, uncut: u32) -> u32 {
    tokens.min(lanes.max(uncut))
}

/// The rows of the pass a lane reads whole at its program's default size
/// (`Facts::default_pass`), which a top of `tokens` holds, where one of its
/// `passes` reads a row input stating its rows: a denoiser's latents, beside
/// its prompt. None of a lane of `patches`, whose share is fitted with the
/// top, and none a top of so few rows never held.
fn whole_rows(facts: &poem_ir::Facts, passes: &[WholePass], patches: u64, tokens: u32) -> u32 {
    let reads = (passes.iter()).any(|pass| !pass.rows && pass.stated.is_some());
    (facts.default_pass())
        .filter(|&rows| reads && patches == 0 && rows <= tokens)
        .unwrap_or(0)
}

/// What else a fire of `compiled` at `lanes` and a `tokens` top takes once
/// the weights are down and arming has fired it, which neither voxel plan's
/// working set counts: the planes its dense gemms decode (bounded by their
/// stated formats), the readout's indices (eight bytes a lane and row) and
/// the recurrences' extended run ([`crate::store::rs::extended_run_bytes`]).
fn fit_extras(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    lanes: u32,
    tokens: u32,
) -> Result<u64> {
    let tiles = (room::decoded_weight_planes(
        trace,
        compiled,
        room::stated_elements(trace, decodes_dense(trace, compiled)),
    )
    .iter())
    .map(|plane| crate::store::decoded_weight_reserve(plane.widest, 1))
    .fold(0, u64::saturating_add);
    Ok(tiles
        .saturating_add(readout_indices(lanes, tokens))
        .saturating_add(crate::store::rs::extended_run_bytes(trace, tokens)?))
}

/// The readout's indices a fire of `lanes` at a `tokens` top lays: eight
/// bytes a lane and row.
fn readout_indices(lanes: u32, tokens: u32) -> u64 {
    u64::from(lanes)
        .saturating_mul(u64::from(tokens))
        .saturating_mul(8)
}

/// Whether `compiled` decodes its dense planes whole at load: a class
/// attending both ways decodes its planes over all its rows once.
fn decodes_dense(trace: &poem_ir::Trace, compiled: &CompiledModel) -> bool {
    let decoding = poem_exec::feeds::classes_reading(trace, compiled, |def| {
        matches!(def, poem_ir::Def::Weight(w)
            if crate::weights::decodes_at_load(&trace.params[*w as usize]))
    });
    (crate::exports::wide_classes(trace, compiled).iter()).any(|class| decoding.contains(class))
}

/// The paging the state pool lays (`(page_size, context, slots, pages)`):
/// its windowed rows read through `window`, a fire of `tokens` rows past
/// it, `lanes` seated, a spare windowed page a lane where `spare`. What a
/// fit counts one working set at ([`crate::store::least_sequence_backed`])
/// is the pool's own: a sliding layer at its window, its record beside.
fn pool_paging(
    (page_size, context, slots, pages): (u32, u32, u32, u64),
    window: Option<poem_exec::store::kv::Sliding>,
    tokens: u32,
    lanes: u32,
    spare: bool,
) -> Result<Paging> {
    Ok(Paging::of(page_size, context, slots, pages)?
        .windowed(window, tokens)
        .seated(lanes)
        .spare(spare))
}

/// Whether a voxel load whose tokens a fire may cut takes the token rule's
/// `top`: where that holds `floor` (what no fire of it cuts, [`seats_floor`]:
/// each lane whole as its program states it) and no voxel input of it is
/// seated from what the top or the room leaves (`RowCount::Unbounded`),
/// whose seat a narrower top would cut.
fn takes_token_top(top: u32, floor: u32, inputs: &[poem_ir::GuestInput]) -> bool {
    top >= floor && !(inputs.iter()).any(|input| input.rows == Some(poem_ir::RowCount::Unbounded))
}

/// What one pass of the load's fit ends in: the fit `fit` it serves,
/// the floors it seats of its program's default size and what it misses
/// of them (`short`, said where it is served); or a stated fit at the token
/// rule's top fitted again at the widest rung ([`refits_at_widest`]),
/// the fit it took held meanwhile.
enum Pass<T> {
    Done {
        fit: T,
        floors: Vec<net::Floor>,
        short: Option<String>,
    },
    Refit {
        fit: T,
        floors: Vec<net::Floor>,
    },
}

/// The fit a pass at the token rule's top took, stated or uniform, held
/// while the widest rung is fitted: its floors, and the anchor run it was
/// priced at.
struct Kept<T> {
    fit: T,
    floors: Vec<net::Floor>,
    run: u64,
}

/// What follows a pass: the fit served at the anchor run `run` it was
/// priced at, or the pass again at the widest rung, holding the first.
enum Next<T> {
    Serve { fit: T, run: u64 },
    Refit(Option<Kept<T>>),
}

/// What follows the load's pass `pass`, fitted at the anchor run `run`,
/// holding the fit `first` a pass before it refitted (the one seating more
/// of the default where two did, by [`net::by_floor`]): that fit is served
/// at its own run where the pass seats less of the default, or no more of
/// it while both miss it ([`keeps_first`]), or refuses the card (it starts;
/// the refit does not), as any other fault still refuses the load.
fn after_pass<T>(first: Option<Kept<T>>, pass: Result<Pass<T>>, run: u64) -> Result<Next<T>> {
    let short_said = |short: &Option<String>| {
        if let Some(short) = short {
            tracing::warn!(
                "this load does not seat its program's default size: {short}; a request naming \
                 no size is drawn at the largest size it seats"
            );
        }
    };
    let served = |kept: Kept<T>, why: &str| {
        tracing::warn!("the fit laid again {why}: the fit laid before it is served");
        short_said(&net::floor_short(&kept.floors));
        Next::Serve {
            fit: kept.fit,
            run: kept.run,
        }
    };
    match (pass, first) {
        (Ok(Pass::Refit { fit, floors }), first) => {
            Ok(Next::Refit(Some(held(first, Kept { fit, floors, run }))))
        }
        (Ok(Pass::Done { floors, .. }), Some(kept)) if keeps_first(&floors, &kept.floors) => {
            Ok(served(kept, "seats no more of this program's default size"))
        }
        (Ok(Pass::Done { fit, short, .. }), _) => {
            short_said(&short);
            Ok(Next::Serve { fit, run })
        }
        (Err(Fault::Card(why)), Some(kept)) => {
            Ok(served(kept, &format!("refuses the card ({why})")))
        }
        (Err(fault), _) => Err(fault),
    }
}

/// Of the fit held (`first`) and one a later pass took (`later`), the one
/// held on: the first where it seats more of the default ([`net::by_floor`]),
/// else the later.
fn held<T>(first: Option<Kept<T>>, later: Kept<T>) -> Kept<T> {
    match first {
        Some(first)
            if matches!(
                net::by_floor(&later.floors, &first.floors),
                net::ByFloor::Uniform { .. }
            ) =>
        {
            first
        }
        _ => later,
    }
}

/// The passes the load's fits are laid in, and what follows each: at
/// most three. The first lays both fits without the default size's floor,
/// at the token rule's top where the load asks it (`cut`); a stated fit
/// there not taken is laid again at the widest rung ([`after_pass`]). Where
/// the fit a pass takes misses its default, and no fit held seats it, both
/// are laid again with each rung priced with it (`priced`), from the token
/// rule's top, once, the fit that missed it held: the priced passes end at
/// the widest rung, and none past it. A fit held is served where the passes
/// after it refuse the card, or seat no more of the default.
struct Passes<T> {
    cut_asked: bool,
    cut: bool,
    priced: bool,
    first: Option<Kept<T>>,
    /// Each pass laid: whether priced, what it took, and why another
    /// followed it, where one did.
    laid: Vec<(bool, std::time::Duration, Option<String>)>,
}

/// What follows a pass: the fit served at the anchor run it was priced
/// at, or another pass (`reprice`: both fits again, the floor priced; else
/// the stated fit alone at the widest rung).
enum Then<T> {
    Serve { fit: T, run: u64 },
    Again { reprice: bool },
}

impl<T> Passes<T> {
    fn new(cut: bool, priced: bool) -> Self {
        Self {
            cut_asked: cut,
            cut,
            priced,
            first: None,
            laid: Vec::new(),
        }
    }

    /// What follows the pass `pass`, laid at the anchor run `run` in
    /// `took`, of a load whose program states a default (`states_floor`).
    fn after(
        &mut self,
        pass: Result<Pass<T>>,
        run: u64,
        took: std::time::Duration,
        states_floor: bool,
    ) -> Result<Then<T>> {
        let short = match &pass {
            Ok(Pass::Done { floors, .. } | Pass::Refit { floors, .. }) => net::floor_short(floors),
            Err(_) => None,
        };
        self.laid.push((self.priced, took, None));
        // (a fit held that seats the default already, where only the one
        // at the widest rung misses it, is served without pricing again)
        let first_seats =
            (self.first.as_ref()).is_some_and(|first| net::floor_short(&first.floors).is_none());
        if states_floor && !self.priced && short.is_some() && !first_seats {
            // (the fit that led to it is held through the priced passes: one
            // that starts is served where they refuse, or seat no more)
            if let Ok(Pass::Done { fit, floors, .. } | Pass::Refit { fit, floors }) = pass {
                self.first = Some(held(self.first.take(), Kept { fit, floors, run }));
            }
            if let Some(last) = self.laid.last_mut() {
                last.2 = short.map(|short| {
                    format!(
                        "the program's default size did not fit beside the fits as laid ({short})"
                    )
                });
            }
            self.priced = true;
            self.cut = self.cut_asked;
            return Ok(Then::Again { reprice: true });
        }
        Ok(match after_pass(self.first.take(), pass, run)? {
            Next::Serve { fit, run } => Then::Serve { fit, run },
            Next::Refit(kept) => {
                if let Some(last) = self.laid.last_mut() {
                    last.2 = Some(String::from(
                        "the stated fit at the token rule's top was not taken, so the widest rung \
                         the room holds was fitted",
                    ));
                }
                self.first = kept;
                self.cut = false;
                Then::Again { reprice: false }
            }
        })
    }

    /// The passes laid and what each took: one line for one pass, and
    /// for more, why each after the first was laid.
    fn said(&self, states_floor: bool) -> String {
        let secs = |took: &std::time::Duration| took.as_secs_f64();
        let all: std::time::Duration = self.laid.iter().map(|(_, took, _)| *took).sum();
        // (a load whose fits seat its default unpriced compared its uniform
        // fit unpriced too: where it seats less than priced, the choice may
        // be another than a load pricing it from the first)
        let unpriced = if states_floor && !self.priced {
            "; laid without this program's default size beside them, which the fit taken \
             seats, so the uniform fit was compared as laid so"
        } else {
            ""
        };
        if self.laid.len() <= 1 {
            return format!(
                "the fits were laid in one pass, {:.1} s{unpriced}",
                secs(&all)
            );
        }
        let each: Vec<String> = (self.laid.iter())
            .map(|(priced, took, then)| {
                format!(
                    "{} {:.1} s{}",
                    if *priced {
                        "priced with the default size"
                    } else {
                        "laid"
                    },
                    secs(took),
                    then.as_ref()
                        .map(|then| format!(", then again: {then}"))
                        .unwrap_or_default()
                )
            })
            .collect();
        format!(
            "the fits were laid in {} passes, {:.1} s in all: {}{unpriced}",
            self.laid.len(),
            secs(&all),
            each.join("; ")
        )
    }
}

/// Whether the fit held from the token rule's top (`kept`) is served over
/// the fit taken after it at the widest rung (`taken`): where that seats
/// less of the default, or no more while both miss it, the token rule's
/// top is not given up for nothing. Where both seat it, or neither states
/// one, the pass's own choice stands.
fn keeps_first(taken: &[net::Floor], kept: &[net::Floor]) -> bool {
    match net::by_floor(taken, kept) {
        net::ByFloor::Uniform { .. } => true,
        net::ByFloor::Either => net::floor_short(kept).is_some(),
        net::ByFloor::Stated { .. } => false,
    }
}

/// Whether the fits' floors (`by_floor`) choose between two fits that
/// start, before the guard of a token pass fired whole stating neither its
/// lanes nor its length (`silent_guard`: the stated top narrower than the
/// uniform fit's, which could refuse a prompt the uniform fit serves). A
/// stated fit that seats the default goes first, said; one that misses it
/// too does not, as it would lose the prompts and still not seat it.
fn floor_goes_first(by_floor: net::ByFloor, silent_guard: bool) -> bool {
    match by_floor {
        net::ByFloor::Either => false,
        net::ByFloor::Stated { short } => !(silent_guard && short),
        net::ByFloor::Uniform { .. } => true,
    }
}

/// Whether the stated fit at the token rule's top (`cut`), not taken
/// beside the uniform fit (`uniform_taken`: it serves less, or refuses the
/// card), is fitted again at the widest rung the room holds before the
/// uniform fit is served: the token top is a candidate, and costs no load
/// its stated fit. So is one taken that misses its program's default size
/// (`stated_short`, [`net::floor_short`]).
fn refits_at_widest(cut: bool, uniform_taken: bool, stated_short: bool) -> bool {
    cut && (uniform_taken || stated_short)
}

/// The fewest rows a fire top of `tokens` keeps for the inputs as seated:
/// its [`fire_floor`], and a lane of them (`patches`, [`lane_tokens`] at
/// the whole of the seats, and the `text` riding beside them; none where a
/// lane's tokens are unbounded), never past the top itself.
fn seats_floor(tokens: u32, lanes: u32, uncut: u32, patches: u64, text: u64) -> u32 {
    let lane = match patches {
        0 => 0,
        patches => patches.saturating_add(text),
    };
    fire_floor(tokens, lanes, uncut)
        .max(u32::try_from(lane).unwrap_or(u32::MAX))
        .min(tokens)
}

/// The share `k / LANE_SCALE` of a lane's stated needs a voxel load seats
/// and its fire top, of `rungs` (each at least its [`fire_floor`]), where
/// `holds(rung, k)` says the room holds every class at share `k` beside a
/// fire of `rung` tokens and a lane at share `k` fires `lane_tokens(k)`.
/// One lane's voxels whole outrank a wider top: the share is the widest the
/// narrowest rung a lane of it fires at holds, and the top the widest rung
/// that holds them whole, or short of the whole that narrowest rung. A load
/// stating no lane's own seats it whole beside the widest rung that holds.
fn share_and_top(
    rungs: &[u32],
    per_lane: bool,
    lane_tokens: &(dyn Fn(u64) -> u64 + Sync),
    holds: impl Fn(u32, u64) -> bool + Sync,
) -> (u64, Option<u32>) {
    let at_rung = |k: u64| {
        let wanted = lane_tokens(k);
        rungs
            .iter()
            .copied()
            .find(|&rung| u64::from(rung) >= wanted)
    };
    let share = if per_lane {
        widest_lane_share(|k| at_rung(k).is_some_and(|rung| holds(rung, k)))
    } else {
        LANE_SCALE
    };
    let top = if share < LANE_SCALE {
        at_rung(share).or_else(|| rungs.first().copied())
    } else {
        split_top(rungs, |rung| holds(rung, share))
    };
    (share, top)
}

/// The widest of `rungs` (ascending) that `holds`, the narrowest where none
/// does ([`poem_compiler::split_tokens_and_voxels`]'s answer), its rungs
/// asked several a round ([`widest_holding`]).
fn split_top(rungs: &[u32], holds: impl Fn(u32) -> bool + Sync) -> Option<u32> {
    let &first = rungs.first()?;
    // (place `i` the rung before it, place 0 none: held by taking)
    let len = u64::try_from(rungs.len()).unwrap_or(u64::MAX);
    let at = widest_holding(0, len + 1, |i| {
        usize::try_from(i - 1).is_ok_and(|i| holds(rungs[i]))
    });
    Some(match at {
        0 => first,
        at => rungs[usize::try_from(at - 1).unwrap_or(0)],
    })
}

/// The widest `k` in `lo..hi` that `holds`, `lo` taken to hold and `hi` not,
/// as a bisection finds it where `holds` is monotone (each holds to a point
/// and none past it), but asking several points of the span a round side by
/// side ([`side_by_side`]), as many as the host has cores (up to
/// [`WAYS`]): each a fit's working set compiled and laid, so the rounds,
/// not the points, are what a load waits for. One core asks one point a
/// round, the bisection's own.
fn widest_holding(mut lo: u64, mut hi: u64, holds: impl Fn(u64) -> bool + Sync) -> u64 {
    let ways = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, WAYS);
    let ways = u64::try_from(ways).unwrap_or(1);
    while hi - lo > 1 {
        let gap = hi - lo;
        let asked = ways.min(gap - 1);
        let points: Vec<u64> = (1..=asked).map(|i| lo + gap * i / (asked + 1)).collect();
        let held = side_by_side(&points, |&k| holds(k));
        for (&k, held) in points.iter().zip(held) {
            if held {
                lo = k;
            } else {
                hi = k;
                break;
            }
        }
    }
    lo
}

/// The most points [`widest_holding`] asks a round.
const WAYS: usize = 15;

/// The widest common scale `s` in (0, 1] whose working set `bytes_at(s)`
/// keeps within `room`, as [`poem_compiler::scale_within`] bisects it
/// (`2^-SCALE_PROBES` apart, 0 where none fits), its probes asked several
/// a round ([`widest_holding`]).
fn scale_within(room: u64, bytes_at: impl Fn(f64) -> u64 + Sync) -> f64 {
    if bytes_at(1.0) <= room {
        return 1.0;
    }
    let steps = 1u64 << poem_compiler::SCALE_PROBES;
    let scale = |i: u64| i as f64 / steps as f64;
    scale(widest_holding(0, steps, |i| bytes_at(scale(i)) <= room))
}

/// The widest share `k / LANE_SCALE` of the lanes' stated needs that
/// `holds` (the room holds every class at it beside the token top): the
/// whole where it holds that, else the widest below; 0 where none does.
fn widest_lane_share(holds: impl Fn(u64) -> bool + Sync) -> u64 {
    if holds(LANE_SCALE) {
        return LANE_SCALE;
    }
    widest_holding(0, LANE_SCALE, holds)
}

/// The tokens one fire must hold of a lane seated at `share / LANE_SCALE`
/// of its stated needs: of the reading of the most, the patches of each clip
/// its classes attending patches read (`PerToken(n, d)`, `n / d` voxels a
/// token), at the most stated at the share. What one class reads lies over
/// one clip, however many inputs it is (a clip and the picture it opens on);
/// two classes' of one reading ride a pass together (a picture and its
/// references), and two readings' are passes of their own (the experts of a
/// schedule, each its own inputs). 0 where a lane's tokens are unbounded: no class attends
/// patches, none it reads states a most, or one reads an input stating nothing
/// or that its release states no most (a clip of any length; read
/// as stating nothing while the fit seats no lane of unbounded length).
fn lane_tokens(classes: &[VoxelClass], inputs: &[poem_ir::GuestInput], share: u64) -> u64 {
    use poem_exec::feeds::VoxelNeed;
    // (each such class, and the tokens of the clip it reads)
    let mut patched: Vec<(&VoxelClass, u128)> = Vec::new();
    for class in classes {
        let Some(VoxelNeed::PerToken(n, d)) = class.need else {
            continue;
        };
        let mut tokens = 0;
        for &id in &class.read {
            let rows = inputs.get(id).and_then(|input| input.rows);
            // (one whose release states no most, the fit reads
            // as stating nothing while it seats no lane of unbounded length)
            let Some(most) = rows.and_then(|rows| most_at(rows, share)) else {
                return 0;
            };
            let of = (u128::from(most) * u128::from(d)).div_ceil(u128::from(n.max(1)));
            tokens = of.max(tokens);
        }
        patched.push((class, tokens));
    }
    let readings: std::collections::BTreeSet<u64> = (patched.iter())
        .flat_map(|(class, _)| class.readings.iter().copied())
        .collect();
    let fired = |reading: u64| {
        // (classes reading an input alike read one clip)
        let mut clips: Vec<(Vec<usize>, u128)> = Vec::new();
        for (class, tokens) in (patched.iter()).filter(|(c, _)| c.readings.contains(&reading)) {
            let (mut read, mut most) = (class.read.clone(), *tokens);
            clips.retain(|(held, of)| {
                let one = held.iter().any(|id| read.contains(id));
                if one {
                    read.extend(held);
                    most = most.max(*of);
                }
                !one
            });
            clips.push((read, most));
        }
        clips.iter().map(|(_, of)| of).sum::<u128>()
    };
    let most = readings.into_iter().map(fired).max().unwrap_or(0);
    u64::try_from(most).unwrap_or(u64::MAX)
}

/// The widest token lane one fire holds: of each class whose rows read one
/// another or whose program states their most (a prompt a text encoder
/// reads), as many as that most or its position table (plbert's 512), no
/// more than the load's `context`; one row where neither bounds it, never
/// the context. 0 where no class is such (a causal prefill over a kv cache
/// is cut).
fn uncut_tokens(classes: &poem_ir::LaneClasses, context: u32) -> u32 {
    (classes.classes.iter())
        .filter(|class| class.voxel_rows.is_none() && class.whole)
        .map(|class| class.length().map_or(1, |rows| rows.min(context)))
        .max()
        .unwrap_or(0)
}

/// The rows every voxel class holds at once at one rung, beside the asked
/// top (`bytes` of a ladder at that rung): what a load seating each class
/// at one row count, not its own, serves. At least the ladder's clips.
fn uniform_seat(
    room: u64,
    ladder: &poem_compiler::VoxelLadder,
    bytes: impl Fn(&poem_compiler::VoxelLadder) -> u64,
) -> u32 {
    poem_compiler::voxels_within(room, ladder.max_clips, |rows| {
        bytes(&ladder.clone().at(rows))
    })
}

/// What one fire's working set is laid of in a load's fit: its tokens, its
/// voxel ladder (every field of it), whether the uniform fit's scratch is
/// counted, and the run its products' slab is laid at.
#[derive(Clone, PartialEq, Eq, Hash)]
struct LaidKey {
    tokens: u32,
    voxels: Option<(u32, Vec<u32>, u32, Vec<u32>)>,
    net: bool,
    anchor_run: u64,
}

impl LaidKey {
    fn of(
        tokens: u32,
        voxels: &Option<poem_compiler::VoxelLadder>,
        net: bool,
        anchor_run: u64,
    ) -> LaidKey {
        LaidKey {
            anchor_run,
            tokens,
            voxels: voxels.as_ref().map(|ladder| {
                let poem_compiler::VoxelLadder {
                    max_voxels,
                    buckets,
                    max_clips,
                    class_rows,
                } = ladder;
                (*max_voxels, buckets.clone(), *max_clips, class_rows.clone())
            }),
            net,
        }
    }
}

/// A token class a request's pass fires whole: it reads token or row
/// inputs, attends and reads no kv (nothing it reads carries over to a next
/// pass, so no fire cuts it, causal or not), and is no token lane read whole
/// ([`poem_ir::LaneClass::whole`]) and reads no position table. `rows`: it reads
/// a row input, a picture's text riding in its denoiser's fire beside the
/// patches (a denoiser's `context`); `stated`: the most a row input it reads
/// states (`rows = most(n)`), its longest pass,
/// by name. One stating none
/// is silent: under a narrower top than the uniform fit's it could be
/// refused where the uniform fit serves it, and [`net::worse`] would not
/// see it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WholePass {
    class: usize,
    rows: bool,
    stated: Option<(String, u32)>,
}

fn whole_passes(
    trace: &poem_ir::Trace,
    plan: &CompiledModel,
    classes: &poem_ir::LaneClasses,
) -> Vec<WholePass> {
    use poem_ir::{Def, InputAxis, Operation, RuntimeInput};
    let row_input = |def: &Def| match def {
        Def::Input(RuntimeInput::Guest {
            id,
            axis: InputAxis::Row,
            ..
        }) => Some(*id as usize),
        _ => None,
    };
    let reads = poem_exec::feeds::classes_reading(trace, plan, |def| {
        matches!(def, Def::Input(RuntimeInput::Tokens)) || row_input(def).is_some()
    });
    let beside = patches_read_beside(trace, classes);
    let rows = poem_exec::feeds::classes_reading(trace, plan, |def| {
        row_input(def).is_some_and(|id| beside.contains(&id))
    });
    // each row input stating its most, and the classes reading it
    let stated: Vec<(String, u32, poem_ir::check::classes::ClassSet)> = (trace.inputs.iter())
        .enumerate()
        .filter_map(|(id, input)| {
            let most = match input.rows? {
                poem_ir::RowCount::Exact(n) => n,
                rows => rows.most()?,
            };
            let readers =
                poem_exec::feeds::classes_reading(trace, plan, |def| row_input(def) == Some(id));
            Some((format!("`{}`", input.name), most, readers))
        })
        .collect();
    let attends =
        poem_exec::feeds::classes_running(trace, plan, |op| matches!(op, Operation::Attn(_)));
    let tabled = poem_exec::feeds::classes_running(trace, plan, |op| {
        matches!(op, Operation::Gather(poem_ir::Gather::Embed { ids, .. })
        if matches!(
            trace.values.get(ids.0 as usize).map(|value| &value.def),
            Some(Def::Input(RuntimeInput::Positions))
        ))
    });
    (classes.classes.iter().enumerate())
        .filter(|(class, lane)| {
            reads.contains(*class)
                && attends.contains(*class)
                && !lane.reads_kv
                && lane.voxel_rows.is_none()
                && !lane.whole
                && !tabled.contains(*class)
        })
        .map(|(class, _)| WholePass {
            class,
            rows: rows.contains(class),
            stated: (stated.iter())
                .filter(|(.., readers)| readers.contains(class))
                .map(|(name, most, _)| (name.clone(), *most))
                .max_by_key(|(_, most)| *most),
        })
        .collect()
}

/// The row inputs whose rows ride in a fire of a picture's patches: each
/// whose values reach an op a voxel class runs (a denoiser's `context`,
/// attended beside or across its patches in its lane). A row input read in
/// a pass of its own (a mask decoder's `image` embedding, read in no
/// voxel class's fire) rides beside no patches, whatever else the program
/// reads.
fn patches_read_beside(trace: &poem_ir::Trace, classes: &poem_ir::LaneClasses) -> Vec<usize> {
    use poem_ir::{Def, InputAxis, Operands as _, RuntimeInput, ValueId};
    let voxel_words: Vec<u64> = (classes.classes.iter())
        .filter(|class| class.voxel_rows.is_some())
        .flat_map(|class| class.words.iter().copied())
        .collect();
    let rows: Vec<usize> = (trace.values.iter())
        .filter_map(|value| match value.def {
            Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Row,
                ..
            }) => Some(id as usize),
            _ => None,
        })
        .collect();
    let mut operands: Vec<ValueId> = Vec::new();
    (rows.into_iter())
        .filter(|&id| {
            let mut reached = vec![false; trace.values.len()];
            for (at, value) in trace.values.iter().enumerate() {
                reached[at] = matches!(value.def, Def::Input(RuntimeInput::Guest { id: of, axis: InputAxis::Row, .. }) if of as usize == id);
            }
            // (a merge reaches what any of its arms reaches)
            fn holds(trace: &poem_ir::Trace, reached: &[bool], value: ValueId) -> bool {
                let at = value.0 as usize;
                reached.get(at).copied().unwrap_or(false)
                    || matches!(trace.values.get(at).map(|value| &value.def), Some(Def::Merge(arms))
                        if arms.iter().any(|&(arm, _)| holds(trace, reached, arm)))
            }
            trace.nodes.iter().any(|node| {
                operands.clear();
                node.op.inputs(&mut operands);
                if !operands.iter().any(|&value| holds(trace, &reached, value)) {
                    return false;
                }
                if voxel_words.iter().any(|&word| node.guard.holds(word)) {
                    return true;
                }
                operands.clear();
                node.op.outputs(&mut operands);
                for value in &operands {
                    if let Some(reached) = reached.get_mut(value.0 as usize) {
                        *reached = true;
                    }
                }
                false
            })
        })
        .collect()
}

/// The rows a whole lane's text adds to its fire beside its patches: where
/// its text rides in the denoiser's fire (a [`WholePass`] reading a row
/// input), the most that input states, else every text's length
/// (`lengths`: each stated, else the served context) summed; one lane's (a
/// guided pair the driver fires apart where together they do not fit).
/// Nothing where no text rides in it, or none is read whole.
fn riding_rows(lengths: Option<&[u32]>, passes: &[WholePass]) -> u64 {
    let riding: Vec<&WholePass> = passes.iter().filter(|pass| pass.rows).collect();
    if riding.is_empty() {
        return 0;
    }
    let stated = (riding.iter())
        .filter_map(|pass| pass.stated.as_ref().map(|(_, most)| u64::from(*most)))
        .max();
    stated
        .or_else(|| lengths.map(|lengths| lengths.iter().map(|&length| u64::from(length)).sum()))
        .unwrap_or(0)
}

/// The rows a whole lane's text adds to its fire beside its patches: where
/// every text encoder is read whole, what [`riding_rows`] counts (their
/// stated lengths); where one keeps kv ([`denoiser_text`]: a decoder
/// encoder alone, or one beside an encoder read whole), the prompts
/// [`picture_prompts`] counts for one picture, summed: the others'
/// lengths and its own rows. Nothing where no text rides.
fn lane_text(
    lengths: Option<&[u32]>,
    passes: &[WholePass],
    text: Option<Option<u32>>,
    context: u32,
) -> u64 {
    match text {
        None => riding_rows(lengths, passes),
        Some(_) => (picture_prompts(lengths.map(<[u32]>::to_vec), text, context).iter())
            .flatten()
            .map(|&rows| u64::from(rows))
            .sum(),
    }
}

/// The text a picture's denoiser reads beside its patches through a text
/// encoder that keeps kv, its length stated nowhere but by the denoiser's
/// input: where a class reading voxels also reads a row input (its prompt,
/// attended beside the patches in one fire) and a class reading no voxels
/// and read whole by no pass keeps kv, the most any such input states
/// (`None` where none states
/// one). `None` where every text encoder is read whole (its lengths are
/// the prompt), or no such class reads text: a program reading
/// pictures as patches of its own sequence, or none at all. (Which encoder
/// feeds which row input the trace does not say; one keeping kv at all is
/// what tells them apart.)
fn denoiser_text(
    trace: &poem_ir::Trace,
    plan: &CompiledModel,
    classes: &poem_ir::LaneClasses,
) -> Option<Option<u32>> {
    use poem_ir::{Def, InputAxis, RuntimeInput};
    let kept =
        |class: &poem_ir::LaneClass| class.reads_kv && class.voxel_rows.is_none() && !class.whole;
    if !classes.classes.iter().any(kept) {
        return None;
    }
    let denoisers: Vec<usize> = (classes.classes.iter().enumerate())
        .filter(|(_, class)| class.voxel_rows.is_some())
        .map(|(class, _)| class)
        .collect();
    let read: Vec<Option<u32>> = (trace.inputs.iter().enumerate())
        .filter(|(id, _)| {
            let readers = poem_exec::feeds::classes_reading(trace, plan, |def| {
                matches!(def, Def::Input(RuntimeInput::Guest {
                    id: input,
                    axis: InputAxis::Row,
                    ..
                }) if *input as usize == *id)
            });
            denoisers.iter().any(|&class| readers.contains(class))
        })
        .map(|(_, input)| match input.rows? {
            poem_ir::RowCount::Exact(n) => Some(n),
            rows => rows.most(),
        })
        .collect();
    (!read.is_empty()).then(|| read.into_iter().flatten().max())
}

/// The prompts each picture a fire carries, for the bar
/// ([`net::pages_bar`]) and its whole lane ([`lane_text`]): each text an
/// encoder reads whole at its length (`lengths`); and, where a text
/// encoder keeps kv, so no pass of it is read whole, one more prompt at
/// the rows its denoiser reads ([`denoiser_text`]): the most its row input
/// states, else the served `context`. A program reading pictures as patches
/// of its own sequence rides no text in a denoiser's fire: its bar stays
/// the uniform plan's sequences at the context.
fn picture_prompts(
    lengths: Option<Vec<u32>>,
    text: Option<Option<u32>>,
    context: u32,
) -> Option<Vec<u32>> {
    match text {
        None => lengths,
        Some(most) => {
            let mut prompts = lengths.unwrap_or_default();
            prompts.push(most.map_or(context, |most| most.min(context)));
            Some(prompts)
        }
    }
}

/// The rows a lane fires beside its patches: its `text` ([`lane_text`]), or
/// what the default's reads in every stream where that is more, and its
/// other streams' (a clip's sound), at the default's length.
fn beside_patches(text: u64, fire: Option<poem_ir::DefaultFire>) -> u64 {
    fire.map_or(text, |fire| {
        text.max(u64::from(fire.text)) + u64::from(fire.streams)
    })
}

/// The narrowest rung that holds `rows`: of those under the top chosen
/// (`rungs`), else of `every` rung the load may lay.
fn rung_of(rungs: &[u32], every: &[u32], rows: u64) -> Option<u32> {
    let holding = |of: &[u32]| {
        (of.iter().copied())
            .filter(|&at| u64::from(at) >= rows)
            .min()
    };
    holding(rungs).or_else(|| holding(every))
}

/// The least share of the lanes' stated needs that seats the default size
/// (`fire`): its voxels, of the most a lane of each picture's input states,
/// where a class reads it whole. The picture's are those a class attends the
/// patches of or that state their default size, and any
/// of their name (a decode's). One read a tile or a run a fire needs no share
/// of it. `None` where no class reads a picture so.
fn default_share(
    classes: &[VoxelClass],
    inputs: &[poem_ir::GuestInput],
    fire: poem_ir::DefaultFire,
) -> Option<u64> {
    use poem_exec::feeds::VoxelNeed;
    let read = |c: &VoxelClass| -> Vec<&poem_ir::GuestInput> {
        c.read.iter().filter_map(|&id| inputs.get(id)).collect()
    };
    let pictures: Vec<&str> = (classes.iter())
        .flat_map(|c| {
            let patched = matches!(c.need, Some(VoxelNeed::PerToken(..)));
            (read(c).into_iter()).filter(move |input| patched || input.default.is_some())
        })
        .map(|input| input.name.as_str())
        .collect();
    let least = (classes.iter())
        .filter(|c| {
            matches!(
                c.need,
                Some(VoxelNeed::PerToken(..) | VoxelNeed::PerLane(_, None))
            )
        })
        .flat_map(read)
        .filter(|input| pictures.contains(&input.name.as_str()))
        .filter_map(|input| input.rows?.most())
        .map(|most| (u64::from(fire.voxels) * LANE_SCALE).div_ceil(u64::from(most.max(1))))
        .max()
        .unwrap_or(1);
    (!pictures.is_empty()).then(|| least.clamp(1, LANE_SCALE))
}

/// The lanes of a request at the default size (`fire`) that fire together
/// under a `top`, its inputs as `seated`: none where a lane of it is past the
/// top, or past what an input holding its picture seats.
fn default_lanes(
    fire: poem_ir::DefaultFire,
    top: u32,
    seated: &[(usize, poem_ir::RowCount, poem_ir::RowCount)],
) -> u32 {
    let short = seated.iter().any(|(_, stated, seat)| {
        !matches!(seat, poem_ir::RowCount::Tiled { .. })
            && stated.most().is_some_and(|most| most >= fire.voxels)
            && seat.most().is_some_and(|most| most < fire.voxels)
    });
    if short {
        return 0;
    }
    (top / fire.lane().max(1)).min(fire.lanes)
}

/// The rows a picture's text stating no length rides at in a whole lane's
/// fire beside its `patches`: the `context`'s, past which no text
/// encoder's sequence runs, where a rung holding both `seats` a whole lane;
/// else what the widest rung seating a whole lane's patches leaves beside
/// them, no more than the context, and never under [`LEAST_TEXT`] rows (or
/// the context where less): a picture no prompt can go with is not served,
/// so the lane's share gives way for the text and the largest picture is
/// what seats beside it. `seats` holds at a rung or past none, so the rungs
/// past the first that does not are not asked.
fn riding_beside(
    patches: u64,
    context: u64,
    rungs: &[u32],
    mut seats: impl FnMut(u32) -> Result<bool>,
) -> Result<u64> {
    if let Some(&rung) = (rungs.iter()).find(|&&rung| u64::from(rung) >= patches + context)
        && seats(rung)?
    {
        return Ok(context);
    }
    let mut rides = 0;
    for &rung in rungs.iter().filter(|&&rung| u64::from(rung) >= patches) {
        if !seats(rung)? {
            break;
        }
        rides = (u64::from(rung) - patches).min(context);
    }
    Ok(rides.max(LEAST_TEXT.min(context)))
}

/// The rows a picture's text stating no length keeps beside its patches
/// where the context's would not seat a whole lane ([`riding_beside`]):
/// the sequence a picture's text encoder is cut to where it states one (a
/// `max_sequence_length` of 512 rows, whatever its position table holds),
/// so a prompt cut to it is served.
const LEAST_TEXT: u64 = 512;

/// Whether a load firing a pass whole that states no length of it is
/// served the uniform fit: where its top is under the longest such pass
/// the uniform fit serves, its top or the context, whichever is less (no
/// lane of the uniform fit holds more rows than the context, kv or not).
/// At that or more, no request the uniform fit serves is lost (a 512 top
/// under the uniform fit's 65536 and a 40960 context: the uniform fit's; a
/// 17867 top over a 4096 context: the stated fit's).
fn silent_pass_nets(top: u32, uniform_top: u32, context: u32) -> bool {
    top < uniform_top.min(context)
}

/// The voxel room a lane needing `whole` bytes is seated in, where the
/// configured `room` misses some of it: grown by what it misses, no more,
/// while the cache past it keeps `floor` of the room `after_weights`
/// leaves, and only where that is at most a fiftieth of the room (2%,
/// [`AS_MUCH`]); `None` where nothing is missing or it cannot grow.
/// A picture's guest state binds from the same pool as its prompts, and
/// its size is its driver's, unknown here: only a shortfall that leaves
/// the cache practically as it was may be taken from it. A lane missing
/// more stays short, and the uniform fit compares it.
fn grown_room(room: u64, whole: u64, after_weights: u64, floor: u64) -> Option<u64> {
    let missing = whole.saturating_sub(room);
    (missing > 0 && missing <= room / AS_MUCH && whole <= after_weights.saturating_sub(floor))
        .then_some(whole)
}

/// The part of a room within which another counts as holding as much:
/// `1 / AS_MUCH` of it, 2%. A picture's lane is seated whole at the cost of
/// up to that much of the cache's room ([`grown_room`]), and one fit's cache
/// room that much under another's is no loss ([`net::within`]).
const AS_MUCH: u64 = 50;

/// Each class's most rows, by class: the widest voxel value's rows past
/// which a kernel its fire binds declines it ([`taken_rows`]). A class the
/// fit seats no rows of its own (`lanes`: one reading no voxel input)
/// carves its values at the fire's widest voxel rows, so its bound holds
/// every seated class. A class whose program states a lane past its bound
/// is seated short of that lane, and a request past what it seats is
/// refused by name (or tiled, where its program states a tiling).
/// `u32::MAX` for a class seated none or bound by nothing. Every fit seats
/// a class within it (the stated fit, the uniform fit, and so the size
/// walk's), and the room a bound leaves goes to the cache.
fn class_bounds(
    trace: &poem_ir::Trace,
    plan: (&poem_compiler::CompiledModel, &poem_compiler::Budgets),
    lanes: &poem_ir::LaneClasses,
    packs: &crate::plugins::LoadedPacks,
) -> Vec<u32> {
    let taken = taken_rows(trace, plan, packs);
    let seated =
        |class: usize| (lanes.classes.get(class)).is_some_and(|lane| lane.voxel_rows.is_some());
    let widest = (taken.iter().enumerate())
        .filter(|&(class, _)| !seated(class))
        .filter_map(|(_, rows)| *rows)
        .min()
        .unwrap_or(u32::MAX);
    (0..taken.len())
        .map(|class| {
            if !seated(class) {
                return u32::MAX;
            }
            taken[class].unwrap_or(u32::MAX).min(widest)
        })
        .collect()
}

/// Each class's most rows (its widest voxel value's) at which every op it
/// makes that binds a kernel pack is taken by the pack's `configure`, at
/// the rows those rows carve its values (a value of scale `n/d` in a class
/// growing `gn/gd`, `rows * n * gd / (d * gn)` of them): a guard that
/// declines past a size (`conv.upsample`'s output past `i32::MAX`
/// elements) bounds the class, an op taken at any rows or at none does not.
/// `None` for a class no guard bounds; every class's where no device is.
fn taken_rows(
    trace: &poem_ir::Trace,
    (plan, budgets): (&poem_compiler::CompiledModel, &poem_compiler::Budgets),
    packs: &crate::plugins::LoadedPacks,
) -> Vec<Option<u32>> {
    let growth = poem_compiler::arena::voxel_growth(trace, &plan.classes);
    #[cfg(feature = "device")]
    {
        let carved = poem_compiler::arena::value_rows(trace, &plan.classes, &plan.voxel_growth);
        let scale: Vec<Option<(u32, u32)>> = (trace.values.iter())
            .map(|decl| match &decl.ty {
                poem_ir::Ty::Tensor { shape, .. } => {
                    shape.first().and_then(|dim| dim.voxel_scale())
                }
                poem_ir::Ty::Struct(_) => None,
            })
            .collect();
        let (scale, carved) = (&scale, &carved);
        poem::star::pattern::configure_scope(|| {
            (growth.iter().enumerate())
                .map(|(class, &(gn, gd))| {
                    let rows_at = |r: u32| {
                        move |value: poem_ir::ValueId| match scale[value.0 as usize] {
                            Some((n, d)) => u32::try_from(
                                (u128::from(r) * u128::from(n) * u128::from(gd))
                                    .div_ceil(u128::from(d) * u128::from(gn)),
                            )
                            .unwrap_or(u32::MAX),
                            None => (carved.get(value.0 as usize).copied().flatten())
                                .map_or(0, |rows| {
                                    u32::try_from(rows.max(budgets)).unwrap_or(u32::MAX)
                                }),
                        }
                    };
                    (trace.nodes.iter().enumerate())
                        .filter(|(at, _)| {
                            (plan.classes.node_mask.get(*at))
                                .is_some_and(|mask| mask.contains(class))
                        })
                        .filter_map(|(_, node)| {
                            let taken = |r: u32| {
                                let rows = rows_at(r);
                                crate::dispatch::pack_call::pack_call(&node.op, &rows)
                                    .filter(|call| packs.has_primitive(&call.symbol))
                                    .map(|call| packs.stated_scratch(trace, &call, &rows).taken)
                            };
                            // (taken at one row, declined at the most: the
                            // widest it takes between)
                            if !taken(1)? || taken(u32::MAX)? {
                                return None;
                            }
                            let (mut lo, mut hi) = (1u32, u32::MAX);
                            while hi - lo > 1 {
                                let mid = lo + (hi - lo) / 2;
                                if taken(mid) == Some(true) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            Some(lo)
                        })
                        .min()
                })
                .collect()
        })
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (budgets, packs);
        vec![None; growth.len()]
    }
}

/// The bytes of `trace`'s voxel inputs' rows a fire of `compiled` at
/// `ladder` lays, as the store lays them (`voxels::Store::reserve`): at the
/// widest reading class's input rows, its widest value's over its growth,
/// not the ladder's rung (a codec decoder growing a frame to thousands of
/// samples reads one row of them).
fn seat_bytes(
    trace: &poem_ir::Trace,
    compiled: &poem_compiler::CompiledModel,
    ladder: &poem_compiler::VoxelLadder,
) -> u64 {
    crate::voxels::Seat::laid(trace, compiled, ladder).payload_bytes()
}

/// `class`'s bound in `bounds` ([`class_bounds`]); none past the end.
fn bound(bounds: &[u32], class: usize) -> u32 {
    bounds.get(class).copied().unwrap_or(u32::MAX)
}

/// `ladder` with each class held to its bound ([`class_bounds`]): a class
/// past it carries rows of its own, a seated class (one of `classes`) no
/// kernel bounds the ladder's, a class the fit seats none none; `ladder`
/// as it is where none passes.
fn bounded(
    ladder: poem_compiler::VoxelLadder,
    bounds: &[u32],
    classes: &[VoxelClass],
) -> poem_compiler::VoxelLadder {
    let seated = |class: usize| classes.iter().any(|held| held.class == class);
    let rows: Vec<u32> = (0..bounds.len())
        .map(|class| match bounds[class] {
            u32::MAX if !seated(class) => 0,
            bound => (ladder.class_rows.get(class).copied())
                .filter(|&rows| rows > 0)
                .unwrap_or(ladder.max_voxels)
                .min(bound),
        })
        .collect();
    if (0..bounds.len()).all(|class| bounds[class] >= ladder.max_voxels) {
        return ladder;
    }
    ladder.with_class_rows(rows)
}

/// The rows a voxel class of growth `(n, d)` is held to before any fit:
/// for one stating no need, a voxel for each of the `max_clips` clips a
/// fire carries, grown, so a fire of every clip finds a row for each. A
/// stated class is held to nothing past its need: a fire whose clips its
/// rows do not hold goes as fewer clips, more fires (the batcher seats
/// clips up to the rows a fire of the class holds, and refuses by name a
/// request whose own clips pass them), so its need is its seat.
fn clip_floor(max_clips: u32, (n, d): (u32, u32), stated: bool) -> u32 {
    if stated {
        return 0;
    }
    u32::try_from((u64::from(max_clips) * u64::from(n)).div_ceil(u64::from(d.max(1))))
        .unwrap_or(u32::MAX)
        .max(max_clips)
}

/// `classes`, each held to at least `seat` rows: a class stating no need
/// at `seat`, one stating a need at the fire top `tokens` at the lesser of
/// that need and `seat`; none past its bound ([`class_bounds`]).
fn held_to(classes: &[VoxelClass], seat: u32, tokens: u32, bounds: &[u32]) -> Vec<VoxelClass> {
    (classes.iter())
        .map(|class| {
            let held = class
                .rows_needed(tokens, 1)
                .map_or(seat, |need| need.min(seat))
                .min(bound(bounds, class.class));
            VoxelClass {
                floor: class.floor.max(held),
                ..class.clone()
            }
        })
        .collect()
}

/// `most` at `share / LANE_SCALE` of it, rounded up.
fn at_share(most: u64, share: u64) -> u64 {
    u64::try_from((u128::from(most) * u128::from(share)).div_ceil(u128::from(LANE_SCALE)))
        .unwrap_or(u64::MAX)
}

/// The most a lane of `rows` reads at `share / LANE_SCALE` of it
/// ([`at_share`]): one run of a clip read in runs the share of the clip, up to the run, at least one; none where
/// it states no most.
fn most_at(rows: poem_ir::RowCount, share: u64) -> Option<u64> {
    match rows {
        poem_ir::RowCount::Sized { most, of: Some(of) } => {
            Some(at_share(u64::from(of), share).clamp(1, u64::from(most)))
        }
        rows => rows.most().map(|most| at_share(u64::from(most), share)),
    }
}

/// The inputs seated whole whatever the share, by id: each stating its most
/// that only classes of a lane's own read (a clip's sound, its decoder's), the
/// narrowest first, where the room `holds` it whole beside those kept
/// before it; and every input no class of voxels reads: a row input's rows
/// are its own pass's, never cut to the share of a clip of its name.
/// What a class of patches reads is the picture the share is of, and an
/// input of its name goes with it. The rows a lane fires together are its
/// driver's to hold to the top (`model.max-pass-rows()`).
fn kept_whole(
    classes: &[VoxelClass],
    inputs: &[poem_ir::GuestInput],
    mut holds: impl FnMut(&[usize]) -> bool,
) -> Vec<usize> {
    use poem_exec::feeds::VoxelNeed;
    let readers = |id: usize| classes.iter().filter(move |c| c.read.contains(&id));
    let own = |name: &str| {
        (inputs.iter().enumerate())
            .filter(|(_, input)| input.name == name)
            .flat_map(|(id, _)| readers(id))
            .all(|c| matches!(c.need, Some(VoxelNeed::PerLane(_, None))))
    };
    let mut stated: Vec<(u32, usize)> = (inputs.iter().enumerate())
        .filter(|(id, input)| readers(*id).next().is_some() && own(&input.name))
        .filter_map(|(id, input)| match input.rows? {
            poem_ir::RowCount::Most(n) | poem_ir::RowCount::Sized { most: n, of: None } => {
                Some((n, id))
            }
            _ => None,
        })
        .collect();
    stated.sort_unstable();
    let mut kept: Vec<usize> = Vec::new();
    for (_, id) in stated {
        kept.push(id);
        if !holds(&kept) {
            kept.pop();
        }
    }
    kept.extend((0..inputs.len()).filter(|&id| readers(id).next().is_none()));
    kept
}

/// Each voxel input stating `most(n)` voxels a lane, by id, with what it
/// states and what a deployment seating `share / LANE_SCALE` of its lanes'
/// needs serves of it ([`seat_of`]): a tiled input one fire of
/// `fire / LANE_SCALE` of it, at least its tile; none where it seats the
/// whole, or no share at all. An input stating its makers' largest
/// (`made_for(n)`), which refuses nothing, is stated its seat at any share
/// but none, the whole too, as the `most` a lane past it is refused by: the
/// need its classes are laid for. Those `kept` ([`kept_whole`]) are seated
/// whole at any share.
fn seated_inputs(
    inputs: &[poem_ir::GuestInput],
    kept: &[usize],
    share: u64,
    fire: u64,
    whole: u64,
) -> Vec<(usize, poem_ir::RowCount, poem_ir::RowCount)> {
    let at = |n: u32, k: u64| u32::try_from(u64::from(n) * k / LANE_SCALE).unwrap_or(n);
    (inputs.iter().enumerate())
        .filter_map(|(id, input)| {
            let stated = input.rows?;
            let share = if kept.contains(&id) {
                LANE_SCALE
            } else {
                share
            };
            let seated = match stated {
                // (at no share a class is seated at what the others leave
                // ([`VoxelClass::lane_scaled`]), no stated figure of it)
                poem_ir::RowCount::Most(n) if share < LANE_SCALE && share > 0 => {
                    let seated = seat_of(u64::from(n), share, LANE_SCALE, whole);
                    poem_ir::RowCount::Most(u32::try_from(seated).unwrap_or(n))
                }
                poem_ir::RowCount::Sized { most: n, of: None } if share > 0 => {
                    let seated = seat_of(u64::from(n), share, LANE_SCALE, whole);
                    poem_ir::RowCount::Most(u32::try_from(seated).unwrap_or(n))
                }
                // (one run of a clip read in runs: the clip's share, up to
                // the run, still a run a pass past which is refused)
                poem_ir::RowCount::Sized {
                    most: n,
                    of: Some(of),
                } if share > 0 => {
                    let seated = seat_of(u64::from(of), share, LANE_SCALE, whole);
                    poem_ir::RowCount::Sized {
                        most: u32::try_from(seated).unwrap_or(n).min(n),
                        of: Some(of),
                    }
                }
                poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most,
                    sized: true,
                } if share > 0 => poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most: (at(most, share) / multiple.max(1) * multiple).max(multiple),
                    sized: false,
                },
                poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most,
                    sized: false,
                } if share < LANE_SCALE => poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most: at(most, share).max(1),
                    sized: false,
                },
                poem_ir::RowCount::Tiled { most, tile } if fire < LANE_SCALE => {
                    poem_ir::RowCount::Tiled {
                        most: at(most, fire).max(tile),
                        tile,
                    }
                }
                _ => return None,
            };
            Some((id, stated, seated))
        })
        .collect()
}

/// A lane's seat of a need of `most` at the share `k / of`: at least one,
/// and the whole of one no wider than `whole`. That is the token pass no fire cuts
/// ([`uncut_tokens`]): every stated input no wider than it, in its own
/// voxels, is seated whole, whether or not it rides that pass (a speech
/// model's phonemes do; a small per-lane input that does not is seated whole too,
/// and the fit charges it whole, so the room still balances). The share
/// takes only the wider ones (a sentence's frames' samples), so a sentence
/// the load served before the share is still seated.
fn seat_of(most: u64, k: u64, of: u64, whole: u64) -> u64 {
    let scaled = (u128::from(most) * u128::from(k) / u128::from(of.max(1))) as u64;
    if most <= whole { most } else { scaled }.max(1)
}

impl VoxelClass {
    /// This class with a need that is a lane's own (`PerLane`) taken at
    /// `k / of` of it (none at all, its floor, at 0), whole where no wider
    /// than `whole` ([`seat_of`]), and one reading a tiled input (`Tiled`) at one
    /// fire of `fire / of` of it, at least a tile; any other as it is.
    fn lane_scaled(&self, k: u64, fire: u64, of: u64, whole: u64) -> VoxelClass {
        use poem_exec::feeds::VoxelNeed;
        let at = |v: u64, k: u64| (u128::from(v) * u128::from(k) / u128::from(of.max(1))) as u64;
        let need = match self.need {
            Some(VoxelNeed::PerLane(..)) if k == 0 => None,
            Some(VoxelNeed::PerLane(v, None)) => {
                Some(VoxelNeed::PerLane(seat_of(v, k, of, whole), None))
            }
            // (one run of a clip read in runs: the clip's share, up to the
            // run)
            Some(VoxelNeed::PerLane(run, Some(clip))) => Some(VoxelNeed::PerLane(
                seat_of(clip, k, of, whole).min(run),
                None,
            )),
            Some(VoxelNeed::Tiled { most, tile }) => {
                Some(VoxelNeed::PerLane(at(most, fire).max(tile), None))
            }
            need => need,
        };
        VoxelClass {
            need,
            ..self.clone()
        }
    }

    /// The rows a fire of `tokens` tokens and `clips` clips needs of it
    /// (what it reads, grown), where it states a need.
    fn rows_needed(&self, tokens: u32, clips: u32) -> Option<u32> {
        let (n, d) = self.growth;
        let voxels = self.need?.voxels(tokens, clips);
        Some(
            u32::try_from((voxels * u64::from(n)).div_ceil(u64::from(d.max(1))))
                .unwrap_or(u32::MAX)
                .max(self.floor),
        )
    }

    /// Each class's rows (`rows`, by class) and the voxels they read, said.
    fn said(classes: &[VoxelClass], rows: &[u32]) -> String {
        classes
            .iter()
            .map(|c| {
                let (n, d) = c.growth;
                let input = u64::from(rows[c.class]) * u64::from(d) / u64::from(n.max(1));
                format!(
                    "class {} (`{}`): {} rows ({input} voxels in)",
                    c.class, c.input, rows[c.class]
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// `apart`'s answer, where there is one to ask, beside `here`'s: the two
/// asked at once, `apart` on a thread of its own.
fn beside<A: Send, B>(
    apart: Option<impl FnOnce() -> A + Send>,
    here: impl FnOnce() -> B,
) -> (Option<A>, B) {
    std::thread::scope(|scope| {
        let apart = apart.map(|apart| scope.spawn(apart));
        let here = here();
        let apart = apart
            .map(|apart| (apart.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        (apart, here)
    })
}

/// `f` of each of `items`, in their order, over the host's threads: each
/// item's work its own, none shared.
fn side_by_side<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 32)
        .min(items.len().max(1));
    let mut done: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let f = &f;
                scope.spawn(move || {
                    (t..items.len())
                        .step_by(threads)
                        .map(|at| (at, f(&items[at])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    done.sort_unstable_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, r)| r).collect()
}

/// The widest fire whose lanes of `rows` prompt rows put no more (lane,
/// value head) blocks of the trace's widest chunked gated delta walk than the
/// card has SMs; `None` where `rows` is 0 or the trace has no such walk.
fn walk_fire_fit(trace: &poem_ir::Trace, rows: u32, sms: u32) -> Option<u32> {
    if rows == 0 {
        return None;
    }
    let heads = trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta { v_heads, .. }) => Some(*v_heads),
            _ => None,
        })
        .max()?;
    Some((sms / heads.max(1)).max(1) * rows)
}

/// The pinned bytes a staging slot gives the masks one fire's lanes state:
/// [`crate::inputs::MASK_ALLOWANCE`], or a test's.
fn mask_allowance(knobs: &crate::Knobs) -> u64 {
    #[cfg(feature = "test-pins")]
    if let Some(bytes) = knobs.mask_allowance {
        return bytes;
    }
    let _ = knobs;
    crate::inputs::MASK_ALLOWANCE
}

/// The activation rungs below the largest (SPEC decision 6): for every
/// power of two of tokens, the largest bucket at most that many tokens and
/// its carve, where that carve is smaller than the arena for every fire.
/// Smallest first.
pub(super) fn activation_rungs(
    trace: &poem_ir::Trace,
    budgets: &Budgets,
    compiled: &CompiledModel,
) -> Result<Vec<(u32, poem_compiler::ArenaMap)>> {
    let max = budgets.tokens.max_tokens;
    let mut tokens: Vec<u32> = engine::memory::rungs(1, max)
        .into_iter()
        .filter_map(|rung| {
            budgets
                .tokens
                .buckets
                .iter()
                .copied()
                .filter(|&bucket| bucket <= rung && bucket < max)
                .max()
        })
        .collect();
    tokens.dedup();
    let mut rungs = Vec::new();
    for rung in tokens {
        let map = if rung == 1 {
            poem_compiler::arena_decode_rung(trace, budgets, compiled, rung)?
        } else {
            poem_compiler::arena_rung(trace, budgets, compiled, rung)?
        };
        if map.bytes < compiled.arena.bytes {
            rungs.push((rung, map));
        }
    }
    Ok(rungs)
}

#[cfg(test)]
mod main_seat_tests {
    use super::{
        VoxelClass, grown_room, held_to, riding_beside, riding_rows, scale_within, split_top,
        widest_holding,
    };
    use poem_compiler::{Budget, Budgets, DeviceProfile};

    /// A whole lane's fire holds its text beside its patches where the text
    /// rides in it: a 2048² picture fires 16384 patches and its text's
    /// stated rows (32: 16416, past a 16384 rung); the most its `context` states,
    /// where it states one, over the encoders' lengths; one lane's, a
    /// guided pair fired apart where it does not fit; a text read in a fire
    /// of its own (sdxl's), or where no text is read whole, adds none.
    #[test]
    fn a_whole_lanes_fire_holds_the_text_riding_in_it() {
        let pass = |rows, stated: Option<u32>| super::WholePass {
            class: 3,
            rows,
            stated: stated.map(|most| ("`context`".to_string(), most)),
        };
        assert_eq!(16384 + riding_rows(Some(&[32]), &[pass(true, None)]), 16416);
        assert_eq!(riding_rows(Some(&[256, 77]), &[pass(true, None)]), 333);
        assert_eq!(riding_rows(Some(&[256, 77]), &[pass(true, Some(512))]), 512);
        assert_eq!(riding_rows(Some(&[77]), &[pass(false, None)]), 0);
        // no text read whole
        assert_eq!(riding_rows(None, &[pass(true, None)]), 0);
    }

    /// A picture's prompts, for the cache room's bar, where its text rides
    /// in its denoiser's fire through an encoder keeping kv (no pass of it
    /// read whole, so no lengths): one prompt a picture, at the most its row
    /// input states (no more than the context), else the served context.
    /// Lengths an encoder reads whole are taken as they are, and a load
    /// whose denoiser reads no text has none, its bar the uniform plan's sequences.
    #[test]
    fn a_pictures_prompts_are_the_rows_its_denoiser_reads() {
        use super::picture_prompts;
        // (z_image's text states no length: the 4096 context)
        assert_eq!(picture_prompts(None, Some(None), 4096), Some(vec![4096]));
        // (krea2's 546, stated)
        assert_eq!(
            picture_prompts(None, Some(Some(546)), 4096),
            Some(vec![546])
        );
        assert_eq!(
            picture_prompts(None, Some(Some(8192)), 4096),
            Some(vec![4096])
        );
        // (every encoder read whole states its own: flux's T5 and CLIP)
        assert_eq!(
            picture_prompts(Some(vec![512, 77]), None, 4096),
            Some(vec![512, 77])
        );
        // (one keeping kv beside one read whole: hunyuan_video's Llama,
        // stating no length, beside its CLIP's 77)
        assert_eq!(
            picture_prompts(Some(vec![77]), Some(None), 4096),
            Some(vec![77, 4096])
        );
        // (no text rides: a chat reading pictures in its own sequence)
        assert_eq!(picture_prompts(None, None, 4096), None);
        // z_image on the L40S: its encoder keeps 560 MiB a sequence at the
        // 4096 context (the uniform fit's 512 of them: 286720 MiB); a 2048² lane is
        // 16384 patches, at most four a 65536-token fire. Its own room,
        // 12784 MiB, is under the uniform fit's 13987 but over its pictures' prompts:
        // it is taken, where the uniform plan's sequences made it the uniform fit's.
        let mib = 1u64 << 20;
        let bar = super::net::pages_bar(Some(560 * mib), 512, 65536, 16384, 286720 * mib);
        assert_eq!(bar, 4 * 560 * mib);
        let served = |room: u64| super::net::Served {
            lanes: Vec::new(),
            readings: Vec::new(),
            slots: 512,
            clips: 512,
            context: 4096,
            room,
            floors: Vec::new(),
        };
        assert_eq!(
            super::net::worse(&served(12784 * mib), &served(13987 * mib), bar),
            None
        );
        let sequences = super::net::pages_bar(None, 512, 65536, 16384, 286720 * mib);
        assert!(super::net::worse(&served(12784 * mib), &served(13987 * mib), sequences).is_some());
    }

    /// The trace tells a picture's text riding in its denoiser's fire from
    /// a chat reading pictures: z_image's `context`, read beside its
    /// patches, rides (stating no most, so at the context), and a chat
    /// model reading pictures as patches of its own sequence rides none.
    #[test]
    fn a_picture_programs_text_rides_and_a_chats_pictures_do_not() {
        use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder};
        let text = |name: &str| {
            let program = poem_compiler::catalog::parse(name).unwrap_or_else(|| panic!("{name}"));
            let trace = program.trace(poem_ir::Platform::Cuda);
            let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
            let compiled = poem_compiler::compile_axes(&trace, &budgets, &DeviceProfile::default())
                .unwrap_or_else(|why| panic!("{name}: {why}"));
            let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
            super::denoiser_text(&trace, &compiled, &classes)
        };
        assert_eq!(text("z_image-bf16-kv-bf16"), Some(None));
        assert_eq!(text("qwen3_vl-bf16-kv-bf16"), None);
    }

    /// A picture's whole lane is its largest picture's patches and the text
    /// its denoiser reads beside them. Where a text encoder keeps kv, that
    /// text is no less than the longest prompt its driver admits (its
    /// meta's `text.max_tokens`, padded out as it pads, no longer than the
    /// context; the context where it cuts nowhere; none where its meta names
    /// no prompt, as haru's frames read one row of its own): z_image's prompt, read
    /// only in its denoiser's fire, states no most, so the lane counts the
    /// 4096 rows of the context beside 2048²'s 16384 patches, past the 512
    /// its driver admits, and its top is a rung of at least 20480, where one
    /// of 16384 a prompt of 32 rows overran. Where every text encoder is
    /// read whole (flux, sd35, wan2), the lane is counted as before, to the
    /// row. A program whose latents state no most (flux3's) has no whole
    /// lane to seat. A row input read in a pass of no patches' fire rides
    /// beside none: sam2's mask decoder reads `image` and `features` apart
    /// from its 1024² picture's 65536 patches, which the widest top holds
    /// whole.
    #[test]
    fn a_pictures_whole_lane_holds_the_longest_prompt_its_driver_admits() {
        use super::{LANE_SCALE, VoxelClass, clip_floor, denoiser_text, lane_text, lane_tokens};
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let context = 4096u32;
        // the longest prompt the driver admits, as its meta states it: its
        // `text`'s cut, padded out; or, where its prompts are `conditions`
        // (each encoding cut or padded to its `tokens`), the most rows any
        // of them writes, a pooled encoding's one
        let admitted = |meta: &str| -> u64 {
            let meta: serde_json::Value = serde_json::from_str(meta).expect("meta reads");
            let conditions = meta["conditions"].as_array().map(|conditions| {
                (conditions.iter())
                    .flat_map(|condition| condition["blocks"].as_array().into_iter().flatten())
                    .map(|block| {
                        (block.as_array().into_iter().flatten())
                            .map(|encoding| match encoding["rows"].as_str() {
                                Some("end") => 1,
                                _ => encoding["tokens"].as_u64().unwrap_or(0),
                            })
                            .max()
                            .unwrap_or(0)
                    })
                    .max()
                    .unwrap_or(0)
            });
            let text = &meta["text"];
            if text.is_null() && conditions.is_none() {
                return 0;
            }
            let most = (text["max_tokens"].as_u64())
                .or(conditions)
                .unwrap_or(u64::from(context));
            let multiple = text["pad"]["multiple"].as_u64().unwrap_or(1).max(1);
            most.div_ceil(multiple)
                .saturating_mul(multiple)
                .min(u64::from(context))
        };
        let lanes =
            poem_compiler::testing::over_traced(&formats, poem_ir::Platform::Cuda, |row, trace| {
                let ladder = poem_compiler::VoxelLadder::of(trace, Some(65536), None, 4)?;
                let mut budgets =
                    poem_compiler::Budgets::of(poem_compiler::Budget::new(4, context))
                        .with_voxels(ladder.clone());
                // (an edit's text encoder sees its pictures: P-Image's, H3's)
                if let Some(patches) = crate::tune::patches(trace, 4) {
                    budgets = budgets.with_patches(patches);
                }
                let plan = poem_compiler::compile_axes(
                    trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .unwrap_or_else(|why| panic!("{} does not compile: {why}", row.name));
                let classes = poem_exec::feeds::lane_classes(trace, &plan, &[]);
                let text = denoiser_text(trace, &plan, &classes);
                let needs = poem_exec::feeds::voxel_needs(trace, &plan);
                let fitted: Vec<VoxelClass> = (classes.classes.iter().enumerate())
                    .filter(|(_, class)| class.voxel_rows.is_some())
                    .map(|(class, _)| {
                        let growth = plan.voxel_growth.get(class).copied().unwrap_or((1, 1));
                        let stated = needs.iter().find(|need| need.class == class);
                        let need = stated.and_then(|need| need.need);
                        VoxelClass {
                            class,
                            growth,
                            floor: clip_floor(ladder.max_clips, growth, need.is_some()),
                            need,
                            input: stated.map_or_else(String::new, |need| need.input.clone()),
                            read: stated.map_or_else(Vec::new, |need| {
                                need.read.iter().map(|&id| id as usize).collect()
                            }),
                            readings: poem_exec::feeds::readings_of(
                                &trace.facts,
                                &classes.classes[class].words,
                            ),
                        }
                    })
                    .collect();
                let lengths: Vec<u32> = (classes.classes.iter())
                    .filter(|class| class.voxel_rows.is_none() && class.whole)
                    .map(|class| class.length().map_or(context, |rows| rows.min(context)))
                    .collect();
                let lengths = (!lengths.is_empty()).then_some(lengths);
                let passes = super::whole_passes(trace, &plan, &classes);
                let patches = lane_tokens(&fitted, &trace.inputs, LANE_SCALE);
                let rides = lane_text(lengths.as_deref(), &passes, text, context);
                let before = super::riding_rows(lengths.as_deref(), &passes);
                let prompts = super::picture_prompts(lengths.clone(), text, context);
                Some((
                    row.name.clone(),
                    (patches, rides, admitted(&row.meta())),
                    (text.is_some(), before, prompts == lengths),
                ))
            });
        type Lane = (String, (u64, u64, u64), (bool, u64, bool));
        let lanes: Vec<Lane> = lanes.into_iter().flatten().collect();
        let row = |name: &str| {
            (lanes.iter())
                .find(|(at, ..)| at.starts_with(&format!("{name}-")))
                .unwrap_or_else(|| panic!("no `{name}` among {lanes:?}"))
        };
        let of = |name: &str| row(name).1;
        // every text encoder read whole: the lane and the bar as before
        for name in ["flux", "sd35", "wan2"] {
            let (_, (_, rides, _), (kv, before, same)) = row(name);
            assert!(!kv && *rides == *before && *same, "{name}: {:?}", row(name));
        }
        // z_image: 2048² is 128² patches; its prompt states no most (the
        // context), its driver admits 512
        assert_eq!(of("z_image"), (16384, 4096, 512));
        // sam2: a picture of 1024² is 4096 patches; its mask decoder's
        // `image` and `features` rows are read in a pass of their own, in no
        // fire of the patches, and ride beside none of them
        assert_eq!((of("sam2").0, of("sam2").1), (4096, 0));
        let rungs: Vec<u32> = (9..=16).map(|p| 1u32 << p).collect();
        let needed = |lane: u64| {
            (rungs.iter())
                .find(|&&rung| u64::from(rung) >= lane)
                .copied()
        };
        assert_eq!(needed(16384 + 512), Some(32768));
        // (a whole lane may be the widest top's, not past it)
        assert_eq!(needed(65536), Some(65536));
        for name in ["flux2", "krea2", "qwen_image", "z_image"] {
            assert!(of(name).0 > 0 && row(name).2.0, "{name}: {:?}", row(name));
        }
        // every whole lane beside a text encoder keeping kv counts at least
        // the longest prompt its driver admits
        for (name, (patches, rides, admitted), (kv, ..)) in &lanes {
            assert!(
                !*kv || *patches == 0 || rides >= admitted,
                "{name}: {patches} patches, {rides} text rows counted, {admitted} admitted"
            );
        }
    }

    /// A search asking several points a round finds what the bisection it
    /// stands for finds, to the row: the widest share, the top's rung and
    /// the common scale, at every boundary of a span and on any cores.
    #[test]
    fn a_search_asking_several_points_a_round_finds_what_bisection_does() {
        let bisect = |mut lo: u64, mut hi: u64, holds: &dyn Fn(u64) -> bool| {
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if holds(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        for span in [2u64, 3, 7, 64, 1000, 65536] {
            for edge in (0..span).step_by(usize::try_from(span / 50 + 1).unwrap_or(1)) {
                let holds = |k: u64| k <= edge;
                assert_eq!(
                    widest_holding(0, span, holds),
                    bisect(0, span, &holds),
                    "{span} {edge}"
                );
            }
        }
        let rungs = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
        for most in [0, 512, 700, 4096, 65535, 65536, 1 << 20] {
            let holds = |rung: u32| rung <= most;
            assert_eq!(
                split_top(&rungs, holds),
                poem_compiler::split_tokens_and_voxels(&rungs, holds),
                "{most}"
            );
        }
        assert_eq!(split_top(&[], |_| true), None);
        for room in [0u64, 1, 333, 4095, 4096, 1 << 20, 4_000_000] {
            let bytes = |s: f64| (s * 4_000_000.0) as u64 + 7;
            assert_eq!(
                scale_within(room, bytes).to_bits(),
                poem_compiler::scale_within(room, bytes).to_bits(),
                "{room}"
            );
        }
    }

    /// A picture's text stating no length rides at the served context
    /// where a whole lane seats beside it: z_image at 2048² (16384 patches,
    /// its `context` stating only a multiple of 32) at a 4096 context
    /// fires 20480 tokens, past the 16384 rung, at the 32768 one; where that
    /// seats no whole lane, at what a wider rung leaves beside its patches,
    /// and at least 512 rows, the picture giving way for them. qwen_image,
    /// its release stating no length either, at 1024² a guided pair of
    /// 4096 patches each: 12288 tokens within its 17867 top.
    #[test]
    fn a_text_stating_no_length_rides_at_the_context_where_its_lane_seats() {
        let rungs = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
        let up_to = |most: u32| move |rung: u32| Ok(rung <= most);
        let rides = |patches, context, rungs: &[u32], most| {
            riding_beside(patches, context, rungs, up_to(most)).ok()
        };
        // (the lengths the load fills in: each stated, else the context)
        let pass = super::WholePass {
            class: 3,
            rows: true,
            stated: None,
        };
        let context = riding_rows(Some(&[4096]), &[pass]);
        assert_eq!(context, 4096);
        assert_eq!(rides(16384, context, &rungs, 32768), Some(4096));
        // (no rung past the patches seats a whole lane: the text keeps 512
        // rows, and the share gives way for them)
        assert_eq!(rides(16384, context, &rungs, 16384), Some(512));
        assert_eq!(rides(16384, context, &rungs, 8192), Some(512));
        let qwen = [512, 1024, 2048, 4096, 8192, 16384, 17867];
        assert_eq!(rides(8192, 4096, &qwen, 17867), Some(4096));
        assert_eq!(rides(8192, 4096, &qwen, 8192), Some(512));
        // a rung between leaves what it holds past the patches
        assert_eq!(rides(8192, 4096, &[8192, 10240, 16384], 10240), Some(2048));
        // a context under 512 rows is the most a text keeps
        assert_eq!(rides(8192, 256, &qwen, 8192), Some(256));
    }

    /// A picture's lane short of its whole in the configured share grows
    /// the room by exactly what it misses, from the cache down to its
    /// floor, where that is at most 2% of the room: sdxl on a 24 GB card,
    /// 11105 MiB configured, misses 217 MiB of 1024² with the products laid
    /// in 32 MiB runs and is seated whole; at 64 MiB runs it misses 313 and
    /// stays short. Where nothing is missing the room is as configured, and
    /// a cache that cannot give it leaves the room as it was.
    #[test]
    fn a_lane_short_of_its_whole_grows_the_room_by_what_it_misses() {
        let mib = 1u64 << 20;
        let room = 11105 * mib;
        // (the cache past it keeps one sequence at the context, 784 MiB)
        let floor = 784 * mib;
        let whole = |missing: u64| room + missing * mib;
        assert_eq!(
            grown_room(room, whole(217), 17085 * mib, floor),
            Some(whole(217))
        );
        assert_eq!(grown_room(room, whole(313), 17085 * mib, floor), None);
        assert_eq!(grown_room(room, 11000 * mib, 17085 * mib, floor), None);
        assert_eq!(grown_room(room, room, 17085 * mib, floor), None);
        assert_eq!(grown_room(room, whole(30), 17085 * mib, 6000 * mib), None);
    }

    /// The room a run is given is grown from the configured share alone,
    /// never from what a fit at a run asked before it grew: sdxl on a 24 GB
    /// card (4090's profile), 11210 MiB configured, is whole at 16 MiB runs
    /// in 11378 (+168), at 32 in 11426 (+216), at 64 in 11522 (+312, past
    /// the 224 a fiftieth allows). Asked 16, 128, 64, 32, it takes 32; from
    /// the 16 fit's room the 64 one would be +144 and taken.
    #[test]
    fn the_room_a_run_is_given_does_not_hang_on_the_runs_asked_before_it() {
        let mib = |n: u64| n << 20;
        let configured = mib(11210);
        let (after_weights, floor) = (mib(17085), mib(784));
        // (128 MiB is not seated whole either: at least 64's)
        let whole = |run: u64| match run >> 20 {
            16 => mib(11378),
            32 => mib(11426),
            _ => mib(11522),
        };
        let room_at = |run: u64| {
            grown_room(configured, whole(run), after_weights, floor).unwrap_or(configured)
        };
        let mut asked = Vec::new();
        let run = super::widest_seating(mib(256), mib(16), |run| {
            asked.push(run >> 20);
            whole(run) <= room_at(run)
        });
        assert_eq!(asked, [16, 128, 64, 32]);
        assert_eq!(run, Some(mib(32)));
        assert_eq!(room_at(mib(32)), mib(11426));
        assert_eq!(room_at(mib(64)), configured);
        // (the room the 16 fit grew would have taken 64)
        assert!(grown_room(whole(mib(16)), whole(mib(64)), after_weights, floor).is_some());
    }
    use poem_exec::feeds::VoxelNeed;

    fn class(class: usize, need: Option<VoxelNeed>) -> VoxelClass {
        VoxelClass {
            class,
            growth: (1, 1),
            floor: 4,
            need,
            input: "latents".into(),
            read: vec![0],
            readings: vec![0],
        }
    }

    /// The fit charges a fire's voxel inputs at the rows the store lays
    /// them: a codec decoder (Qwen3-TTS's) growing each frame it reads to
    /// its samples is charged its frames, not the samples' rung.
    #[test]
    fn a_decoders_voxel_input_is_charged_at_the_rows_it_reads() {
        let trace = poem_compiler::testing::deployment("qwen3_tts-bf16-kv-bf16")
            .trace(poem_ir::Platform::Cuda);
        let ladder = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4)
            .expect("a voxel ladder")
            .at(1 << 20);
        let budgets = Budgets::of(Budget::new(4, 256)).with_voxels(ladder.clone());
        let compiled = poem_compiler::compile_axes(&trace, &budgets, &DeviceProfile::default())
            .expect("compiles");
        let rung = crate::voxels::Seat::of(&trace, &ladder).payload_bytes();
        let charged = super::seat_bytes(&trace, &compiled, &ladder);
        assert!(0 < charged && charged * 64 < rung, "{charged} of {rung}");
    }

    /// A largest size not seated whole at the full run is seated at the
    /// widest narrower run that seats it, halving no narrower than the
    /// least: a lane whole at 64 MiB takes 64, not 16. A narrower run never
    /// seats less (its slab leaves the classes more room), so the least is
    /// asked first: one whole at no run (krea2 on a 32 GB card) is asked
    /// once, and the run stays full; one whole at the least alone takes it.
    #[test]
    fn a_largest_size_takes_the_widest_run_that_seats_it() {
        let mib = |n: u64| n << 20;
        let tried = |whole: fn(u64) -> bool| {
            let mut tried = Vec::new();
            let at = super::widest_seating(mib(256), mib(16), |run| {
                tried.push(run >> 20);
                whole(run)
            });
            (at.map(|run| run >> 20), tried)
        };
        assert_eq!(tried(|run| run <= 64 << 20), (Some(64), vec![16, 128, 64]));
        assert_eq!(tried(|_| false), (None, vec![16]));
        assert_eq!(
            tried(|run| run <= 16 << 20),
            (Some(16), vec![16, 128, 64, 32])
        );
        // sdxl on a 24 GB card: whole at 32 MiB, not at 64
        assert_eq!(
            tried(|run| run <= 32 << 20),
            (Some(32), vec![16, 128, 64, 32])
        );
    }

    /// A voxel load whose tokens a fire may cut takes the token rule's top
    /// only where it holds what no fire cuts and seats no input from the
    /// top: haru's 38968 beside its 4113-row floor takes it; a top under
    /// its floor, or a clip whose latents are seated from the top (wan2's,
    /// of no most), keeps the widest rung the room holds.
    #[test]
    fn a_cut_load_takes_the_token_top_only_where_it_holds_its_lanes_whole() {
        // clip on the L40S: the token top of 30049 holds its 512-row floor
        // (its picture is no patch lane), but the stated fit there seats
        // `pixels` at 30770176 voxels a lane against the uniform fit's
        // 67108864: it serves less, and the stated fit at the widest rung
        // is fitted and compared before the uniform fit is served
        let served = |pixels: u64| super::net::Served {
            lanes: Vec::new(),
            readings: vec![("`pixels`".into(), pixels)],
            slots: 64,
            clips: 64,
            context: 77,
            room: 30 << 30,
            floors: Vec::new(),
        };
        let lost = super::net::worse(&served(30_770_176), &served(67_108_864), 0);
        assert!(
            lost.as_deref().is_some_and(|lost| lost.contains("pixels")),
            "{lost:?}"
        );
        assert!(super::refits_at_widest(true, lost.is_some(), false));
        // haru's stated fit at its token top serves as much: it is taken
        let held = super::net::worse(&served(67_108_864), &served(67_108_864), 0);
        assert!(!super::refits_at_widest(true, held.is_some(), false));
        assert!(super::refits_at_widest(true, false, true));
        // a load at the widest rung already is compared once, as before
        assert!(!super::refits_at_widest(false, true, true));
        // (the floors choose before the silent passes' guard, but for a
        // stated fit missing the default too)
        use super::net::ByFloor;
        assert!(!super::floor_goes_first(ByFloor::Either, false));
        assert!(super::floor_goes_first(
            ByFloor::Stated { short: false },
            true
        ));
        assert!(!super::floor_goes_first(
            ByFloor::Stated { short: true },
            true
        ));
        assert!(super::floor_goes_first(
            ByFloor::Stated { short: true },
            false
        ));
        assert!(super::floor_goes_first(
            ByFloor::Uniform { short: true },
            true
        ));
        // (the widest rung seating no more of the default keeps the token
        // rule's top; seating more of it, or all of it, takes the widest)
        let floor = |seated: u64| super::net::Floor {
            input: "latents".into(),
            default: 4096,
            seated,
        };
        assert!(super::keeps_first(&[floor(1024)], &[floor(1024)]));
        assert!(super::keeps_first(&[floor(512)], &[floor(1024)]));
        assert!(!super::keeps_first(&[floor(2048)], &[floor(1024)]));
        assert!(!super::keeps_first(&[floor(4096)], &[floor(1024)]));
        // The refit's pass: the first fit held is served at the anchor run
        // it was priced at where the widest rung seats no more of the
        // default or refuses the card; any other fault refuses the load.
        use super::{Kept, Next, Pass, after_pass};
        let kept = || {
            Some(Kept {
                fit: "token top",
                floors: vec![floor(1024)],
                run: 64 << 20,
            })
        };
        let done = |seated: u64| {
            Ok(Pass::Done {
                fit: "widest",
                floors: vec![floor(seated)],
                short: None,
            })
        };
        let served = |next: crate::Result<Next<&'static str>>| match next {
            Ok(Next::Serve { fit, run }) => Some((fit, run >> 20)),
            _ => None,
        };
        assert_eq!(
            served(after_pass(kept(), done(1024), 8 << 20)),
            Some(("token top", 64))
        );
        assert_eq!(
            served(after_pass(kept(), done(4096), 8 << 20)),
            Some(("widest", 8))
        );
        let refused = Err(crate::Fault::Card("the card is short".into()));
        assert_eq!(
            served(after_pass(kept(), refused, 8 << 20)),
            Some(("token top", 64))
        );
        // (and by the figures it was laid with, whatever the refused pass
        // counted: what a clip lacks of its room, [`super::Clips`])
        let laid = Kept {
            fit: ("token top", [700u64, 900]),
            floors: vec![floor(1024)],
            run: 64 << 20,
        };
        let refused = Err(crate::Fault::Card("the card is short".into()));
        assert!(matches!(
            after_pass(Some(laid), refused, 8 << 20),
            Ok(Next::Serve {
                fit: ("token top", [700, 900]),
                ..
            })
        ));
        let refused: crate::Result<Pass<&str>> = Err(crate::Fault::Card("short".into()));
        assert!(after_pass(None, refused, 8 << 20).is_err());
        let faulted: crate::Result<Pass<&str>> = Err(crate::Fault::Runtimeless);
        assert!(after_pass(kept(), faulted, 8 << 20).is_err());
        // (a refit held for a short first fit; one not short holds none)
        let refit = |fit: &'static str, seated: u64| {
            Ok(Pass::Refit {
                fit,
                floors: vec![floor(seated)],
            })
        };
        // (a refit holds the fit it took, stated or uniform, at its run; of
        // two, the one seating more of the default, the later where even)
        let held = |next: crate::Result<Next<&'static str>>| match next {
            Ok(Next::Refit(Some(Kept { fit, run, .. }))) => Some((fit, run >> 20)),
            _ => None,
        };
        assert_eq!(
            held(after_pass(None, refit("uniform", 4096), 64 << 20)),
            Some(("uniform", 64))
        );
        assert_eq!(
            held(after_pass(kept(), refit("later", 512), 8 << 20)),
            Some(("token top", 64))
        );
        assert_eq!(
            held(after_pass(kept(), refit("later", 1024), 8 << 20)),
            Some(("later", 8))
        );
        assert_eq!(
            held(after_pass(kept(), refit("later", 2048), 8 << 20)),
            Some(("later", 8))
        );
        // (both seating the default, or neither stating one: the pass's own
        // choice stands, as before the floor)
        assert!(!super::keeps_first(&[floor(4096)], &[floor(4096)]));
        assert!(!super::keeps_first(&[], &[]));
    }

    /// A load's fits are laid in three passes at most, whatever each pass
    /// ends in: unpriced at the token rule's top, then at the widest rung
    /// (where the fit held there seats the default) or priced at both (where
    /// it misses it); none circles. Once a pass has ended in a fit, no way
    /// ends in the card refused: that fit starts.
    #[test]
    fn the_fits_are_laid_in_three_passes_at_most() {
        use super::{Pass, Passes, Then};
        let floor = |seated: u64| super::net::Floor {
            input: "latents".into(),
            default: 4096,
            seated,
        };
        // Each pass ends in one of these, as the fit laid at it may: done
        // or refitted (a refit only at the token rule's top), short of the
        // default or not, or refusing the card.
        let ends = |cut: bool| -> Vec<u8> {
            if cut {
                vec![0, 1, 2, 3, 4]
            } else {
                vec![0, 1, 4]
            }
        };
        let pass = |end: u8| -> crate::Result<Pass<u32>> {
            match end {
                0 | 1 => Ok(Pass::Done {
                    fit: 0,
                    floors: vec![floor(if end == 0 { 4096 } else { 8 })],
                    short: None,
                }),
                2 | 3 => Ok(Pass::Refit {
                    fit: 0,
                    floors: vec![floor(if end == 2 { 4096 } else { 8 })],
                }),
                _ => Err(crate::Fault::Card("short".into())),
            }
        };
        let mut most = 0;
        let mut ways: Vec<(Vec<u8>, bool)> = vec![(Vec::new(), true)];
        while let Some((path, cut)) = ways.pop() {
            for end in ends(cut) {
                let mut walked = path.clone();
                walked.push(end);
                // (the passes before it walked again, then this one)
                let mut passes = Passes::new(true, false);
                let mut then = None;
                for &e in &walked {
                    then = Some(passes.after(pass(e), 0, std::time::Duration::ZERO, true));
                }
                assert!(
                    passes.laid.len() <= 3,
                    "{walked:?} laid {}",
                    passes.laid.len()
                );
                // (a fit some pass before the last ended in starts)
                let fitted = walked[..walked.len() - 1].iter().any(|&e| e < 4);
                assert!(
                    !(fitted && matches!(then, Some(Err(_)))),
                    "{walked:?} refuses the card after a fit"
                );
                most = most.max(passes.laid.len());
                if let Some(Ok(Then::Again { .. })) = then {
                    ways.push((walked, passes.cut));
                }
            }
        }
        assert_eq!(most, 3);
        let input = |rows| poem_ir::GuestInput {
            name: String::new(),
            rows: Some(rows),
            default: None,
            grid: None,
            behind: false,
        };
        let haru = [input(poem_ir::RowCount::Most(4096))];
        assert!(super::takes_token_top(38968, 4113, &haru));
        assert!(!super::takes_token_top(512, 4113, &haru));
        let wan2 = [input(poem_ir::RowCount::Unbounded)];
        assert!(!super::takes_token_top(4871, 0, &wan2));
    }

    /// A seated class no kernel bounds keeps the uniform rung where every
    /// bounded class is held below it: only the bounded classes carry rows
    /// of their own; a class the fit seats none carries none.
    #[test]
    fn an_unbounded_class_keeps_the_rung_its_bounded_peers_fall_under() {
        let ladder = poem_compiler::VoxelLadder::new(1000, 4);
        let at = super::bounded(
            ladder.clone(),
            &[u32::MAX, 100],
            &[class(0, None), class(1, None)],
        );
        assert_eq!((at.max_voxels, at.class_rows), (1000, vec![1000, 100]));
        let at = super::bounded(ladder, &[u32::MAX, 100], &[class(1, None)]);
        assert_eq!((at.max_voxels, at.class_rows), (100, vec![0, 100]));
    }

    /// A class stating `most(n)` under a voxel for each of a fire's clips,
    /// grown, is seated at its need, not at the clips: a decoder making
    /// 2048 samples a frame, 512 clips a fire, states 131072 rows a lane,
    /// under the 1048576 the clips would ask; a silent class keeps that
    /// floor.
    #[test]
    fn a_stated_class_under_its_clips_floor_is_seated_at_its_need() {
        let (clips, growth) = (512, (2048, 1));
        let stated = VoxelClass {
            floor: super::clip_floor(clips, growth, true),
            growth,
            ..class(0, Some(VoxelNeed::PerLane(64, None)))
        };
        assert_eq!(stated.rows_needed(1, 1), Some(131_072));
        let held = held_to(&[stated], 4_000_000, 1, &[]);
        assert_eq!(held[0].rows_needed(1, 1), Some(131_072));
        assert_eq!(super::clip_floor(clips, growth, false), 1_048_576);
    }
}

#[cfg(test)]
mod lane_share_tests {
    use super::{LANE_SCALE, VoxelClass, lane_tokens, seated_inputs, widest_lane_share};
    use poem_exec::feeds::VoxelNeed;

    fn class(need: VoxelNeed) -> VoxelClass {
        VoxelClass {
            class: 0,
            growth: (1, 1),
            floor: 4,
            need: Some(need),
            input: "latents".into(),
            read: vec![0],
            readings: vec![0],
        }
    }

    /// A picture's share is fitted with the token top: the widest share
    /// whose own lane's tokens (the patches of what it seats) and decode fit
    /// the room together, the top the widest rung beside it. Less room seats
    /// a smaller picture, and its top and its decode shrink with it; a lane
    /// of the share always fits the top.
    #[test]
    fn the_picture_share_and_the_top_are_fitted_together() {
        let denoise = VoxelClass {
            class: 0,
            ..class(VoxelNeed::PerToken(1, 1))
        };
        let decode = VoxelClass {
            class: 1,
            ..class(VoxelNeed::PerLane(65536, None))
        };
        let classes = [denoise, decode];
        let inputs = [poem_ir::GuestInput {
            name: "latents".into(),
            rows: Some(poem_ir::RowCount::Most(65536)),
            default: None,
            grid: None,
            behind: false,
        }];
        let rungs: Vec<u32> = (9..=16).map(|p| 1u32 << p).collect();
        // a token costs 1000 bytes, a decoded voxel 100
        let bytes = |tokens: u32, share: u64| {
            let decode = classes[1].lane_scaled(share, 0, LANE_SCALE, 0);
            u64::from(tokens) * 1000 + u64::from(decode.rows_needed(tokens, 1).unwrap()) * 100
        };
        let fit = |room: u64| {
            let share = widest_lane_share(|k| {
                let wanted = lane_tokens(&classes, &inputs, k);
                (rungs.iter())
                    .find(|&&rung| u64::from(rung) >= wanted)
                    .is_some_and(|&rung| bytes(rung, k) <= room)
            });
            let top =
                poem_compiler::split_tokens_and_voxels(&rungs, |rung| bytes(rung, share) <= room)
                    .unwrap();
            let decode = classes[1]
                .lane_scaled(share, 0, LANE_SCALE, 0)
                .rows_needed(top, 1)
                .unwrap();
            assert!(lane_tokens(&classes, &inputs, share) <= u64::from(top));
            (share, top, decode)
        };
        let whole = fit(65536 * 1000 + 65536 * 100);
        assert_eq!(whole, (LANE_SCALE, 65536, 65536));
        let less = fit(16384 * 1000 + 65536 * 100);
        let least = fit(4096 * 1000 + 65536 * 100);
        assert!(
            least.0 < less.0 && less.0 < whole.0,
            "{least:?} {less:?} {whole:?}"
        );
        assert!(
            least.1 < less.1 && less.1 < whole.1,
            "{least:?} {less:?} {whole:?}"
        );
        assert!(
            least.2 < less.2 && less.2 < whole.2,
            "{least:?} {less:?} {whole:?}"
        );
        // a load stating no lane's own is fitted as before: no share, no tokens
        assert_eq!(lane_tokens(&classes[..1], &[], LANE_SCALE), 0);
    }

    /// Each catalog program stating its makers' largest (`made_for(n)`, which
    /// refuses nothing) is seated at least `n` a lane where the card holds
    /// it, so the figure is one a deployment meets: on a card of ample room,
    /// where only a lane's tokens bound the share ([`super::share_and_top`]),
    /// one lane of the whole of what its program states fires within the
    /// widest top a fire takes ([`super::MOST_FIRE_ROWS`]), its classes as
    /// compiled (hunyuan_video's alone does not: no card holds its `n`);
    /// and the whole share states each sized input its `n` as the `most`
    /// its drivers bound a lane by. The L40S drew sd15's and sdxl's
    /// 1024x1024, z_image's 2048x2048 and qwen_image's 2400x1792: their `n`
    /// is no more.
    #[test]
    fn each_makers_largest_is_a_seat_a_deployment_meets() {
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        // (pixels drawn on the L40S, the program's latent pixels a side)
        let drawn: [(&str, u64, u64); 4] = [
            ("sd15-", 1024 * 1024, 8),
            ("sdxl-", 1024 * 1024, 8),
            ("z_image-", 2048 * 2048, 8),
            ("qwen_image-", 2400 * 1792, 16),
        ];
        let sized = |rows: Option<poem_ir::RowCount>| match rows {
            Some(rows) if rows.refused_past().is_none() => rows.most(),
            _ => None,
        };
        let met = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let stated: Vec<(usize, u32, String)> = (trace.inputs.iter().enumerate())
                    .filter_map(|(id, input)| Some((id, sized(input.rows)?, input.name.clone())))
                    .collect();
                if stated.is_empty() {
                    return None;
                }
                let ladder = poem_compiler::VoxelLadder::of(&trace, Some(65536), None, 4)?;
                let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 4096))
                    .with_voxels(ladder.clone());
                let plan = poem_compiler::compile_axes(
                    &trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .unwrap_or_else(|why| panic!("{}: {why}", row.name));
                let classes = poem_exec::feeds::lane_classes(&trace, &plan, &[]);
                let needs = poem_exec::feeds::voxel_needs(&trace, &plan);
                let fitted: Vec<VoxelClass> = (classes.classes.iter().enumerate())
                    .filter(|(_, class)| class.voxel_rows.is_some())
                    .map(|(class, _)| {
                        let growth = plan.voxel_growth.get(class).copied().unwrap_or((1, 1));
                        let stated = needs.iter().find(|need| need.class == class);
                        let need = stated.and_then(|need| need.need);
                        VoxelClass {
                            class,
                            growth,
                            floor: super::clip_floor(ladder.max_clips, growth, need.is_some()),
                            need,
                            input: stated.map_or_else(String::new, |need| need.input.clone()),
                            read: stated.map_or_else(Vec::new, |need| {
                                need.read.iter().map(|&id| id as usize).collect()
                            }),
                            readings: poem_exec::feeds::readings_of(
                                &trace.facts,
                                &classes.classes[class].words,
                            ),
                        }
                    })
                    .collect();
                let lane = lane_tokens(&fitted, &trace.inputs, LANE_SCALE);
                let seated = seated_inputs(&trace.inputs, &[], LANE_SCALE, LANE_SCALE, 0);
                Some((row.name.clone(), stated, lane, seated))
            },
        );
        let met: Vec<_> = met.into_iter().flatten().collect();
        // (hunyuan_video's 720x1280 at 129 frames is 118800 patches a lane,
        // and minimax_h3's 15 s at 768x1344 102816, which no fire takes
        // whole: no card holds their `n`, and a seat is the share of the top
        // a lane gets)
        let past_top = ["hunyuan_video-", "minimax_h3-"];
        for (name, stated, lane, seated) in &met {
            let fires = *lane <= u64::from(super::MOST_FIRE_ROWS);
            assert_eq!(
                fires,
                !past_top.iter().any(|prefix| name.starts_with(prefix)),
                "{name}: one lane of what it states fires {lane} tokens, against the widest top \
                 a fire takes, {}",
                super::MOST_FIRE_ROWS
            );
            if !fires {
                continue;
            }
            for &(id, n, _) in stated {
                let seat = (seated.iter())
                    .find(|(at, ..)| *at == id)
                    .and_then(|(.., seated)| seated.refused_past());
                assert!(
                    seat.is_some_and(|seat| seat >= n),
                    "{name}: input {id}, sized at {n}, is seated {seat:?} on the whole share"
                );
            }
            for &(prefix, pixels, f) in &drawn {
                if name.starts_with(prefix) {
                    for (id, n, input) in stated {
                        // (an encode's `pixels` in pixels, a `latents` in latents)
                        let unit = if input == "pixels" { 1 } else { f * f };
                        assert!(
                            u64::from(*n) <= pixels / unit,
                            "{name}: input {id} sized at {n}, past the {pixels} pixels the L40S \
                             drew"
                        );
                    }
                }
            }
        }
        for (prefix, ..) in drawn {
            assert!(
                met.iter().any(|(name, ..)| name.starts_with(prefix)),
                "no `{prefix}` program states a sized input"
            );
        }
    }

    /// The widest token pass a fire holds whole of each `pick` trace in the
    /// catalog ([`super::uncut_tokens`]), at a `context`.
    fn uncut_of(pick: &str, context: u32) -> Vec<u32> {
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let uncut = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats).filter(|row| row.name.starts_with(pick)),
            poem_ir::Platform::Cuda,
            |_, trace| {
                let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 2048));
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4) {
                    budgets = budgets.with_voxels(ladder);
                }
                let plan = poem_compiler::compile_axes(
                    &trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .expect("compiles");
                let classes = poem_exec::feeds::lane_classes(&trace, &plan, &[]);
                super::uncut_tokens(&classes, context)
            },
        );
        assert!(!uncut.is_empty(), "no `{pick}` in the catalog");
        uncut
    }

    /// A program whose token passes read a kv cache (its prompt's prefill is
    /// cut) and whose voxels state a lane's own and no token's (voxcpm2's
    /// decode) never has a top under a row for each lane it admits: short
    /// of a whole lane's voxels, the top is the narrowest rung at that
    /// floor, not the narrowest of the ladder (2 tokens, which refused
    /// every prompt); one whose voxels fit whole keeps the widest rung that
    /// holds them, and one stating no lane's own, the widest that holds.
    #[test]
    fn a_kv_programs_top_keeps_a_row_for_each_lane() {
        use super::{fire_floor, share_and_top};
        let ladder: Vec<u32> = (0..=16).map(|p| 1u32 << p).collect();
        let lanes = 64;
        let floor = fire_floor(65536, lanes, 0);
        assert_eq!(floor, 64);
        let rungs: Vec<u32> = ladder.iter().copied().filter(|&r| r >= floor).collect();
        let none = |_: u64| 0;
        // a token costs 1000 bytes; a whole lane's voxels, 40 GB
        let fits =
            |room: u64| move |rung: u32, k: u64| u64::from(rung) * 1000 + k * 600_000 <= room;
        let (share, top) = share_and_top(&rungs, true, &none, fits(20_000_000_000));
        assert!(share < LANE_SCALE);
        assert_eq!(top, Some(64), "share {share}");
        let (share, top) = share_and_top(&rungs, true, &none, fits(50_000_000_000));
        assert_eq!((share, top), (LANE_SCALE, Some(65536)));
        // the ladder unfloored would have fired 1 token
        assert_eq!(
            share_and_top(&ladder, true, &none, fits(20_000_000_000)).1,
            Some(1)
        );
        // a token load is fitted as before: its widest rung the room holds
        let (share, top) = share_and_top(&rungs, false, &none, |rung, _| rung <= 4096);
        assert_eq!((share, top), (LANE_SCALE, Some(4096)));
        // a pass no fire cuts floors it past the lanes
        assert_eq!(fire_floor(65536, 64, 4096), 4096);
        assert_eq!(fire_floor(512, 64, 4096), 512);
    }

    /// Kokoro's phonemes are read whole by plbert, a bidirectional encoder
    /// over a 512-row position table: its top holds a sentence of them, so a
    /// 65-token sentence (the request a 64-token top refused) and its
    /// longest, 510 phonemes and their two bounds, both fit. A transcriber,
    /// whose text a kv cache reads (its prefill is cut), floors nothing, nor
    /// a codec's quantizer, which mixes no rows.
    #[test]
    fn a_pass_no_fire_cuts_floors_the_top_at_its_position_table() {
        for uncut in uncut_of("kokoro", 4096) {
            assert_eq!(uncut, 512);
            assert!(
                510 + 2 <= uncut,
                "the longest sentence and its two bounds: {uncut}"
            );
        }
        for uncut in uncut_of("kokoro", 256) {
            assert_eq!(uncut, 256);
        }
        for uncut in uncut_of("qwen3_asr", 65536) {
            assert_eq!(uncut, 0);
        }
        // its codec's quantizer embeds codes a row at a time, no attention:
        // cutting it changes nothing, and it states no whole pass
        for uncut in uncut_of("qwen3_tts", 65536) {
            assert_eq!(uncut, 0);
        }
        // flux reads T5, which has no position table: its pass is the 512
        // ids the release cuts a prompt to, stated, not the load's context
        // (which floored the L40S's top at 4096 and refused the load)
        for uncut in uncut_of("flux", 65536) {
            assert!(uncut <= 512, "flux's text pass: {uncut}");
        }
        for uncut in uncut_of("sd35", 65536) {
            assert!(uncut <= 256, "sd35's text pass: {uncut}");
        }
    }

    /// Kokoro states a sentence's phonemes (`embedded`, at most 512) and its
    /// samples' sines (512 phonemes of 50 frames of 600 samples each): a
    /// share that seats a tenth of the sines leaves the phonemes whole, since
    /// the top holds the 512-token pass plbert reads them in already, so a
    /// sentence the load served before is still seated.
    #[test]
    fn a_share_seats_an_input_no_wider_than_the_uncut_pass_whole() {
        use super::seat_of;
        let share = 6796;
        assert_eq!(seat_of(512, share, LANE_SCALE, 512), 512);
        assert_eq!(seat_of(512, share, LANE_SCALE, 0), 53);
        assert_eq!(seat_of(15_360_000, share, LANE_SCALE, 512), 1_592_812);
        assert_eq!(seat_of(15_360_000, 0, LANE_SCALE, 0), 1);
        // Its frames keep the samples' share: held to 512 of them, a small
        // card had no share for any and 17 frames in the vocoder.
        assert_eq!(seat_of(25_600, 512, LANE_SCALE, 512), 200);
        assert_eq!(seat_of(15_360_000, 512, LANE_SCALE, 512), 200 * 600);
    }

    /// A clip of picture and sound, its picture seated at 21.8% of its
    /// largest (6488 of 29700 latents, each 8192 rows of its decode): the
    /// sound's decode at its 500 whole (15360 rows each) lies under the
    /// picture's, so both readings of it are seated whole, not at 109. Where
    /// the room does not hold them they take the share.
    #[test]
    fn a_sound_the_room_holds_whole_takes_no_share() {
        use super::kept_whole;
        use poem_ir::RowCount;
        let input = |name: &str, rows| poem_ir::GuestInput {
            name: name.into(),
            rows: Some(rows),
            default: None,
            grid: None,
            behind: false,
        };
        let picture = RowCount::Sized {
            most: 29_700,
            of: None,
        };
        // (the denoiser's picture and sound, then the two decoders')
        let inputs = [
            input("latents", picture),
            input("audio", RowCount::Most(500)),
            input("latents", picture),
            input("audio", RowCount::Most(500)),
        ];
        let reads = |id: usize, growth: u32, need| VoxelClass {
            growth: (growth, 1),
            read: vec![id],
            ..class(need)
        };
        let classes = [
            reads(0, 1, VoxelNeed::PerToken(1, 1)),
            reads(2, 8192, VoxelNeed::PerLane(29_700, None)),
            reads(3, 15_360, VoxelNeed::PerLane(500, None)),
        ];
        let share = 14_318;
        let seats = |room: u32| {
            // (a reading fires apart from the others: the widest is the arena)
            let kept = kept_whole(&classes, &inputs, |kept| {
                (classes.iter()).all(|c| {
                    let whole = c.read.iter().all(|id| kept.contains(id));
                    let at = if whole { LANE_SCALE } else { share };
                    c.lane_scaled(at, 0, LANE_SCALE, 0).rows_needed(0, 1) <= Some(room)
                })
            });
            let seated = seated_inputs(&inputs, &kept, share, share, 0);
            [0, 1, 2, 3].map(|at| {
                (seated.iter().find(|(id, ..)| *id == at))
                    .map_or(inputs[at].rows, |(.., seated)| Some(*seated))
                    .and_then(RowCount::most)
            })
        };
        let picture = 6488 * 8192;
        assert_eq!(
            seats(picture),
            [Some(6488), Some(500), Some(6488), Some(500)]
        );
        let sound = 500 * 15_360;
        assert_eq!(
            seats(sound - 1),
            [Some(6488), Some(500), Some(6488), Some(109)],
            "the rows a denoiser reads are not its decoder's clip"
        );
    }

    /// A clip of 384000 voxels a lane, 30 seconds: a load seating a sixteenth
    /// of it serves what it seats, one of 512 is refused by the input's name
    /// and what would seat it, and by a context the operator stated beside.
    #[test]
    fn a_load_that_seats_no_clip_worth_taking_is_refused() {
        let of = |facts: &poem_ir::Facts, seat: u32| super::Clips {
            seats: vec![(
                "`mel` 0.0 s of sound a lane of the 30.0 s".into(),
                384_000,
                seat,
                poem_exec::feeds::least_seat(facts, 0, 384_000),
            )],
            lacks: 0,
            under: poem_exec::feeds::least_said(facts),
            short: 300 << 20,
            room_line: String::new(),
        };
        let seating = |seat| of(&poem_ir::Facts::default(), seat);
        let padded = poem_ir::Facts {
            whole_clips: true,
            ..poem_ir::Facts::default()
        };
        assert!(of(&padded, 383_999).admit(4096, true).is_err());
        assert!(super::Clips::default().admit(4096, true).is_ok());
        assert!(seating(24_000).admit(4096, true).is_ok());
        assert!(seating(23_999).admit(4096, true).is_err());
        let said = |declared| {
            let why = seating(512).admit(8192, declared).expect_err("refused");
            why.to_string()
        };
        for named in ["`mel` 0.0 s", "300 MiB more"] {
            assert!(said(true).contains(named), "{}", said(true));
        }
        assert!(said(false).contains("stated 8192-token context"));
        // A vocoder the fit gave no share of its own has 17 frames, 0.4 s.
        let speaks = poem_ir::Facts {
            speaks: true,
            seconds: vec![(0, 40)],
            ..poem_ir::Facts::default()
        };
        let frames = [poem_ir::GuestInput {
            rows: Some(poem_ir::RowCount::Most(25_600)),
            name: "aligned".into(),
            default: None,
            grid: None,
            behind: false,
        }];
        let left = |seat: u64, gave: &[usize]| {
            let mut clips = super::Clips::default();
            clips.left(&speaks, &frames, &[(0, seat)], gave);
            clips.admit(512, true)
        };
        assert!(left(17, &[]).is_err());
        assert!(left(650, &[]).is_ok() && left(17, &[0]).is_ok());
        assert!(!said(true).contains("8192"));
    }

    /// A denoiser of 1500 rows beside a prompt's 512, no patches, fires 2012
    /// a lane, whatever its decoder's clip is seated: the top holds them. A
    /// picture's rows are its patches', which its share is fitted with, and a
    /// top that never held the pass is not held to it.
    #[test]
    fn a_top_holds_the_rows_a_lane_reads_whole() {
        let facts = poem_ir::Facts {
            fire_rows: Some(2 * 2012),
            default_rows: Some(2012),
            ..poem_ir::Facts::default()
        };
        let pass = |stated: Option<u32>| super::WholePass {
            class: 0,
            rows: false,
            stated: stated.map(|rows| ("`latents`".into(), rows)),
        };
        let rows = |stated, patches, top| super::whole_rows(&facts, &[pass(stated)], patches, top);
        assert_eq!(rows(Some(1500), 0, 2234), 2012);
        assert_eq!(rows(Some(1500), 0, 512), 0);
        assert_eq!(rows(Some(1500), 4096, 65_536), 0);
        assert_eq!(
            rows(None, 0, 65_536),
            0,
            "a chat's widest pass is a picture's"
        );
    }

    /// A clip of 121 frames at 768x512 fires 8318 rows a lane: 6144
    /// patches, its prompt's 1024 in two streams, 126 of sound. A prompt
    /// counted once and no sound came to a 7513-token top, which fires none
    /// of it; the lane's sum takes the 8934 rung, and its share seats the
    /// default.
    #[test]
    fn a_lane_is_the_sum_of_all_it_fires_together() {
        use super::{beside_patches, default_share, share_and_top};
        let fire = poem_ir::DefaultFire {
            lanes: 1,
            patches: 6144,
            voxels: 6144,
            text: 2048,
            streams: 126,
            decode: None,
        };
        let beside = beside_patches(1024, Some(fire));
        assert_eq!(u64::from(fire.patches) + beside, u64::from(fire.lane()));
        let inputs = [poem_ir::GuestInput {
            name: "latents".into(),
            rows: Some(poem_ir::RowCount::Sized {
                most: 29_700,
                of: None,
            }),
            default: None,
            grid: None,
            behind: false,
        }];
        let classes = [
            class(VoxelNeed::PerToken(1, 1)),
            class(VoxelNeed::PerLane(29_700, None)),
        ];
        let least = default_share(&classes, &inputs, fire).expect("a class of patches");
        let seat = |share: u64| super::seat_of(29_700, share, LANE_SCALE, 0);
        assert_eq!((seat(least), seat(least - 1)), (6144, 6143));
        // (a room that holds the 8934 rung's fire and no wider one)
        let fired = |beside: u64| {
            let of = |k: u64| lane_tokens(&classes, &inputs, k) + beside;
            let (share, top) = share_and_top(&[4096, 7513, 8934, 10_625], true, &of, |rung, _| {
                rung <= 8934
            });
            (share >= least, top)
        };
        assert_eq!(fired(beside), (true, Some(8934)));
        let short = |k: u64| lane_tokens(&classes, &inputs, k) + 1024;
        assert!(short(least) <= 7513, "the rung a prompt counted once took");
        // A guided picture's pair, 2 x 16461 rows, is held by a rung past the
        // top a token rule chose for one lane.
        // (one read whole, no patches, its default size stated)
        let unet = poem_ir::GuestInput {
            default: Some(4096),
            rows: Some(poem_ir::RowCount::Most(16_384)),
            ..inputs[0].clone()
        };
        let pair = poem_ir::DefaultFire {
            lanes: 2,
            patches: 4096,
            voxels: 4096,
            text: 77,
            streams: 0,
            decode: None,
        };
        let whole = [class(VoxelNeed::PerLane(2 * 16_384, None))];
        assert_eq!(default_share(&whole, &[unet], pair), Some(LANE_SCALE / 4));
        let fires = |top| super::default_lanes(pair, top, &[]);
        assert_eq!((fires(8346), fires(8345), fires(4172)), (2, 1, 0));
        let every = [16_384, 25_268, 35_734, 65_536];
        assert_eq!(super::rung_of(&every[..2], &every, 16_461), Some(25_268));
        assert_eq!(super::rung_of(&every[..2], &every, 32_922), Some(35_734));
        assert_eq!(super::rung_of(&every[..2], &every, 66_544), None);
    }

    /// What the deployment seats a lane is the widest share of its stated
    /// need the room left past the top holds: the whole where it all fits,
    /// less as the room shrinks, and each `most(n)` input says the share.
    #[test]
    fn the_deployment_bound_shrinks_with_the_room() {
        // a class of 65536 voxels a lane at 1000 bytes a voxel
        let need = 65536u64;
        let share = |room: u64| {
            widest_lane_share(|k| {
                let at = class(VoxelNeed::PerLane(need, None)).lane_scaled(k, 0, LANE_SCALE, 0);
                u64::from(at.rows_needed(0, 1).unwrap()) * 1000 <= room
            })
        };
        assert_eq!(share(need * 1000), LANE_SCALE);
        let half = share(need * 500);
        let quarter = share(need * 250);
        assert!(quarter < half && half < LANE_SCALE, "{quarter} {half}");
        let inputs = vec![
            poem_ir::GuestInput {
                name: "latents".into(),
                rows: Some(poem_ir::RowCount::Most(65536)),
                default: None,
                grid: None,
                behind: false,
            },
            poem_ir::GuestInput {
                name: "context".into(),
                rows: Some(poem_ir::RowCount::Multiple(16)),
                default: None,
                grid: None,
                behind: false,
            },
        ];
        assert!(seated_inputs(&inputs, &[], LANE_SCALE, LANE_SCALE, 0).is_empty());
        let seated = seated_inputs(&inputs, &[], half, half, 0);
        assert_eq!(seated.len(), 1, "{seated:?}");
        let (id, stated, at) = seated[0];
        assert_eq!((id, stated), (0, poem_ir::RowCount::Most(65536)));
        let at = at.most().unwrap();
        assert!(at <= 32768 && at > 32000, "{at}");
        // what is seated holds in the room it was fitted to
        assert!(u64::from(at) * 1000 <= need * 500);
    }

    /// One run of a clip read in runs is
    /// seated the share of the clip up to the run: hunyuan_video's decode,
    /// a run of 17 latent frames of 32x32 of a clip of 33 frames of 90x160,
    /// is seated the clip's share below `run / whole` and the run above it,
    /// as its input states it, still a run a pass.
    #[test]
    fn a_run_of_a_clip_is_seated_the_clips_share_up_to_the_run() {
        let (run, whole) = (17u32 * 32 * 32, 33u32 * 90 * 160);
        let need = |k: u64| {
            let at = class(VoxelNeed::PerLane(u64::from(run), Some(u64::from(whole))));
            at.lane_scaled(k, 0, LANE_SCALE, 0).need
        };
        let input = poem_ir::GuestInput {
            name: "latents".into(),
            rows: Some(poem_ir::RowCount::Sized {
                most: run,
                of: Some(whole),
            }),
            default: None,
            grid: None,
            behind: false,
        };
        let seated = |k: u64| {
            let seated = seated_inputs(std::slice::from_ref(&input), &[], k, k, 0);
            assert_eq!(seated.len(), 1, "{seated:?}");
            seated[0].2
        };
        // (the share at which the clip's share is the run)
        let even = u64::from(run) * LANE_SCALE / u64::from(whole);
        let below = even - 1;
        let at_below = u64::from(whole) * below / LANE_SCALE;
        assert!(at_below < u64::from(run), "{at_below}");
        assert_eq!(need(below), Some(VoxelNeed::PerLane(at_below, None)));
        assert_eq!(
            seated(below),
            poem_ir::RowCount::Sized {
                most: u32::try_from(at_below).unwrap(),
                of: Some(whole)
            }
        );
        for above in [even + 1, LANE_SCALE / 2, LANE_SCALE] {
            assert_eq!(need(above), Some(VoxelNeed::PerLane(u64::from(run), None)));
            assert_eq!(seated(above), input.rows.unwrap(), "{above}");
        }
        // (no share: the room seats it, as any lane's own need)
        assert_eq!(need(0), None);
        // more of the card is never less of it
        let mut last = 0;
        for k in (1..=LANE_SCALE).step_by(97) {
            let Some(VoxelNeed::PerLane(at, None)) = need(k) else {
                panic!("{k}");
            };
            assert!(at >= last && at <= u64::from(run), "{k}: {at}");
            last = at;
        }
    }

    /// A decode read a tile a fire is seated for a
    /// tile in the picture's fit: the share rises past what a decode of the
    /// whole picture in one fire leaves it, the top is the rung its lane
    /// needs, and one fire of the decode is seated from what the room leaves
    /// beside them, never less than a tile, never past the share.
    #[test]
    fn a_tiled_decode_is_seated_a_tile_in_the_pictures_fit() {
        let (most, tile) = (65536u64, 4096u64);
        let denoise = VoxelClass {
            class: 0,
            ..class(VoxelNeed::PerToken(1, 1))
        };
        let fit = |decode: VoxelNeed, room: u64| {
            let classes = [
                denoise.clone(),
                VoxelClass {
                    class: 1,
                    ..class(decode)
                },
            ];
            let stated = match decode {
                VoxelNeed::Tiled { most, tile } => poem_ir::RowCount::Tiled {
                    most: most as u32,
                    tile: tile as u32,
                },
                _ => poem_ir::RowCount::Most(most as u32),
            };
            let inputs = [poem_ir::GuestInput {
                name: "latents".into(),
                rows: Some(stated),
                default: None,
                grid: None,
                behind: false,
            }];
            let rungs: Vec<u32> = (9..=16).map(|p| 1u32 << p).collect();
            // a token costs 1000 bytes, a decoded voxel 4000
            let bytes = |tokens: u32, k: u64, fire: u64| {
                let decode = classes[1].lane_scaled(k, fire, LANE_SCALE, 0);
                u64::from(tokens) * 1000 + u64::from(decode.rows_needed(tokens, 1).unwrap()) * 4000
            };
            let fits = |k: u64, fire: u64| {
                let wanted = lane_tokens(&classes, &inputs, k);
                (rungs.iter())
                    .find(|&&rung| u64::from(rung) >= wanted)
                    .is_some_and(|&rung| bytes(rung, k, fire) <= room)
            };
            let tiled = matches!(decode, VoxelNeed::Tiled { .. });
            let share = widest_lane_share(|k| fits(k, 0));
            let needed = (rungs.iter())
                .copied()
                .find(|&rung| u64::from(rung) >= lane_tokens(&classes, &inputs, share));
            let top = match needed {
                Some(needed) if tiled => needed,
                _ => poem_compiler::split_tokens_and_voxels(&rungs, |rung| {
                    bytes(rung, share, 0) <= room
                })
                .unwrap(),
            };
            let lane = widest_lane_share(|k| {
                lane_tokens(&classes, &inputs, k) <= u64::from(top) && bytes(top, k, 0) <= room
            });
            let fire = widest_lane_share(|d| d <= lane && bytes(top, lane, d) <= room);
            let seated = seated_inputs(&inputs, &[], lane, fire, 0);
            let read = seated.first().map_or(stated, |(_, _, at)| *at);
            (lane, read)
        };
        let room = 65536 * 1000 + 16384 * 4000;
        let (whole, whole_read) = fit(VoxelNeed::PerLane(most, None), room);
        let (share, read) = fit(VoxelNeed::Tiled { most, tile }, room);
        // one fire of the whole picture leaves less than half of it
        assert!(whole < LANE_SCALE / 2, "{whole}");
        assert!(
            u64::from(whole_read.most().unwrap()) < most / 2,
            "{whole_read:?}"
        );
        // a tile a fire past what one fire keeps: the picture rises past it
        assert!(share > whole, "{share} {whole}");
        let poem_ir::RowCount::Tiled {
            most: fire,
            tile: t,
        } = read
        else {
            panic!("{read:?}");
        };
        assert_eq!(u64::from(t), tile);
        assert!(u64::from(fire) >= tile, "{fire}");
        // the room past the top the share needs seats one fire of it
        assert!(u64::from(fire) > tile, "{fire}");
        assert!(
            u64::from(fire) <= most * share / LANE_SCALE,
            "{fire} {share}"
        );
        // a room holding no more than a tile beside the top seats a tile
        let (_, least) = fit(VoxelNeed::Tiled { most, tile }, 512 * 1000 + tile * 4000);
        assert_eq!(least.most().map(u64::from), Some(tile), "{least:?}");
    }

    /// A denoiser reading a clip of any size (its `latents` states no most)
    /// beside a decode of the same name bounding a frame (as Wan's): the denoiser's tokens are not the decode's frame's
    /// (by the input it reads, not its name), and the program bounds no
    /// lane's tokens, so its top is not a rung a lane's stated tokens need;
    /// a picture model whose denoiser states its most bounds them.
    #[test]
    fn a_lane_whose_denoiser_states_no_most_bounds_no_tokens() {
        let tokens = VoxelClass {
            class: 0,
            ..class(VoxelNeed::PerToken(4, 1))
        };
        let decode = VoxelClass {
            class: 1,
            read: vec![1],
            ..class(VoxelNeed::Tiled {
                most: 3520,
                tile: 1024,
            })
        };
        let input = |rows| poem_ir::GuestInput {
            name: "latents".into(),
            rows,
            default: None,
            grid: None,
            behind: false,
        };
        let frame = poem_ir::RowCount::Tiled {
            most: 3520,
            tile: 1024,
        };
        let classes = [tokens, decode];
        let clip = [input(None), input(Some(frame))];
        assert_eq!(lane_tokens(&classes, &clip, LANE_SCALE), 0);
        let picture = [
            input(Some(poem_ir::RowCount::Most(16800))),
            input(Some(frame)),
        ];
        assert_eq!(lane_tokens(&classes, &picture, LANE_SCALE), 16800 / 4);
        // a fire holds a picture and its references at once, a class each: the
        // patches of both, all together; where one states nothing, its tokens
        // are unbounded
        let referenced = |read: Vec<usize>| -> Vec<VoxelClass> {
            let one = |id| VoxelClass {
                read: vec![id],
                ..classes[0].clone()
            };
            read.into_iter().map(one).collect()
        };
        let inputs = [
            input(Some(poem_ir::RowCount::Most(16800))),
            input(Some(frame)),
            input(None),
            input(Some(poem_ir::RowCount::Unbounded)),
            input(Some(poem_ir::RowCount::Most(4096))),
        ];
        let tokens = |read| lane_tokens(&referenced(read), &inputs, LANE_SCALE);
        assert_eq!(tokens(vec![0, 4]), (16800 + 4096) / 4);
        assert_eq!(tokens(vec![0, 2]), 0);
        // a clip of any length states no tokens, as one
        // stating nothing does, while the fit seats no such lanes
        assert_eq!(tokens(vec![0, 3]), 0);
        assert_eq!(tokens(vec![3]), 0);
        // a clip and the picture it opens on are one clip of one class, and
        // two experts, each of a reading and inputs of its own, never ride a
        // pass together
        let expert = |read, reading| VoxelClass {
            read,
            readings: vec![reading],
            ..classes[0].clone()
        };
        let clip = input(Some(poem_ir::RowCount::Most(16800)));
        let inputs = [clip.clone(), clip.clone(), clip.clone(), clip];
        let experts = [expert(vec![0, 1], 1), expert(vec![2, 3], 2)];
        assert_eq!(lane_tokens(&experts, &inputs, LANE_SCALE), 16800 / 4);
    }
}

#[cfg(test)]
mod hold_tests {
    use super::hold_of;
    use crate::store::{MEASURING, holds};

    /// A streaming 35B mixture on a 32 GB card: its bodies' record says
    /// 1680 MiB, and arming after the pool was backed took 2992. Held the
    /// record, every other boot armed short and left the driver nothing.
    #[test]
    fn a_late_arming_is_held_more_than_its_record() {
        const MIB: u64 = 1 << 20;
        let (live, claim, recorded, took) = (11_908 * MIB, 704 * MIB, 1680 * MIB, 2992 * MIB);
        let held = |late| {
            holds(claim, live, hold_of(true, Some(recorded), late), 0)
                .expect("the card holds the record")
                .0
        };
        assert!(held(true) >= took, "{} MiB", held(true) / MIB);
        assert_eq!(held(false), recorded, "armed before the last fit");
        assert_eq!(hold_of(true, None, false), MEASURING);
        assert_eq!(hold_of(false, Some(recorded), true), 0);
    }
}

#[cfg(test)]
mod pool_paging_tests {
    /// One working set is counted at the paging the pool lays: csm's windowed
    /// rows (a window of 250, beside its voxel inputs) paged through their
    /// window, a fire of the top's rows past it, their record beside, as the
    /// pool seats them, not at a paging stating no window.
    #[test]
    fn a_working_set_is_counted_at_the_paging_the_pool_lays() {
        const MIB: u64 = 1 << 20;
        let trace =
            poem_compiler::testing::deployment("csm-bf16-kv-bf16").trace(poem_ir::Platform::Cuda);
        let window = crate::store::window_of(&trace).expect("its window");
        assert_eq!(window.map(|window| window.tokens), Some(250));
        let pooled =
            super::pool_paging((16, 4096, 1, 1), window, 4096, 4, false).expect("a paging");
        assert_eq!(
            pooled.window,
            Some(poem_exec::store::kv::Windowed {
                tokens: 250,
                fire_pages: 4096 / 16 + 1,
                lanes: 4,
                spare: 0,
                outlives: true,
            })
        );
        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 4096));
        let set = |paging| {
            let shapes = crate::store::Shapes::of(&trace, paging, &budgets, None, &[], false);
            crate::store::least_sequence_backed(
                &trace,
                &shapes.expect("its shapes"),
                paging,
                (2 * MIB, 2 * MIB),
                1 << 36,
                None,
            )
            .expect("its chunks")
        };
        let unwindowed = super::Paging::of(16, 4096, 1, 1).expect("a paging");
        // (the ring and the record the window lays are among its chunks)
        assert_ne!(set(pooled), set(unwindowed));
        // A fire's own rows past its lanes' rings follow its top: two pages
        // for each of its rows' (a run may start inside one), and one.
        let shapes = crate::store::Shapes::of(&trace, pooled, &budgets, None, &[], false);
        let shapes = shapes.expect("its shapes");
        let own = |tokens| {
            (crate::store::pool_tables(&trace, &shapes, pooled, tokens, 1 << 36))
                .expect("its tables")
                .own_rows
        };
        let grown = own(4096) - own(2048);
        assert!(own(1) > 0 && grown > own(1), "{} {grown}", own(1));
        assert_eq!(own(8192) - own(4096), 2 * grown);
    }
}

#[cfg(test)]
mod side_span_tests {
    use poem_exec::fire::fallback::{own_runs_refused, reads_axis, side_span};
    use poem_exec::fire::{ClassWindow, WindowTable};
    use poem_ir::{ClassSet, PerAxis, RowAxis};

    /// Every set of `n` classes of at most `most`, smallest first.
    fn subsets(n: usize, most: usize, mut f: impl FnMut(&[usize])) {
        for size in 1..=most.min(n) {
            let mut pick: Vec<usize> = (0..size).collect();
            loop {
                f(&pick);
                let mut i = size;
                while i > 0 && pick[i - 1] == n - size + i - 1 {
                    i -= 1;
                }
                if i == 0 {
                    break;
                }
                pick[i - 1] += 1;
                for j in i..size {
                    pick[j] = pick[j - 1] + 1;
                }
            }
        }
    }

    /// `laid` classes a lane each, a row each, in the order given.
    fn table(n: usize, laid: &[u8]) -> WindowTable {
        let mut classes = vec![ClassWindow::default(); n];
        for (at, &class) in laid.iter().enumerate() {
            classes[class as usize] = ClassWindow {
                row_offset: at as u32,
                rows: 1,
                lane_offset: at as u32,
                lanes: 1,
            };
        }
        WindowTable::seriated(classes, laid.iter().map(|&c| u32::from(c)).collect())
    }

    /// `stem` served with its picture parts.
    fn served(stem: &str) -> &'static poem_compiler::catalog::Deployment {
        let one_rank =
            || poem_compiler::catalog::one_rank(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
        let plain = poem_compiler::catalog::target(stem, one_rank())
            .unwrap_or_else(|why| panic!("{stem}: {}", why.0));
        let program = &plain.served.program;
        let parts: Vec<String> = program
            .media(&poem::star::Knobs::default())
            .into_keys()
            .filter(|part| program.parts().any(|p| p == part))
            .collect();
        assert!(!parts.is_empty(), "{stem} serves no picture part");
        let mut deploy = one_rank();
        deploy.parts = parts;
        poem_compiler::catalog::target(stem, deploy)
            .unwrap_or_else(|why| panic!("{stem} with its pictures: {}", why.0))
    }

    /// `opened` shaped as the load shapes it (`super::shape`, the L40S's
    /// profile, its side streams on or off) and its plan compiled.
    fn as_served(
        stem: &str,
        opened: &poem_ir::Trace,
        streams: bool,
    ) -> (poem_ir::Trace, poem_compiler::CompiledModel) {
        let (chip, _) = crate::chip::resolve("NVIDIA L40S", &crate::chip::facts(8, 9, 142), None);
        let grouped = crate::chip::Engine::of(&chip).grouped;
        let mut trace = opened.clone();
        let shaped = super::shape(&mut trace, &chip, 142, grouped, &crate::Knobs::default())
            .unwrap_or_else(|why| panic!("{stem} shapes: {why:?}"));
        let mut profile = shaped.profile;
        if !streams {
            profile.side_streams = 0;
            profile.branches = false;
            profile.dag_streams = false;
        }
        let load = engine::load::Budgets {
            max_lanes: 8,
            max_tokens: 2048,
            ..engine::load::Budgets::default()
        };
        let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(8, 2048));
        if let Some(ladder) = crate::api::patch_ladder(&trace, &load) {
            budgets = budgets.with_patches(ladder);
        }
        if let Some(ladder) =
            poem_compiler::VoxelLadder::of(&trace, Some(4096), None, load.max_lanes)
        {
            budgets = budgets.with_voxels(ladder);
        }
        let compiled = poem_compiler::compile_axes_remembering(
            &trace,
            &budgets,
            &profile,
            &poem_compiler::Carves::default(),
        )
        .unwrap_or_else(|why| panic!("{stem} compiles: {why:?}"));
        (trace, compiled)
    }

    /// The classes of `compiled` each axis's regions hold.
    fn on_axes(compiled: &poem_compiler::CompiledModel) -> PerAxis<Vec<bool>> {
        let n = compiled.classes.classes.len();
        let mut on: PerAxis<Vec<bool>> = PerAxis::from_fn(|_| vec![false; n]);
        for (at, region) in compiled.template().iter().enumerate() {
            for class in region.mask.iter().filter(|&c| c < n) {
                on[compiled.axis_of(at)][class] = true;
            }
        }
        on
    }

    /// GLM-5.3-Flash of ten layers and its tower, laid at 862 rows on 37 GiB, came
    /// 68 MiB short of holding its weights, and was said to have no narrower fire.
    /// Walked as the refit walks it, on the program itself, its tower served: the
    /// arena is the tower's there, and no row given frees any of it, so the next
    /// plan is laid at half the rows for what lies beside the arena.
    #[test]
    fn an_arena_its_tower_fills_gives_nothing_for_its_rows() {
        use super::room::{Fewest, Fire, narrowed, next_laid, refit_budget, stated_elements};
        use crate::kernels_cuda::attn::plan::{Device, Toggles};
        const MIB: u64 = 1 << 20;
        let (entry, context) = ("glm5_next(size=v5p3_flash,layers=10)", 4096);
        let (chip, _) =
            crate::chip::resolve("NVIDIA RTX A6000", &crate::chip::facts(8, 6, 84), None);
        let engine = crate::chip::Engine::of(&chip);
        let mut trace = served(entry).trace(poem_ir::Platform::Cuda);
        let knobs = crate::Knobs::default();
        let shaped = super::shape(&mut trace, &chip, 84, engine.grouped, &knobs)
            .unwrap_or_else(|why| panic!("{entry} shapes: {why:?}"));
        let facts = crate::store::kv::probe(&trace).expect("its kv rows");
        let load = engine::load::Budgets {
            max_lanes: 512,
            max_tokens: context,
            ..engine::load::Budgets::default()
        };
        let mut asked = crate::api::bake_budgets(&load, &trace);
        asked.buckets = crate::api::rung_lattice(&engine, context);
        let fire = Fire {
            trace: &trace,
            profile: &shaped.profile,
            facts: &facts,
            device: Device {
                num_sm: 84,
                ..Device::L40S
            },
            toggles: Toggles::default(),
            engine: &engine,
            page_size: 16,
            context,
        };
        let takes = |lanes: u32, rows: u32| -> crate::Result<u64> {
            let budgets = poem_compiler::Budgets {
                tokens: refit_budget(&asked, &asked, &engine, (lanes, rows)),
                patches: crate::api::patch_ladder(&trace, &load),
                voxels: None,
            };
            let arena = poem_compiler::compile_axes(&trace, &budgets, &shaped.profile)
                .map(|plan| plan.arena_bytes());
            let takes = fire.takes(&budgets, stated_elements(&trace, false), false)?;
            eprintln!("{rows} rows, {lanes} lanes: arena {arena:?}, takes {takes}");
            Ok(takes)
        };
        let laid = (256, 862);
        let most = takes(laid.0, laid.1).expect("the plan laid") - 96 * MIB;
        let fewest = Fewest::of(true, 0);
        let fits =
            |lanes: u32, rows: u32| -> crate::Result<bool> { Ok(takes(lanes, rows)? <= most) };
        assert_eq!(narrowed(laid, fewest, fits).expect("a walk"), None);
        assert_eq!(
            next_laid(laid, fewest, false, fits).expect("a walk"),
            Some((256, 431))
        );
    }

    /// Every catalog program served with its picture parts, shaped as the
    /// load shapes it (`super::shape`, the L40S's profile, its side streams
    /// on and off), and every set of its classes laid in the order the plan
    /// lays them: every region of every fire windows, on its own axis and
    /// on each side axis, the rule window.rs asks. A token region of adapted
    /// or scored classes beside pictures it does not hold (Qwen3-VL's LoRA
    /// linears, under a picture prompt with an adapter beside two decoding
    /// picture answers, one adapted) reads no picture row, so how its classes
    /// lie on the patch axis is not asked; a region that reads one (a tower's
    /// merge into the text) is, and keeps its one run.
    #[test]
    fn every_set_of_a_picture_program_s_classes_windows() {
        // Each rule's programs: an adapter's linears beside pictures
        // (Qwen3-VL), a scored attention's plan (Qwen4), and both in sixteen
        // classes (Gemma 3); every set of up to four classes, the three that
        // laid the patch axis apart among them.
        let served: Vec<_> = ["qwen3_vl", "qwen4", "gemma3"].map(served).into();
        let readers = poem_compiler::testing::sweep_over(
            served,
            poem_ir::Platform::Cuda,
            |row, opened| {
                let stem = &row.name;
                let mut readers = 0usize;
                for streams in [true, false] {
                    let (trace, compiled) = as_served(stem, &opened, streams);
                    let n = compiled.classes.classes.len();
                    let on = on_axes(&compiled);
                    let template = compiled.template();
                    // The regions of another axis that read a picture's rows, each
                    // still asked its one run there: laid apart, it is refused.
                    for (at, region) in template.iter().enumerate() {
                        let own = compiled.axis_of(at);
                        for side in [RowAxis::Patches, RowAxis::Voxels] {
                            if side == own || !reads_axis(&trace, region.nodes.clone(), side) {
                                continue;
                            }
                            let held: Vec<u8> = region
                                .mask
                                .iter()
                                .filter(|&c| c < n && on[side][c])
                                .map(|c| c as u8)
                                .collect();
                            // (every class whose pictures it reads is in its mask, so a
                            // fire never lays one apart there: a class of no picture
                            // is laid between them, which the rule must refuse)
                            let Some(apart) =
                                (0..n as u8).find(|&c| !region.mask.contains(c as usize))
                            else {
                                continue;
                            };
                            if held.len() < 2 {
                                continue;
                            }
                            readers += 1;
                            let laid = [&held[..1], &[apart][..], &held[1..]].concat();
                            assert_eq!(
                                side_span(&trace, &table(n, &laid), region, side),
                                Err(2),
                                "{stem}: region {at} reads {side:?} rows and is not asked their run"
                            );
                        }
                    }
                    subsets(n, 4, |pick| {
                        let tables = PerAxis::from_fn(|axis| {
                            compiled.order_for(axis).map(|order| {
                                let present =
                                    ClassSet::of(pick.iter().copied().filter(|&c| on[axis][c]));
                                table(n, &order.class_order(&present))
                            })
                        });
                        for (at, region) in template.iter().enumerate() {
                            let own = compiled.axis_of(at);
                            for side in [RowAxis::Patches, RowAxis::Voxels] {
                                if let Some(laid) = &tables[side] {
                                    assert!(
                                        side_span(&trace, laid, region, side).is_ok(),
                                        "{stem} (streams {streams}): classes {pick:?} refused in region {at} \
                                     on {side:?}"
                                    );
                                }
                            }
                            if let Some(laid) = &tables[own] {
                                let runs = laid.spans(&region.mask).len();
                                assert_eq!(
                                    own_runs_refused(&compiled, own, region, runs),
                                    None,
                                    "{stem} (streams {streams}): classes {pick:?} in {runs} runs of region {at}"
                                );
                            }
                        }
                    });
                }
                assert!(
                    readers > 0,
                    "{stem}: no token region reads a picture's rows"
                );
            },
        );
        assert_eq!(readers.len(), 3, "each program traces");
    }

    /// A fire that lays a region's classes apart where it reads their rows
    /// (Qwen3-VL's picture merge into its text, a class of no picture laid
    /// between three of its pictures' on the patch axis) refuses the lanes
    /// whose going lays it in one run, that class's alone: its two
    /// neighbours of other classes, and the pictures' three, are not named,
    /// and go to the engine again (`engine::Error::Lanes`).
    #[test]
    fn a_fire_laying_a_reader_s_classes_apart_refuses_the_lanes_that_break_it() {
        // (its lanes corrected or not, so its pictures' classes are several)
        let row = served("qwen3_vl")
            .with_places([("attn.o_proj", 16)], poem_ir::Platform::Cuda)
            .unwrap_or_else(|why| panic!("qwen3_vl takes adapters: {}", why.0));
        let opened = row
            .try_trace(poem_ir::Platform::Cuda)
            .expect("qwen3_vl traces");
        let (trace, compiled) = as_served("qwen3_vl", &opened, true);
        let n = compiled.classes.classes.len();
        let on = on_axes(&compiled);
        let (at, region) = (compiled.template().iter().enumerate())
            .find(|(at, region)| {
                compiled.axis_of(*at) == RowAxis::Tokens
                    && reads_axis(&trace, region.nodes.clone(), RowAxis::Patches)
            })
            .expect("a token region reads the pictures' rows");
        let pictures: Vec<u8> = (region.mask.iter())
            .filter(|&c| c < n && on[RowAxis::Patches][c])
            .map(|c| c as u8)
            .take(3)
            .collect();
        let apart = (0..n as u8)
            .find(|&c| !region.mask.contains(c as usize))
            .expect("a class the merge does not hold");
        let innocent: Vec<u8> = (0..n as u8)
            .filter(|&c| !on[RowAxis::Patches][c as usize] && c != apart)
            .take(2)
            .collect();
        assert_eq!((pictures.len(), innocent.len()), (3, 2), "region {at}");
        // A lane a class: the pictures', the innocent two, and the one apart.
        let lanes: Vec<u8> = [&pictures[..], &innocent[..], &[apart][..]].concat();
        let present = ClassSet::of(lanes.iter().map(|&c| c as usize));
        let tokens = table(
            n,
            &compiled
                .order_for(RowAxis::Tokens)
                .expect("a token order")
                .class_order(&present),
        );
        let patches = table(n, &[pictures[0], apart, pictures[1], pictures[2]]);
        let voxels = WindowTable::default();
        let fault = crate::window::lays_whole(
            &trace,
            &compiled,
            PerAxis::new([&tokens, &patches, &voxels]),
        )
        .expect_err("the merge's pictures lie apart");
        let rows: Vec<poem_exec::fire::LaneRow> = (lanes.iter().enumerate())
            .map(|(source, &class)| poem_exec::fire::LaneRow {
                source: source as u32,
                class: u32::from(class),
                ..Default::default()
            })
            .collect();
        let fault = fault.of_lanes(&rows);
        let crate::error::Fault::Fragmented { classes, .. } = &fault else {
            panic!("not a fragmented fire: {fault}");
        };
        assert_eq!(classes, &[u32::from(apart)], "{fault}");
        let engine::Error::Lanes(refused) = crate::api::fault(fault) else {
            panic!("the fire is refused whole");
        };
        assert_eq!(
            refused.iter().map(|lane| lane.lane).collect::<Vec<_>>(),
            vec![5],
            "the lane apart alone"
        );
    }
}
