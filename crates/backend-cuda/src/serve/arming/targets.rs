//! What the arm walk arms: the load's deployment, the compositions each
//! stated step's buckets cross with the engine's classes, and the order they
//! are captured in.

#[allow(clippy::wildcard_imports)]
use super::*;

pub(super) struct Deployment {
    /// The most lanes a decode step at any bucket carries.
    pub(super) ceiling: u32,
    /// The widest bucket a step of decoding lanes alone composes at: its
    /// lanes' rows padded.
    pub(super) decode_top: u32,
    /// The widest octave bucket a scored decode step pads up to.
    pub(super) decode_top_scored: u32,
    pub(super) patch_points: Vec<u32>,
    pub(super) decoders: Vec<usize>,
    pub(super) prefilling: Vec<usize>,
    /// The classes keyed only for a speculative decoder's fires (plain but
    /// for reading the drafts): armed alone, never beside another class.
    pub(super) drafting: Vec<usize>,
    /// Pure-adapted classes (`adapter_only`): decode arms at every decode bucket
    /// (plus mixed plain+adapted decode), while prefill/mixed arm at power-of-two
    /// octave buckets (`adapted_prefill_buckets`) to keep load-time arming compact.
    pub(super) adapted: poem_ir::ClassSet,
    pub(super) adapted_prefill_buckets: Vec<u32>,
    /// The scored classes (plain but for capturing scores): decode arms only at
    /// `scored_decode_buckets` (`[1, decode_top]`) and prefill arms only at
    /// `scored_prefill_buckets` (power-of-four octaves from 64 + top).
    pub(super) scored: poem_ir::ClassSet,
    pub(super) scored_decode_buckets: Vec<u32>,
    pub(super) scored_prefill_buckets: Vec<u32>,
    /// The classes past the plain tiers a served program fires (a switch):
    /// keyed by the bucket alone, beside any class.
    pub(super) switched: Vec<usize>,
    pub(super) media: Vec<usize>,
    pub(super) wide: Vec<usize>,
    pub(super) decoding: poem_ir::ClassSet,
    pub(super) seats: u32,
    pub(super) context: u32,
    pub(super) max_lanes: u32,
    /// `engine.prefill_lanes`: the most lanes a fire of prompts alone pads to.
    pub(super) prefill_lanes: u32,
    pub(super) patch_fold: u32,
    /// Whether the load is an expert-parallel rank's, which fires a step
    /// with no lanes of its own at every bucket its group fires.
    pub(super) idle: bool,
}

#[derive(Default)]
pub(super) struct Targets {
    pub(super) targets: Vec<(u32, BodySynth)>,
    pub(super) unfireable: Vec<String>,
}

pub(super) fn unfireable_line(
    deployment: &Deployment,
    what: &str,
    at: &str,
    note: Option<&str>,
) -> String {
    let (note, comma) = match note {
        Some(note) => (note, ", "),
        None => ("", ""),
    };
    format!(
        "{what} at {at} ({note}{comma}{} seat(s) x {} context, {} lane(s))",
        deployment.seats, deployment.context, deployment.max_lanes,
    )
}

/// Whether every `Attn::ScoreCapture` node in `trace` reads a native `Bf16`
/// KV pool with a supported head dimension (`<= 512`). Pools stored as `E4m3`
/// or quantized formats cannot run `attn.score_capture`, so scored classes
/// must not be armed on them.
pub(crate) fn trace_supports_score_capture(trace: &poem_ir::Trace) -> bool {
    let mut saw_capture = false;
    for node in &trace.nodes {
        let poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture {
            cache, head_dim, ..
        }) = &node.op
        else {
            continue;
        };
        saw_capture = true;
        if *head_dim > 512 {
            return false;
        }
        let Some(poem_ir::Def::Cache(row)) = trace.values.get(cache.0 as usize).map(|v| &v.def)
        else {
            return false;
        };
        let Some(poem_ir::CacheRow::Kv {
            dtype: poem_ir::Dtype::Bf16,
            rows: None,
            ..
        }) = trace.caches.get(*row as usize)
        else {
            return false;
        };
    }
    saw_capture
}

/// Sparse decode rungs armed for scored classes (`Builtin::Scores`): single-lane
/// decode (`buckets[0]`, typically 1) plus `decode_top`. Single-lane eviction
/// decodes pay zero padding, while multi-lane scored decodes pad to `decode_top`
/// instead of arming every decode rung.
pub(crate) fn scored_decode_buckets(buckets: &[u32], decode_top: u32) -> Vec<u32> {
    let Some(&first) = buckets.first() else {
        return Vec::new();
    };
    let top = buckets
        .iter()
        .copied()
        .find(|&b| b >= decode_top)
        .or_else(|| buckets.last().copied())
        .unwrap_or(first);
    if top == first {
        vec![first]
    } else {
        vec![first, top]
    }
}

/// Sparse prefill rungs armed for scored classes (`Builtin::Scores`):
/// power-of-four octaves from 64 (`64, 256, 1024, 4096, ...`) plus the lattice
/// top so every scored prompt replays an armed body without paying 13–16 extra
/// prefill bodies at load.
pub(crate) fn scored_prefill_buckets(buckets: &[u32]) -> Vec<u32> {
    let mut rungs: Vec<u32> = buckets
        .iter()
        .copied()
        .filter(|&b| b >= 64 && b.is_power_of_two() && b.trailing_zeros().is_multiple_of(2))
        .collect();
    if let Some(&top) = buckets.last()
        && rungs.last() != Some(&top)
    {
        rungs.push(top);
    }
    rungs
}

pub(crate) fn scored_decode_bucket(buckets: &[u32], decode_top: u32, rows: u32) -> Option<u32> {
    scored_decode_buckets(buckets, decode_top)
        .into_iter()
        .find(|&b| b >= rows)
}

pub(crate) fn scored_prefill_bucket(buckets: &[u32], rows: u32) -> Option<u32> {
    scored_prefill_buckets(buckets)
        .into_iter()
        .find(|&b| b >= rows)
}

/// Octave prefill/mixed rungs armed for pure-adapted classes (`adapter_only`):
/// power-of-two octaves (`1, 2, 4, 8, ..., top`) so adapted prompts and mixed
/// steps always hit a captured body without multiplying the full 63-bucket
/// lattice across adapted classes and `rs_bodies`.
pub(crate) fn adapted_prefill_buckets(buckets: &[u32]) -> Vec<u32> {
    engine::load::armed::scored_buckets(buckets)
}

pub(crate) fn adapted_prefill_bucket(buckets: &[u32], rows: u32) -> Option<u32> {
    engine::load::armed::scored_bucket(buckets, rows)
}

pub(super) fn decode_keys(deployment: &Deployment, bucket: u32, into: &mut Targets) {
    if bucket > deployment.decode_top.max(deployment.decode_top_scored) {
        return;
    }
    let lanes = bucket.min(deployment.ceiling);
    for class in deployment.decoders.iter().copied() {
        if deployment.scored.contains(class) {
            if bucket > deployment.decode_top_scored
                || (!deployment.scored_decode_buckets.is_empty()
                    && !deployment.scored_decode_buckets.contains(&bucket))
            {
                continue;
            }
        } else if bucket > deployment.decode_top {
            continue;
        }
        into.targets
            .push((bucket, BodySynth::Decode { lanes, class }));
    }
    // Also arm mixed plain+adapted decode compositions (e.g., c0 + c2) when
    // both a plain decoder and an adapted decoder exist so heterogeneous
    // batches replay inside ONE captured CUDA graph.
    if lanes >= 2 && bucket <= deployment.decode_top {
        for plain in deployment.decoders.iter().copied().filter(|&c| {
            !deployment.adapted.contains(c)
                && !deployment.scored.contains(c)
                && !deployment.drafting.contains(&c)
        }) {
            for adapted in deployment
                .decoders
                .iter()
                .copied()
                .filter(|&c| deployment.adapted.contains(c))
            {
                let mut mix = Vec::with_capacity(lanes as usize);
                mix.push((plain, 1));
                for _ in 1..lanes {
                    mix.push((adapted, 1));
                }
                into.targets.push((bucket, BodySynth::Wide { lanes: mix }));
            }
        }
    }
}

pub(super) fn prefill_keys(deployment: &Deployment, point: u32, into: &mut Targets) {
    for class in deployment.prefilling.iter().copied() {
        if deployment.scored.contains(class)
            && !deployment.scored_prefill_buckets.is_empty()
            && !deployment.scored_prefill_buckets.contains(&point)
        {
            continue;
        }
        if deployment.adapted.contains(class)
            && !deployment.adapted_prefill_buckets.is_empty()
            && !deployment.adapted_prefill_buckets.contains(&point)
        {
            continue;
        }
        // A drafting class fires its rows on one lane (a block draft, a
        // verify): its body is recorded for that schedule.
        let spread = if deployment.drafting.contains(&class) {
            (point <= deployment.context).then(|| vec![point])
        } else {
            Shell::spread(
                point,
                deployment.seats.min(match deployment.prefill_lanes {
                    0 => deployment.max_lanes,
                    cap => deployment.max_lanes.min(cap),
                }),
                deployment.context,
            )
        };
        match spread {
            Some(rows) => into
                .targets
                .push((point, BodySynth::Prefill { class, rows })),
            None => into.unfireable.push(unfireable_line(
                deployment,
                &format!("prefill c{class}"),
                &format!("bucket {point}"),
                None,
            )),
        }
    }
}

pub(super) fn mixed_keys(deployment: &Deployment, point: u32, into: &mut Targets) {
    // Scored classes were previously inside `deployment.drafting` (when drafting
    // matched all `!plain` classes); keeping them excluded here preserves that
    // pre-existing arming behavior now that `drafting` is narrowed to `drafts_only`.
    let alone = |class: &usize| !deployment.drafting.contains(class) && !deployment.scored.contains(*class);
    for decode in deployment.decoders.iter().copied().filter(alone) {
        let decode_adapted = deployment.adapted.contains(decode);
        for class in deployment.prefilling.iter().copied().filter(alone) {
            let class_adapted = deployment.adapted.contains(class);
            // Pair only same-adapter-state decode+prefill (plain+plain, adapted+adapted)
            // and restrict adapted mixed steps to octave buckets to avoid 4x Cartesian
            // arming blowup on hybrid models.
            if decode_adapted != class_adapted {
                continue;
            }
            if decode_adapted
                && !deployment.adapted_prefill_buckets.is_empty()
                && !deployment.adapted_prefill_buckets.contains(&point)
            {
                continue;
            }
            let rows = (point >= 2 && deployment.seats >= 2)
                .then(|| {
                    Shell::spread(
                        point - 1,
                        (deployment.seats - 1).min(deployment.max_lanes.saturating_sub(1)),
                        deployment.context,
                    )
                })
                .flatten();
            match rows {
                Some(rows) => into.targets.push((
                    point,
                    BodySynth::Mixed {
                        decode,
                        class,
                        rows,
                    },
                )),
                None => into.unfireable.push(unfireable_line(
                    deployment,
                    &format!("mixed c{decode}+c{class}"),
                    &format!("bucket {point}"),
                    None,
                )),
            }
        }
    }
}

pub(super) fn tower_keys(deployment: &Deployment, point: u32, into: &mut Targets) {
    for patches in deployment.patch_points.iter().copied() {
        for class in deployment.media.iter().copied() {
            let fold = deployment.patch_fold.max(1);
            let owed = patches.div_ceil(fold).max(1);
            if owed > point || point > deployment.context || deployment.seats == 0 {
                into.unfireable.push(unfireable_line(
                    deployment,
                    &format!("tower c{class}"),
                    &format!("bucket {point} + patch rung {patches}"),
                    Some(&format!("{owed} placeholder row(s) owed")),
                ));
                continue;
            }
            into.targets.push((
                point,
                BodySynth::Tower {
                    class,
                    rows: point,
                    images: 1,
                    patches,
                },
            ));
        }
    }
}

pub(super) fn wide_keys(deployment: &Deployment, point: u32, into: &mut Targets) {
    let plain: Vec<usize> = deployment
        .wide
        .iter()
        .copied()
        .filter(|class| !deployment.drafting.contains(class) && !deployment.scored.contains(*class))
        .collect();
    match wide_lanes(deployment, point, &plain) {
        Some(lanes) => into.targets.push((point, BodySynth::Wide { lanes })),
        None => into.unfireable.push(unfireable_line(
            deployment,
            "wide",
            &format!("bucket {point}"),
            None,
        )),
    }
    // Every class a fire may run at once, a switched class among them: a
    // fire with a class past the plain tiers keys by its bucket alone
    // (`record::Ladder::of`), whichever classes it mixes, so one such
    // composition a bucket records it.
    if !deployment.switched.is_empty() {
        let every: Vec<usize> = plain
            .iter()
            .copied()
            .chain(deployment.switched.iter().copied())
            .collect();
        match wide_lanes(deployment, point, &every) {
            Some(lanes) => into.targets.push((point, BodySynth::Wide { lanes })),
            None => into.unfireable.push(unfireable_line(
                deployment,
                "wide with a switched class",
                &format!("bucket {point}"),
                None,
            )),
        }
    }
}

/// A wide composition of `classes` at bucket `point`, as many lanes as the
/// bucket seats (a body's launch grids hold the lanes it recorded, no more):
/// a lane of each class, the rest of the seats each prompting class's in
/// turn (each decoding class's where none prompts); a decoding lane takes a
/// row and the bucket's other rows spread over the prompting lanes. `None`
/// where fewer than two lanes result.
pub(super) fn wide_lanes(
    deployment: &Deployment,
    point: u32,
    classes: &[usize],
) -> Option<Vec<LaneRows>> {
    let seats = deployment.seats.min(deployment.max_lanes).min(point) as usize;
    let decodes = |class: &usize| deployment.decoding.contains(*class);
    let mut lanes: Vec<usize> = classes.iter().copied().take(seats).collect();
    let prompting: Vec<usize> = lanes.iter().copied().filter(|c| !decodes(c)).collect();
    let fill = if prompting.is_empty() {
        lanes.clone()
    } else {
        prompting
    };
    while lanes.len() < seats && !fill.is_empty() {
        lanes.push(fill[(lanes.len() - classes.len().min(seats)) % fill.len()]);
    }
    if lanes.len() < 2 {
        return None;
    }
    let decoders = lanes.iter().filter(|class| decodes(class)).count() as u32;
    let prompts = lanes.len() as u32 - decoders;
    let mut spread = if prompts == 0 {
        Vec::new()
    } else {
        Shell::spread(point.checked_sub(decoders)?, prompts, deployment.context)?
    }
    .into_iter();
    lanes
        .into_iter()
        .map(|class| {
            Some(if decodes(&class) {
                (class, 1)
            } else {
                (class, spread.next()?)
            })
        })
        .collect()
}

/// An expert-parallel rank idles through its peers' steps at every bucket
/// (`Shell::fire_idle`): armed like any composition, an idle step replays
/// what a busy one's peers replay, and never walks eagerly beside them.
pub(super) fn idle_keys(deployment: &Deployment, point: u32, into: &mut Targets) {
    if deployment.idle {
        into.targets.push((point, BodySynth::Idle));
    }
}

/// The compositions a step at a bucket is recorded by: the engine's classes
/// crossed with it, whatever the stated step's kind. A body's key is its
/// bucket, the classes its lanes are of and their treatment
/// (`record::BodyKey`), never how many rows a lane takes, so a step of any
/// kind keys one of these: each decoding class's lanes alone, each
/// prompting class's (a one-row piece of a prompt among them; an image's
/// tower too), a decoding class's beside a prompting class's, and every
/// class at once (a wide composition). An expert-parallel rank's idle step
/// rides each bucket. Crossed with every kind, not the stated step's: a key
/// names the classes present (`record::Ladder`), which a `StepKind` does not,
/// so a stated step of one kind forms keys of another's composition (a
/// prefill step's lanes of several classes keys as the wide one).
pub(super) const ARMS: [fn(&Deployment, u32, &mut Targets); Kind::COUNT] = [
    decode_keys,
    prefill_keys,
    mixed_keys,
    tower_keys,
    wide_keys,
    idle_keys,
];

/// Removes compositions that would record the exact same [`record::BodyKey`]
/// (`bucket`, ladder classes under `plain`, patch rung, and recurrent-row
/// treatment). On a standard two-class model (`decoders=[d]`, `prefilling=[p]`,
/// `wide=[d, p]`), `mixed_keys` and `wide_keys` emit identical keys at every
/// bucket >= 2, causing the second capture to overwrite (or redundantly fire
/// over) the first and inflating cold-ready time.
///
/// When distinct compositions share a key (such as a switched-class
/// `Decode`/`Prefill`/`Mixed` colliding with `Wide(plain + switched)`, all of
/// which collapse to an empty `Ladder` in `record::Ladder::of`), the strictly
/// broader composition `(distinct_present_classes.len(), total_lanes)` wins so
/// the captured body's grids and conditional arms cover every firing lane. On
/// an exact tie (2-class `Mixed` vs `Wide`), the earlier target (`Mixed`) is
/// kept, preserving capture order (`Kind::Mixed` rank). `BodySynth::Idle` uses
/// its own dedup slot so it never collides with a switched-class body whose
/// `Ladder` is also empty.
pub(super) fn dedup_targets(
    targets: Vec<(u32, BodySynth, Treatment)>,
    plain: &poem_ir::ClassSet,
) -> Vec<(u32, BodySynth, Treatment)> {
    type DedupKey = (u32, Vec<usize>, Option<u32>, record::RsBody, bool);
    let mut out: Vec<(u32, BodySynth, Treatment)> = Vec::with_capacity(targets.len());
    let mut by_key: std::collections::HashMap<DedupKey, (usize, (usize, usize))> =
        std::collections::HashMap::with_capacity(targets.len());
    for entry in targets {
        let (bucket, ref target, treatment) = entry;
        let (lanes, _) = target.lanes();
        let mut present: Vec<usize> = lanes.iter().map(|&(c, _)| c).collect();
        present.sort_unstable();
        present.dedup();
        let breadth = (present.len(), lanes.len());
        let ladder_classes = if present.iter().all(|&c| plain.contains(c)) {
            present
        } else {
            Vec::new()
        };
        let patch_rung = match *target {
            BodySynth::Tower { patches, .. } => Some(patches),
            _ => None,
        };
        let is_idle = matches!(target, BodySynth::Idle);
        let key: DedupKey = (bucket, ladder_classes, patch_rung, treatment.rs, is_idle);
        match by_key.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                let idx = out.len();
                out.push(entry);
                slot.insert((idx, breadth));
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let (idx, prev_breadth) = *slot.get();
                if breadth > prev_breadth {
                    out[idx] = entry;
                    slot.insert((idx, breadth));
                }
            }
        }
    }
    out
}

/// Sorts the lattice's compositions into the order they are captured in:
/// every decode body first, then the top bucket's other compositions, then
/// the rest by kind and bucket (a bucket's folding body before those that
/// buffer, as the set orders them), a vision tower's compositions last, its
/// top bucket's first (the warm fire its narrower ones capture cold behind).
/// A body's replay gaps depend on what the process captured before it, so
/// the decode bodies the step rate rides on are captured first: captured
/// after the top bucket's compositions, an L40S one-lane decode's every
/// kernel-to-kernel gap ran ~0.3 us wider (64 -> 320 ns; Qwen3.5-0.8B c1
/// 369.6 against 379.5 tok/s, Qwen3-0.6B 444 against 459), its kernels the
/// same. The order is
/// kept apart from which compositions the allowance keeps: that is the
/// set's order (`Shell::rule_rank`), applied by giving back the worst-ranked
/// capture whenever the bodies pass their allowance (`arm_target`).
pub(super) fn capture_order(targets: &mut [(u32, BodySynth, Treatment)], top: Option<u32>) {
    let rank = |kind: Kind| match kind {
        Kind::Decode => 0u8,
        Kind::Mixed => 1,
        Kind::Prefill => 2,
        Kind::Wide => 3,
        Kind::Tower => 4,
        Kind::Idle => 5,
    };
    targets.sort_by_key(|(bucket, target, _)| {
        let at_top = Some(*bucket) == top;
        let kind = target.kind();
        (
            kind != Kind::Decode,
            !at_top || kind == Kind::Tower,
            rank(kind),
            !at_top,
            *bucket,
        )
    });
}

impl core::fmt::Display for BodySynth {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BodySynth::Decode { lanes, class } => write!(f, "decode c{class} x{lanes}"),
            BodySynth::Prefill { class, rows } => {
                write!(f, "prefill c{class} {rows:?}")
            }
            BodySynth::Mixed {
                decode,
                class,
                rows,
            } => {
                write!(f, "mixed c{decode}+c{class} {rows:?}")
            }
            BodySynth::Tower {
                class,
                rows,
                images,
                patches,
            } => write!(f, "tower c{class} {rows}r x{images} img {patches}p"),
            BodySynth::Wide { lanes } => {
                write!(f, "wide ")?;
                for (at, (class, rows)) in lanes.iter().enumerate() {
                    if at > 0 {
                        f.write_str("+")?;
                    }
                    write!(f, "c{class}:{rows}")?;
                }
                Ok(())
            }
            BodySynth::Idle => f.write_str("idle"),
        }
    }
}

impl Shell {
    /// Every composition the lattice arms, in arming's order (the top
    /// bucket's first, then by kind and bucket), each with its recurrent
    /// rows' treatment and the stated step it records; `None` where there
    /// is nothing to arm.
    ///
    /// The compositions are the load's stated step set's (`Shell::steps`:
    /// every step the runtime may stamp), walked in its order: each shape at each bucket its
    /// rows pad to, by the engine's classes crossed with it ([`ARMS`]),
    /// recorded for its treatment ([`Shell::rs_bodies`]). A bucket an
    /// earlier shape of the same treatment walked is not walked again.
    pub(super) fn lattice_targets(&self) -> Option<LatticeTargets> {
        let ceiling = self.lane_ceiling();
        if ceiling == 0 {
            return None;
        }
        let seats = self.held.len() as u32;
        let context = if self.page_tables == 0 {
            self.budget.max_tokens
        } else {
            self.pools.paging().context()
        };
        let max_lanes = self.fire_lanes();
        let classes = self.compiled.classes.classes.len();
        let textual = |class: usize| !self.media.contains(class);
        // A class past the plain tiers whose fires run a kernel arm of their
        // own (a switch: dflash's block draft) but no adapter, no score
        // capture and no media: a served program fires it, so the lattice
        // captures it at load, keyed as its fire keys (by its bucket alone).
        let switched = |class: usize| {
            !self.tiers.plain.contains(class)
                && !self.landing[class].is_empty()
                && self.landing[class].iter().any(|request| {
                    !request.has_adapter() && !request.captures_scores() && !request.has_media()
                })
        };
        let staged = self
            .towered
            .then_some(self.patch_seat)
            .flatten()
            .is_some_and(|seat| seat.row_bytes > 0);
        let patch_points: Vec<u32> = match (staged, self.budgets.patches.as_ref()) {
            (true, Some(ladder)) => ladder.buckets.clone(),
            _ => Vec::new(),
        };
        let decode_top = self.bucket_for(ceiling).unwrap_or(ceiling);
        let scored = engine::load::armed::scored_classes(&self.landing);
        let can_score = trace_supports_score_capture(&self.trace);
        let scored_decode_buckets = if can_score {
            scored_decode_buckets(&self.budget.buckets, decode_top)
        } else {
            Vec::new()
        };
        let scored_prefill_buckets = if can_score {
            scored_prefill_buckets(&self.budget.buckets)
        } else {
            Vec::new()
        };
        let decode_top_scored = scored_decode_buckets.last().copied().unwrap_or(decode_top);
        let skip_unarmable_scored = |class: usize| !can_score && scored.contains(class);
        let adapted = engine::load::armed::adapted_classes(&self.landing);
        let adapted_prefill_buckets = adapted_prefill_buckets(&self.budget.buckets);
        let deployment = Deployment {
            ceiling,
            decode_top,
            decode_top_scored,
            patch_points,
            decoders: self
                .decoding
                .iter()
                .filter(|class| {
                    textual(*class)
                        && !skip_unarmable_scored(*class)
                        && (self.tiers.plain.contains(*class) || switched(*class))
                })
                .collect(),
            prefilling: (0..classes)
                .filter(|class| {
                    !self.decoding.contains(*class)
                        && textual(*class)
                        && !skip_unarmable_scored(*class)
                        && (self.tiers.plain.contains(*class) || switched(*class))
                })
                .collect(),
            media: self
                .media
                .iter()
                .filter(|class| {
                    !self.decoding.contains(*class) && self.tiers.plain.contains(*class)
                })
                .collect(),
            wide: self
                .decoding
                .iter()
                .chain((0..classes).filter(|class| !self.decoding.contains(*class)))
                .filter(|class| {
                    textual(*class)
                        && !skip_unarmable_scored(*class)
                        && !adapted.contains(*class)
                        && !self.landing[*class].is_empty()
                        && self.tiers.plain.contains(*class)
                })
                .collect(),
            switched: (0..classes)
                .filter(|class| textual(*class) && switched(*class))
                .collect(),
            drafting: (0..classes)
                .filter(|class| {
                    !self.landing[*class].iter().any(poem_ir::Request::plain)
                        && self.landing[*class]
                            .iter()
                            .any(engine::load::armed::drafts_only)
                })
                .collect(),
            adapted,
            adapted_prefill_buckets,
            scored,
            scored_decode_buckets,
            scored_prefill_buckets,
            decoding: self.decoding.clone(),
            seats,
            context,
            max_lanes,
            prefill_lanes: self.prefill_lanes,
            patch_fold: self.patch_fold,
            idle: self.ep.is_some(),
        };
        let mut walked_folds = std::collections::HashSet::new();
        let mut walked_buffered = std::collections::HashSet::new();
        let mut targets: Vec<(u32, BodySynth, Treatment)> = Vec::new();
        let mut unfireable = Vec::new();
        for (at, shape) in self.steps.shapes.iter().enumerate() {
            for bucket in self.buckets_of(shape) {
                // Folded steps cross every composition kind at each bucket
                // (their keys name present classes, not `StepKind`). Buffered
                // prompt/mixed steps compose ONLY at `buffered_rungs`
                // (`Shell::stamped_bucket`), never at finer decode buckets:
                // arming `prefill_keys`/`mixed_keys`/`wide_keys` on every
                // `(Buffers, Decode)` bucket multiplies unreachable `~rs`/`~rss`/
                // `~rsx` (`rs_ext`) bodies across every decode rung.
                let arms: &[fn(&Deployment, u32, &mut Targets)] =
                    if shape.treatment == engine::Treatment::Folds {
                        if !walked_folds.insert(bucket) {
                            continue;
                        }
                        &ARMS
                    } else {
                        let decode_only = shape.kind == engine::StepKind::Decode;
                        if !walked_buffered.insert((decode_only, bucket)) {
                            continue;
                        }
                        if decode_only {
                            if deployment.prefilling.is_empty() {
                                &[decode_keys, wide_keys]
                            } else {
                                &[decode_keys]
                            }
                        } else {
                            &[prefill_keys, mixed_keys, wide_keys]
                        }
                    };
                let mut found = Targets::default();
                for enumerate in arms {
                    enumerate(&deployment, bucket, &mut found);
                }
                unfireable.extend(found.unfireable);
                for (bucket, target) in found.targets {
                    for rs in self.rs_bodies(bucket, &target, shape.treatment) {
                        targets.push((bucket, target.clone(), Treatment { rs, shape: at }));
                    }
                }
            }
        }
        unfireable.sort();
        unfireable.dedup();
        let mut targets = dedup_targets(targets, &self.tiers.plain);
        let top = targets.iter().map(|(bucket, ..)| *bucket).max();
        capture_order(&mut targets, top);
        if targets.is_empty() {
            return None;
        }
        Some(LatticeTargets {
            targets,
            top,
            unfireable,
        })
    }

    /// The buckets a stated shape's steps compose at: each its rows pad to
    /// (`Shell::bucket_for`), its rows themselves on a load with no buckets;
    /// a buffering step with a prompt's rows at its rung's alone
    /// ([`Shell::buffered_rung`]).
    pub(super) fn buckets_of(&self, shape: &engine::StepShape) -> Vec<u32> {
        if shape.treatment == engine::Treatment::Buffers && shape.kind != engine::StepKind::Decode {
            return self.bucket_for(shape.rung).into_iter().collect();
        }
        let buckets = &self.budget.buckets;
        if buckets.is_empty() {
            return (shape.rows.lo..=shape.rows.hi).collect();
        }
        let top = buckets.last().copied().unwrap_or(shape.rows.hi);
        let padded = |rows: u32| self.bucket_for(rows).unwrap_or(top);
        let (from, to) = (padded(shape.rows.lo), padded(shape.rows.hi));
        buckets
            .iter()
            .copied()
            .filter(|&bucket| from <= bucket && bucket <= to)
            .collect()
    }

    /// The bodies a composition is recorded as for a step of `treatment`
    /// (`record::RsBody`, the key a serving fire's lanes pick): a folding
    /// step's one; a buffering step's, one where its lanes buffer rows, one
    /// more where a decoding lane's carry may run past a chunk (a beam
    /// lane's: split over the device's spare blocks), and one more where a
    /// prompting lane may replay buffered rows ahead of its own (a decoding
    /// lane replays its carried rows in its decode step's own kernels,
    /// `dispatch::ssm`). A tower's and an idle step's buffer none.
    pub(super) fn rs_bodies(
        &self,
        bucket: u32,
        target: &BodySynth,
        treatment: engine::Treatment,
    ) -> Vec<record::RsBody> {
        if treatment == engine::Treatment::Folds {
            return vec![record::RsBody::Folds];
        }
        if matches!(target, BodySynth::Tower { .. } | BodySynth::Idle) {
            return Vec::new();
        }
        let (lanes, _) = target.lanes();
        let decodes = lanes
            .iter()
            .any(|&(class, _)| self.decoding.contains(class));
        let prompts = lanes
            .iter()
            .any(|&(class, _)| !self.decoding.contains(class));
        let splits = self
            .buffers
            .as_ref()
            .is_some_and(|buffers| buffers.split_room() != 0);
        let mut bodies = vec![record::RsBody::Buffers];
        if decodes && splits {
            bodies.push(record::RsBody::Splits);
        }
        if prompts {
            if bucket <= self.device.ctx().tuning().ssm_gdn_scan_until() {
                bodies.push(record::RsBody::ReplaysShort);
            }
            bodies.push(record::RsBody::Replays);
        }
        bodies
    }

    /// The step compositions this load's builder forms,
    /// over `rules` and the load's facts as they stand before arming: what
    /// the arm walk takes its targets from. The rungs are the arena's
    /// (every one a fire can carve, up to one fire's tokens).
    pub(crate) fn walk_steps(&mut self, rules: &engine::StepRules) {
        let max_tokens = self.budget.max_tokens;
        let mut rungs: Vec<u32> = self
            .arena
            .rungs(self.compiled.arena_forked.as_ref())
            .into_iter()
            .map(|(tokens, _)| tokens)
            .filter(|&tokens| tokens < max_tokens)
            .collect();
        rungs.push(max_tokens);
        let facts = engine::StepFacts {
            rungs,
            max_lanes: self.fire_lanes(),
            max_tokens,
            max_readouts: crate::api::readout_facts().fire_rows(
                u32::try_from(poem_compiler::arena::readouts_ceiling(&self.budget))
                    .unwrap_or(u32::MAX),
            ),
            buffers: self.buffers.is_some(),
            attachments: engine::Attachments::served(
                true,
                !self.inputs().is_empty(),
                self.rs_snapshots() > 0,
            ),
            // (CUDA lays every mixed step within its limits)
            mixed: engine::MixedLanes::Any,
        };
        self.steps = engine::StepShapes::of(rules, &facts);
    }

    /// The bucket a buffering step with a prompt's rows (a mixed or prompt
    /// step whose lanes buffer or replay recurrent rows) of `rows` rows
    /// composes at: the smallest buffered rung in the walked set holding
    /// them (`engine::StepFacts::buffered_rungs`, coarser than the folded
    /// lattice), which the runtime asks the step's activation rung for
    /// (`FireRequest::pads_to`). Its bodies are recorded there alone, not
    /// at every finer bucket: they are many (each class set, each of
    /// buffering, splitting and replaying), and a prompt's are the widest.
    /// A decode step's buffering lanes keep their own bucket.
    pub(in super::super) fn buffered_rung(&self, rows: u32) -> Option<u32> {
        self.steps
            .shapes
            .iter()
            .filter(|shape| shape.treatment == engine::Treatment::Buffers)
            .map(|shape| shape.rung)
            .find(|&rung| rung >= rows)
            .and_then(|rung| self.bucket_for(rung))
    }

    /// The bucket a step stamped `shape` composes at where its shape names
    /// one: a buffering mixed or prompt step's rung ([`Shell::buffered_rung`]);
    /// `None` for any other (it composes at its rows' own bucket).
    pub(in super::super) fn stamped_bucket(&self, shape: engine::FireShape) -> Option<u32> {
        let stated = self.steps.shapes.get(shape.id as usize)?;
        (stated.treatment == engine::Treatment::Buffers && stated.kind != engine::StepKind::Decode)
            .then(|| self.bucket_for(stated.rung))
            .flatten()
    }

    /// The set the arm walk takes its targets from ([`Shell::walk_steps`]).
    pub(crate) fn steps(&self) -> &engine::StepShapes {
        &self.steps
    }

    /// The set the load states (`shapes`, from its stated facts) with
    /// those of it its arm walk left eager: each whose steps compose at a
    /// bucket where the last whole arming recorded no body of its treatment
    /// for some composition it walked, or walked none. Each is named.
    pub(crate) fn stated_steps(&self, shapes: engine::StepShapes) -> engine::StatedSteps {
        let mut eager = Vec::new();
        if self.arm_deferred {
            tracing::info!(
                "the arm walk runs at the starting weight residency: what it \
                 leaves eager is named then"
            );
            return engine::StatedSteps { shapes, eager };
        }
        for (at, shape) in shapes.shapes.iter().enumerate() {
            let missing: Vec<u32> = self
                .buckets_of(shape)
                .into_iter()
                .filter(|&bucket| self.walked.get(&(shape.treatment, bucket)) != Some(&true))
                .collect();
            if !missing.is_empty() {
                tracing::info!(
                    "step shape {at} [{shape}] runs eager: no body recorded at \
                     bucket(s) {missing:?}"
                );
                eager.push(u32::try_from(at).unwrap_or(u32::MAX));
            }
        }
        engine::StatedSteps { shapes, eager }
    }
}

/// What [`Shell::lattice_targets`] enumerates: each composition with its
/// bucket and recurrent rows' treatment, the top bucket, and the keys no
/// synthetic fire reaches.
pub(super) struct LatticeTargets {
    pub(super) targets: Vec<(u32, BodySynth, Treatment)>,
    pub(super) top: Option<u32>,
    pub(super) unfireable: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scored_classes_arm_only_at_scored_buckets() {
        let buckets = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];
        let decode_top = 48;
        let scored_decode = scored_decode_buckets(&buckets, decode_top);
        let scored_prefill = scored_prefill_buckets(&buckets);
        assert_eq!(scored_decode, vec![1, 48]);
        assert_eq!(scored_prefill, vec![64, 128]);
        let decode_top_scored = scored_decode.last().copied().unwrap_or(decode_top);
        assert_eq!(decode_top_scored, 48);

        let deployment = Deployment {
            ceiling: 48,
            decode_top,
            decode_top_scored,
            patch_points: Vec::new(),
            decoders: vec![0, 2],
            prefilling: vec![1, 3],
            drafting: vec![2, 3],
            adapted: poem_ir::ClassSet::default(),
            adapted_prefill_buckets: Vec::new(),
            scored: poem_ir::ClassSet::of([2usize, 3]),
            scored_decode_buckets: scored_decode.clone(),
            scored_prefill_buckets: scored_prefill.clone(),
            switched: Vec::new(),
            media: Vec::new(),
            wide: vec![0, 1, 2, 3],
            decoding: poem_ir::ClassSet::of([0usize, 2]),
            seats: 64,
            context: 4096,
            max_lanes: 64,
            prefill_lanes: 0,
            patch_fold: 1,
            idle: false,
        };

        let mut found = Targets::default();
        for &bucket in &buckets {
            decode_keys(&deployment, bucket, &mut found);
            prefill_keys(&deployment, bucket, &mut found);
        }

        let buckets_of_class = |want: usize| -> Vec<u32> {
            found
                .targets
                .iter()
                .filter_map(|(b, t)| match t {
                    BodySynth::Decode { class, .. } | BodySynth::Prefill { class, .. }
                        if *class == want =>
                    {
                        Some(*b)
                    }
                    _ => None,
                })
                .collect()
        };

        // Plain classes arm across every bucket up to their ceiling.
        assert_eq!(
            buckets_of_class(0),
            vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
        );
        assert_eq!(buckets_of_class(1), buckets.to_vec());

        // Scored decode arms only at [1, decode_top], and scored prefill only
        // at sparse power-of-four rungs from 64 + top.
        assert_eq!(buckets_of_class(2), vec![1, 48]);
        assert_eq!(buckets_of_class(3), vec![64, 128]);
    }

    #[test]
    fn trace_supports_score_capture_checks_native_bf16_kv() {
        let mk = |dtype: poem_ir::Dtype| -> poem_ir::Trace {
            poem_ir::Trace {
                name: "score-kv-check".into(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: vec![poem_ir::CacheRow::Kv {
                    name: "kv0".into(),
                    planes: vec![128, 128],
                    dtype,
                    window: None,
                    head_dim: 64,
                    live: None,
                    shard: poem_ir::Split::Replicated,
                    rows: None,
                }],
                values: vec![
                    poem_ir::ValueDecl {
                        ty: poem_ir::Ty::Tensor {
                            shape: Vec::new(),
                            dtype,
                        },
                        def: poem_ir::Def::Cache(0),
                    },
                    poem_ir::ValueDecl {
                        ty: poem_ir::Ty::Tensor {
                            shape: vec![poem_ir::Dim::Tokens, poem_ir::Dim::Const(128)],
                            dtype: poem_ir::Dtype::Bf16,
                        },
                        def: poem_ir::Def::Input(poem_ir::RuntimeInput::Tokens),
                    },
                    poem_ir::ValueDecl {
                        ty: poem_ir::Ty::Tensor {
                            shape: vec![poem_ir::Dim::Capturing, poem_ir::Dim::Const(64)],
                            dtype: poem_ir::Dtype::F32,
                        },
                        def: poem_ir::Def::Op(0),
                    },
                ],
                nodes: vec![poem_ir::Node {
                    op: poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture {
                        q: poem_ir::ValueId(1),
                        plan: poem_ir::ValueId(1),
                        cache: poem_ir::ValueId(0),
                        head_dim: 64,
                        kv_heads: 2,
                        q_heads: 2,
                        sm_scale: 0.125,
                        observe: 1,
                        into: None,
                        scores: poem_ir::ValueId(2),
                    }),
                    guard: poem_ir::Guard::Always,
                }],
                outputs: Vec::new(),
                drafter: None,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
                covers: Vec::new(),
                cover_hints: Vec::new(),
                banks: Vec::new(),
                ragged_axes: Vec::new(),
            }
        };
        assert!(trace_supports_score_capture(&mk(poem_ir::Dtype::Bf16)));
        assert!(!trace_supports_score_capture(&mk(poem_ir::Dtype::E4m3)));
    }

    #[test]
    fn buffered_decode_buckets_never_arm_prompt_or_replay_bodies_off_buffered_rungs() {
        let deployment = Deployment {
            ceiling: 64,
            decode_top: 64,
            decode_top_scored: 64,
            patch_points: Vec::new(),
            decoders: vec![0],
            prefilling: vec![1],
            drafting: Vec::new(),
            adapted: poem_ir::ClassSet::default(),
            adapted_prefill_buckets: Vec::new(),
            scored: poem_ir::ClassSet::default(),
            scored_decode_buckets: Vec::new(),
            scored_prefill_buckets: Vec::new(),
            switched: Vec::new(),
            media: Vec::new(),
            wide: vec![0, 1],
            decoding: poem_ir::ClassSet::of([0usize]),
            seats: 64,
            context: 4096,
            max_lanes: 64,
            prefill_lanes: 0,
            patch_fold: 1,
            idle: false,
        };
        let decode_arms: &[fn(&Deployment, u32, &mut Targets)] = &[decode_keys];
        let mut found = Targets::default();
        for bucket in [1u32, 2, 4, 8, 16, 32] {
            for enumerate in decode_arms {
                enumerate(&deployment, bucket, &mut found);
            }
        }
        assert!(
            found
                .targets
                .iter()
                .all(|(_, t)| matches!(t, BodySynth::Decode { .. })),
            "non-buffered-rung decode buckets must only arm Decode bodies under Treatment::Buffers"
        );
        let prompt_arms: &[fn(&Deployment, u32, &mut Targets)] =
            &[prefill_keys, mixed_keys, wide_keys];
        let mut buffered_rung_found = Targets::default();
        for bucket in [64u32, 512, 4096] {
            for enumerate in prompt_arms {
                enumerate(&deployment, bucket, &mut buffered_rung_found);
            }
        }
        assert!(
            buffered_rung_found
                .targets
                .iter()
                .any(|(b, t)| *b == 64 && matches!(t, BodySynth::Prefill { .. })),
            "buffered_rungs must still arm Prefill/Mixed/Wide bodies"
        );
        assert!(
            buffered_rung_found
                .targets
                .iter()
                .any(|(b, t)| *b == 4096 && matches!(t, BodySynth::Mixed { .. })),
            "buffered_rungs must still arm Mixed bodies at top rung"
        );
    }

    /// Host-only structural coverage gate: across every non-empty subset of
    /// `{plain_prefill (c0), plain_media (c1), adapted (c2), plain_decode (c16)}`
    /// and every `(bucket, patch_rung, RsBody)` combination the scheduler can
    /// form, every fire must EITHER match an armed key produced by `ARMS` OR be
    /// explicitly classified as `stated_eager` (adapted or mixed/buffered media)
    /// — leaving zero `unrecorded` / `sealed_declines` gaps.
    #[test]
    fn every_scheduler_composition_is_either_armed_or_stated_eager() {
        let buckets = [1u32, 2, 4, 8, 16, 32, 64, 128, 256];
        let buffered_rungs = [64u32, 256];
        let patch_points = [64u32, 256];
        let patch_fold = 4u32;
        let media = poem_ir::ClassSet::of([1usize]);
        let eager_classes = poem_ir::ClassSet::of([2usize]);
        let decoding = poem_ir::ClassSet::of([16usize]);

        let deployment = Deployment {
            ceiling: 32,
            decode_top: 32,
            decode_top_scored: 32,
            patch_points: patch_points.to_vec(),
            decoders: vec![16],
            prefilling: vec![0],
            drafting: Vec::new(),
            adapted: poem_ir::ClassSet::default(),
            adapted_prefill_buckets: Vec::new(),
            scored: poem_ir::ClassSet::default(),
            scored_decode_buckets: Vec::new(),
            scored_prefill_buckets: Vec::new(),
            switched: Vec::new(),
            media: vec![1],
            wide: vec![16, 0],
            decoding: decoding.clone(),
            seats: 64,
            context: 4096,
            max_lanes: 64,
            prefill_lanes: 0,
            patch_fold,
            idle: false,
        };

        // Collect all armed `(bucket, sorted_present_classes, patch_rung, rs)` keys
        // after `dedup_targets`, asserting zero duplicate keys remain.
        let plain = poem_ir::ClassSet::of([0usize, 1, 16]);
        let mut raw_targets: Vec<(u32, BodySynth, Treatment)> = Vec::new();
        for &bucket in &buckets {
            let mut found = Targets::default();
            for enumerate in &ARMS {
                enumerate(&deployment, bucket, &mut found);
            }
            for (b, t) in found.targets {
                raw_targets.push((
                    b,
                    t,
                    Treatment {
                        rs: record::RsBody::Folds,
                        shape: 0,
                    },
                ));
            }
            if bucket <= deployment.decode_top {
                let mut dec = Targets::default();
                decode_keys(&deployment, bucket, &mut dec);
                for (b, t) in dec.targets {
                    for rs in [record::RsBody::Buffers, record::RsBody::Splits] {
                        raw_targets.push((b, t.clone(), Treatment { rs, shape: 1 }));
                    }
                }
            }
            if buffered_rungs.contains(&bucket) {
                let mut buf = Targets::default();
                for enumerate in [prefill_keys, mixed_keys, wide_keys] {
                    enumerate(&deployment, bucket, &mut buf);
                }
                for (b, t) in buf.targets {
                    let decodes = t.lanes().0.iter().any(|&(c, _)| decoding.contains(c));
                    let prompts = t.lanes().0.iter().any(|&(c, _)| !decoding.contains(c));
                    raw_targets.push((
                        b,
                        t.clone(),
                        Treatment {
                            rs: record::RsBody::Buffers,
                            shape: 2,
                        },
                    ));
                    if decodes {
                        raw_targets.push((
                            b,
                            t.clone(),
                            Treatment {
                                rs: record::RsBody::Splits,
                                shape: 2,
                            },
                        ));
                    }
                    if prompts {
                        raw_targets.push((
                            b,
                            t,
                            Treatment {
                                rs: record::RsBody::Replays,
                                shape: 2,
                            },
                        ));
                    }
                }
            }
        }
        let deduped = dedup_targets(raw_targets, &plain);
        // Record each armed key alongside the `(max_lanes, max_images)` its
        // captured body holds (so a replay with `images > held_images` or
        // `lanes > held_lanes` would fail `grew_past` / `sealed_short`).
        type ArmedKey = (u32, Vec<u32>, Option<u32>, record::RsBody);
        let mut armed: std::collections::HashMap<ArmedKey, (u32, u32)> =
            std::collections::HashMap::new();
        for (bucket, target, treatment) in &deduped {
            let (lanes, media_lanes) = target.lanes();
            let mut classes: Vec<u32> = lanes.iter().map(|&(c, _)| c as u32).collect();
            classes.sort_unstable();
            classes.dedup();
            let (patch, held_images) = match *target {
                BodySynth::Tower {
                    patches, images, ..
                } => (Some(patches), images),
                _ => (None, media_lanes.iter().map(|&(imgs, _)| imgs).sum()),
            };
            let held_lanes = lanes.len() as u32;
            assert!(
                armed
                    .insert(
                        (*bucket, classes, patch, treatment.rs),
                        (held_lanes, held_images)
                    )
                    .is_none(),
                "dedup_targets left duplicate key for bucket={bucket} target={target} rs={:?}",
                treatment.rs
            );
        }

        // Sweep every non-empty class subset, bucket, patch rung (including
        // padding-overshoot cases where `patch_bucket / patch_fold > bucket`),
        // recurrent treatment, and A3 span-cut `(lanes, images)` shape (e.g.
        // 0-image text head/tail, 1-image standalone, 8x64px interleaved
        // multi-image cuts, and multi-lane media batches).
        let all_classes = [0u32, 1, 2, 16];
        for mask in 1usize..(1usize << all_classes.len()) {
            let present: Vec<u32> = all_classes
                .iter()
                .enumerate()
                .filter_map(|(i, &c)| ((mask >> i) & 1 != 0).then_some(c))
                .collect();
            let has_media = present.iter().any(|&c| media.contains(c as usize));
            let decode_only = present.iter().all(|&c| decoding.contains(c as usize));
            let patch_choices: &[Option<u32>] = if has_media {
                &[Some(64), Some(256)]
            } else {
                &[None]
            };
            let lane_image_choices: &[(u32, u32)] = if has_media {
                // 1-lane 1-image (standalone), 1-lane 8-image (A3 8x64px interleaved),
                // 1-lane 2-image (A3 split piece), 2-lane 2-image (concurrent media).
                &[(1, 1), (1, 2), (1, 8), (2, 2)]
            } else {
                &[(present.len() as u32, 0)]
            };
            for &bucket in &buckets {
                if decode_only && bucket > deployment.decode_top {
                    continue;
                }
                if present.len() > 1 && bucket < present.len() as u32 {
                    continue;
                }
                for &patch in patch_choices {
                    let rs_choices: Vec<record::RsBody> = if decode_only {
                        vec![
                            record::RsBody::Folds,
                            record::RsBody::Buffers,
                            record::RsBody::Splits,
                        ]
                    } else if buffered_rungs.contains(&bucket) {
                        let has_dec = present.iter().any(|&c| decoding.contains(c as usize));
                        if has_dec {
                            vec![
                                record::RsBody::Folds,
                                record::RsBody::Buffers,
                                record::RsBody::Splits,
                                record::RsBody::Replays,
                            ]
                        } else {
                            vec![
                                record::RsBody::Folds,
                                record::RsBody::Buffers,
                                record::RsBody::Replays,
                            ]
                        }
                    } else {
                        vec![record::RsBody::Folds]
                    };
                    for rs in rs_choices {
                        for &(lanes, images) in lane_image_choices {
                            if lanes < present.len() as u32 || lanes > bucket {
                                continue;
                            }
                            let stated_eager =
                                present.iter().any(|&c| eager_classes.contains(c as usize))
                                    || crate::serve::prepare::is_stated_eager_media(
                                        present.iter().copied(),
                                        &media,
                                        &plain,
                                        crate::serve::prepare::MediaFireShape {
                                            rs,
                                            lanes,
                                            images,
                                            token_bucket: bucket,
                                            patch_bucket: patch.unwrap_or(0),
                                            patch_fold,
                                        },
                                    );
                            let replays_without_grew_past = armed
                                .get(&(bucket, present.clone(), patch, rs))
                                .is_some_and(|&(held_lanes, held_images)| {
                                    if has_media {
                                        lanes <= held_lanes && images <= held_images
                                    } else {
                                        true
                                    }
                                });
                            assert!(
                                replays_without_grew_past || stated_eager,
                                "unrecorded/sealed_short fire gap: bucket={bucket} \
                                 classes={present:?} patch={patch:?} rs={rs:?} \
                                 lanes={lanes} images={images} is neither replayable \
                                 from an armed body nor stated_eager"
                            );
                            // Standalone 1-lane, 1-image folded plain media within
                            // `owed <= bucket` must stay on the armed tower graph.
                            if present == [1]
                                && rs == record::RsBody::Folds
                                && lanes == 1
                                && images == 1
                                && let Some(p) = patch
                                && p.div_ceil(patch_fold).max(1) <= bucket
                            {
                                assert!(
                                    replays_without_grew_past && !stated_eager,
                                    "standalone 1-image folded tower at bucket={bucket} \
                                     patch={p} must replay an armed body, not run eager"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dedup_targets_eliminates_duplicate_mixed_and_wide_keys() {
        let mk_treatment = |rs| Treatment { rs, shape: 0 };

        // 1. Standard 2-class model: Mixed(16, 0) and Wide(16, 0) collide at every
        // bucket >= 2 and every RsBody; dedup drops every duplicate Wide and keeps Mixed.
        let plain2 = poem_ir::ClassSet::of([0usize, 16]);
        let dep2 = Deployment {
            ceiling: 32,
            decode_top: 32,
            decode_top_scored: 32,
            patch_points: Vec::new(),
            decoders: vec![16],
            prefilling: vec![0],
            drafting: Vec::new(),
            adapted: poem_ir::ClassSet::default(),
            adapted_prefill_buckets: Vec::new(),
            scored: poem_ir::ClassSet::default(),
            scored_decode_buckets: Vec::new(),
            scored_prefill_buckets: Vec::new(),
            switched: Vec::new(),
            media: Vec::new(),
            wide: vec![16, 0],
            decoding: poem_ir::ClassSet::of([16usize]),
            seats: 64,
            context: 4096,
            max_lanes: 64,
            prefill_lanes: 0,
            patch_fold: 1,
            idle: false,
        };
        let mut raw = Vec::new();
        for bucket in [1u32, 2, 4, 8, 16, 32, 64, 128] {
            let mut found = Targets::default();
            for enumerate in &ARMS {
                enumerate(&dep2, bucket, &mut found);
            }
            for (b, t) in found.targets {
                raw.push((b, t, mk_treatment(record::RsBody::Folds)));
            }
        }
        let wide_before = raw
            .iter()
            .filter(|(_, t, _)| matches!(t, BodySynth::Wide { .. }))
            .count();
        let mixed_before = raw
            .iter()
            .filter(|(_, t, _)| matches!(t, BodySynth::Mixed { .. }))
            .count();
        assert_eq!(wide_before, 7);
        assert_eq!(mixed_before, 7);

        let deduped = dedup_targets(raw.clone(), &plain2);
        assert_eq!(deduped.len(), raw.len() - wide_before);
        assert_eq!(
            deduped
                .iter()
                .filter(|(_, t, _)| matches!(t, BodySynth::Wide { .. }))
                .count(),
            0,
            "all duplicate 2-class Wide targets must be eliminated"
        );
        assert_eq!(
            deduped
                .iter()
                .filter(|(_, t, _)| matches!(t, BodySynth::Mixed { .. }))
                .count(),
            mixed_before,
            "Mixed targets must be retained on exact tie"
        );

        // 2. Three plain classes: Mixed(0, 1), Mixed(2, 1), and Wide(0, 2, 1) all have
        // distinct class sets and must all be kept.
        let plain3 = poem_ir::ClassSet::of([0usize, 1, 2]);
        let dep3 = Deployment {
            decoders: vec![0, 2],
            prefilling: vec![1],
            wide: vec![0, 2, 1],
            decoding: poem_ir::ClassSet::of([0usize, 2]),
            ..dep2
        };
        let mut found3 = Targets::default();
        for enumerate in &ARMS {
            enumerate(&dep3, 16, &mut found3);
        }
        let raw3: Vec<_> = found3
            .targets
            .into_iter()
            .map(|(b, t)| (b, t, mk_treatment(record::RsBody::Folds)))
            .collect();
        let deduped3 = dedup_targets(raw3.clone(), &plain3);
        assert_eq!(deduped3.len(), raw3.len());
        assert_eq!(
            deduped3
                .iter()
                .filter(|(_, t, _)| matches!(t, BodySynth::Wide { .. }))
                .count(),
            1
        );

        // 3. Switched class + Idle at the same bucket: Decode(sw), Prefill(sw),
        // Mixed(plain_dec, sw), and Wide(plain + sw) all map to an empty Ladder,
        // so the strictly broadest Wide(plain + sw) wins; Idle is preserved on
        // its own slot.
        let plain_sw = poem_ir::ClassSet::of([0usize, 1]);
        let raw_sw = vec![
            (
                16u32,
                BodySynth::Decode {
                    lanes: 16,
                    class: 2,
                },
                mk_treatment(record::RsBody::Folds),
            ),
            (
                16u32,
                BodySynth::Prefill {
                    class: 2,
                    rows: vec![16],
                },
                mk_treatment(record::RsBody::Folds),
            ),
            (
                16u32,
                BodySynth::Mixed {
                    decode: 0,
                    class: 2,
                    rows: vec![15],
                },
                mk_treatment(record::RsBody::Folds),
            ),
            (
                16u32,
                BodySynth::Wide {
                    lanes: vec![(0, 1), (1, 8), (2, 7)],
                },
                mk_treatment(record::RsBody::Folds),
            ),
            (16u32, BodySynth::Idle, mk_treatment(record::RsBody::Folds)),
        ];
        let deduped_sw = dedup_targets(raw_sw, &plain_sw);
        assert_eq!(deduped_sw.len(), 2);
        assert!(matches!(deduped_sw[0].1, BodySynth::Wide { .. }));
        assert!(matches!(deduped_sw[1].1, BodySynth::Idle));
    }

    #[test]
    fn capture_order_puts_decode_bodies_first_and_towers_last() {
        let folds = Treatment {
            rs: record::RsBody::Folds,
            shape: 0,
        };
        let tower = |rows, patches| BodySynth::Tower {
            class: 3,
            rows,
            images: 1,
            patches,
        };
        let mut targets: Vec<(u32, BodySynth, Treatment)> = vec![
            (64, tower(64, 64), folds),
            (
                16,
                BodySynth::Prefill {
                    class: 0,
                    rows: vec![16],
                },
                folds,
            ),
            (
                64,
                BodySynth::Mixed {
                    decode: 16,
                    class: 0,
                    rows: vec![1],
                },
                folds,
            ),
            (
                1,
                BodySynth::Decode {
                    lanes: 1,
                    class: 16,
                },
                folds,
            ),
            (16, tower(16, 16), folds),
            (
                64,
                BodySynth::Wide {
                    lanes: vec![(16, 1), (0, 1)],
                },
                folds,
            ),
            (
                64,
                BodySynth::Prefill {
                    class: 0,
                    rows: vec![64],
                },
                folds,
            ),
            (
                16,
                BodySynth::Decode {
                    lanes: 16,
                    class: 16,
                },
                folds,
            ),
            (
                16,
                BodySynth::Mixed {
                    decode: 16,
                    class: 0,
                    rows: vec![1],
                },
                folds,
            ),
            (
                64,
                BodySynth::Decode {
                    lanes: 64,
                    class: 16,
                },
                folds,
            ),
        ];
        capture_order(&mut targets, Some(64));
        let kinds: Vec<Kind> = targets.iter().map(|(_, t, _)| t.kind()).collect();
        let decodes = kinds.iter().filter(|&&k| k == Kind::Decode).count();
        assert!(
            kinds[..decodes].iter().all(|&k| k == Kind::Decode),
            "every decode body precedes every other kind: {kinds:?}"
        );
        let towers = kinds.iter().filter(|&&k| k == Kind::Tower).count();
        assert!(
            kinds[kinds.len() - towers..]
                .iter()
                .all(|&k| k == Kind::Tower),
            "towers come last: {kinds:?}"
        );
        assert_eq!(
            targets[kinds.len() - towers].0,
            64,
            "the top bucket's tower first"
        );
        assert_eq!(
            targets[decodes].0, 64,
            "after the decode bodies, the top bucket's compositions"
        );
    }

    #[test]
    fn adapted_classes_arm_compactly_without_wide_or_cross_mixed_blowup() {
        let buckets = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
        let adapted_prefill = adapted_prefill_buckets(&buckets);
        assert_eq!(adapted_prefill, vec![1, 2, 4, 8, 16, 32, 64]);

        let deployment = Deployment {
            ceiling: 16,
            decode_top: 16,
            decode_top_scored: 16,
            patch_points: Vec::new(),
            decoders: vec![0, 2],
            prefilling: vec![1, 3],
            drafting: Vec::new(),
            adapted: poem_ir::ClassSet::of([2usize, 3]),
            adapted_prefill_buckets: adapted_prefill.clone(),
            scored: poem_ir::ClassSet::default(),
            scored_decode_buckets: Vec::new(),
            scored_prefill_buckets: Vec::new(),
            switched: Vec::new(),
            media: Vec::new(),
            wide: vec![0, 1],
            decoding: poem_ir::ClassSet::of([0usize, 2]),
            seats: 64,
            context: 4096,
            max_lanes: 64,
            prefill_lanes: 0,
            patch_fold: 1,
            idle: false,
        };

        let mut found = Targets::default();
        for &bucket in &buckets {
            decode_keys(&deployment, bucket, &mut found);
            prefill_keys(&deployment, bucket, &mut found);
            mixed_keys(&deployment, bucket, &mut found);
            wide_keys(&deployment, bucket, &mut found);
        }

        // Adapted decode (c2) arms at every decode bucket up to decode_top.
        let c2_decode: Vec<u32> = found
            .targets
            .iter()
            .filter_map(|(b, t)| match t {
                BodySynth::Decode { class: 2, .. } => Some(*b),
                _ => None,
            })
            .collect();
        assert_eq!(c2_decode, vec![1, 2, 3, 4, 6, 8, 12, 16]);

        // Adapted prefill (c3) arms only at power-of-two octave buckets.
        let c3_prefill: Vec<u32> = found
            .targets
            .iter()
            .filter_map(|(b, t)| match t {
                BodySynth::Prefill { class: 3, .. } => Some(*b),
                _ => None,
            })
            .collect();
        assert_eq!(c3_prefill, adapted_prefill);

        // Mixed pairs only same-adapter-state (c0+c1 at all >=2, c2+c3 at octaves >=2);
        // zero cross-adapter mixed (c0+c3 or c2+c1).
        let c2_c3_mixed: Vec<u32> = found
            .targets
            .iter()
            .filter_map(|(b, t)| match t {
                BodySynth::Mixed {
                    decode: 2,
                    class: 3,
                    ..
                } => Some(*b),
                _ => None,
            })
            .collect();
        assert_eq!(c2_c3_mixed, vec![2, 4, 8, 16, 32, 64]);
        assert!(
            !found.targets.iter().any(|(_, t)| matches!(
                t,
                BodySynth::Mixed {
                    decode: 0,
                    class: 3,
                    ..
                } | BodySynth::Mixed {
                    decode: 2,
                    class: 1,
                    ..
                }
            )),
            "cross-adapter mixed compositions must not be emitted"
        );
    }
}
