//! The shell's pipelines: the cover fingerprint, the pipeline cache keys and
//! archive, and the load's walk that warms every step shape's pipelines.

use super::stage::Form;
use super::*;

/// A form the walk's lanes fire: what a request asks beside its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct WalkForm {
    drafts: bool,
    scores: bool,
    adapted: bool,
    /// Its switches, by their set's index.
    switches: usize,
}

impl Shell {
    /// What the runtime's host cover depends on here
    /// (`engine::Engine::cover_fingerprint`): the device and its OS release
    /// (`crate::stored::measured_on`, the part a committed cover is filed
    /// under), the guest emitter's version, the kernel sources a fire
    /// dispatches, and the picks that route among them. Not the binary or
    /// the OS's build: a build or update that changes none of these reuses
    /// an earlier boot's cover, or the device's committed one.
    #[must_use]
    pub fn cover_fingerprint(&self) -> String {
        let fnv = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
        };
        let kernels = crate::kernels_metal::sources::SOURCES.iter().fold(
            0xcbf2_9ce4_8422_2325u64,
            |h, (name, text)| {
                name.bytes()
                    .chain([0u8])
                    .chain(text.bytes())
                    .chain([0u8])
                    .fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
            },
        );
        // Every decision as the load resolved it, rung by rung (the dense
        // ladder measured or taken at load among them): the tuning's own
        // Debug names the profile's source alone, so a pick that changed
        // under one source kept the cover an earlier pick was timed under.
        let decisions: String = self
            .tuning
            .profile()
            .entries()
            .map(|(spec, rungs, _)| format!("{}={rungs:?};", spec.id))
            .collect();
        format!(
            "metal|{}|emitter {}|kernels {kernels:016x}|tuning {:016x}|picks {:016x}",
            crate::stored::measured_on(self.device.name(), self.device.cores()),
            eta_compiler::codegen::metal::METAL_M1_EMITTER_VERSION,
            // What routes beside the picks: not the tuning's Debug, which
            // names the profile's source, so a measured boot and the
            // committed boot of the same picks would key apart.
            fnv(format!(
                "wide {} cores {:?} family {}",
                self.tuning.wide_range(),
                self.tuning.cores(),
                self.device.family()
            )
            .as_bytes()),
            fnv(decisions.as_bytes()),
        )
    }

    /// Builds, before ready, every compute pipeline a fire of this load
    /// can meet: at each rung, a prefill fire of the rung's rows (one lane)
    /// and a decode fire of as many one-row lanes as the rung and the seats
    /// take, each prepared and encoded and its frame dropped uncommitted,
    /// so nothing runs and no seat, slot or rung changes. Returns the fires
    /// walked and
    /// the pipelines built.
    /// What decides the pipelines this load builds: the device, its OS
    /// build, this binary, the model's graph, the rungs, the token and lane
    /// budgets, the paging, the step set the walk fires, what routes among
    /// the kernels ([`routing`]), the compiled plan (its regions and copies
    /// are priced by the device's measured rates, which no decision states),
    /// where the weights lie, and whether the load splits work with the
    /// Neural Engine or checks for NaN. A later boot with the same key builds
    /// the same keys; any change and it walks again.
    #[must_use]
    pub fn pipeline_cache_key(&self, steps: &engine::StepShapes) -> String {
        let fnv = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
        };
        #[cfg(target_vendor = "apple")]
        let os = objc2_foundation::NSProcessInfo::processInfo()
            .operatingSystemVersionString()
            .to_string();
        #[cfg(not(target_vendor = "apple"))]
        let os = String::new();
        let binary = std::env::current_exe()
            .and_then(std::fs::metadata)
            .map(|meta| {
                let at = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                format!("{}:{at}", meta.len())
            })
            .unwrap_or_default();
        let trace = fnv(format!("{:?}", self.trace).as_bytes());
        let paging = self.paging();
        let weights: Vec<_> = self
            .weights
            .lines()
            .into_iter()
            .map(|(owner, _)| owner)
            .collect();
        let shape = format!(
            "{:?}|{:?}|{}:{}:{}|{steps:?}|{}|{:016x}|{weights:?}|ane {} nan {}",
            self.arena.rung_tokens(),
            self.budgets.tokens,
            paging.page_size,
            paging.pages_per_slot,
            paging.context(),
            routing(&self.tuning, self.device.family()),
            fnv(format!("{:?}", self.compiled).as_bytes()),
            self.ane.is_some(),
            self.nan_flags.is_some(),
        );
        format!(
            "metal-pipelines-3|{}|{os}|{binary}|{trace:016x}|{:016x}",
            self.device.name(),
            fnv(shape.as_bytes())
        )
    }

    /// The keys of every pipeline built: file, entrypoint, stamp, page
    /// strides and function constants.
    #[must_use]
    pub fn pipeline_keys(&self) -> Vec<crate::api::PipelineKeyText> {
        self.pipelines
            .keys()
            .into_iter()
            .map(|(file, entry, stamp, strides, constants)| {
                (
                    file.into(),
                    entry.into(),
                    stamp.into(),
                    strides,
                    constants.to_vec(),
                )
            })
            .collect()
    }

    /// Builds `keys` (a list an earlier boot of the same load wrote): the
    /// pipelines, before ready, without walking. Returns how many it built.
    pub fn build_pipelines(&self, keys: &[crate::api::PipelineKeyText]) -> Result<u64> {
        let before = self.pipelines.compiled();
        for (file, entry, stamp, strides, constants) in keys {
            let leak = |text: &str| -> &'static str { Box::leak(text.to_owned().into_boxed_str()) };
            // A fire states its constants as a static slice; a listed key's
            // are leaked once, as its names are, and the pipeline built is
            // keyed by their values.
            let constants: &'static [(u32, crate::kernels_metal::encode::FunctionConst)] =
                if constants.is_empty() {
                    &[]
                } else {
                    Box::leak(constants.clone().into_boxed_slice())
                };
            let fire = crate::kernels_metal::Fire {
                stamp: leak(stamp),
                page_strides: *strides,
                function_constants: constants,
                ..crate::kernels_metal::Fire::at(leak(file), leak(entry))
            };
            self.pipelines.warm(&self.device, fire)?;
        }
        Ok(self.pipelines.compiled() - before)
    }

    /// Builds against (or records into) the binary archive at `path`.
    #[cfg(target_vendor = "apple")]
    pub fn use_pipeline_archive(&self, path: &std::path::Path) {
        self.pipelines.use_archive(self.device.device(), path);
    }

    /// Writes the binary archive to `path`.
    #[cfg(target_vendor = "apple")]
    pub fn save_pipeline_archive(&self, path: &std::path::Path) -> bool {
        self.pipelines.save_archive(path)
    }

    /// Seals the pipelines built ([`Shell::warm_pipelines`]), with every
    /// fixed pipeline beside them (`crate::kernels_metal::runtime::fixed_pipelines`:
    /// a beam group's head step and copies, and on a load buffering
    /// recurrent rows its row copies, carried scans and the prompt scans
    /// `crate::kernels_metal::ssm::prompt_pipelines` names), which a fire names
    /// by its lanes' shape and no walked rung keys. Refuses the load by name
    /// where one does not build, so a pipeline a fire can name is built
    /// before ready or the load fails: no fire builds one after ready, and
    /// none meets one the load lacks.
    /// Wires the pool, spans and held weights resident before ready
    /// ([`crate::device::Context::warm_residency`]), so the first request pays no
    /// first-submit wiring.
    pub fn warm_residency(&self) -> Result<std::time::Duration> {
        self.device.warm_residency()
    }

    pub fn seal_pipelines(&self) -> Result<()> {
        let recurrent = self.rs_layout.is_some();
        let prompts = if recurrent {
            crate::kernels_metal::ssm::prompt_pipelines(&self.tuning)
        } else {
            Vec::new()
        };
        for fire in crate::kernels_metal::runtime::fixed_pipelines(recurrent)
            .into_iter()
            .chain(prompts)
        {
            self.pipelines.warm(&self.device, fire).map_err(|fault| Fault::Device {
                call: "building a fixed pipeline before ready",
                why: format!(
                    "`{}` of `{}`, a pipeline this load's fires can name, did not build: {fault}",
                    fire.entrypoint, fire.file
                ),
            })?;
        }
        self.pipelines.seal();
        if !self.feeds.inputs.is_empty() {
            tracing::info!(
                "the kernels of the classes guest inputs feed build in the first fire that meets \
                 them: only a request shapes their clips"
            );
        }
        Ok(())
    }

    /// Whether a lane of `word` runs in a class that reads a guest input or
    /// the grids of a clip ([`gridded`]): a lane the walk, which feeds
    /// neither, cannot fire.
    pub(super) fn fed(&self, word: u64) -> bool {
        (self.compiled.classes.class_of(word)).is_some_and(|class| {
            self.gridded.contains(class)
                || (self.feeds.inputs.iter()).any(|(_, readers)| readers.contains(class))
        })
    }

    /// The adapter the walk's lane of `word` names: one where its class is
    /// corrected, any, for a dry fire reads no plane of it.
    fn walked_adapter(&self, word: u64) -> Option<u32> {
        let class = self.compiled.classes.class_of(word)?;
        self.corrected.contains(class).then_some(0)
    }

    /// Fires refused for an unbuilt pipeline since the last call.
    pub fn take_unbuilt_pipelines(&self) -> u64 {
        self.pipelines.take_unbuilt()
    }

    /// The host-bridged collectives (host round trips) and the fires that
    /// ran one since last taken: `Tally::HostSync` and `Tally::Eager`.
    pub fn take_host_bridged(&self) -> (u64, u64) {
        self.host_bridged.take()
    }

    /// Weight bytes fires read from the serving file since last taken:
    /// `Tally::WeightsFilledBytes`.
    pub fn take_weights_read(&self) -> u64 {
        self.weights_read.take()
    }

    /// The step set the runtime's builder forms over this load
    /// ([`engine::StepShapes::of`] of [`engine::StepRules::runtime`] over the
    /// load's own facts), for a walk the load request did not hand one.
    #[must_use]
    pub fn step_shapes(&self) -> engine::StepShapes {
        engine::StepShapes::of(
            &engine::StepRules::runtime(),
            &engine::StepFacts::of(
                &self.pool_chunk_facts(),
                self.budgets.tokens.max_lanes,
                self.budgets.tokens.max_tokens,
                u32::try_from(poem_compiler::arena::readouts_ceiling(&self.budgets.tokens))
                    .unwrap_or(u32::MAX),
                engine::Attachments::default(),
            ),
        )
    }

    /// [`Shell::warm_pipelines_over`] the runtime's set over this load
    /// ([`Shell::step_shapes`]).
    pub fn warm_pipelines(&mut self) -> Result<(u32, u64)> {
        let steps = self.step_shapes();
        self.warm_pipelines_over(&steps)
    }

    /// Builds, before ready, every pipeline a step of `steps` dispatches:
    /// each shape in the set's order, smallest first, at
    /// its rung, under its treatment's verbs, at the rows its span reaches
    /// (one, every matmul band start inside it, each unrolled few-rows
    /// matmul's top, 2 / 4 / 8, and its top) and at each readout tier inside
    /// its `readout_rows` (the same points, every row of the prompt read
    /// out), so a dense routing a step's rows or readouts reach is built (the
    /// M1's `dense_gemv_t_rows8` in a c64 step, met after ready and
    /// refused). Metal records no bodies: every shape is walked, none eager.
    pub fn warm_pipelines_over(&mut self, steps: &engine::StepShapes) -> Result<(u32, u64)> {
        use engine::frame::Shell as FrameShell;
        let before = self.pipelines.compiled();
        // As few lanes as hold a fire's rows, from seat 0: a fire's matmul
        // tiles follow its rows, its attention one row a lane (a one-row
        // lane reaches the decode form), its lm_head the rows it reads out.
        // A lane holds the context at most, so a fire wider than it is
        // several lanes'. What a program computes once a lane (a pooled
        // row, its norm) follows the lanes alone: each lane count is walked
        // beside the shapes, two rows a lane.
        let context = self.paging().context().max(1);
        let standing = self.rung;
        self.warming = true;
        // The forms the walk fires, from the plan: every word a request
        // reaches that serving arms (a plain one, a drafter's verify: plain
        // but for reading its pass's drafts, and one capturing its
        // attention scores, alone or with drafts; on a load an adapter
        // corrects, each of them corrected too), at each rung's prompt
        // and at one row; and on a model serving rs verbs, each under every
        // verb a lane takes (a fold, a buffer folding nothing, a buffer
        // replaying what it held and folding it), so its verify and drain
        // kernels are built too. A guest program's pipelines are built at
        // its registration, not here.
        let facts = self.trace.facts.clone();
        // A form's switches (a drafted block's lanes, say) are one of the
        // sets the plan's requests state, named by their index.
        let mut switch_sets: Vec<Vec<(String, String)>> = Vec::new();
        let adapts = !self.corrected.is_empty();
        let mut forms: Vec<WalkForm> = facts
            .requests()
            .iter()
            .filter(|request| {
                request.departures()
                    == usize::from(request.query_len() != 1)
                        + usize::from(request.drafts())
                        + usize::from(request.captures_scores())
                        + usize::from(adapts && request.has_adapter())
                        + request.switches().len()
            })
            .map(|request| {
                let mut set = request.switches().to_vec();
                set.sort_unstable();
                let at = switch_sets
                    .iter()
                    .position(|s| *s == set)
                    .unwrap_or_else(|| {
                        switch_sets.push(set);
                        switch_sets.len() - 1
                    });
                WalkForm {
                    drafts: request.drafts(),
                    scores: request.captures_scores(),
                    adapted: request.has_adapter(),
                    switches: at,
                }
            })
            // A scored form needs the load's capture seat (its `attn.scores`
            // outputs): a pipeline stage ahead of the last holds score ops of
            // its layers but no outputs, so it arms none.
            .filter(|form| !form.scores || self.capture.is_some())
            .collect();
        forms.sort_unstable();
        forms.dedup();
        let word = |rows: u32, form: WalkForm| {
            let request = switch_sets[form.switches].iter().fold(
                poem::Request::new(rows, false)
                    .drafting(form.drafts)
                    .capturing_scores(form.scores)
                    .adapted(form.adapted),
                |request, (name, value)| request.switched(name, value),
            );
            facts.word(&request)
        };
        // The walk's lanes name slot refs, as the runtime's do: each shape's
        // first slot past the engine's tables run (the null chunk and the
        // tables, chunks 0..1+tables, are no slot's), inside the pool
        // whatever the seat count (seat 0's own runs, laid shape by shape
        // for every seat, can lie past the pool's last chunk). No kernel
        // reads them.
        let layout = *self.pools.layout();
        let past_tables = 1 + layout.tables;
        let first = |shape: Option<crate::store::layout::Slots>| {
            shape.map_or(0, |s| s.per_chunk * past_tables)
        };
        let page_size = self.paging().page_size.max(1);
        let kv_pages = vec![first(layout.list); context.div_ceil(page_size) as usize];
        let record = vec![first(layout.fixed); layout.pieces as usize];
        let windows: Vec<Vec<u32>> = layout
            .window_lists()
            .map(|window| {
                vec![
                    window.slots.per_chunk * past_tables;
                    context.div_ceil(window.tokens.max(1)) as usize
                ]
            })
            .collect();
        let verbs: Vec<(engine::fire::RsVerb, u32)> = if self.serves_rs_verbs() {
            let per = layout.rs_tokens.max(1);
            let rs_ref = first(layout.rs);
            let pages = |tokens: u32| vec![rs_ref; tokens.div_ceil(per).max(1) as usize];
            let held = 1u32;
            vec![
                (engine::fire::RsVerb::Fold, 0),
                (
                    engine::fire::RsVerb::Buffer {
                        pages: pages(context),
                        base: 0,
                        folded: 0,
                        fold: engine::fire::FoldLen::Host(0),
                        lineage: engine::fire::Lineage::Set,
                    },
                    0,
                ),
                (
                    engine::fire::RsVerb::Buffer {
                        pages: pages(context),
                        base: 0,
                        folded: 0,
                        fold: engine::fire::FoldLen::Host(held),
                        lineage: engine::fire::Lineage::Set,
                    },
                    held,
                ),
            ]
        } else {
            vec![(engine::fire::RsVerb::Fold, 0)]
        };
        // A scored form (capturing its scores, alone or with drafts) is
        // walked at the rungs' octaves alone (`engine::load::armed`), every
        // plain one at every rung: a scored fire's kernels past the plain
        // ones' are the capture's, which no rung's rows key.
        let rungs = self.arena.rung_tokens();
        let octaves = engine::load::armed::scored_buckets(&rungs);
        // Every band start of the matmul routing
        // (`crate::kernels_metal::linear::gemm::row_bands`: the fixed bands and
        // where the profile's `kernel.dense` changes its pick): a shape's
        // rows, and its readouts, reach every band its span holds.
        let bands = crate::kernels_metal::linear::gemm::row_bands(&self.tuning);
        let attends = crate::kernels_metal::attn::arbiter::row_starts(&self.tuning);
        // A fire the Neural Engine shares leaves the rows past a whole
        // procedure to the GPU: their kernels turn on the tail's rows alone,
        // so one tail in each band, and at each few-rows top, builds them. A
        // later procedure's tail takes the same ones while a 32-row tile fits
        // past it: a rung wider than a tile is a whole number of tiles (the
        // ladder's powers of two, or a halving of `FIRE_CEILING`'s tokens).
        let tails: Vec<u32> = self.ane.as_ref().map_or_else(Vec::new, |ane| {
            bands
                .iter()
                .copied()
                .chain([2, 4, 8, 32])
                .filter_map(|tail| ane.with_tail(tail))
                .collect()
        });
        let inside = |span: engine::shapes::Span, extra: &[u32]| -> Vec<u32> {
            let mut at: Vec<u32> = bands
                .iter()
                .chain(&attends)
                .chain(extra)
                .copied()
                .chain([span.hi])
                .filter(|&n| n >= span.lo.max(1) && n <= span.hi)
                .collect();
            at.sort_unstable();
            at.dedup();
            at
        };
        // A treatment's verbs: a folding shape's lanes fold, a buffering
        // one's buffer (folding nothing, or replaying what they held).
        let verbs_of = |treatment: engine::Treatment| -> Vec<usize> {
            match treatment {
                engine::Treatment::Folds => vec![0],
                engine::Treatment::Buffers if verbs.len() > 1 => (1..verbs.len()).collect(),
                engine::Treatment::Buffers => vec![0],
            }
        };
        // What the walk fires, each once: (rung, prompt rows, rows read
        // out, the fewest lanes, form, verb), a prompt of one row the decode
        // forms.
        #[allow(clippy::type_complexity)]
        let mut fired: std::collections::HashSet<(u32, u32, u32, u32, WalkForm, usize)> =
            std::collections::HashSet::new();
        #[allow(clippy::type_complexity)]
        let mut plan: Vec<(u32, u32, u32, u32, WalkForm, usize)> = Vec::new();
        for shape in &steps.shapes {
            // The arena's rung the shape runs at: its own, or the
            // narrowest past it (a lattice's last rung is one fire's tokens).
            let rung = rungs
                .iter()
                .copied()
                .find(|&r| r >= shape.rung)
                .or_else(|| rungs.last().copied())
                .unwrap_or(shape.rung);
            debug_assert!(
                self.ane.is_none() || rung < 32 || rung.is_multiple_of(32),
                "a rung of {rung} rows leaves a split's tail no whole tile"
            );
            let top = rung
                .min(self.budgets.tokens.max_tokens)
                .min(context.saturating_mul(self.budgets.tokens.max_lanes.max(1)))
                .max(1);
            let mut fires: Vec<(u32, u32)> = Vec::new();
            // A step's rows: one (the decode forms), and as a prompt each
            // band start inside its rows, each unrolled few-rows matmul's top
            // (2 / 4 / 8: a decode step of 5-8 lanes runs `rows8`), and its
            // top; a prompt's matmuls are a decode step's at the same rows.
            fires.push((1, 1));
            fires.extend(
                inside(shape.rows, &[2, 4, 8])
                    .into_iter()
                    .chain(
                        tails
                            .iter()
                            .copied()
                            .filter(|&rows| rows >= shape.rows.lo && rows <= shape.rows.hi),
                    )
                    .filter(|&rows| rows > 1)
                    .map(|rows| (rows, 1)),
            );
            // The readout tiers: a prompt of as many rows reads out every
            // one of them, the lm_head at that row count.
            for reads in inside(shape.readout_rows, &[2, 4, 8]) {
                if reads > 1 {
                    fires.push((reads, reads));
                }
            }
            for (rows, reads) in fires {
                let rows = rows.min(top);
                let reads = reads.min(rows);
                for &form in forms
                    .iter()
                    .filter(|form| !form.scores || octaves.contains(&rung))
                {
                    if self.fed(word(rows, form)) {
                        continue;
                    }
                    for verb in verbs_of(shape.treatment) {
                        let key = (rung, rows, reads, 1, form, verb);
                        if fired.insert(key) {
                            plan.push(key);
                        }
                    }
                }
            }
        }
        let seats = engine::shapes::Span {
            lo: 2,
            hi: self
                .budgets
                .tokens
                .max_lanes
                .min(self.budgets.tokens.max_tokens / 2),
        };
        let treatments: std::collections::BTreeSet<usize> = steps
            .shapes
            .iter()
            .flat_map(|shape| verbs_of(shape.treatment))
            .collect();
        for lanes in inside(seats, &[2, 4, 8]) {
            let Some(rung) = rungs.iter().copied().find(|&r| r >= 2 * lanes) else {
                continue;
            };
            for &form in &forms {
                if form.scores && !octaves.contains(&rung) || self.fed(word(2, form)) {
                    continue;
                }
                for &verb in &treatments {
                    plan.push((rung, 2 * lanes, lanes, lanes, form, verb));
                }
            }
        }
        // A load with a tower also walks fires that carry one image.
        let fold = self.patch_fold.max(1);
        let side = (1..=fold).find(|s| s * s == fold).unwrap_or(1);
        let row_bytes = self.patch_seat.map_or(0, |seat| seat.row_bytes as usize);
        let mut pictures: Vec<(u32, u32)> = Vec::new();
        if let Some(seat) = self.patch_seat {
            let most = u32::try_from(seat.rows).unwrap_or(u32::MAX) / fold * fold;
            let fits = rungs
                .last()
                .copied()
                .unwrap_or(0)
                .min(self.budgets.tokens.max_tokens)
                .min(context);
            let mut counts: Vec<u32> = bands
                .iter()
                .copied()
                .chain([fold, most])
                .map(|n| n.div_ceil(fold) * fold)
                .filter(|&n| n >= fold && n <= most)
                .collect();
            counts.sort_unstable();
            counts.dedup();
            for patches in counts {
                let rows = patches / fold;
                if rows > fits {
                    continue;
                }
                if let Some(rung) = rungs.iter().copied().find(|&r| r >= rows) {
                    pictures.push((rung, patches));
                }
            }
        }
        // Each beside every set of the plan's switches a picture's lane may
        // state; a reading a guest input feeds is not walked.
        let pictures: Vec<((u32, u32), u64)> = pictures
            .into_iter()
            .flat_map(|(rung, patches)| {
                let words: std::collections::BTreeSet<u64> = switch_sets
                    .iter()
                    .flat_map(|set| [(set, false), (set, adapts)])
                    .map(|(set, adapted)| {
                        let request = poem::Request::new(patches / fold, false)
                            .with_media(true)
                            .adapted(adapted);
                        facts.word(&set.iter().fold(request, |request, (name, value)| {
                            request.switched(name, value)
                        }))
                    })
                    .filter(|&word| !self.fed(word))
                    .collect();
                words.into_iter().map(move |word| ((rung, patches), word))
            })
            .collect();
        // The rows one fire reads logits for at most: a tier past it is no
        // step's.
        let readouts = u32::try_from(poem_compiler::arena::readouts_ceiling(&self.budgets.tokens))
            .unwrap_or(u32::MAX)
            .max(1);
        let _ = crate::kernels_metal::linear::gemm::record_shapes(true);
        // Each quantized projection's route at every row count below the
        // most the walk fires it at (`qmm::cover_rows`): the bands and tops
        // alone miss points the route keys on other row counts.
        let _ = crate::kernels_metal::linear::qmm::cover_rows(true);
        let mut shapes = Vec::new();
        let walked = (|| -> Result<u32> {
            let mut fires = 0u32;
            for (rung, rows, reads, lanes, form, verb) in plan {
                let (verb, held) = (&verbs[verb].0, verbs[verb].1);
                let most = context.saturating_sub(held).max(1);
                let rows = rows
                    .min(most.saturating_mul(self.budgets.tokens.max_lanes.max(1)))
                    .max(1);
                let reads = reads.min(rows).min(readouts).max(1);
                let lanes = rows.div_ceil(most).max(lanes);
                // Lane `at`'s part of `total` rows, spread evenly: never more
                // rows read out than the lane holds.
                let part = |total: u32, at: u32| total / lanes + u32::from(at < total % lanes);
                // A draft head takes a token and its trunk logits at each
                // position. The speculative pass reads every row.
                if form.drafts && reads != rows {
                    continue;
                }
                if self.rung != rung {
                    self.set_rung(self.rung, rung)?;
                }
                let tokens = vec![0u32; rows as usize];
                let tails: Vec<Vec<u32>> = (0..lanes)
                    .map(|at| {
                        let held = part(rows, at);
                        (held - part(reads, at).max(1)..held).collect()
                    })
                    .collect();
                let lane: Vec<Seated<'_>> = (0..lanes)
                    .zip(&tails)
                    .map(|(at, tail)| {
                        let rows = part(rows, at);
                        let word = word(rows, form);
                        Seated {
                            adapter: self.walked_adapter(word),
                            replay_stated: None,
                            held: Some(held),
                            rs: verb,
                            refs: true,
                            pages: &kv_pages,
                            record: (!record.is_empty()).then_some(&record[..]),
                            windows: &windows,
                            readout: (tail.len() > 1).then_some(&tail[..]),
                            ..Seated::of(Lane {
                                slot: at,
                                word,
                                tokens: &tokens[..rows as usize],
                            })
                        }
                    })
                    .collect();
                // Each dropped fire's command buffer goes back with its own
                // pool: left to the thread's, a walk of more fires than the
                // queue holds command buffers blocks making the next one.
                let fired = pooled(|| -> Result<()> {
                    let prepared = FrameShell::prepare(
                        self,
                        StepView {
                            lanes: &lane,
                            attachments: &[],
                            media: &[],
                            clips: &[],
                            done: None,
                        },
                        None,
                    )?;
                    drop(self.walk(&prepared, Form::DryShared)?);
                    // A fire the Neural Engine shares runs on the GPU alone
                    // once the split is retired: both forms are built.
                    if self.ane.as_ref().is_some_and(|ane| ane.shares(rows)) {
                        drop(self.walk(&prepared, Form::DryAlone)?);
                    }
                    Ok(())
                });
                // A dry fire is never enqueued, which rewinds a fire's
                // handles: the next binds its own from where the load
                // sealed them, so the walk holds one fire's handles, not
                // every fire's.
                self.handles.rewind();
                fired?;
                fires += 1;
            }
            // The text fires' matmul shapes.
            shapes = crate::kernels_metal::linear::gemm::record_shapes(true);
            for ((rung, patches), form) in &pictures {
                let (rung, patches, form) = (*rung, *patches, *form);
                if self.rung != rung {
                    self.set_rung(self.rung, rung)?;
                }
                let rows = patches / fold;
                let tokens = vec![0u32; rows as usize];
                let payload = vec![0u8; patches as usize * row_bytes];
                let routes: Vec<i32> = (0..patches)
                    .map(|at| {
                        if at < rows {
                            at as i32
                        } else {
                            PATCH_ROUTE_DROP
                        }
                    })
                    .collect();
                let positions = vec![0i32; 3 * patches as usize];
                let grids = [1, side as i32, (patches / side) as i32];
                let token_positions = if self.states_mrope {
                    vec![0i32; 3 * rows as usize]
                } else {
                    Vec::new()
                };
                let image = [crate::serve::Media {
                    lane: 0,
                    rows: &[patches],
                    patches: &payload,
                    routes: &routes,
                    positions: &positions,
                    grids: &grids,
                    token_positions: &token_positions,
                    ends: &[],
                    marks: &[],
                    runs: &[],
                    places: &[],
                }];
                let lane = [Seated {
                    adapter: self.walked_adapter(form),
                    replay_stated: None,
                    held: Some(0),
                    rs: &verbs[0].0,
                    refs: true,
                    pages: &kv_pages,
                    record: (!record.is_empty()).then_some(&record[..]),
                    windows: &windows,
                    ..Seated::of(Lane {
                        slot: 0,
                        word: form,
                        tokens: &tokens,
                    })
                }];
                let fired = pooled(|| -> Result<()> {
                    let prepared = FrameShell::prepare(
                        self,
                        StepView {
                            lanes: &lane,
                            attachments: &[],
                            media: &image,
                            clips: &[],
                            done: None,
                        },
                        None,
                    )?;
                    drop(self.walk(&prepared, Form::DryShared)?);
                    if self.ane.as_ref().is_some_and(|ane| ane.shares(rows)) {
                        drop(self.walk(&prepared, Form::DryAlone)?);
                    }
                    Ok(())
                });
                // A dry fire is never enqueued, which rewinds a fire's
                // handles: the next binds its own from where the load
                // sealed them, so the walk holds one fire's handles, not
                // every fire's.
                self.handles.rewind();
                fired?;
                fires += 1;
            }
            Ok(fires)
        })();
        self.warming = false;
        let pictured = crate::kernels_metal::linear::gemm::record_shapes(false);
        let covered = crate::kernels_metal::linear::qmm::cover_rows(false);
        tracing::debug!(
            covered,
            "metal: the walk covered every row count of its quantized projections"
        );
        let fires = walked?;
        // What the walk mapped goes back, and the rung stands where it
        // stood, its staged regions zeroed as the load laid them.
        if self.rung != standing {
            self.set_rung(self.rung, standing)?;
        } else {
            self.rehost(self.arena.current());
        }
        // The walk's lanes state no attention mask; a request's may.
        for node in &self.trace.nodes {
            if let poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
                head_dim,
                mask: poem_ir::RaggedMask::Stated,
                ..
            }) = &node.op
            {
                let fire =
                    crate::kernels_metal::attn::ragged::masked_kernel(&self.tuning, *head_dim)?;
                self.pipelines.warm(&self.device, fire)?;
            }
        }
        // Build the plain kernels the image fires' shapes route to at every row count.
        for &(columns, contraction, out, most) in &pictured {
            for rows in 1..=most {
                if let Some(fire) = crate::kernels_metal::linear::gemm::route_of(
                    &self.tuning,
                    rows,
                    columns,
                    contraction,
                    out,
                ) {
                    self.pipelines.warm(&self.device, fire)?;
                }
                // A product whose split does not land at these rows lands
                // whole, and the split copies its halves.
                if split_copies(&self.tuning, rows, columns, contraction, out) {
                    self.pipelines.warm(
                        &self.device,
                        crate::kernels_metal::gather::split_rows_bf16_fire(),
                    )?;
                }
            }
        }
        shapes.extend(pictured);
        // Every dense matmul kernel a fire's rows can reach is built: each
        // shape the walk dispatched, at every row count up to the most it
        // dispatched it at, routes (gemm::route_of under this load's tuning)
        // to a kernel the walk built, or the load is refused by name here,
        // never a fire while serving.
        let built: std::collections::HashSet<String> = self
            .pipelines
            .keys()
            .into_iter()
            .map(|(_, entry, ..)| entry.to_string())
            .collect();
        let tuning = &self.tuning;
        let mut unbuilt: Vec<String> = Vec::new();
        for &(columns, contraction, out, most) in &shapes {
            for rows in 1..=most {
                match crate::kernels_metal::linear::gemm::route_of(
                    tuning,
                    rows,
                    columns,
                    contraction,
                    out,
                ) {
                    Some(fire) if built.contains(fire.entrypoint) => {}
                    Some(fire) => unbuilt.push(format!(
                        "{} at {rows} x {columns} x {contraction}",
                        fire.entrypoint
                    )),
                    None => unbuilt.push(format!(
                        "no kernel lands {out:?} at {rows} x {columns} x {contraction}"
                    )),
                }
                let copy = crate::kernels_metal::gather::split_rows_bf16_fire();
                if split_copies(tuning, rows, columns, contraction, out)
                    && !built.contains(copy.entrypoint)
                {
                    unbuilt.push(format!(
                        "{} after a product at {rows} x {columns} x {contraction}",
                        copy.entrypoint
                    ));
                }
            }
        }
        tracing::info!(
            shapes = shapes.len(),
            unbuilt = unbuilt.len(),
            "metal: the walk's matmul shapes route only to kernels it built"
        );
        if let Some(first) = unbuilt.first() {
            return Err(Fault::Param {
                name: "kernel.dense".to_string(),
                why: Box::leak(
                    format!(
                        "routes a matmul the load's walk did not build its kernel for: {first} \
                         ({} such row counts); a fire there would be refused",
                        unbuilt.len()
                    )
                    .into_boxed_str(),
                ),
            });
        }
        Ok((fires, self.pipelines.compiled() - before))
    }
}

/// What routes a load's fires among the kernels, as text: every decision the
/// profile resolves, rung by rung (a source's name does not tell a decision
/// that changed under it), and the facts that route beside them. Not the
/// tuning's Debug: it holds the dense picks read so far, in no order.
fn routing(tuning: &crate::kernels_metal::Tuning, family: u32) -> String {
    let decisions: String = tuning
        .profile()
        .entries()
        .map(|(spec, rungs, _)| format!("{}={rungs:?};", spec.id))
        .collect();
    format!(
        "wide {} cores {:?} family {family} {decisions}",
        tuning.wide_range(),
        tuning.cores()
    )
}

/// Whether a product recorded as `out` at `rows` rows is landed whole and
/// its split copies its halves: a split product
/// ([`crate::kernels_metal::linear::gemm::Out::Split`]) where its halves do
/// not fall on the tile it routes to
/// ([`crate::kernels_metal::linear::gemm::split_lands`]).
fn split_copies(
    tuning: &crate::kernels_metal::Tuning,
    rows: u32,
    columns: u32,
    contraction: u32,
    out: crate::kernels_metal::linear::gemm::Out,
) -> bool {
    matches!(out, crate::kernels_metal::linear::gemm::Out::Split(cut)
        if crate::kernels_metal::linear::gemm::split_lands(tuning, rows, columns, contraction, cut).is_none())
}

/// The classes that read the grids of a fire's clips. One need read no
/// guest input itself: a decoder's rows of its own beside a clip's.
pub(super) fn gridded(trace: &poem_ir::Trace, classes: &poem_ir::ClassTable) -> poem_ir::ClassSet {
    use poem_ir::{Def, Operands as _, RuntimeInput};
    let mut gridded = poem_ir::ClassSet::default();
    let mut reads = Vec::new();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        reads.clear();
        node.op.inputs(&mut reads);
        if reads.iter().any(|read| {
            matches!(
                trace.values[read.0 as usize].def,
                Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
            )
        }) {
            mask.iter().for_each(|class| gridded.insert(class));
        }
    }
    gridded
}

#[cfg(test)]
mod tests {
    use super::{gridded, routing};
    use poem_compiler::testing::over_traced;
    use poem_ir::{Def, Dtype, Operands as _, Platform, RuntimeInput};

    /// Over the catalog, a class that reads a clip's grid is one the walk
    /// passes over (`Shell::fed`), though it read no guest input: a
    /// decoder's own rows beside a clip's, which some program here has.
    /// And a class cuts its clips by the patch it reads them at, though its
    /// program's other readings have another.
    #[test]
    fn no_class_the_walk_fires_needs_a_clip() {
        let formats = [(Dtype::Bf16, Dtype::Bf16)];
        let beside = over_traced(&formats, Platform::Metal, |row, trace| {
            let classes = poem_ir::resolve_classes(trace).expect("its readings resolve");
            let gridded = gridded(trace, &classes);
            let patches = poem_exec::feeds::token_patches(trace, &classes);
            let mut beside = false;
            for (class, patch) in patches.iter().enumerate() {
                let reads = |wanted: &dyn Fn(&RuntimeInput) -> bool| {
                    let mut reads = Vec::new();
                    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
                        if mask.contains(class) {
                            node.op.inputs(&mut reads);
                        }
                    }
                    reads.iter().any(|read| {
                        let def = &trace.values[read.0 as usize].def;
                        matches!(def, Def::Input(input) if wanted(input))
                    })
                };
                let clip = reads(&|input| {
                    matches!(input, RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
                });
                let fed = reads(&|input| matches!(input, RuntimeInput::Guest { .. }));
                assert!(
                    !clip || gridded.contains(class),
                    "{}: the walk fires class {class}, which needs a clip",
                    row.name
                );
                beside |= clip && !fed;
                let other = reads(
                    &|input| matches!(input, RuntimeInput::TokenGrid { p } if *patch != Some(*p)),
                );
                assert!(!other, "{}: class {class} cuts by another patch", row.name);
            }
            beside
        });
        assert!(beside.contains(&true), "no program has such a class");
    }

    /// A load's routing text is its decisions', whatever dense picks its
    /// fires have read; a changed decision or fact is another text.
    #[test]
    fn the_routing_text_is_the_decisions_alone() {
        let told = |overrides: &str, wide: bool, reads: &[(u32, u32, u32)]| {
            let tuning = crate::chip::tuning(overrides, wide);
            for &(rows, n, k) in reads {
                let _ = tuning.dense(rows, n, k);
            }
            routing(&tuning, 9)
        };
        let reads: Vec<(u32, u32, u32)> = (1..40).map(|rows| (rows, 1024, 1024)).collect();
        let backwards: Vec<_> = reads.iter().rev().copied().collect();
        let plain = told("", false, &[]);
        assert_eq!(plain, told("", false, &reads));
        assert_eq!(plain, told("", false, &backwards));
        assert_ne!(plain, told("", true, &[]));
        assert_ne!(plain, told("[kernel]\nmoe.path = \"mpp\"", false, &[]));
        assert_ne!(plain, routing(&crate::chip::tuning("", false), 10));
    }
}
