pub mod reload;
pub use artifact::tokenizers;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};

use tokenizer::Tokenizer;

static MODEL: crate::slot::Slot<Arc<Model>> = crate::slot::Slot::new();
static COVER_FINGERPRINT: crate::slot::Slot<String> = crate::slot::Slot::new();

#[derive(Clone, Debug)]
pub struct ModelMetadata {
    pub tokenizer: Option<Vec<(String, Vec<u8>)>>,
    /// What names the artifact's weights by content; `None` where its
    /// objects carry no digest.
    pub weights: Option<[u8; 32]>,
}

/// The deployment `model_id` names: the program served.
pub fn deployment_of(model_id: &str, artifact: &Path) -> Result<crate::catalog::Deployment> {
    crate::catalog::served_program()
        .filter(|d| d.name == model_id)
        .ok_or_else(|| {
            anyhow!("the engine loaded {model_id:?} from {artifact:?}, which no program serves")
        })
}

fn compiled_tokenizer(metadata: &ModelMetadata) -> Option<Result<Tokenizer>> {
    let objects = metadata.tokenizer.as_ref()?;
    Some((|| {
        let canonical = tokenizer::canonical::CanonicalTokenizer::from_objects(|name| {
            objects
                .iter()
                .find(|(have, _)| have == name)
                .map(|(_, bytes)| bytes.clone())
        })?;
        Tokenizer::from_canonical(&canonical)
    })())
}

/// Whether `model_id` may boot without a tokenizer file: a program serves
/// it, which starts with the tokenizers it states and without one it states
/// none of.
pub(crate) fn deployment_allows_absent_tokenizer(model_id: &str, tokenizer_path: &Path) -> bool {
    deployment_of(model_id, tokenizer_path).is_ok()
}

/// Whether a program serves `model_id` and states its tokenizers: it starts
/// without one that is missing, and says so.
pub(crate) fn states_tokenizers(model_id: &str, weights: &Path) -> bool {
    deployment_of(model_id, weights)
        .is_ok_and(|deployment| !deployment.program().program.tokenizers().is_empty())
}

#[allow(clippy::too_many_arguments)]
pub fn register(
    name: String,
    model_id: &str,
    facts: poem_ir::Facts,
    inputs: Vec<poem_ir::InputDecl>,
    classes: poem_ir::LaneClasses,
    kv_page_size: u32,
    rs: RsCaps,
    eta: EtaCaps,
    tokenizer_path: PathBuf,
    metadata: &ModelMetadata,
) -> Result<()> {
    let deployment = deployment_of(model_id, &tokenizer_path)?;
    // A program states how each of its tokenizers is read; one stating none
    // reads the one file it is handed.
    let program =
        Some(deployment.program()).filter(|served| !served.program.tokenizers().is_empty());
    let read = match program {
        Some(served) => {
            let read = tokenizers::stated(
                &served.program,
                metadata.tokenizer.as_deref(),
                &tokenizer_path,
            )
            .with_context(|| {
                format!("`{model_id}` does not start with this release's tokenizers")
            })?;
            for why in read.missing.values() {
                tracing::warn!("`{model_id}` serves token ids alone: {why}");
            }
            read
        }
        None => packaged(&deployment, model_id, metadata, &tokenizer_path)?,
    };
    let tokenizers::Stated {
        named: tokenizers,
        missing: missing_tokenizers,
        identity,
    } = read;
    let identity = identity_of(&deployment, metadata, &identity);
    let meta = match rs.folds_as_run {
        true => without_a_drafter(&deployment.meta())
            .with_context(|| format!("`{model_id}` states a meta that does not read"))?,
        false => deployment.meta(),
    };
    if let Ok(stated) = serde_json::from_str(&meta) {
        crate::inferlet::host::media::hears(&stated)
            .map_err(|why| anyhow!("`{model_id}` does not start: {why}"))?;
    }

    let model = Arc::new(Model {
        name,
        image: deployment.image().map_err(|why| {
            anyhow!("`{model_id}` states a still front end this runtime refuses: {why:#}")
        })?,
        facts,
        inputs,
        classes,
        kv_page_size,
        rs_caps: rs,
        eta_caps: eta,
        tokenizers,
        missing_tokenizers,
        vocab_size: deployment.model.vocab,
        num_layers: deployment.deploy.layers.unwrap_or(deployment.model.layers),
        meta,
        identity,
    });
    one_input_a_name_a_reading(&model)
        .map_err(|name| anyhow!("`{model_id}` states input `{name}` two ways in one reading"))?;
    MODEL.set(model).map_err(|_| {
        anyhow!("a model is already registered; the runtime serves exactly one model")
    })?;
    Ok(())
}

/// `meta` stating no drafter: what a load whose state takes no row back
/// publishes, so every program writes a token a pass.
fn without_a_drafter(meta: &str) -> Result<String> {
    let mut meta: serde_json::Value = serde_json::from_str(meta)?;
    if let Some(stated) = meta.as_object_mut()
        && stated.remove("draft").is_some()
    {
        tracing::info!(
            "this engine's recurrent state takes no draft back: the model's drafter is not used"
        );
    }
    Ok(meta.to_string())
}

fn one_input_a_name_a_reading(model: &Model) -> std::result::Result<(), String> {
    let mut readings: Vec<Vec<(String, String)>> = vec![Vec::new()];
    for switch in &model.facts.switches {
        readings = readings
            .into_iter()
            .flat_map(|set| {
                switch.values.iter().map(move |value| {
                    let mut set = set.clone();
                    set.push((switch.name.clone(), value.clone()));
                    set
                })
            })
            .collect();
    }
    for switches in &readings {
        let Ok(lane) = model.lane(switches) else {
            continue;
        };
        for (at, &a) in lane.inputs.iter().enumerate() {
            let name = &model.inputs[a as usize].name;
            if lane.inputs[at + 1..]
                .iter()
                .any(|&b| model.inputs[b as usize].name == *name)
            {
                return Err(name.clone());
            }
        }
    }
    Ok(())
}

/// The tokenizer of a model that states none, the artifact's or the one its
/// checkpoint holds.
fn packaged(
    deployment: &crate::catalog::Deployment,
    model_id: &str,
    metadata: &ModelMetadata,
    tokenizer_path: &Path,
) -> Result<tokenizers::Stated> {
    let (tokenizer, identity) = match compiled_tokenizer(metadata) {
        Some(compiled) => (Some(compiled?), Vec::new()),
        None => {
            let read = tokenizers::unstated(tokenizer_path)?;
            if let Some(why) = &read.unread {
                tracing::warn!("{why}");
            }
            if let Some((_, from)) = &read.found {
                tracing::info!("`{model_id}` reads its tokenizer from {}", from.display());
            }
            let identity = read.identity()?;
            (read.found.map(|(tokenizer, _)| tokenizer), identity)
        }
    };
    let placeholder = tokenizer.is_none();
    let tokenizer = match tokenizer {
        Some(tokenizer) => tokenizer,
        None => Tokenizer::from_vocab(&["</s>".into()]),
    };
    let tokenizer = Arc::new(tokenizer);
    let named = if placeholder {
        BTreeMap::new()
    } else {
        let roles = &deployment.model.roles;
        let named = tokenizers::Named::new(
            tokenizer.clone(),
            roles.iter().map(|(role, token)| (role, token)),
        )
        .map_err(|fault| anyhow!("`{model_id}` refuses this artifact's tokenizer: {fault}"))?;
        BTreeMap::from([("tokenizer".to_string(), Arc::new(named))])
    };
    if !placeholder {
        let contract = tokenizer::contract::Contract {
            pinned: deployment.model.pinned.clone(),
        };
        contract
            .verify(&tokenizer)
            .map_err(|fault| anyhow!("`{model_id}` refuses this artifact's tokenizer: {fault}"))?;
    }
    Ok(tokenizers::Stated {
        named,
        missing: BTreeMap::new(),
        identity,
    })
}

/// What the model is, apart from how this worker serves it. `weights` is the
/// artifact's digest, or the package's model id where it carries none;
/// `tokenizer` is what tells a release's, the objects an artifact carries
/// telling its own.
fn identity_of(
    deployment: &crate::catalog::Deployment,
    metadata: &ModelMetadata,
    tokenizer: &[u8],
) -> state::ModelIdentity {
    let mut hasher = blake3::Hasher::new();
    match &metadata.tokenizer {
        Some(objects) => {
            let mut objects: Vec<&(String, Vec<u8>)> = objects.iter().collect();
            objects.sort_by(|a, b| a.0.cmp(&b.0));
            for (name, bytes) in objects {
                hasher.update(&(name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
                hasher.update(&(bytes.len() as u64).to_le_bytes());
                hasher.update(bytes);
            }
        }
        None => {
            hasher.update(tokenizer);
        }
    }
    state::ModelIdentity {
        // Its ropes turned otherwise, its state is another's.
        model: match deployment.served.knobs.context {
            Some(context) => format!("{} within {context}", deployment.model.id),
            None => deployment.model.id.clone(),
        },
        weights: match metadata.weights {
            Some(digest) => blake3::Hash::from(digest).to_hex().to_string(),
            None => deployment.model.id.clone(),
        },
        tokenizer: hasher.finalize().to_hex().to_string(),
    }
}

pub fn model() -> Arc<Model> {
    MODEL.get().expect("model accessed before registration")
}

/// The model where one is registered (a scheduler built in a test has none).
pub fn registered() -> Option<Arc<Model>> {
    MODEL.get()
}

/// So a key means the same state across restarts and every worker serving
/// the model, whatever its engine, variant or page size.
pub fn identity() -> Option<state::ModelIdentity> {
    MODEL.get().map(|m| m.identity.clone())
}

/// Records or updates the active engine `.piepack` / `Cover` fingerprint for
/// this worker so [`state::NumericsClass::cover_fingerprint`] reflects live
/// kernel schedules across bootstrap and step-boundary hot-swaps.
pub fn set_cover_fingerprint(fingerprint: String) {
    COVER_FINGERPRINT.replace(fingerprint);
}

/// Active `.piepack` / `Cover` fingerprint recorded at bootstrap (if any).
pub fn cover_fingerprint() -> Option<String> {
    COVER_FINGERPRINT.get()
}

/// Registers a model of `classes` alone, nothing else stated: what a
/// scheduler test whose admission reads the model's classes (a voxel class's
/// rows) runs against. A test calling it runs in a process of its own, as
/// the model is the process's.
#[cfg(test)]
pub(crate) fn register_classes(classes: poem_ir::LaneClasses) {
    let model = Model {
        name: "classes".into(),
        image: None,
        facts: poem_ir::Facts::default(),
        inputs: Vec::new(),
        classes,
        kv_page_size: 16,
        rs_caps: RsCaps {
            state_size: 0,
            buffer_page_size: 0,
            window_state: false,
            folds_as_run: false,
            ring_cut: None,
        },
        eta_caps: EtaCaps {
            has_attn_page_mask: false,
            pages_per_lane: false,
            hold_for_arrivals: false,
            has_lora: false,
            adapter_attachments: false,
            rs_snapshots: 0,
            step_snapshots: 0,
            budget: eta_ir::validate::Budget {
                room_bytes: 0,
                stages_whole: true,
                submit: None,
            },
            pass_room: None,
        },
        tokenizers: BTreeMap::new(),
        missing_tokenizers: BTreeMap::new(),
        vocab_size: 0,
        num_layers: 0,
        meta: String::new(),
        identity: state::ModelIdentity {
            model: "classes".into(),
            weights: "classes".into(),
            tokenizer: String::new(),
        },
    };
    assert!(
        MODEL.set(Arc::new(model)).is_ok(),
        "a model is registered already"
    );
}

/// Clears what [`register`] set, for [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    MODEL.clear();
    COVER_FINGERPRINT.clear();
    reload::reset();
}

pub struct Model {
    name: String,
    image: Option<poem::star::ImageSpec>,
    facts: poem_ir::Facts,
    inputs: Vec<poem_ir::InputDecl>,
    classes: poem_ir::LaneClasses,
    kv_page_size: u32,
    rs_caps: RsCaps,
    eta_caps: EtaCaps,
    tokenizers: BTreeMap<String, Arc<tokenizers::Named>>,
    /// The tokenizers it states and was started without, each with why.
    missing_tokenizers: BTreeMap<String, String>,
    vocab_size: u32,
    num_layers: u32,
    /// What it publishes of itself to its guests, as JSON
    /// (`program(..., meta = ...)`), unread.
    meta: String,
    identity: state::ModelIdentity,
}

/// A lane of a pass's switches, as the model's graph runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lane {
    pub switches: Vec<(String, String)>,
    pub inputs: Vec<u32>,
    /// Some class it lands in reads a kv cache: it binds `state`.
    pub reads_kv: bool,
    /// Some class it lands in reads a recurrent state: it binds `state` too.
    pub reads_state: bool,
    /// No class it lands in keeps anything in a record
    /// ([`poem_ir::LaneClass::recordless`]).
    pub recordless: bool,
    /// No class it lands in reads a row of the kv list
    /// ([`poem_ir::LaneClass::pageless`]).
    pub pageless: bool,
    /// Some class it lands in reads `tokens`: it binds `embed`.
    pub embeds: bool,
    /// The outputs some class it lands in writes.
    pub outputs: Vec<poem_ir::OutputDecl>,
    /// The patch its token grid reads: its voxels attend as one token row a patch.
    pub patch: Option<[u32; 3]>,
    /// The least voxel rows a fire of some class it lands in carries; `None`
    /// where none reads voxels.
    pub voxel_rows: Option<u64>,
    /// How far each of its voxel outputs reads, as every class it lands in
    /// writing that output says it.
    pub reaches: Vec<poem_ir::ClassReach>,
}

#[derive(Debug, Clone, Copy)]
pub struct RsCaps {
    pub state_size: u64,
    pub buffer_page_size: u32,
    /// The engine serves the model's windowed layers as ring + buffer
    /// (CONTRACT-BC 19, 21; `Capabilities::windowed_state`): each ring is
    /// record bytes (in `state_size`), the unfolded rows sit in the window
    /// buffer, the rs store's buffer pages. A windowed layer replays no
    /// buffered row: its buffered K/V are read, not recomputed, so a fire
    /// carries no recurrent rows for them.
    pub window_state: bool,
    /// The state folds every row as it runs, none held back in a buffer
    /// ([`crate::store::rs::RsStore::folds_as_run`]): no row is taken back,
    /// so the model is published without the drafter it states.
    pub folds_as_run: bool,
    /// How the rings are cut into the record's pieces, where that is a
    /// choice ([`::engine::chunk::ChunkFacts::ring_cut`]).
    pub ring_cut: Option<u32>,
}

impl RsCaps {
    /// The model has a bounded half beside its kv: a folded state.
    pub fn has_state(&self) -> bool {
        self.state_size > 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EtaCaps {
    pub has_attn_page_mask: bool,
    /// Some engine's lanes take a shared page's room each: no cached page is
    /// mapped into a set ([`::engine::Capabilities::pages_per_lane`]).
    pub pages_per_lane: bool,
    /// Every engine's frames run long: a frame with the device idle waits
    /// briefly for processes just admitted
    /// ([`::engine::Capabilities::hold_for_arrivals`]).
    pub hold_for_arrivals: bool,
    pub has_lora: bool,
    pub adapter_attachments: bool,
    /// [`::engine::Capabilities::rs_snapshots`], the least of the engines'.
    pub rs_snapshots: u32,
    /// The snapshots one step lands across its lanes: `rs_snapshots` where
    /// an engine's bound is a whole fire's; 0, no bound, where every
    /// engine's is a lane's alone (`ChunkFacts::snapshots_per_lane`).
    pub step_snapshots: u32,
    /// What a guest program's registration binds within
    /// ([`eta_ir::validate::bind_within`]): the least of the engines'
    /// ([`guest_budget`]).
    pub budget: eta_ir::validate::Budget,
    /// The room one guest pass has on every engine that bounds it
    /// ([`::engine::chunk::ChunkFacts::pass_room`]), the least of theirs.
    pub pass_room: Option<::engine::chunk::PassRoom>,
}

/// The budget a guest program binds within on an engine whose pools
/// `chunks` states and whose guest stages `cost` holds: an instance's state
/// room is its state chunks' bytes less what the engine holds back of them;
/// where the device states a bound on one submission, a stage is held to it
/// at the rates the load measured, which must then be stated (refused by
/// name otherwise: a bound with nothing to cost against it holds nothing).
pub fn guest_budget(
    chunks: &::engine::chunk::ChunkFacts,
    cost: &::engine::GuestCost,
) -> Result<eta_ir::validate::Budget, String> {
    let submit = match cost.submit_bound_ns {
        None => None,
        Some(bound_ns) => {
            let launch_ns = cost.launch_ns.ok_or(
                "the device states a bound on one submission and its load measured no \
                 launch_ns to cost a guest stage against it",
            )?;
            let gbps = cost.elementwise_gbps.filter(|gbps| *gbps > 0.0).ok_or(
                "the device states a bound on one submission and its load measured no \
                     elementwise_gbps to cost a guest stage against it",
            )?;
            Some(eta_ir::validate::SubmitBound {
                bound_ns,
                launch_ns: launch_ns as f64,
                elementwise_bytes_per_ns: gbps,
            })
        }
    };
    Ok(eta_ir::validate::Budget {
        room_bytes: chunks.guest_room_bytes(),
        stages_whole: !cost.sizes_stages,
        submit,
    })
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("name", &self.name).finish()
    }
}

impl Model {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How this model reads a still, if it does.
    pub fn image(&self) -> Option<&poem::star::ImageSpec> {
        self.image.as_ref()
    }

    /// The model's trunk may take one picture across several fires.
    pub(crate) fn splits_picture_rows(&self) -> bool {
        self.facts.split_picture_rows
    }

    /// The model's pictures read their own rows ahead (`inputs.picture_ends()`).
    pub(crate) fn picture_ceilings(&self) -> bool {
        self.facts.picture_ceilings
    }

    /// The names the model gives its tokenizers, those it was started without
    /// among them: none for a model that reads no text.
    pub fn tokenizer_names(&self) -> impl Iterator<Item = &String> {
        (self.tokenizers.keys()).chain(self.missing_tokenizers.keys())
    }

    /// The tokenizer the model names `name`: none where it names none so, and
    /// an error where the model was started without it.
    pub fn tokenizer_named(&self, name: &str) -> Result<Option<&Arc<tokenizers::Named>>> {
        if let Some(why) = self.missing_tokenizers.get(name) {
            anyhow::bail!("`{}` was started without it: {why}", self.name);
        }
        Ok(self.tokenizers.get(name))
    }

    /// The model's only tokenizer. One of none or of several is refused:
    /// its tokenizers are asked for by name.
    pub fn tokenizer(&self) -> Result<&Arc<tokenizers::Named>> {
        tokenizers::only(&self.name, &self.tokenizers, &self.missing_tokenizers)
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn facts(&self) -> &poem_ir::Facts {
        &self.facts
    }

    #[must_use]
    pub fn word(&self, request: &poem::Request) -> u64 {
        self.facts.word(request)
    }

    /// A lane in a both-ways class is never cut, keyed or logged by its tokens.
    #[must_use]
    pub fn wide(&self, word: u64) -> bool {
        self.classes.of(word).is_some_and(|class| class.wide)
    }

    /// The class of a lane reading its pass's drafts (a verify), which fires
    /// beside lanes of its own class alone: an engine records a drafter's
    /// class by itself, so a step mixing it with another class walks.
    #[must_use]
    pub fn verify_class(&self, word: u64) -> Option<usize> {
        if !self.facts.holds(word, poem_ir::Builtin::Drafts) {
            return None;
        }
        let word = word & self.classes.mask;
        self.classes
            .classes
            .iter()
            .position(|class| class.words.contains(&word))
    }

    /// An input's id is its index here.
    pub fn inputs(&self) -> &[poem_ir::InputDecl] {
        &self.inputs
    }

    /// Input `name` as a lane of `switches` reads it: a name is one input
    /// within a reading, and may be another in the next.
    pub fn input(
        &self,
        name: &str,
        switches: &[(String, String)],
    ) -> Option<(u32, &poem_ir::InputDecl)> {
        let mut named = (0u32..)
            .zip(&self.inputs)
            .filter(|(_, input)| input.name == name);
        let first = named.next()?;
        if named.next().is_none() {
            return Some(first);
        }
        let lane = self.lane(switches).ok()?;
        (0u32..)
            .zip(&self.inputs)
            .find(|(id, input)| input.name == name && lane.inputs.contains(id))
    }

    pub fn classes(&self) -> &poem_ir::LaneClasses {
        &self.classes
    }

    /// A lane of the guest `switches`, over the classes any runtime switch value lands it in.
    pub fn lane(&self, switches: &[(String, String)]) -> Result<Lane, String> {
        let mut guest = poem::Request::new(1, false);
        for (name, value) in switches {
            self.facts.check(name, value)?;
            if guest.switch(name).is_some() {
                return Err(format!("the switch `{name}` is set twice"));
            }
            guest = guest.switched(name, value);
        }
        let words: Vec<u64> = (0..1u32 << 8)
            .map(|bits| {
                let request = poem::Request::new(if bits & 1 == 0 { 1 } else { 2 }, bits & 2 != 0)
                    .adapted(bits & 4 != 0)
                    .drafting(bits & 8 != 0)
                    .capturing_scores(bits & 16 != 0)
                    .with_media(bits & 32 != 0)
                    .encoding(bits & 64 != 0)
                    .starting(bits & 128 != 0);
                let request = switches
                    .iter()
                    .fold(request, |r, (name, value)| r.switched(name, value));
                self.facts.word(&request)
            })
            .collect();
        let inputs = (0u32..)
            .zip(&self.inputs)
            .filter(|(_, input)| words.iter().any(|&word| input.read_by(word)))
            .map(|(id, _)| id)
            .collect();
        let landed: Vec<&poem_ir::LaneClass> = words
            .iter()
            .filter_map(|&word| self.classes.of(word))
            .collect();
        let mut outputs: Vec<poem_ir::OutputDecl> = Vec::new();
        for decl in landed.iter().flat_map(|class| &class.outputs) {
            if !outputs.iter().any(|seen| seen.name == decl.name) {
                outputs.push(decl.clone());
            }
        }
        let mut reaches: Vec<poem_ir::ClassReach> = Vec::new();
        for said in landed.iter().flat_map(|class| &class.reaches) {
            if !reaches.contains(said) {
                reaches.push(said.clone());
            }
        }
        Ok(Lane {
            switches: switches.to_vec(),
            inputs,
            reads_kv: landed.iter().any(|class| class.reads_kv),
            reads_state: landed.iter().any(|class| class.reads_state),
            recordless: !landed.is_empty() && landed.iter().all(|class| class.recordless),
            pageless: !landed.is_empty() && landed.iter().all(|class| class.pageless),
            embeds: landed.iter().any(|class| class.embeds),
            outputs,
            patch: landed.iter().find_map(|class| class.patch),
            voxel_rows: landed.iter().filter_map(|class| class.voxel_rows).min(),
            reaches,
        })
    }

    /// The output `output` a clip of `extent` cells bound to `input` makes on
    /// a lane of `switches`: its extent, how many of its frames stay as they
    /// are where the clip goes on, and the passes that make those from `made`
    /// on, as one of the whole clip does ([`poem_ir::reach::Reach::pieces`]), each within
    /// what a fire of the lane carries and what the input is bound at most.
    pub fn cut_clip(
        &self,
        switches: &[(String, String)],
        input: &str,
        output: &str,
        extent: [u32; 3],
        made: u32,
    ) -> Result<([u32; 3], u32, Vec<poem_ir::reach::Piece>), String> {
        use poem_ir::RowCount;
        let lane = self.lane(switches)?;
        let decl = |id: u32| &self.inputs[id as usize];
        let id = (lane.inputs.iter().copied())
            .find(|&id| decl(id).name == input)
            .ok_or_else(|| format!("a lane of {switches:?} takes no input `{input}`"))?;
        let mut said = (lane.reaches.iter())
            .filter(|said| said.output == output && said.reach.input == id)
            .map(|said| &said.reach);
        let (Some(reach), None) = (said.next(), said.next()) else {
            return Err(format!(
                "a lane of {switches:?} makes no one `{output}` of the clip on `{input}`"
            ));
        };
        let rows = decl(id).rows;
        // (an input of a stated grid, or padded to a multiple, is bound whole)
        let whole = decl(id).grid.is_some()
            || matches!(
                rows,
                Some(
                    RowCount::Exact(_)
                        | RowCount::Multiple(_)
                        | RowCount::MultipleUpTo { .. }
                        | RowCount::PatchesPlus { .. }
                )
            );
        let most = (lane.voxel_rows.into_iter())
            .chain(rows.and_then(RowCount::refused_past).map(u64::from))
            .min()
            .filter(|_| !whole)
            .unwrap_or(u64::MAX);
        let pieces = reach.pieces(extent, made, most).map_err(|why| {
            crate::planner::lead_code(
                crate::planner::NEVER_FITS,
                format!(
                    "a clip of {extent:?} on `{input}` is past the {most} cells a fire here \
                     carries, and can't be read in pieces: {why}"
                ),
            )
        })?;
        let out = reach.out(extent).zip(reach.settled(extent));
        let (out, settled) = out.ok_or("its output has no extent")?;
        Ok((out, settled, pieces))
    }

    /// What reading output `name` asks of a fire: the runtime switches every
    /// class writing it has on, which the reading lane's word then carries.
    #[must_use]
    pub fn output_switches(&self, name: &str) -> Vec<poem_ir::Builtin> {
        let writers: Vec<&poem_ir::LaneClass> = self
            .classes
            .classes
            .iter()
            .filter(|class| class.outputs.iter().any(|decl| decl.name == name))
            .collect();
        [poem_ir::Builtin::Drafts, poem_ir::Builtin::Scores]
            .into_iter()
            .filter(|&builtin| {
                !writers.is_empty()
                    && writers.iter().all(|class| {
                        class
                            .words
                            .iter()
                            .all(|&word| self.facts.holds(word, builtin))
                    })
            })
            .collect()
    }

    /// Output `name` as the classes writing it declare it.
    #[must_use]
    pub fn output(&self, name: &str) -> Option<&poem_ir::OutputDecl> {
        self.classes
            .classes
            .iter()
            .flat_map(|class| &class.outputs)
            .find(|decl| decl.name == name)
    }

    /// What it publishes of itself to its guests, as JSON: its program's
    /// `program(..., meta = ...)`, `{}` where it states none.
    pub fn meta(&self) -> &str {
        &self.meta
    }

    pub fn kv_page_size(&self) -> u32 {
        self.kv_page_size
    }

    pub fn num_layers(&self) -> u32 {
        self.num_layers
    }

    pub fn rs_caps(&self) -> RsCaps {
        self.rs_caps
    }

    pub fn eta_caps(&self) -> EtaCaps {
        self.eta_caps
    }
}

#[cfg(test)]
mod absent_tokenizer_tests {
    fn program(entry: &str) -> crate::catalog::Deployment {
        let program = crate::catalog::open_spec(entry).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        crate::catalog::Deployment::of_target(
            program,
            poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
        )
        .unwrap_or_else(|e| panic!("{entry}: {e:?}"))
    }

    /// Models that read no text start with no tokenizer because their
    /// programs state none, whatever their vocabulary: a vision tower's 1000
    /// classes and a forecaster's two alike.
    #[test]
    fn a_program_stating_no_tokenizer_starts_without_one_whatever_its_vocabulary() {
        for entry in [
            "vit(layers=2,size=base)",
            "convnext(size=tiny)",
            "dino2(layers=2,size=base)",
            "sam2(size=tiny)",
            "chronos(layers=2,size=bolt_tiny)",
        ] {
            let served = program(entry);
            assert!(
                served.program().program.tokenizers().is_empty(),
                "{entry} states none"
            );
        }
    }
}
