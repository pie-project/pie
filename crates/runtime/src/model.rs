pub mod reload;
pub mod tokenizers;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};

use chat_template::Instruct;
use tokenizer::Tokenizer;

static MODEL: crate::slot::Slot<Arc<Model>> = crate::slot::Slot::new();
static PAD: crate::slot::Slot<Option<u32>> = crate::slot::Slot::new();
static COVER_FINGERPRINT: crate::slot::Slot<String> = crate::slot::Slot::new();

#[derive(Clone, Debug)]
pub struct ModelMetadata {
    pub tokenizer: Option<Vec<(String, Vec<u8>)>>,
    pub config: Vec<u8>,
}

/// The deployment `model_id` names: the program served, where it is that;
/// of the package an artifact's stamp names; or of this build's catalog for
/// a raw checkpoint.
pub fn deployment_of(model_id: &str, artifact: &Path) -> Result<crate::catalog::Deployment> {
    if let Some(served) = crate::catalog::served_program().filter(|d| d.name == model_id) {
        return Ok(served);
    }
    if checkpoint::file::serve::stamp_of(artifact)?.is_none() {
        return crate::catalog::catalog().parse(model_id).ok_or_else(|| {
            anyhow!("the engine loaded {model_id:?}, which names no deployment this build serves")
        });
    }
    let package = crate::engine::load::carried(artifact)?;
    let (model, deploy) = package.manifest().parse(model_id).ok_or_else(|| {
        anyhow!(
            "the engine loaded {model_id:?}, which the package `{}` names no deployment of",
            package.name()
        )
    })?;
    Ok(crate::catalog::Deployment::of(
        Arc::clone(&package),
        model,
        deploy,
    ))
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

/// Whether a model may boot without a tokenizer file: a program, which
/// starts with the tokenizers it states and without one it states none of;
/// an older package by [`package_allows_absent_tokenizer`]; or a stamped
/// `.zt` serving artifact whose source checkpoint carried no tokenizer.
pub(crate) fn allows_absent_tokenizer(
    deployment: &crate::catalog::Deployment,
    tokenizer_path: &Path,
) -> bool {
    deployment.program().is_some()
        || package_allows_absent_tokenizer(deployment)
        || checkpoint::file::serve::stamp_of(tokenizer_path)
            .ok()
            .flatten()
            .is_some()
}

/// Whether an older package may boot without a tokenizer file: its
/// vocabulary is non-LLM (vision, ConvNet, audio codec/CTC, protein,
/// time-series, diffusion: `vocab <= 2048`), or it declares no tokenizer
/// contract. Goes with the packages: a program states its tokenizers.
fn package_allows_absent_tokenizer(deployment: &crate::catalog::Deployment) -> bool {
    deployment.model.vocab <= 2048
        || (deployment.markers().is_empty()
            && deployment.model.tokenizer.pinned.is_empty()
            && deployment
                .model
                .template
                .as_ref()
                .is_none_or(|t| t.format == "raw" && t.stop.is_empty()))
}

pub(crate) fn deployment_allows_absent_tokenizer(model_id: &str, tokenizer_path: &Path) -> bool {
    deployment_of(model_id, tokenizer_path)
        .is_ok_and(|d| allows_absent_tokenizer(&d, tokenizer_path))
}

/// Whether a program serves `model_id` and states its tokenizers: it starts
/// without one that is missing, and says so.
pub(crate) fn states_tokenizers(model_id: &str, weights: &Path) -> bool {
    deployment_of(model_id, weights).is_ok_and(|deployment| {
        (deployment.program()).is_some_and(|served| !served.program.tokenizers().is_empty())
    })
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
    // A program states how each of its tokenizers is read; an older package
    // reads the one file it is handed.
    let program = (deployment.program()).filter(|served| !served.program.tokenizers().is_empty());
    let (read, instruct) = match program {
        Some(served) => {
            let read = tokenizers::stated(
                &served.program,
                metadata.tokenizer.as_deref(),
                &tokenizer_path,
            )
            .with_context(|| format!("`{model_id}` refuses this release's tokenizer"))?;
            for why in read.missing.values() {
                tracing::warn!("`{model_id}` serves token ids alone: {why}");
            }
            // It states no template, a driver assembling its turns: the host
            // builds none.
            (read, None)
        }
        None => packaged(&deployment, model_id, metadata, &tokenizer_path)?,
    };
    let tokenizers::Stated {
        named: tokenizers,
        missing: missing_tokenizers,
        identity,
    } = read;
    let identity = identity_of(&deployment, metadata, &identity);
    let stated_facts = facts_of(&deployment, &eta)
        .map_err(|why| anyhow!("`{model_id}` states facts this runtime refuses: {why}"))?;

    let model = Arc::new(Model {
        name,
        image: deployment.image().map_err(|why| {
            anyhow!("`{model_id}` states a still front end this runtime refuses: {why:#}")
        })?,
        deployment: deployment.clone(),
        instruct,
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
        stated_facts,
        conditions: deployment.conditions(),
        identity,
    });
    one_input_a_name_a_reading(&model)
        .map_err(|name| anyhow!("`{model_id}` states input `{name}` two ways in one reading"))?;
    MODEL.set(model).map_err(|_| {
        anyhow!("a model is already registered; the runtime serves exactly one model")
    })?;
    Ok(())
}

/// The facts `deployment` states, and those of the block drafter `eta`'s
/// engines seed ([`poem::facts::of_drafter`]).
fn facts_of(
    deployment: &crate::catalog::Deployment,
    eta: &EtaCaps,
) -> std::result::Result<poem::facts::Facts, String> {
    let drafter = (eta.draft_block > 0).then_some(poem_ir::BlockDrafter {
        rows: eta.draft_block,
        mask_token: eta.draft_mask_token,
        proposals_from: eta.draft_proposals_from,
    });
    with_drafter(deployment.facts().map_err(|why| why.0)?, drafter)
}

/// `facts`, and those of `drafter`, where the engines seed one.
fn with_drafter(
    mut facts: poem::facts::Facts,
    drafter: Option<poem_ir::BlockDrafter>,
) -> std::result::Result<poem::facts::Facts, String> {
    let Some(drafter) = drafter else {
        return Ok(facts);
    };
    for (name, value) in poem::facts::of_drafter(drafter) {
        if facts.iter().any(|(stated, _)| *stated == name) {
            return Err(format!(
                "`{name}` is its block drafter's (`block_drafter(...)`), which the host states"
            ));
        }
        facts.push((name, value));
    }
    facts.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(facts)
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
/// checkpoint holds, and the template the package states over it.
fn packaged(
    deployment: &crate::catalog::Deployment,
    model_id: &str,
    metadata: &ModelMetadata,
    tokenizer_path: &Path,
) -> Result<(tokenizers::Stated, Option<Arc<dyn Instruct>>)> {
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
        None if allows_absent_tokenizer(deployment, tokenizer_path) => {
            Tokenizer::from_vocab(&["</s>".into()])
        }
        None => anyhow::bail!(
            "`{model_id}` has no tokenizer: {}",
            tokenizers::wanted(tokenizer_path)
        ),
    };
    let tokenizer = Arc::new(tokenizer);
    let named = if placeholder {
        BTreeMap::new()
    } else {
        let roles = &deployment.model.tokenizer.roles;
        let named = tokenizers::Named::new(
            tokenizer.clone(),
            roles.iter().map(|(role, token)| (role, token)),
        )
        .map_err(|fault| anyhow!("`{model_id}` refuses this artifact's tokenizer: {fault}"))?;
        BTreeMap::from([("tokenizer".to_string(), Arc::new(named))])
    };
    let build = |spec: chat_template::Spec| {
        chat_template::build(&spec, tokenizer.clone())
            .map_err(|why| anyhow!("`{model_id}` states a template this runtime refuses: {why}"))
    };
    let template = template_of(&deployment.model);
    let instruct = match template {
        Some(mut raw) if placeholder => {
            raw.format = "raw".into();
            raw.stop = vec!["</s>".into()];
            Some(build(raw)?)
        }
        template => {
            let contract = tokenizer::contract::Contract {
                markers: deployment.markers(),
                pinned: deployment.model.tokenizer.pinned.clone(),
            };
            contract.verify(&tokenizer).map_err(|fault| {
                anyhow!("`{model_id}` refuses this artifact's tokenizer: {fault}")
            })?;
            template.map(build).transpose()?
        }
    };
    let read = tokenizers::Stated {
        named,
        missing: BTreeMap::new(),
        identity,
    };
    Ok((read, instruct))
}

/// What the model is, apart from how this worker serves it. `weights` is the
/// package's model id until artifacts carry a digest of their source weights;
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
        model: deployment.model.id.clone(),
        weights: deployment.model.id.clone(),
        tokenizer: hasher.finalize().to_hex().to_string(),
    }
}

/// The template a model's package states, as the template crate reads it.
/// The template `model` states, as the host builds it; none where a driver
/// assembles its turns (a program's).
pub(crate) fn template_of(model: &poem::star::Model) -> Option<chat_template::Spec> {
    let t = model.template.as_ref()?;
    Some(chat_template::Spec {
        format: t.format.clone(),
        thinking: t.thinking,
        preserve_thinking: t.preserve_thinking,
        reasoning_effort: t.reasoning_effort,
        tools: t.tools,
        xml_tools: t.xml_tools,
        generation_suffix: t.generation_suffix.clone(),
        quiet_suffix: t.quiet_suffix.clone(),
        identity: t.identity.clone(),
        stop: t.stop.clone(),
        bos: t.bos.clone(),
        eos: t.eos.clone(),
    })
}

/// Whether `deployment` states the template the host's chat, tools and
/// reasoning interfaces speak: a program's does not, a driver assembling its
/// turns.
pub fn templated(deployment: &crate::catalog::Deployment) -> Result<()> {
    if deployment.model.template.is_none() {
        anyhow::bail!(
            "`{}` states no template (a program serves it); serve it with a driver",
            deployment.model.id
        );
    }
    Ok(())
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

/// Clears what [`register`] set, for [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    MODEL.clear();
    PAD.clear();
    COVER_FINGERPRINT.clear();
    reload::reset();
}

pub fn media_pad() -> Option<u32> {
    PAD.get_or_init(|| {
        let m = model();
        let spelling = m.image()?.placeholder.clone();
        match m.tokenizer().ok()?.tokenizer().encode(&spelling)[..] {
            [id] => Some(id),
            _ => None,
        }
    })
}

pub struct Model {
    name: String,
    deployment: crate::catalog::Deployment,
    image: Option<poem::star::ImageSpec>,
    /// Its template as the host builds it; none where it states none.
    instruct: Option<Arc<dyn Instruct>>,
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
    /// What it states by name for its guests, in name order.
    stated_facts: poem::facts::Facts,
    /// Each denoiser input a prompt makes, by the input's name.
    conditions: Vec<(String, poem::generative::Condition)>,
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
    /// Some class it lands in reads `tokens`: it binds `embed`.
    pub embeds: bool,
    /// The outputs some class it lands in writes.
    pub outputs: Vec<poem_ir::OutputDecl>,
    /// The patch its token grid reads: its voxels attend as one token row a patch.
    pub patch: Option<[u32; 3]>,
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
}

impl RsCaps {
    /// The model has a bounded half beside its kv: a folded state.
    pub fn has_state(&self) -> bool {
        self.state_size > 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EtaCaps {
    pub draft_block: u32,
    pub draft_mask_token: u32,
    pub draft_proposals_from: u32,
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

    /// The architecture word the package states, for inferlets that ask.
    pub fn arch(&self) -> &str {
        &self.deployment.model.arch
    }

    /// How this model reads a still, if it does.
    pub fn image(&self) -> Option<&poem::star::ImageSpec> {
        self.image.as_ref()
    }

    /// How a `h` × `w` still is laid out before the tower reads it.
    pub fn laid(&self, h: u32, w: u32, budget: &str) -> Result<poem::star::Laid> {
        Ok(self.deployment.laid(h, w, budget)?)
    }

    /// Its template as the host builds it, where it states one.
    pub fn instruct(&self) -> Option<&dyn Instruct> {
        self.instruct.as_deref()
    }

    /// The model's template, as the host's chat, tools and reasoning
    /// interfaces speak it. A program states none: a driver assembles its
    /// turns, and a model a program serves is refused here.
    pub fn templated(&self) -> Result<&dyn Instruct> {
        templated(&self.deployment)?;
        self.instruct().ok_or_else(|| {
            anyhow!(
                "`{}` states no template the host builds",
                self.deployment.model.id
            )
        })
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
        Ok(Lane {
            switches: switches.to_vec(),
            inputs,
            reads_kv: landed.iter().any(|class| class.reads_kv),
            reads_state: landed.iter().any(|class| class.reads_state),
            embeds: landed.iter().any(|class| class.embeds),
            outputs,
            patch: landed.iter().find_map(|class| class.patch),
        })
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

    /// The facts it states by name for its guests, in name order: its
    /// program's (an older package's generative facts by the same names),
    /// and the block drafter its engines seed (`draft.*`).
    pub fn stated_facts(&self) -> &[(String, poem::facts::FactValue)] {
        &self.stated_facts
    }

    /// Each denoiser input a prompt makes, by the input's name: its
    /// program's (`model(..., conditions = ...)`).
    pub fn conditions(&self) -> &[(String, poem::generative::Condition)] {
        &self.conditions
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
    use super::*;

    fn program(entry: &str) -> crate::catalog::Deployment {
        let program = crate::catalog::open_spec(entry).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        crate::catalog::Deployment::of_target(
            program,
            poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
        )
        .unwrap_or_else(|e| panic!("{entry}: {e:?}"))
    }

    /// The miniatures of models that read no text start with no tokenizer
    /// because their programs state none, whatever their vocabulary: a
    /// vision tower's 1000 classes and a protein model's 33 tokens alike.
    #[test]
    fn a_program_stating_no_tokenizer_starts_without_one_whatever_its_vocabulary() {
        let nowhere = Path::new("/nonexistent/weights");
        for entry in [
            "vit_mini",
            "convnext_mini",
            "dino2_mini",
            "sam2_mini",
            "chronos_mini",
        ] {
            let served = program(entry);
            let program = served.program().expect("a program");
            assert!(
                program.program.tokenizers().is_empty(),
                "{entry} states none"
            );
            assert!(allows_absent_tokenizer(&served, nowhere), "{entry}");
        }
    }
}

#[cfg(test)]
mod facts_tests {
    use super::*;
    use poem::facts::FactValue::{Int, Text};

    #[test]
    fn a_seeded_block_drafter_joins_the_stated_facts_in_name_order() {
        let stated = vec![
            ("latent.channels".to_string(), Int(16)),
            ("schedule.kind".to_string(), Text("flow".into())),
        ];
        let drafter = poem_ir::BlockDrafter {
            rows: 16,
            mask_token: 7,
            proposals_from: 1,
        };
        assert_eq!(with_drafter(stated.clone(), None).unwrap(), stated);
        let names: Vec<String> = (with_drafter(stated.clone(), Some(drafter)).unwrap())
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(
            names,
            [
                "draft.mask_token",
                "draft.proposals_from",
                "draft.rows",
                "latent.channels",
                "schedule.kind"
            ]
        );
        let clash = vec![("draft.rows".to_string(), Int(4))];
        let why = with_drafter(clash, Some(drafter)).unwrap_err();
        assert!(why.contains("draft.rows"), "{why}");
    }
}

#[cfg(test)]
mod cover_fingerprint_tests {
    use super::*;

    #[test]
    fn set_cover_fingerprint_updates_after_hot_swap() {
        COVER_FINGERPRINT.clear();
        set_cover_fingerprint("fp-v1".to_string());
        assert_eq!(cover_fingerprint().as_deref(), Some("fp-v1"));
        set_cover_fingerprint("fp-v2".to_string());
        assert_eq!(
            cover_fingerprint().as_deref(),
            Some("fp-v2"),
            "hot-swap must overwrite COVER_FINGERPRINT"
        );
        COVER_FINGERPRINT.clear();
    }
}
