//! The catalog: model packages and every deployment they list, each under
//! the name it is served by. Pie ships its packages beside it; the tests read the
//! repository's through [`repository`]. Nothing here names a model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, LazyLock, OnceLock};

use checkpoint::contract::ModelContract;
use poem::generative::Generative;
use poem::star::{Deploy, Knobs, Model, Package, Program, Published};
use poem::{Dtype, Platform, Trace};

/// Why a model does not serve a deployment.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Refused(pub String);

/// What serves a deployment: an older package, by the deployment its slug
/// names; or a program (an entry and the files it loads), served as its
/// checkpoint stores it.
#[derive(Clone)]
pub enum Origin {
    Package(Arc<Package>),
    Program(Arc<Served>),
}

/// A program and the knobs it serves a checkpoint by.
pub struct Served {
    pub program: Arc<Program>,
    pub knobs: Knobs,
    digest: String,
    /// Whether it serves an artifact, its planes as the lowered trace names
    /// them, not a release its formats read.
    artifact: bool,
}

/// One deployment of one model, under the name it is served by.
#[derive(Clone)]
pub struct Deployment {
    pub name: String,
    pub origin: Origin,
    pub model: Model,
    pub deploy: Deploy,
}

impl Deployment {
    #[must_use]
    pub fn of(package: Arc<Package>, model: &Model, deploy: Deploy) -> Deployment {
        Deployment {
            name: model.name(&deploy),
            origin: Origin::Package(package),
            model: model.clone(),
            deploy,
        }
    }

    /// The program `program` serving `src` as `src` stores it, under
    /// `name`: the parts it holds, of each exclusive group `drafter` where
    /// it is the group's, else the first it holds; each weight at the
    /// precision it is stored at; its kv at `kv`, else the model's own;
    /// across `tp` tensor and `ep` expert ranks.
    pub fn of_program(
        program: Program,
        name: &str,
        src: &ztensor::Source,
        drafter: Option<&str>,
        kv: Option<Dtype>,
        tp: u32,
        ep: u32,
    ) -> Result<Deployment, Refused> {
        let entry = program.entry().to_string();
        let said = |why: &dyn std::fmt::Display| Refused(format!("`{entry}`: {why:#}"));
        if artifact_formats(src).map_err(|e| said(&e))?.is_some() {
            return Err(said(
                &"this checkpoint is an artifact, served at the platform its planes are lowered \
                  for (`Deployment::of_artifact`)",
            ));
        }
        let parts = program
            .serving_parts(src, None, drafter)
            .map_err(|e| said(&e))?;
        let precisions = program.stored_precisions(src).map_err(|e| said(&e))?;
        let digest = program.digest().map_err(|e| said(&e))?;
        let drafters: Vec<String> = program.exclusive().iter().flatten().cloned().collect();
        // A weightless part (a drafter's rows alone) is the model's own, as
        // an older deployment drafting by itself states no drafter.
        let weightless = program.weightless();
        let (served_drafters, served_parts): (Vec<String>, Vec<String>) = parts
            .iter()
            .filter(|p| !weightless.contains(*p))
            .cloned()
            .partition(|p| drafters.contains(p));
        // Its weights named with their activations' quantization, as the
        // model computes over what it stores (`model(..., acts = ...)`):
        // the program applies it, given no `act` knob.
        let act = program.stored_acts(&precisions).map_err(|e| said(&e))?;
        let groups = program.groups();
        let mut stored: Vec<poem::Precision> = precisions
            .iter()
            .map(|(name, p)| poem::Precision {
                act: groups
                    .get(name)
                    .and_then(|g| act.get(g).copied())
                    .filter(|a| poem::Precision::pairs(p.dtype, *a)),
                ..*p
            })
            .collect();
        stored.sort_by_key(|p| format!("{p:?}"));
        stored.dedup();
        let kv = kv.or(program.kv()).unwrap_or(Dtype::Bf16);
        let knobs = Knobs {
            kv: Some(kv),
            precisions,
            parts: Some(parts),
            ..Knobs::default()
        };
        let deploy = Deploy {
            weights: stored,
            kv,
            tp,
            ep,
            parts: served_parts,
            drafter: served_drafters.into_iter().next(),
            yarn: None,
            tap: None,
            layers: None,
            experts: None,
        };
        Deployment::of_served(Arc::new(program), name, knobs, deploy, digest)
            .map_err(|e| said(&e.0))
    }

    /// The program `program` serving the artifact `src` as it stores it:
    /// each weight at the format its plane states (`formats`, by object),
    /// read back through the joins the compiler lowers it by; its parts and
    /// drafter those whose lowered trace reads every object the artifact
    /// holds and no other, `drafter` if named; its kv and ranks the
    /// config's; lowered for `platform`, the one its planes are laid out
    /// for (an artifact is imported to one).
    #[allow(clippy::too_many_arguments)]
    pub fn of_artifact(
        program: Program,
        name: &str,
        src: &ztensor::Source,
        formats: &BTreeMap<String, Dtype>,
        drafter: Option<&str>,
        kv: Option<Dtype>,
        tp: u32,
        ep: u32,
        platform: Platform,
    ) -> Result<Deployment, Refused> {
        let program = Arc::new(program);
        let entry = program.entry().to_string();
        let said = |why: &dyn std::fmt::Display| Refused(format!("`{entry}`: {why:#}"));
        let held = |part: &str| {
            program.fields_of(part).iter().any(|field| {
                formats
                    .keys()
                    .any(|o| o == field || o.starts_with(&format!("{field}.")))
            })
        };
        let weightless = program.weightless().clone();
        let drafters: Vec<String> = program.exclusive().iter().flatten().cloned().collect();
        let parts: BTreeSet<String> = program
            .parts()
            .filter(|p| !drafters.iter().any(|d| d == p) && !weightless.contains(*p))
            .filter(|p| held(p))
            .map(str::to_string)
            .collect();
        // The drafters it may draft by, in the order a checkpoint is served
        // by: its weighted ones it holds, then by itself, then by none.
        let candidates: Vec<Option<String>> = match drafter {
            Some(d) if drafters.iter().any(|x| x == d) => vec![Some(d.to_string())],
            Some(d) => return Err(said(&format!("the model has no drafter `{d}`"))),
            None => drafters
                .iter()
                .filter(|d| !weightless.contains(*d) && held(d))
                .chain(drafters.iter().filter(|d| weightless.contains(*d)))
                .map(|d| Some(d.clone()))
                .chain([None])
                .collect(),
        };
        let kv = kv.or(program.kv()).unwrap_or(Dtype::Bf16);
        let digest = program.digest().map_err(|e| said(&e))?;
        let objects: BTreeSet<&str> = formats.keys().map(String::as_str).collect();
        let mut tried = Vec::new();
        for candidate in candidates {
            let mut serving = parts.clone();
            serving.extend(candidate.iter().cloned());
            // The joins the compiler lowers these parts by, which its
            // weights' dtypes do not move: at a nominal target.
            let nominal = Knobs {
                kv: Some(kv),
                weights: Some(Dtype::Bf16),
                parts: Some(serving.clone()),
                ..Knobs::default()
            };
            let joins = match program.trace(name, platform, &nominal) {
                Ok(trace) => lowering_of(&trace, tp).joins,
                Err(why) => {
                    tried.push(format!("{candidate:?}: {why:#}"));
                    continue;
                }
            };
            let precisions = program.artifact_precisions(formats, &joins);
            let act = program.stored_acts(&precisions).map_err(|e| said(&e))?;
            let groups = program.groups();
            let mut stored: Vec<poem::Precision> = precisions
                .iter()
                .map(|(weight, p)| poem::Precision {
                    act: groups
                        .get(weight)
                        .and_then(|g| act.get(g).copied())
                        .filter(|a| poem::Precision::pairs(p.dtype, *a)),
                    ..*p
                })
                .collect();
            stored.sort_by_key(|p| format!("{p:?}"));
            stored.dedup();
            let knobs = Knobs {
                kv: Some(kv),
                precisions,
                parts: Some(serving.clone()),
                ..Knobs::default()
            };
            let deploy = Deploy {
                weights: stored,
                kv,
                tp,
                ep,
                parts: serving
                    .iter()
                    .filter(|p| !drafters.contains(*p))
                    .cloned()
                    .collect(),
                drafter: candidate.clone().filter(|d| !weightless.contains(d)),
                yarn: None,
                tap: None,
                layers: None,
                experts: None,
            };
            let mut served = match Deployment::of_served(
                Arc::clone(&program),
                name,
                knobs,
                deploy,
                digest.clone(),
            ) {
                Ok(served) => served,
                Err(why) => {
                    tried.push(format!("{candidate:?}: {}", why.0));
                    continue;
                }
            };
            if let Origin::Program(s) = &mut served.origin {
                Arc::get_mut(s).expect("one owner yet").artifact = true;
            }
            let read: BTreeSet<String> = served
                .lowering(platform)
                .read
                .unwrap_or_default()
                .into_iter()
                .collect();
            let unread: Vec<&str> = objects
                .iter()
                .filter(|o| !read.contains(**o))
                .copied()
                .collect();
            if !unread.is_empty() {
                tried.push(format!("{candidate:?}: reads none of {unread:?}"));
                continue;
            }
            match served.contract(src, platform) {
                Ok(_) => return Ok(served),
                Err(why) => tried.push(format!("{candidate:?}: {why}")),
            }
        }
        Err(said(&format!(
            "no deployment of its parts reads this artifact's planes as they are, drafting by \
             each it may: {}",
            tried.join("; ")
        )))
    }

    /// The program `program` imported to `deploy`'s target, its one dtype
    /// (each group laid out as the model's `precisions(target)` states, its
    /// activations as the model computes over them): its parts and drafter
    /// `deploy`'s, else, naming no drafter, drafting by itself where it can;
    /// its kv and ranks `deploy`'s; under its entry's stem. What
    /// `ztensor import --spec` stamps. A part, precision or kv the program
    /// cannot lay out is refused by name, never defaulted. Its layers, if
    /// stated, cut the model short: fewer than its depth.
    pub fn of_target(
        program: impl Into<Arc<Program>>,
        deploy: Deploy,
    ) -> Result<Deployment, Refused> {
        let program: Arc<Program> = program.into();
        let entry = program.entry().to_string();
        let said = |why: &dyn std::fmt::Display| Refused(format!("`{entry}`: {why:#}"));
        for (stated, what) in [
            (deploy.tap.is_some(), "a tap"),
            (deploy.experts.is_some(), "an expert count"),
        ] {
            if stated {
                return Err(said(&format!(
                    "a target states {what}, which a program states itself"
                )));
            }
        }
        let [target] = deploy.weights[..] else {
            return Err(said(&format!(
                "a target is one dtype, not {:?}",
                deploy.weights
            )));
        };
        let declared: BTreeSet<&str> = program.parts().collect();
        let drafters: Vec<String> = program.exclusive().iter().flatten().cloned().collect();
        let mut parts: BTreeSet<String> = BTreeSet::new();
        for part in &deploy.parts {
            if !declared.contains(part.as_str()) || drafters.contains(part) {
                return Err(said(&format!("the model has no part `{part}`")));
            }
            parts.insert(part.clone());
        }
        if let Some(d) = &deploy.drafter {
            if !drafters.contains(d) {
                return Err(said(&format!("the model has no drafter `{d}`")));
            }
            parts.insert(d.clone());
        }
        if let Some(layers) = deploy.layers {
            let depth = program.depth().unwrap_or(0);
            if layers == 0 || layers >= depth {
                return Err(said(&format!(
                    "a cut to {layers} layers of a model {depth} deep: a cut keeps fewer, and one"
                )));
            }
        }
        let knobs = |parts: BTreeSet<String>| Knobs {
            kv: Some(deploy.kv),
            weights: Some(target.dtype),
            parts: Some(parts),
            layers: deploy.layers,
            yarn: deploy.yarn,
            ..Knobs::default()
        };
        let name = Path::new(&entry)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&entry)
            .to_string();
        // Naming none, it drafts by itself where it can (its weightless
        // drafter), as an older deployment naming none did: not where a cut
        // leaves it nothing to draft by.
        let mut knobs = knobs(parts.clone());
        if deploy.drafter.is_none() {
            let weightless = program.weightless();
            let mut drafting = parts;
            drafting.extend(drafters.iter().filter(|d| weightless.contains(*d)).cloned());
            let by_itself = Knobs {
                parts: Some(drafting),
                ..knobs.clone()
            };
            if by_itself.parts != knobs.parts
                && program.trace(&name, Platform::Cuda, &by_itself).is_ok()
            {
                knobs = by_itself;
            }
        }
        let digest = program.digest().map_err(|e| said(&e))?;
        let served =
            Deployment::of_served(program, &name, knobs, deploy, digest).map_err(|e| said(&e.0))?;
        // Its activations as the target states them: the model's to state.
        if let Some(act) = target.act {
            let s = served.program().expect("served by a program");
            let acted = s
                .program
                .target_acts(&s.knobs)
                .map_err(|e| said(&e))?
                .into_values()
                .any(|a| a == act);
            if !acted {
                return Err(said(&format!(
                    "the model computes over {:?} at no {act:?}: it states how it computes \
                     over what it holds (`model(..., acts = ...)`)",
                    target.dtype
                )));
            }
        }
        Ok(served)
    }

    /// The program `program` served under `name` by `knobs`, deployed as
    /// `deploy`: its model's facts the program's.
    pub(crate) fn of_served(
        program: Arc<Program>,
        name: &str,
        knobs: Knobs,
        deploy: Deploy,
        digest: String,
    ) -> Result<Deployment, Refused> {
        let drafters: Vec<String> = program.exclusive().iter().flatten().cloned().collect();
        let weightless = program.weightless().clone();
        let (spelled, pinned, roles) = program
            .tokenizers()
            .values()
            .next()
            .map(|(spec, _)| {
                let pinned = spec
                    .specials
                    .iter()
                    .map(|(t, id)| (t.clone(), *id))
                    .collect();
                let roles = spec
                    .roles
                    .iter()
                    .map(|(role, t)| (role.clone(), t.clone()))
                    .collect();
                (spec.vocab, pinned, roles)
            })
            .unwrap_or_default();
        // Its vocabulary as an inferlet sizes a distribution: the width of
        // the logits it scores, padded past the ids its tokenizer spells.
        let traced = program
            .trace(name, Platform::Cuda, &knobs)
            .map_err(|e| Refused(format!("{e:#}")))?;
        let vocab = logits_width(&traced).unwrap_or(spelled);
        let mut marked = std::collections::BTreeMap::new();
        for (part, media) in program.media(&knobs) {
            let poem::star::Media::Image(image) = media;
            if let Some(m) = image.markers {
                let mut group = vec![m.prefix, m.placeholder, m.suffix];
                group.retain(|marker| !marker.is_empty());
                marked.insert(part, vec![group]);
            }
        }
        let id = Path::new(program.entry())
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(program.entry())
            .to_string();
        let model = Model {
            id: id.clone(),
            mini: false,
            parts: program
                .parts()
                .filter(|p| !drafters.iter().any(|d| d == p) && !weightless.contains(*p))
                .map(str::to_string)
                .collect(),
            drafters: drafters
                .into_iter()
                .filter(|d| !weightless.contains(d))
                .collect(),
            taps: false,
            // A program states no template: a driver assembles its turns.
            template: None,
            tokenizer: poem::star::Tokenizer {
                markers: Vec::new(),
                pinned,
                roles,
                parts: marked,
            },
            arch: id,
            layers: knobs.layers.or(program.depth()).unwrap_or(0),
            vocab,
            configs: Vec::new(),
            spec_config: None,
        };
        Ok(Deployment {
            name: name.to_string(),
            origin: Origin::Program(Arc::new(Served {
                program,
                knobs,
                digest,
                artifact: false,
            })),
            model,
            deploy,
        })
    }

    /// This deployment's model, by what serves it, deployed as `deploy`: a
    /// package's under the name its slug spells, a program's under its own.
    #[must_use]
    pub fn with(&self, deploy: Deploy) -> Deployment {
        let (name, origin) = match &self.origin {
            Origin::Package(_) => (self.model.name(&deploy), self.origin.clone()),
            // A program serves its checkpoint as stored: only its kv is the
            // deployment's to change.
            Origin::Program(s) => (
                self.name.clone(),
                Origin::Program(Arc::new(Served {
                    program: Arc::clone(&s.program),
                    knobs: Knobs {
                        kv: Some(deploy.kv),
                        ..s.knobs.clone()
                    },
                    digest: s.digest.clone(),
                    artifact: s.artifact,
                })),
            ),
        };
        Deployment {
            name,
            origin,
            model: self.model.clone(),
            deploy,
        }
    }

    /// The older package serving it, where one does.
    #[must_use]
    pub fn package(&self) -> Option<&Arc<Package>> {
        match &self.origin {
            Origin::Package(p) => Some(p),
            Origin::Program(_) => None,
        }
    }

    /// The program serving it, where one does.
    #[must_use]
    pub fn program(&self) -> Option<&Served> {
        match &self.origin {
            Origin::Package(_) => None,
            Origin::Program(s) => Some(s),
        }
    }

    /// What serves it, as an artifact's stamp records it: the package's
    /// name, or the program's entry.
    #[must_use]
    pub fn origin_name(&self) -> &str {
        match &self.origin {
            Origin::Package(p) => p.name(),
            Origin::Program(s) => s.program.entry(),
        }
    }

    /// A digest of what serves it: the package's, or every file of the
    /// program's.
    #[must_use]
    pub fn digest(&self) -> String {
        match &self.origin {
            Origin::Package(p) => p.digest(),
            Origin::Program(s) => s.digest.clone(),
        }
    }

    /// How it reads a still, where it reads stills. A program's still
    /// marked by no tokens (`media.image(..., markers = ...)`) is read by no
    /// host splice: none, here.
    pub fn image(&self) -> Result<Option<poem::star::ImageSpec>, Refused> {
        match &self.origin {
            Origin::Package(p) => p
                .image(&self.model.id, &self.deploy)
                .map_err(|why| Refused(format!("{why:#}"))),
            Origin::Program(s) => Ok(served_image(s).map(|(image, m)| poem::star::ImageSpec {
                patch: image.patch,
                block: image.block,
                mrope: image.mrope,
                row_end: image.row_end,
                end: image.end,
                prefix: m.prefix,
                placeholder: m.placeholder,
                suffix: m.suffix,
            })),
        }
    }

    /// The size an `h` × `w` still is framed to before it is read, under
    /// `budget` (`still` or `video`; a program frames both alike).
    pub fn frame(&self, h: u32, w: u32, budget: &str) -> Result<(u32, u32), Refused> {
        Ok(self.laid(h, w, budget)?.canvas)
    }

    /// How an `h` × `w` still is laid out on that frame; a package stretches
    /// it to the whole.
    pub fn laid(&self, h: u32, w: u32, budget: &str) -> Result<poem::star::Laid, Refused> {
        let laid = match &self.origin {
            Origin::Package(p) => p
                .frame(&self.model.id, &self.deploy, h, w, budget)
                .map(poem::star::Laid::stretched),
            Origin::Program(s) => {
                let Some((image, _)) = served_image(s) else {
                    return Err(Refused(format!("`{}` reads no stills", self.name)));
                };
                image.resize.laid(h, w)
            }
        };
        laid.map_err(|why| Refused(format!("{why:#}")))
    }

    /// The model admits the deployment and its trace builds and shards.
    pub fn check(&self, platform: Platform) -> Result<(), Refused> {
        if self.package().is_some() {
            self.model
                .admits(&self.deploy)
                .map_err(|why| Refused(format!("{why:#}")))?;
        }
        self.try_trace(platform).map(drop)
    }

    /// The trace its package or program records, as one rank runs it
    /// unlowered.
    pub fn recorded(&self, platform: Platform) -> Result<Trace, Refused> {
        match &self.origin {
            Origin::Package(p) => p.trace(&self.model.id, &self.deploy, &self.name, platform),
            Origin::Program(s) => s.program.trace(&self.name, platform, &s.knobs),
        }
        .map_err(|why| Refused(format!("{why:#}")))
    }

    pub fn try_trace(&self, platform: Platform) -> Result<Trace, Refused> {
        let trace = self.recorded(platform)?;
        lowered(trace, &self.deploy).map_err(Refused)
    }

    /// [`Deployment::try_trace`], panicking: for a listed deployment, which builds.
    #[must_use]
    pub fn trace(&self, platform: Platform) -> Trace {
        self.try_trace(platform)
            .unwrap_or_else(|why| panic!("`{}` does not build: {why}", self.name))
    }

    pub fn contract(
        &self,
        src: &ztensor::Source,
        platform: Platform,
    ) -> Result<ModelContract, poem::import::Error> {
        whole(self.deploy.tp)?;
        match &self.origin {
            Origin::Package(p) => {
                p.import_lazy_lowered(&self.model.id, &self.deploy, src, platform, || {
                    self.lowering(platform)
                })
            }
            Origin::Program(s) if s.artifact => {
                let trace =
                    self.try_trace(platform)
                        .map_err(|why| poem::import::Error::Illegible {
                            name: self.name.clone(),
                            detail: why.0,
                        })?;
                poem::import::own_contract(src, &trace.params, self.deploy.tp, platform)
            }
            Origin::Program(s) => {
                s.program
                    .import_lowered(src, platform, &s.knobs, &self.lowering(platform))
            }
        }
    }

    /// What the compiler decides of this deployment's weights that its
    /// import stores so: nothing where it does not trace. It costs a trace
    /// and follows from the deployment's description alone, so each is
    /// lowered once a process, keyed by its package's content.
    pub fn lowering(&self, platform: Platform) -> poem::Lowering {
        type Key = (String, String, Deploy, Platform);
        static LOWERED: LazyLock<std::sync::Mutex<std::collections::HashMap<Key, poem::Lowering>>> =
            LazyLock::new(Default::default);
        let key = (
            self.digest(),
            self.model.id.clone(),
            self.deploy.clone(),
            platform,
        );
        if let Some(lowering) = LOWERED.lock().ok().and_then(|held| held.get(&key).cloned()) {
            return lowering;
        }
        let lowering = self
            .recorded(platform)
            .map(|trace| lowering_of(&trace, self.deploy.tp))
            .unwrap_or_default();
        if let Ok(mut held) = LOWERED.lock() {
            held.insert(key, lowering.clone());
        }
        lowering
    }

    /// Whether this deployment may read `src`: false only where
    /// [`Deployment::contract`] refuses it, for no format of its package
    /// takes the checkpoint by its header facts (`Package::may_read`).
    #[must_use]
    pub fn may_read(&self, src: &ztensor::Source, platform: Platform) -> bool {
        match &self.origin {
            Origin::Package(p) => p.may_read(&self.model.id, &self.deploy, src, platform),
            // A program is bound to the checkpoint it serves when made.
            Origin::Program(_) => true,
        }
    }

    /// What an older package states of itself as a generative model
    /// (`generation(...)`); none for a program, which states its facts by
    /// name ([`Deployment::facts`]).
    pub fn try_generative(&self) -> Result<Option<Generative>, Refused> {
        match &self.origin {
            Origin::Package(p) => p
                .generative(&self.model.id, &self.deploy)
                .map_err(|why| Refused(format!("{why:#}"))),
            Origin::Program(_) => Ok(None),
        }
    }

    /// Each denoiser input a prompt makes, by the input's name: a program's
    /// `model(..., conditions = ...)`; none for an older package.
    #[must_use]
    pub fn conditions(&self) -> Vec<(String, poem::generative::Condition)> {
        match &self.origin {
            Origin::Package(_) => Vec::new(),
            Origin::Program(p) => p.program.conditions(),
        }
    }

    /// The facts it states by name for its guests, in name order: a
    /// program's `model(..., facts = ...)`, an older package's generative
    /// facts by the names a program states them by.
    pub fn facts(&self) -> Result<poem::facts::Facts, Refused> {
        match &self.origin {
            Origin::Package(_) => Ok(self
                .try_generative()?
                .map(|g| g.facts())
                .unwrap_or_default()),
            Origin::Program(p) => Ok(p.program.stated_facts()),
        }
    }

    /// [`Deployment::try_generative`], panicking: for a listed deployment.
    #[must_use]
    pub fn generative(&self) -> Option<Generative> {
        self.try_generative()
            .unwrap_or_else(|why| panic!("`{}` states no generative facts: {why}", self.name))
    }

    /// This miniature at the depth and routed expert count `src`'s
    /// configuration states, where its package lays out other weights at
    /// them than at its own: a checkpoint cut to other counts than listed.
    #[must_use]
    pub fn cut(&self, src: &ztensor::Source, platform: Platform) -> Option<Deployment> {
        let package = self.package()?;
        if !self.model.mini {
            return None;
        }
        let count = |keys: &[&str]| {
            keys.iter()
                .flat_map(|key| [(*key).to_string(), format!("text_config.{key}")])
                .find_map(|path| poem::import::format::stated(src, &path))
                .filter(|n| n.fract() == 0.0 && *n >= 1.0 && *n <= f64::from(u32::MAX))
                .map(|n| n as u32)
        };
        let deploy = Deploy {
            layers: count(&["num_hidden_layers"]).filter(|n| *n != self.model.layers),
            experts: count(&["n_routed_experts", "num_experts", "num_local_experts"]),
            ..self.deploy.clone()
        };
        if deploy == self.deploy {
            return None;
        }
        let cut = Deployment::of(Arc::clone(package), &self.model, deploy);
        let params = |d: &Deployment| d.recorded(platform).ok().map(|trace| trace.params);
        let own = params(self)?;
        params(&cut).filter(|cut| *cut != own)?;
        Some(cut)
    }

    /// The marker groups the tokenizer must hold for the parts served.
    #[must_use]
    pub fn markers(&self) -> Vec<Vec<String>> {
        self.model.tokenizer.markers_for(&self.deploy.parts)
    }
}

/// The still a served program reads and the tokens marking it, where it
/// reads marked stills.
fn served_image(s: &Served) -> Option<(poem::star::Image, poem::star::Markers)> {
    s.program.media(&s.knobs).into_values().find_map(|media| {
        let poem::star::Media::Image(image) = media;
        let markers = image.markers.clone()?;
        Some((image, markers))
    })
}

/// The refusal of a deployment no format of which takes a checkpoint by
/// its header facts, which its contract is then not asked for.
fn untaken(deployment: &Deployment) -> poem::import::Error {
    poem::import::Error::Illegible {
        name: deployment.model.id.clone(),
        detail: "no format of it takes this checkpoint by its header facts".to_string(),
    }
}

/// An import reads a whole checkpoint; a split rank bands its share out of an
/// artifact instead.
pub fn whole(tp: u32) -> Result<(), poem::import::Error> {
    if tp == 1 {
        return Ok(());
    }
    Err(poem::import::Error::Illegible {
        name: String::new(),
        detail: format!(
            "an import states the WHOLE checkpoint and this contract is built for {tp} \
             ranks; nothing has banded the file it is reading"
        ),
    })
}

/// The trace each rank of `deploy` runs, from the one the package records:
/// the cuts it leaves to the compiler inferred ([`crate::shard::infer`]),
/// its products of one activation joined ([`crate::pack`]), split across its
/// tensor ranks ([`crate::shard`]), its u4 projections tiled orthogonally
/// after sharding where the platform reads them so ([`crate::tile`]), and its
/// experts across its expert ranks.
pub fn lowered(trace: Trace, deploy: &Deploy) -> Result<Trace, String> {
    lowered_with(trace, deploy, 0)
}

/// [`lowered`], each expert rank holding `replicas` slots past its share of
/// a layer's experts.
pub fn lowered_with(mut trace: Trace, deploy: &Deploy, replicas: u32) -> Result<Trace, String> {
    let (shape, _) = resolved(&mut trace, deploy.tp);
    let trace = crate::pack::pack_as(trace, &shape);
    let trace = crate::shard::shard(trace, deploy.tp).map_err(|why| why.to_string())?;
    let trace = crate::tile::tile(trace);
    crate::expert::lower(trace, deploy.ep, replicas).map_err(|why| why.to_string())
}

/// `trace` with the cuts it leaves to the compiler resolved across `tp`
/// ranks ([`crate::shard::infer::resolve`]), the cuts an import reads it by,
/// and the shape [`crate::pack`] joins its products by: its params as one
/// rank cuts them. One rank's cuts ARE that shape, so they are inferred
/// once, not once for each.
fn resolved(trace: &mut Trace, tp: u32) -> (Vec<poem_ir::Param>, Vec<(String, poem_ir::Split)>) {
    if tp == 1 {
        let cuts = crate::shard::infer::resolve(trace, tp);
        (crate::pack::shape(trace), cuts)
    } else {
        let shape = crate::pack::shape(trace);
        (shape, crate::shard::infer::resolve(trace, tp))
    }
}

/// What [`lowered`] decides of `trace`'s weights that an import across `tp`
/// ranks stores so.
#[must_use]
/// The width of `trace`'s logits, where it scores any.
fn logits_width(trace: &Trace) -> Option<u32> {
    let out = trace.outputs.iter().find(|o| o.name == "logits")?;
    match &trace.values[out.value.0 as usize].ty {
        poem_ir::Ty::Tensor { shape, .. } => match shape.last() {
            Some(poem_ir::Dim::Const(w)) => u32::try_from(*w).ok(),
            _ => None,
        },
        poem_ir::Ty::Struct(_) => None,
    }
}

/// What an artifact's objects state of the weights they are
/// (`ztensor::format::plane_of`): each one's format, by the object's name;
/// none where `src` is no artifact stating it (a release's tensors). An
/// artifact some of whose objects state it and some not, or one stating a
/// format this build does not spell, is refused.
pub fn artifact_formats(src: &ztensor::Source) -> Result<Option<BTreeMap<String, Dtype>>, String> {
    use ztensor::format::plane_of::{PlaneOf, Role};
    let mut formats = BTreeMap::new();
    let mut unstated = Vec::new();
    for name in src.names().filter(|n| !n.starts_with("__meta__/")) {
        let tensor = src
            .tensor(name)
            .map_err(|e| format!("read `{name}`: {e}"))?;
        match PlaneOf::of(tensor.attributes()).map_err(|e| format!("`{name}`: {e}"))? {
            None => unstated.push(name.to_string()),
            Some(PlaneOf { role, .. }) if role != Role::Codes => {}
            Some(PlaneOf { format, .. }) => {
                let dtype = Dtype::ALL
                    .iter()
                    .copied()
                    .find(|d| d.spelling() == format)
                    .ok_or_else(|| {
                        format!("`{name}` is stored `{format}`, a format this build does not spell")
                    })?;
                formats.insert(name.to_string(), dtype);
            }
        }
    }
    if formats.is_empty() {
        return Ok(None);
    }
    if let Some(first) = unstated.first() {
        return Err(format!(
            "the artifact states the format of some planes and not of `{first}` ({} in all)",
            unstated.len()
        ));
    }
    Ok(Some(formats))
}

pub fn lowering_of(trace: &Trace, tp: u32) -> poem::Lowering {
    let mut trace = trace.clone();
    let (shape, cuts) = resolved(&mut trace, tp);
    let joins = crate::pack::joins_as(&trace, &shape);
    let packed = crate::pack::pack_as(trace, &shape);
    // Resolve tiling orthogonally AFTER sharding (Axiom 2.2) so only weights
    // whose per-rank local geometry aligns to `TILED_BAND x TILED_STEP` tile.
    let sharded = crate::shard::shard(packed.clone(), tp).unwrap_or(packed);
    let mut tiled = crate::tile::tiled(&sharded);
    let lowered = crate::tile::tile(sharded);
    // A tiled join's legs are read tiled too, each leg's scales beside its codes.
    for join in &joins {
        if tiled.contains(&join.name) {
            tiled.extend(join.legs.iter().cloned());
        }
    }
    let read = Some(lowered.params.iter().map(|p| p.name.clone()).collect());
    poem::Lowering {
        joins,
        tiled,
        read,
        cuts,
    }
}

/// The rank counts [`Catalog::splits`] tries.
pub const RANKS: [u32; 3] = [2, 4, 8];

pub struct Catalog {
    packages: Vec<Arc<Package>>,
    deployments: Vec<Deployment>,
    splits: OnceLock<Vec<Split>>,
}

/// A listed deployment at one count of [`RANKS`], and whether it builds
/// there: asked of one split when it is named, of all when they are walked.
struct Split {
    deployment: Deployment,
    builds: OnceLock<bool>,
}

impl Split {
    fn builds(&self) -> bool {
        *self
            .builds
            .get_or_init(|| self.deployment.check(Platform::Cuda).is_ok())
    }
}

impl Catalog {
    pub fn new(packages: Vec<Package>) -> Result<Catalog, Refused> {
        let mut catalog = Catalog::empty();
        for package in packages {
            catalog.add(Arc::new(package))?;
        }
        Ok(catalog)
    }

    fn empty() -> Catalog {
        Catalog {
            packages: Vec::new(),
            deployments: Vec::new(),
            splits: OnceLock::new(),
        }
    }

    /// Adds `package`, refused if it holds a model or lists a deployment
    /// another package already does.
    fn add(&mut self, package: Arc<Package>) -> Result<(), Refused> {
        let manifest = package.manifest();
        if let Some(taken) = manifest.models.iter().find(|m| self.model(&m.id).is_some()) {
            return Err(Refused(format!(
                "the package `{}` holds `{}`, which another package already holds",
                package.name(),
                taken.id
            )));
        }
        let mut deployments = Vec::new();
        for (id, deploy) in &manifest.deployments {
            let model = manifest.model(id).ok_or_else(|| {
                Refused(format!(
                    "the package `{}` lists a deployment of `{id}`, which it holds no model of",
                    package.name()
                ))
            })?;
            deployments.push(Deployment::of(Arc::clone(&package), model, deploy.clone()));
        }
        self.packages.push(package);
        self.deployments.extend(deployments);
        Ok(())
    }

    /// The catalog of `tree`, a package that does not load left out and reported.
    pub fn of_tree(tree: &Tree) -> (Catalog, Vec<Refused>) {
        let mut catalog = Catalog::empty();
        let mut refused = Vec::new();
        for (name, files) in tree.packages.iter().filter(|(_, files)| !is_program(files)) {
            let added = loaded(name, files, &tree.library)
                .and_then(|package| catalog.add(Arc::new(package)));
            if let Err(why) = added {
                refused.push(why);
            }
        }
        (catalog, refused)
    }

    /// The package `name` of `tree` alone, with the `//lib/` files it loads:
    /// what serving it reads, no other package loaded. `None` when the tree
    /// holds no package of that name. Unlike [`Catalog::of_tree`] it does not
    /// see the other packages, so it cannot refuse a model two packages hold.
    pub fn one_of_tree(tree: &Tree, name: &str) -> Option<Result<Package, Refused>> {
        let (_, files) = tree
            .packages
            .iter()
            .find(|(n, files)| n == name && !is_program(files))?;
        Some(loaded(name, files, &tree.library))
    }

    pub fn from_tree(tree: &Tree) -> Result<Catalog, Refused> {
        let (catalog, refused) = Catalog::of_tree(tree);
        match refused.into_iter().next() {
            None => Ok(catalog),
            Some(why) => Err(why),
        }
    }

    pub fn from_dir(root: &Path) -> Result<Catalog, Refused> {
        Catalog::from_tree(&Tree::read(root)?)
    }

    #[must_use]
    pub fn packages(&self) -> &[Arc<Package>] {
        &self.packages
    }

    #[must_use]
    pub fn package(&self, name: &str) -> Option<&Arc<Package>> {
        self.packages.iter().find(|p| p.name() == name)
    }

    #[must_use]
    pub fn package_of(&self, id: &str) -> Option<&Arc<Package>> {
        self.packages
            .iter()
            .find(|package| package.manifest().model(id).is_some())
    }

    #[must_use]
    pub fn model(&self, id: &str) -> Option<(&Arc<Package>, &Model)> {
        self.packages
            .iter()
            .find_map(|package| package.manifest().model(id).map(|model| (package, model)))
    }

    pub fn models(&self) -> impl Iterator<Item = (&Arc<Package>, &Model)> {
        self.packages
            .iter()
            .flat_map(|package| package.manifest().models.iter().map(move |m| (package, m)))
    }

    /// The listed deployments, each on one rank.
    pub fn deployments(&self) -> impl Iterator<Item = &Deployment> {
        self.deployments.iter()
    }

    /// A few of [`Catalog::deployments`], in listed order: the first of each
    /// model's, and each that brings a setting no row before it did (a
    /// weight precision, the KV dtype, a rank count, a part, a drafter, a
    /// YaRN stretch, a tap, a cut). What a test checks of the deployments
    /// short of every one: each forward, and each setting on some forward;
    /// a model at each of its settings is what the whole catalog adds.
    pub fn deployment_sample(&self) -> impl Iterator<Item = &Deployment> {
        let mut models: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        self.deployments.iter().filter(move |row| {
            let deploy = &row.deploy;
            let mut settings: Vec<String> = deploy
                .weights
                .iter()
                .map(|precision| format!("weights={precision:?}"))
                .collect();
            settings.push(format!("kv={:?}", deploy.kv));
            settings.push(format!("tp={}", deploy.tp));
            settings.push(format!("ep={}", deploy.ep));
            settings.extend(deploy.parts.iter().map(|part| format!("part={part}")));
            settings.push(format!("drafter={}", deploy.drafter.is_some()));
            settings.push(format!("yarn={}", deploy.yarn.is_some()));
            settings.push(format!("tap={}", deploy.tap.is_some()));
            settings.push(format!(
                "cut={}",
                deploy.layers.is_some() || deploy.experts.is_some()
            ));
            let mut brings = models.insert(row.model.id.as_str());
            for setting in settings {
                brings |= seen.insert(setting);
            }
            brings
        })
    }

    /// The listed deployments at every count of [`RANKS`] they shard across.
    pub fn splits(&self) -> impl Iterator<Item = &Deployment> {
        let splits = self.split_rows();
        if splits.iter().any(|split| split.builds.get().is_none()) {
            let next = std::sync::atomic::AtomicUsize::new(0);
            on_threads(splits.len(), || {
                while let Some(split) =
                    splits.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    split.builds();
                }
            });
        }
        splits
            .iter()
            .filter(|split| split.builds())
            .map(|split| &split.deployment)
    }

    /// Every split candidate, none of them built yet.
    /// A few of [`Catalog::splits`] a model: the first of its deployments
    /// split across the fewest of [`RANKS`] that builds, and the first
    /// split across the most. What a test checks of a split, short of every
    /// split: a model's splits are one forward banded at a count, so the
    /// shapes they take repeat across its schemas and the counts between.
    pub fn split_sample(&self) -> impl Iterator<Item = &Deployment> {
        let splits = self.split_rows();
        let (few, most) = (RANKS[0], RANKS[RANKS.len() - 1]);
        let mut groups: Vec<((&str, u32), Vec<usize>)> = Vec::new();
        for (at, split) in splits.iter().enumerate() {
            let tp = split.deployment.deploy.tp;
            if tp != few && tp != most {
                continue;
            }
            let key = (split.deployment.model.id.as_str(), tp);
            match groups.iter_mut().find(|(k, _)| *k == key) {
                Some((_, ats)) => ats.push(at),
                None => groups.push((key, vec![at])),
            }
        }
        let picked: Vec<std::sync::Mutex<Option<usize>>> =
            groups.iter().map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        on_threads(groups.len(), || {
            loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((_, ats)) = groups.get(idx) else {
                    break;
                };
                let first = ats.iter().copied().find(|&at| splits[at].builds());
                *picked[idx].lock().expect("sample slot") = first;
            }
        });
        let mut ats: Vec<usize> = picked
            .into_iter()
            .filter_map(|m| m.into_inner().expect("sample slot"))
            .collect();
        ats.sort_unstable();
        ats.into_iter().map(move |at| &splits[at].deployment)
    }

    fn split_rows(&self) -> &[Split] {
        self.splits.get_or_init(|| {
            self.split_candidates()
                .map(|deployment| Split {
                    deployment,
                    builds: OnceLock::new(),
                })
                .collect()
        })
    }

    /// `f` over every listed deployment and each split the model admits,
    /// with its trace on `platform`, where that builds (and shards): a
    /// sweep that traces the whole catalog, tracing each once, on up to 32
    /// threads (a trace of a large model is most of a second, and the
    /// catalog lists hundreds, each at every count of [`RANKS`]). The
    /// results come back in the order the deployments list.
    pub fn sweep<T: Send>(
        &self,
        platform: Platform,
        f: impl Fn(&Deployment, Trace) -> T + Sync,
    ) -> Vec<T> {
        let items: Vec<Deployment> = self
            .deployments
            .iter()
            .cloned()
            .chain(
                self.split_candidates()
                    .filter(|split| split.model.admits(&split.deploy).is_ok()),
            )
            .collect();
        sweep_over(items.iter(), platform, f)
    }

    /// Each listed deployment at every count of [`RANKS`], whether or not
    /// it shards across them.
    fn split_candidates(&self) -> impl Iterator<Item = Deployment> + '_ {
        self.deployments.iter().flat_map(|whole| {
            RANKS.into_iter().map(|tp| {
                let deploy = Deploy {
                    tp,
                    ..whole.deploy.clone()
                };
                whole.with(deploy)
            })
        })
    }

    /// A listed deployment or one of its splits, by name.
    #[must_use]
    pub fn deployment(&self, name: &str) -> Option<&Deployment> {
        self.deployments().find(|d| d.name == name).or_else(|| {
            self.split_rows()
                .iter()
                .find(|split| split.deployment.name == name)
                .filter(|split| split.builds())
                .map(|split| &split.deployment)
        })
    }

    /// The deployment `name` spells, listed or not.
    #[must_use]
    pub fn parse(&self, name: &str) -> Option<Deployment> {
        self.packages.iter().find_map(|package| {
            let (model, deploy) = package.manifest().parse(name)?;
            Some(Deployment::of(Arc::clone(package), model, deploy))
        })
    }

    /// The contract `trace`'s params land from `checkpoint` by: a stamped artifact's own
    /// planes, else the import contract of the deployment `trace` names.
    pub fn contract_for(&self, trace: &Trace, checkpoint: &Path) -> Result<ModelContract, String> {
        let said = |error: &dyn std::fmt::Display| format!("{error:#}");
        let source = checkpoint::file::snapshot::open(checkpoint)
            .map_err(|e| format!("open the checkpoint {checkpoint:?}: {e}"))?;
        if let Some(stamp) = checkpoint::file::serve::stamp_of(checkpoint).map_err(|e| said(&e))? {
            if stamp.package.is_empty() {
                return Err(format!(
                    "{checkpoint:?} names no model package; import the checkpoint again with \
                     this build"
                ));
            }
            let package = self.package(&stamp.package).ok_or_else(|| {
                format!(
                    "{checkpoint:?} was imported with the package `{}`, which this build's \
                     catalog does not hold",
                    stamp.package
                )
            })?;
            return stamped_contract(package, &stamp, &source, trace, checkpoint);
        }
        let (base_name, stage_tp) = strip_pp_suffix(&trace.name);
        let deployment = self.parse(base_name).ok_or_else(|| {
            format!(
                "{:?} names no deployment of a model this build ships, so a checkpoint's \
                 tensors cannot be mapped onto its params",
                trace.name
            )
        })?;
        let ranks = stage_tp
            .unwrap_or(deployment.deploy.tp)
            .max(deployment.deploy.ep);
        if ranks > 1 {
            return Err(format!(
                "{:?} is a {ranks}-rank deployment and {checkpoint:?} is an unconverted \
                 checkpoint: the ranks band their shares out of a stamped artifact, so convert \
                 it first (`ztensor import`) and serve the artifact",
                trace.name
            ));
        }
        deployment
            .contract(&source, trace.platform)
            .map_err(|error| {
                format!(
                    "the import contract for {:?} does not fit {checkpoint:?}: {error}",
                    trace.name
                )
            })
    }

    pub fn published(&self) -> impl Iterator<Item = &Published> {
        self.packages
            .iter()
            .flat_map(|package| package.manifest().published.iter())
    }

    /// The listed deployments, the most likely to read a checkpoint first: whole
    /// models before miniatures (which read a prefix of the whole's planes), then
    /// the most parts and drafter, then package order.
    #[must_use]
    pub fn candidates(&self) -> Vec<&Deployment> {
        let mut candidates: Vec<&Deployment> = self.deployments().collect();
        candidates.sort_by_key(|d| {
            (
                d.model.mini,
                std::cmp::Reverse(d.deploy.parts.len() + usize::from(d.deploy.drafter.is_some())),
            )
        });
        candidates
    }

    /// [`Catalog::candidates`] as `src` is read: a miniature listed at
    /// another depth or expert count than `src`'s configuration states is
    /// tried cut to them instead, after every deployment read as listed.
    #[must_use]
    pub fn candidates_of(&self, src: &ztensor::Source, platform: Platform) -> Vec<Deployment> {
        let (mut listed, mut cuts) = (Vec::new(), Vec::new());
        for d in self.candidates() {
            match d.cut(src, platform) {
                Some(cut) => cuts.push(cut),
                None => listed.push(d.clone()),
            }
        }
        listed.append(&mut cuts);
        listed
    }

    pub fn fits<'a>(
        &'a self,
        src: &'a ztensor::Source,
        platform: Platform,
    ) -> impl Iterator<Item = (Deployment, Result<ModelContract, poem::import::Error>)> + 'a {
        self.candidates_of(src, platform).into_iter().map(move |d| {
            let read = match d.may_read(src, platform) {
                true => d.contract(src, platform),
                false => Err(untaken(&d)),
            };
            (d, read)
        })
    }

    /// The listed deployment that reads `src` as stored.
    pub fn identify(&self, src: &ztensor::Source, platform: Platform) -> Result<&str, Unmatched> {
        let mut misses: Vec<(String, String)> = Vec::new();
        for deployment in self.candidates() {
            let read = match deployment.may_read(src, platform) {
                true => deployment.contract(src, platform),
                false => Err(untaken(deployment)),
            };
            match read {
                Ok(contract) => match requantizes(&contract) {
                    None => return Ok(&deployment.name),
                    Some(plane) => misses.push((
                        deployment.name.clone(),
                        format!(
                            "reads this checkpoint only by re-quantizing `{plane}` from the form \
                             it is stored in; a second quantization is taken by `--deployment`, \
                             not by identification"
                        ),
                    )),
                },
                Err(why) => misses.push((deployment.name.clone(), why.to_string())),
            }
        }
        Err(Unmatched { misses })
    }

    /// The trace of the model `id`, listed or not, on one rank: the engines' test geometries.
    #[must_use]
    pub fn trace_of(&self, id: &str, w: Dtype, kv: Dtype, platform: Platform) -> Trace {
        let package = self
            .package_of(id)
            .unwrap_or_else(|| panic!("no package holds `{id}`"));
        package
            .trace(id, &one_rank(w, kv), id, platform)
            .unwrap_or_else(|why| panic!("`{id}` does not trace: {why:#}"))
    }

    pub fn import_of(
        &self,
        id: &str,
        w: Dtype,
        kv: Dtype,
        src: &ztensor::Source,
        platform: Platform,
    ) -> Result<ModelContract, poem::import::Error> {
        let package = self
            .package_of(id)
            .unwrap_or_else(|| panic!("no package holds `{id}`"));
        let lowering = package
            .trace(id, &one_rank(w, kv), id, platform)
            .map(|trace| lowering_of(&trace, 1))
            .unwrap_or_default();
        package.import_lowered(id, &one_rank(w, kv), src, platform, &lowering)
    }

    /// The package of `id` with its `function` renamed `whole_<function>` and
    /// `source` appended beside it: a part of a model traced or read alone.
    pub fn replacing(&self, id: &str, function: &str, source: &str) -> Result<Package, String> {
        let package = self
            .package_of(id)
            .ok_or_else(|| format!("no package holds `{id}`"))?;
        let stated = format!("def {function}(");
        let has_top_level = |text: &str| {
            text.starts_with(&stated) || text.lines().any(|line| line.starts_with(&stated))
        };
        if !package.files().any(|(_, text)| has_top_level(text)) {
            return Err(format!("`{id}`'s package defines no `{function}`"));
        }
        let renamed = format!("def whole_{function}(");
        let files: Vec<(String, String)> = package
            .files()
            .map(|(name, text)| {
                let text = if has_top_level(text) {
                    let rewritten: String = text
                        .split_inclusive('\n')
                        .map(|line| {
                            if let Some(rest) = line.strip_prefix(&stated) {
                                format!("{renamed}{rest}")
                            } else {
                                line.to_string()
                            }
                        })
                        .collect();
                    rewritten + "\n" + source
                } else {
                    text.to_string()
                };
                (name.to_string(), text)
            })
            .collect();
        let files: Vec<(&str, &str)> = files
            .iter()
            .map(|(f, s)| (f.as_str(), s.as_str()))
            .collect();
        Package::new(package.name(), &files).map_err(|why| format!("{why:#}"))
    }
}

/// The contract `checkpoint`, an artifact stamped with `package`, holds for
/// `trace`: what [`Catalog::contract_for`] answers of a stamped artifact,
/// from its package alone.
pub fn stamped_contract(
    package: &Package,
    stamp: &checkpoint::serving::Stamp,
    source: &ztensor::Source,
    trace: &Trace,
    checkpoint: &Path,
) -> Result<ModelContract, String> {
    let (base_name, stage_tp) = strip_pp_suffix(&trace.name);
    let (_, deploy) = package.manifest().parse(base_name).ok_or_else(|| {
        format!(
            "{:?} names no deployment of the package `{}` {checkpoint:?} carries",
            trace.name,
            package.name()
        )
    })?;
    let tp = stage_tp.unwrap_or(deploy.tp);
    poem::import::own_contract(source, &trace.params, tp, trace.platform).map_err(|error| {
        if let poem::import::Error::Missing(ref missing) = error
            && ((!stamp.package_digest.is_empty() && stamp.package_digest != package.digest())
                || poem::import::is_older_layout_plane(source, missing))
        {
            let model = if stamp.deployment.is_empty() {
                trace.name.as_str()
            } else {
                stamp.deployment.as_str()
            };
            return format!(
                "this package was imported with an older layout; re-import with \
                     `ztensor import --force {model}` ({checkpoint:?} misses `{missing}`)"
            );
        }
        format!(
            "{checkpoint:?} does not hold every plane of {:?}: {error}",
            trace.name
        )
    })
}

fn strip_pp_suffix(name: &str) -> (&str, Option<u32>) {
    let (without_tp, stage_tp) = if let Some((prefix, tp_str)) = name.rsplit_once("-tp")
        && !tp_str.is_empty()
        && tp_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(tp) = tp_str.parse::<u32>()
        && tp > 1
    {
        (prefix, Some(tp))
    } else {
        (name, None)
    };
    if let Some((base, rest)) = without_tp.rsplit_once("-pp")
        && let Some((stage, total)) = rest.split_once("of")
        && !stage.is_empty()
        && !total.is_empty()
        && stage.bytes().all(|b| b.is_ascii_digit())
        && total.bytes().all(|b| b.is_ascii_digit())
    {
        return (base, stage_tp);
    }
    (name, None)
}

/// Whether `files`, a package of a tree, are a program's entry instead
/// (`MODEL = model(...)`, one file at the top of the models directory): one
/// `Program::open` reads alone, never a package of the catalog. A tree holds
/// it as it holds the packages, so one written over a package replaces it.
fn is_program(files: &[(String, String)]) -> bool {
    matches!(files, [(_, text)] if poem::star::is_entry(text))
}

/// The package `name` of `files` and the `library` it may load.
fn loaded(
    name: &str,
    files: &[(String, String)],
    library: &[(String, String)],
) -> Result<Package, Refused> {
    let files: Vec<(&str, &str)> = files
        .iter()
        .chain(library)
        .map(|(f, s)| (f.as_str(), s.as_str()))
        .collect();
    Package::new(name, &files)
        .map_err(|why| Refused(format!("the package `{name}` does not load: {why:#}")))
}

/// Packages as a directory holds them: each one's files, and the `//lib/`
/// files every package may load.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tree {
    pub packages: Vec<(String, Vec<(String, String)>)>,
    pub library: Vec<(String, String)>,
}

pub const LIBRARY: &str = "//lib/";

impl Tree {
    pub fn read(root: &Path) -> Result<Tree, Refused> {
        let io = |what: &str, why: std::io::Error| Refused(format!("{what}: {why}"));
        let mut library = Vec::new();
        let lib = root.join("lib");
        if lib.is_dir() {
            walk(&lib, LIBRARY, &mut library)?;
        }
        library.sort();
        let mut packages = Vec::new();
        let dirs = std::fs::read_dir(root).map_err(|why| io(&format!("read {root:?}"), why))?;
        for dir in dirs {
            let dir = dir
                .map_err(|why| io(&format!("read {root:?}"), why))?
                .path();
            // A package is a `.poem` file, or a directory of them, `lib/`
            // excepted.
            if let Some(name) = one_file(&dir) {
                let text = std::fs::read_to_string(&dir)
                    .map_err(|why| io(&format!("read {dir:?}"), why))?;
                let file = format!("{name}.poem");
                packages.push((name, vec![(file, text)]));
                continue;
            }
            if !is_package(&dir) {
                continue;
            }
            let name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Refused(format!("{dir:?} is no package name")))?;
            return Err(Refused(format!(
                "directory package `{name}/` is forbidden; declare each model in a single `{name}.poem` file"
            )));
        }
        packages.sort();
        Ok(Tree { packages, library })
    }

    /// This tree with `files` written over it, each named by its path under a
    /// models directory: `glm5.poem`, `mimo2/model.poem` or `lib/nn.poem`.
    pub fn overlay(
        mut self,
        files: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Tree, Refused> {
        for (path, text) in files {
            let (dir, file) = path.rsplit_once('/').unwrap_or(("", &path));
            let stem = file.strip_suffix(".poem").filter(|stem| !stem.is_empty());
            let Some(stem) = stem else {
                return Err(Refused(format!("`{path}` is no `.poem` file")));
            };
            if dir == "lib" || dir.starts_with("lib/") {
                let name = format!("{LIBRARY}{}", &path["lib/".len()..]);
                put(&mut self.library, name, text);
            } else if dir.is_empty() {
                let at = package_at(&mut self.packages, stem);
                *at = vec![(file.to_string(), text)];
            } else if dir.contains('/') {
                return Err(Refused(format!(
                    "`{path}` is too deep: a package is a `.poem` file or a directory of them"
                )));
            } else {
                put(package_at(&mut self.packages, dir), file.to_string(), text);
            }
        }
        self.packages.sort();
        self.library.sort();
        Ok(self)
    }
}

/// The files of the package `name`, a new one if the tree has none.
fn package_at<'a>(
    packages: &'a mut Vec<(String, Vec<(String, String)>)>,
    name: &str,
) -> &'a mut Vec<(String, String)> {
    let at = match packages.iter().position(|(n, _)| n == name) {
        Some(at) => at,
        None => {
            packages.push((name.to_string(), Vec::new()));
            packages.len() - 1
        }
    };
    &mut packages[at].1
}

fn put(files: &mut Vec<(String, String)>, name: String, text: String) {
    match files.iter_mut().find(|(n, _)| *n == name) {
        Some(file) => file.1 = text,
        None => files.push((name, text)),
    }
}

fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, String)>) -> Result<(), Refused> {
    let entries = std::fs::read_dir(dir).map_err(|why| Refused(format!("read {dir:?}: {why}")))?;
    for entry in entries {
        let path = entry
            .map_err(|why| Refused(format!("read {dir:?}: {why}")))?
            .path();
        let Some(file) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            walk(&path, &format!("{prefix}{file}/"), out)?;
        } else if file.ends_with(".poem") {
            let text = std::fs::read_to_string(&path)
                .map_err(|why| Refused(format!("read {path:?}: {why}")))?;
            out.push((format!("{prefix}{file}"), text));
        }
    }
    Ok(())
}

#[must_use]
pub fn one_rank(w: Dtype, kv: Dtype) -> Deploy {
    Deploy {
        weights: vec![w.into()],
        kv,
        tp: 1,
        ep: 1,
        parts: Vec::new(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    }
}

/// The plane an import would quantize a second time, if any.
#[must_use]
pub fn requantizes(contract: &ModelContract) -> Option<String> {
    use checkpoint::types::Encoding;
    contract.tensors.iter().find_map(|stored| {
        let name = stored.name.strip_suffix(".stored")?;
        if !matches!(stored.encoding, Encoding::Quant(_)) {
            return None;
        }
        let published = contract.tensors.iter().find(|t| t.name == name)?;
        matches!(published.encoding, Encoding::Quant(_)).then(|| name.to_string())
    })
}

/// No listed deployment reads a checkpoint, and why each does not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unmatched {
    pub misses: Vec<(String, String)>,
}

impl std::fmt::Display for Unmatched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "this checkpoint matches no deployment this build ships")?;
        for (deployment, why) in &self.misses {
            write!(f, "\n  {deployment}: {why}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Unmatched {}

/// The `models/` the tests and the tuners read: the directory
/// `PIE_MODELS_DIR` names (a binary run away from any), else that of the
/// checkout the working directory is in, as cargo runs a test of any profile,
/// else what pie finds as `share/pie/models` (`daemon::paths::share_dirs`).
/// The checkout comes before an installed share: an edit to its
/// `models/*.poem` is what its tests check.
///
/// # Panics
///
/// When `PIE_MODELS_DIR` is unset and neither a checkout around the working
/// directory nor any of the share directories holds a `models/`: the message
/// names each place looked.
#[must_use]
pub fn models_dir() -> &'static Path {
    static DIR: LazyLock<std::path::PathBuf> = LazyLock::new(|| {
        if let Some(dir) = std::env::var_os("PIE_MODELS_DIR") {
            return dir.into();
        }
        let checkout = std::env::current_dir().ok().and_then(|dir| {
            dir.ancestors()
                .find(|dir| dir.join(FIXTURES).is_dir())
                .map(|checkout| checkout.join("models"))
        });
        #[cfg(not(target_arch = "wasm32"))]
        let shared = daemon::paths::share_dirs("models");
        #[cfg(target_arch = "wasm32")]
        let shared = Vec::new();
        let looked: Vec<std::path::PathBuf> = checkout.into_iter().chain(shared).collect();
        match looked.iter().find(|dir| dir.is_dir()) {
            Some(dir) => dir.clone(),
            None => panic!(
                "no models: none of {looked:?} is a directory, and PIE_MODELS_DIR names none"
            ),
        }
    });
    &DIR
}

/// The tests' own packages, in a checkout.
const FIXTURES: &str = "crates/poem-compiler/tests/fixtures";

static REPOSITORY_CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    let dir = models_dir();
    Catalog::from_dir(dir).unwrap_or_else(|why| panic!("the packages under {dir:?}: {why}"))
});

static FIXTURE_CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    let models_dir = models_dir();
    let fixtures_dir = &models_dir.join("..").join(FIXTURES);
    if !fixtures_dir.is_dir() {
        return Catalog::from_tree(&Tree {
            packages: Vec::new(),
            library: Vec::new(),
        })
        .expect("empty fixture catalog");
    }
    let mut library = Vec::new();
    let lib_dir = models_dir.join("lib");
    if lib_dir.is_dir() {
        walk(&lib_dir, LIBRARY, &mut library)
            .unwrap_or_else(|why| panic!("fixture library under {lib_dir:?}: {why}"));
        library.sort();
    }
    let mut tree = Tree::read(fixtures_dir)
        .unwrap_or_else(|why| panic!("test fixtures under {fixtures_dir:?}: {why}"));
    tree.library = library;
    Catalog::from_tree(&tree)
        .unwrap_or_else(|why| panic!("test fixtures under {fixtures_dir:?}: {why}"))
});

/// The repository's `models/`, read from disk: what the tests serve.
pub fn repository() -> &'static Catalog {
    &REPOSITORY_CATALOG
}

/// The deployment `name` names. One both a program's target and an older
/// package's row is the target: the two are held equal until the package
/// goes. A row alone is [`repository`]'s.
#[must_use]
pub fn deployment(name: &str) -> Option<&'static Deployment> {
    target_spelled(name)
        .or_else(|| repository().deployment(name))
        .or_else(|| FIXTURE_CATALOG.deployment(name))
        .or_else(|| spelled(name))
}

/// The target `name` spells, where its stem is an entry ([`entries`]) whose
/// program admits it: an older package's model may share the entry's name and
/// be stored in ways no one target is.
fn target_spelled(name: &str) -> Option<&'static Deployment> {
    let (stem, rest) = name.split_once('-')?;
    entries().iter().find(|entry| *entry == stem)?;
    let deploy = spelled_deploy(stem, rest)?;
    spelled_target(name, stem, deploy).ok()
}

static SPELLED: LazyLock<std::sync::Mutex<std::collections::HashMap<String, &'static Deployment>>> =
    LazyLock::new(Default::default);

/// The test spelling of a target, not a slug: `{entry stem}-{deploy}`, the
/// repository's program `models/{entry stem}.poem` imported to the
/// [`Deploy`] its [`Display`](std::fmt::Display) spells
/// ([`Deployment::of_target`]), under that name. For a caller naming a
/// traced model by a string; a server serves a bare entry, never this.
fn spelled(name: &str) -> Option<&'static Deployment> {
    if let Some(d) = SPELLED
        .lock()
        .expect("the spellings' lock is poisoned")
        .get(name)
    {
        return Some(d);
    }
    let (stem, rest) = name.split_once('-')?;
    if !models_dir().join(format!("{stem}.poem")).is_file() {
        return None;
    }
    let deploy = spelled_deploy(stem, rest)?;
    Some(
        spelled_target(name, stem, deploy).unwrap_or_else(|why| {
            panic!("`{name}` spells a target its program refuses: {}", why.0)
        }),
    )
}

/// [`target`] under its test spelling, `name`, once a process.
fn spelled_target(name: &str, stem: &str, deploy: Deploy) -> Result<&'static Deployment, Refused> {
    if let Some(d) = SPELLED
        .lock()
        .expect("the spellings' lock is poisoned")
        .get(name)
    {
        return Ok(d);
    }
    let d = target(stem, deploy)?;
    let d: &'static Deployment = Box::leak(Box::new(Deployment {
        name: name.to_string(),
        ..d.clone()
    }));
    Ok(*SPELLED
        .lock()
        .expect("the spellings' lock is poisoned")
        .entry(name.to_string())
        .or_insert(d))
}

/// The programs `models/` holds, each by its entry's stem, in order: every
/// file at its top that binds a `MODEL`.
pub fn entries() -> &'static [String] {
    static ENTRIES: LazyLock<Vec<String>> = LazyLock::new(|| {
        let dir = models_dir();
        let tree =
            Tree::read(dir).unwrap_or_else(|why| panic!("the models under {dir:?}: {}", why.0));
        tree.packages
            .into_iter()
            .filter(|(_, files)| is_program(files))
            .map(|(stem, _)| stem)
            .collect()
    });
    &ENTRIES
}

/// Each of [`entries`] imported to each of `formats` (its weights' one dtype
/// and its kv), one rank and no part, under its test spelling
/// ([`deployment`]): what a sweep checks of the programs, which no catalog
/// row lists. A format a program refuses is left out, its reason printed; a
/// program that admits none of them panics, since the sweep would pass over
/// it unseen.
pub fn targets(formats: &[(Dtype, Dtype)]) -> impl Iterator<Item = &'static Deployment> + use<> {
    let entries = entries();
    let slots: Vec<std::sync::Mutex<Vec<&'static Deployment>>> = entries
        .iter()
        .map(|_| std::sync::Mutex::default())
        .collect();
    let refused = std::sync::Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(entries.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(stem) = entries.get(at) else { break };
            let mut admitted = Vec::new();
            for &(weights, kv) in formats {
                let deploy = one_rank(weights, kv);
                let name = format!("{stem}-{deploy}");
                match spelled_target(&name, stem, deploy) {
                    Ok(d) => admitted.push(d),
                    Err(why) => eprintln!("no target `{name}`: {}", why.0),
                }
            }
            if admitted.is_empty() {
                refused
                    .lock()
                    .expect("the refusals' lock is poisoned")
                    .push(stem.as_str());
            }
            *slots[at].lock().expect("target slot") = admitted;
        }
    });
    let refused = refused
        .into_inner()
        .expect("the refusals' lock is poisoned");
    assert!(
        refused.is_empty(),
        "these programs admit none of {formats:?}, so a sweep passes over them: {refused:?}"
    );
    slots
        .into_iter()
        .flat_map(|slot| slot.into_inner().expect("target slot"))
}

/// The [`Deploy`] `rest` spells of the program `stem`, by its model's parts
/// and drafters.
pub fn spelled_deploy(stem: &str, rest: &str) -> Option<Deploy> {
    let plain = target(stem, one_rank(Dtype::Bf16, Dtype::Bf16)).ok()?;
    plain.model.parse(rest)
}

/// The repository's program `models/<entry>.poem` imported to `deploy`
/// ([`Deployment::of_target`]), once a process: a model traced at a stated
/// precision, its parts and its kv, with no checkpoint.
pub fn target(entry: &str, deploy: Deploy) -> Result<&'static Deployment, Refused> {
    type Targets = std::collections::HashMap<(String, Deploy), &'static Deployment>;
    static TARGETS: LazyLock<std::sync::Mutex<Targets>> = LazyLock::new(Default::default);
    let key = (entry.to_string(), deploy);
    if let Some(d) = TARGETS
        .lock()
        .expect("the targets' lock is poisoned")
        .get(&key)
    {
        return Ok(d);
    }
    let d: &'static Deployment = Box::leak(Box::new(Deployment::of_target(
        opened(entry)?,
        key.1.clone(),
    )?));
    Ok(*TARGETS
        .lock()
        .expect("the targets' lock is poisoned")
        .entry(key)
        .or_insert(d))
}

/// The program `<entry>.poem` of [`models_dir`], read once a process: its
/// targets share it, each tracing it at knobs of its own, and every program
/// shares the library files it loads.
fn opened(entry: &str) -> Result<Arc<Program>, Refused> {
    static PROGRAMS: LazyLock<std::sync::Mutex<BTreeMap<String, Arc<Program>>>> =
        LazyLock::new(Default::default);
    // The library files the programs load are evaluated once for them all.
    static SHELF: LazyLock<std::sync::Mutex<poem::star::Shelf>> = LazyLock::new(|| {
        let source = poem::star::Source::dir(models_dir());
        std::sync::Mutex::new(poem::star::Shelf::over(source))
    });
    if let Some(program) = PROGRAMS
        .lock()
        .expect("the programs' lock is poisoned")
        .get(entry)
    {
        return Ok(program.clone());
    }
    let file = format!("{entry}.poem");
    let program = SHELF
        .lock()
        .expect("the shelf's lock is poisoned")
        .open(&file)
        .map_err(|e| Refused(format!("`{file}` does not open: {e:#}")))?;
    Ok(PROGRAMS
        .lock()
        .expect("the programs' lock is poisoned")
        .entry(entry.to_string())
        .or_insert_with(|| Arc::new(program))
        .clone())
}

/// The programs' targets `names` spell ([`deployment`]): a sweep's rows past
/// its formats, as a split, a part or a drafter. A target its program
/// refuses is left out, its reason printed; a name that spells none panics.
pub fn rows<'a>(names: &'a [&'a str]) -> impl Iterator<Item = &'static Deployment> + use<'a> {
    names.iter().filter_map(|name| {
        let (stem, deploy) = name
            .split_once('-')
            .and_then(|(stem, rest)| Some((stem, spelled_deploy(stem, rest)?)))
            .unwrap_or_else(|| panic!("`{name}` spells no target of a program"));
        spelled_target(name, stem, deploy)
            .inspect_err(|why| eprintln!("no target `{name}`: {}", why.0))
            .ok()
    })
}

pub fn deployments() -> impl Iterator<Item = &'static Deployment> {
    repository().deployments()
}

pub fn splits() -> impl Iterator<Item = &'static Deployment> {
    repository().splits()
}

/// [`Catalog::deployment_sample`] of the repository's catalog.
pub fn deployment_sample() -> impl Iterator<Item = &'static Deployment> {
    repository().deployment_sample()
}

/// What a catalog sweep checks on every run: [`deployment_sample`] and
/// [`split_sample`]. Its `#[ignore]`d twin sweeps [`deployments`] and
/// [`splits`] whole, nightly.
pub fn sample() -> impl Iterator<Item = &'static Deployment> {
    deployment_sample().chain(split_sample())
}

/// Every row a catalog sweep's nightly twin checks: [`deployments`] and
/// [`splits`].
pub fn every() -> impl Iterator<Item = &'static Deployment> {
    deployments().chain(splits())
}

/// `work` on as many threads as `items` and the machine allow, up to 32, each
/// taking items until none are left. On wasm32, which spawns no thread, the
/// caller's thread takes them all.
fn on_threads(items: usize, work: impl Fn() + Sync) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = items;
        work();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .clamp(1, 32)
            .min(items.max(1));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(&work);
            }
        });
    }
}

/// `f` over each of `rows` with its trace on `platform`, where that builds:
/// tracing each once, on up to 32 threads. The results come back in the
/// order `rows` lists.
pub fn sweep_over<'a, T: Send>(
    rows: impl IntoIterator<Item = &'a Deployment>,
    platform: Platform,
    f: impl Fn(&Deployment, Trace) -> T + Sync,
) -> Vec<T> {
    let items: Vec<&Deployment> = rows.into_iter().collect();
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(items.len(), || {
        loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(item) = items.get(idx) else {
                break;
            };
            if let Ok(trace) = item.try_trace(platform) {
                *slots[idx].lock().expect("sweep slot") = Some(f(item, trace));
            }
        }
    });
    slots
        .into_iter()
        .filter_map(|slot| slot.into_inner().expect("sweep slot"))
        .collect()
}

/// [`Catalog::split_sample`] of the repository's catalog.
pub fn split_sample() -> impl Iterator<Item = &'static Deployment> {
    repository().split_sample()
}

/// [`Catalog::sweep`] over the repository's catalog.
pub fn sweep<T: Send>(platform: Platform, f: impl Fn(&Deployment, Trace) -> T + Sync) -> Vec<T> {
    repository().sweep(platform, f)
}

#[must_use]
pub fn package_of(id: &str) -> Option<&'static Arc<Package>> {
    repository()
        .package_of(id)
        .or_else(|| FIXTURE_CATALOG.package_of(id))
}

/// The deployment `name` spells: a package's model's, listed or not, else
/// the test spelling of a program's target ([`deployment`]).
#[must_use]
pub fn parse(name: &str) -> Option<Deployment> {
    target_spelled(name)
        .cloned()
        .or_else(|| repository().parse(name))
        .or_else(|| spelled(name).cloned())
}

/// `model` deployed as `deploy`, traced as recorded under `name`: a
/// package's model by its id, else the repository's program by its entry
/// stem (its target as [`deployment`] spells it).
pub fn traced(
    model: &str,
    deploy: &Deploy,
    name: &str,
    platform: Platform,
) -> Result<Trace, Refused> {
    if let Some(package) = package_of(model) {
        return package
            .trace(model, deploy, name, platform)
            .map_err(|why| Refused(format!("{why:#}")));
    }
    let spelling = format!("{model}-{deploy}");
    let d = spelled(&spelling)
        .ok_or_else(|| Refused(format!("no package or program holds `{model}`")))?;
    let s = d.program().expect("a spelled target is a program's");
    s.program
        .trace(name, platform, &s.knobs)
        .map_err(|why| Refused(format!("{why:#}")))
}

/// The model `id` traced with every plane at `w` and its kv at `kv`: a
/// package's, else the repository's program by its entry stem.
#[must_use]
pub fn trace_of(id: &str, w: Dtype, kv: Dtype, platform: Platform) -> Trace {
    if package_of(id).is_none() {
        return traced(id, &one_rank(w, kv), id, platform)
            .unwrap_or_else(|why| panic!("`{id}` does not trace: {}", why.0));
    }
    if repository().package_of(id).is_some() {
        repository().trace_of(id, w, kv, platform)
    } else {
        FIXTURE_CATALOG.trace_of(id, w, kv, platform)
    }
}

pub fn import_of(
    id: &str,
    w: Dtype,
    kv: Dtype,
    src: &ztensor::Source,
    platform: Platform,
) -> Result<ModelContract, poem::import::Error> {
    if repository().package_of(id).is_some() {
        repository().import_of(id, w, kv, src, platform)
    } else {
        FIXTURE_CATALOG.import_of(id, w, kv, src, platform)
    }
}

pub fn replacing(id: &str, function: &str, source: &str) -> Result<Package, String> {
    if repository().package_of(id).is_some() {
        repository().replacing(id, function, source)
    } else {
        FIXTURE_CATALOG.replacing(id, function, source)
    }
}

pub fn identify(src: &ztensor::Source, platform: Platform) -> Result<&'static str, Unmatched> {
    repository().identify(src, platform)
}

/// The package `path` is by itself: a `.poem` file beside the packages,
/// named for its stem.
fn one_file(path: &Path) -> Option<String> {
    if !path.is_file() || path.extension().is_none_or(|ext| ext != "poem") {
        return None;
    }
    path.file_stem()?.to_str().map(str::to_string)
}

/// Whether `dir` is a package: a directory, not the libraries', holding a
/// `.poem` file. What its files are named says nothing of what they hold.
fn is_package(dir: &Path) -> bool {
    dir.file_name().is_some_and(|name| name != "lib")
        && std::fs::read_dir(dir).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|entry| entry.path().extension().is_some_and(|ext| ext == "poem"))
        })
}

#[cfg(test)]
mod lb1_tests {
    use super::*;

    #[test]
    fn route_hints_are_disabled_on_all_platforms_for_deepseek_and_glm5() {
        let mut checked = 0usize;
        for platform in [
            Platform::Metal,
            Platform::Wgpu,
            Platform::Xla,
            Platform::Cuda,
        ] {
            let v4 = ["bf16", "bf16-mxfp4", "fp8b128a8-mxfp4a8"].map(|w| {
                crate::testing::deployment(&format!("deepseek_v4_flash_mini-{w}-kv-bf16"))
            });
            let glm5 = ["bf16", "u4g64", "e4m3tile128a8"]
                .map(|w| crate::testing::deployment(&format!("glm53_flash_mini-{w}-kv-bf16")));
            for dep in v4.into_iter().chain(glm5) {
                let trace = dep.trace(platform);
                let hinted = trace
                    .nodes
                    .iter()
                    .filter(|n| {
                        matches!(
                            n.op,
                            poem_ir::Operation::Linear(poem_ir::Linear::MoeRoute {
                                hint: Some(_),
                                ..
                            })
                        )
                    })
                    .count();
                assert_eq!(
                    hinted, 0,
                    "{} on {platform:?} must not emit MoeRoute hints (LB-1)",
                    dep.name
                );
                checked += 1;
            }
        }
        assert!(
            checked >= 8,
            "expected both DeepSeek-V4 and glm5_next mini deployments across 4 platforms, got {checked}"
        );
    }

    #[test]
    fn n2_n4_all_31_packages_trace_desugar_and_check_clean() {
        let deployments_list: &[(&str, &str)] = &[
            (
                "deepseek4",
                "dsv41-flash-mini-fp8b32a8g32-mxfp4a8g32-kv-bf16",
            ),
            (
                "gemma4_diffusion",
                "diffusiongemma-26b-a4b-selfcond-u8g64-u4g64-u4g64-kv-bf16",
            ),
            ("flux2", "flux2-mini-bf16-kv-bf16"),
            ("gemma4", "gemma4-sim-bf16-kv-bf16"),
            ("glm5_next", "glm53-flash-mini-u4g64-u4g64-kv-bf16"),
            ("gpt_oss", "gptoss-20b-mini-bf16-mxfp4-kv-bf16"),
            ("hunyuan3_image", "hunyuanimage3-mini-bf16-kv-bf16"),
            ("inkling", "inkling-mini-l7-e8-bf16-kv-bf16"),
            ("kimi_k3", "kimik3-mini-bf16-mxfp4-kv-bf16"),
            ("llama3", "llama33-70b-mini-l4-bf16-kv-bf16"),
            ("ltx2", "ltx25-mini-bf16-kv-bf16"),
            ("mimo2", "mimo26-flash-mini-e4m3g128a8-mxfp4a8-kv-bf16"),
            ("minimax_h3", "minimax-h3-fl2va-bf16-kv-bf16"),
            ("muse_glimmer", "muse-glimmer-30b-mini-l24-bf16-kv-bf16"),
            ("muse_spark", "muse-spark-open-mini-l8-bf16-nvfp4a4-kv-bf16"),
            (
                "nemotron_h",
                "nemotron3-super-mini-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
            ),
            ("qwen3_asr", "qwen3-asr-0.6b-bf16-kv-bf16"),
            ("qwen3", "qwen3-sim-bf16-kv-bf16"),
            ("qwen3_moe", "qwen3-30b-a3b-mini-bf16-kv-bf16"),
            ("qwen3_tts", "qwen3-tts-0.6b-bf16-kv-bf16"),
            ("qwen4", "qwen38-flash-next-mini-u4g64-u2g128-kv-bf16"),
            ("wan2", "wan22-mini-d128-bf16-kv-bf16"),
            ("z_image", "z-image-mini-bf16-kv-bf16"),
            ("minicpm5", "minicpm5-15b-a2.5b-mini-bf16-kv-bf16"),
            ("lfm3", "lfm3-1.7b-mini-bf16-kv-bf16"),
            ("lfm2_moe", "lfm25-24b-a2b-mini-bf16-kv-bf16"),
            ("nanbeige4", "nanbeige43-3b-mini-bf16-kv-bf16"),
            ("granite_docling", "granite-docling-v2-2b-mini-bf16-kv-bf16"),
            ("unlimited_svg", "unlimited-svg-mini-bf16-kv-bf16"),
            ("fish_drama3", "fish-drama3-mini-bf16-kv-bf16"),
            ("flux3", "flux3-klein-mini-bf16-kv-bf16"),
            ("qwen_image", "qwen-image-2.1-mini-bf16-kv-bf16"),
            ("kandinsky_sr", "kandinsky-imagesr-2.0-mini-bf16-kv-bf16"),
            ("cohere_transcribe", "cohere-transcribe-mini-bf16-kv-bf16"),
            ("nemotron_asr", "nemotron35-asr-mini-bf16-kv-bf16"),
            ("zonos3", "zonos3-sim-bf16-kv-bf16"),
            ("chatterbox", "chatterbox-mini-bf16-kv-bf16"),
            ("f5_tts", "f5-tts-mini-bf16-kv-bf16"),
            ("florence2", "florence2-mini-bf16-kv-bf16"),
            ("flux", "flux1-mini-bf16-kv-bf16"),
            ("gemma3", "gemma3-mini-bf16-kv-bf16"),
            ("kokoro", "kokoro-mini-bf16-kv-bf16"),
            ("krea2", "krea2-mini-bf16-kv-bf16"),
            ("llama4", "llama4-mini-bf16-kv-bf16"),
            ("mistral3", "mistral3-mini-bf16-kv-bf16"),
            ("moondream2", "moondream2-mini-bf16-kv-bf16"),
            ("omnivoice", "omnivoice-mini-bf16-kv-bf16"),
            ("p_image", "p-image-mini-bf16-kv-bf16"),
            ("paddleocr_vl", "paddleocr-vl-mini-bf16-kv-bf16"),
            ("parakeet", "parakeet-mini-bf16-kv-bf16"),
            ("phi4", "phi4-mini-sim-bf16-kv-bf16"),
            ("qwen25_vl", "qwen25-vl-mini-bf16-kv-bf16"),
            ("qwen3_embed", "qwen3-embed-mini-bf16-kv-bf16"),
            ("qwen3_vl", "qwen3-vl-mini-bf16-kv-bf16"),
            ("qwen25", "qwen25-mini-bf16-kv-bf16"),
            ("sdxl", "sdxl-mini-bf16-kv-bf16"),
            ("unlimited_ocr", "unlimited-ocr-mini-bf16-kv-bf16"),
            ("voxcpm2", "voxcpm2-mini-bf16-kv-bf16"),
            ("whisper", "whisper-mini-bf16-kv-bf16"),
            ("chronos", "chronos-mini-bf16-kv-bf16"),
            ("clip", "clip-mini-bf16-kv-bf16"),
            ("csm", "csm-mini-bf16-kv-bf16"),
            ("depth_anything2", "depth-anything2-mini-bf16-kv-bf16"),
            ("dino2", "dino2-mini-bf16-kv-bf16"),
            ("dino3", "dino3-mini-bf16-kv-bf16"),
            ("esm2", "esm2-mini-bf16-kv-bf16"),
            ("hunyuan_video", "hunyuan-video-mini-bf16-kv-bf16"),
            ("mimi", "mimi-mini-bf16-kv-bf16"),
            ("moonshine", "moonshine-mini-bf16-kv-bf16"),
            ("pi0", "pi0-mini-bf16-kv-bf16"),
            ("sam2", "sam2-mini-bf16-kv-bf16"),
            ("sd35", "sd35-mini-bf16-kv-bf16"),
            ("siglip2", "siglip2-mini-bf16-kv-bf16"),
            ("smolvla", "smolvla-mini-bf16-kv-bf16"),
            ("stable_audio", "stable-audio-mini-bf16-kv-bf16"),
            ("timesfm2", "timesfm2-mini-bf16-kv-bf16"),
            ("vggt", "vggt-mini-bf16-kv-bf16"),
            ("vjepa2", "vjepa2-mini-bf16-kv-bf16"),
            ("wav2vec2", "wav2vec2-mini-bf16-kv-bf16"),
            ("convnext", "convnext-mini-bf16-kv-bf16"),
            ("falcon", "falcon1-mini-bf16-kv-bf16"),
            ("gemma2", "gemma2-mini-bf16-kv-bf16"),
            ("gpt2", "gpt2-mini-bf16-kv-bf16"),
            ("gpt_neox", "gpt-neox-mini-bf16-kv-bf16"),
            ("llama", "llama1-mini-bf16-kv-bf16"),
            ("llama2", "llama2-mini-bf16-kv-bf16"),
            ("mistral", "mistral1-mini-bf16-kv-bf16"),
            ("mixtral", "mixtral-mini-bf16-kv-bf16"),
            ("phi2", "phi2-mini-bf16-kv-bf16"),
            ("sd15", "sd15-mini-bf16-kv-bf16"),
            ("vit", "vit-mini-bf16-kv-bf16"),
        ];
        let tmp_zt = std::env::temp_dir().join("pie_n2_empty_ckpt.zt");
        let mut w = ztensor::Writer::create(&tmp_zt).expect("create dummy ztensor");
        w.add("__dummy__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
            .expect("add dummy");
        w.finish().expect("finish dummy ztensor");
        let empty_src = ztensor::Source::open(&tmp_zt).expect("open dummy ztensor");

        for &(pkg, dep_name) in deployments_list {
            let dep = deployments()
                .find(|d| d.origin_name() == pkg && d.name == dep_name)
                .unwrap_or_else(|| panic!("missing deployment {pkg}/{dep_name}"));
            let mut trace = dep.trace(Platform::Cuda);
            poem_ir::check(&trace).unwrap_or_else(|e| panic!("raw trace check `{pkg}`: {e:?}"));
            crate::regime::desugar_with_defaults(&mut trace, &[])
                .unwrap_or_else(|e| panic!("regime desugar `{pkg}`: {e:?}"));
            poem_ir::check(&trace)
                .unwrap_or_else(|e| panic!("desugared trace check `{pkg}`: {e:?}"));
            // Also verify checkpoints(m) evaluates without Starlark errors.
            if let Err(poem::import::Error::Illegible { detail, .. }) =
                dep.contract(&empty_src, Platform::Cuda)
            {
                assert!(
                    !detail.contains("Traceback")
                        && !detail.contains("has no attribute")
                        && !detail.contains("not found"),
                    "checkpoints(m) Starlark error in `{pkg}/{dep_name}`: {detail}"
                );
            }
        }
        // Also verify `qwen36_bonsai` (schema = []).
        let mut bonsai_trace = trace_of(
            "qwen36-27b-bonsai",
            Dtype::Bf16,
            Dtype::Bf16,
            Platform::Cuda,
        );
        poem_ir::check(&bonsai_trace).expect("raw trace check qwen36_bonsai");
        crate::regime::desugar_with_defaults(&mut bonsai_trace, &[])
            .expect("desugar qwen36_bonsai");
        poem_ir::check(&bonsai_trace).expect("desugared trace check qwen36_bonsai");
        if let Err(poem::import::Error::Illegible { detail, .. }) = import_of(
            "qwen36-27b-bonsai",
            Dtype::Bf16,
            Dtype::Bf16,
            &empty_src,
            Platform::Cuda,
        ) {
            assert!(
                !detail.contains("Traceback")
                    && !detail.contains("has no attribute")
                    && !detail.contains("not found"),
                "checkpoints(m) Starlark error in `qwen36_bonsai`: {detail}"
            );
        }
        let _ = std::fs::remove_file(&tmp_zt);
    }

    #[test]
    fn every_model_file_obeys_the_poem_constitution() {
        let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&models_dir).expect("read models/") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                assert_eq!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("lib"),
                    "Article 1.1: directory package forbidden under models/: {path:?}"
                );
                continue;
            }
            // A program's entry is no package: the catalog reads it not.
            if path.extension().and_then(|e| e.to_str()) == Some("poem")
                && !poem::star::is_entry(&std::fs::read_to_string(&path).expect("read model file"))
            {
                files.push(path);
            }
        }
        files.sort();
        assert_eq!(
            files.len(),
            93,
            "expected 93 single-file model packages in models/"
        );

        let mut violations = Vec::new();
        for path in &files {
            let name = path.file_name().unwrap().to_str().unwrap();
            let stem = name.strip_suffix(".poem").unwrap();
            // Article 1.1b: unified `{family}{gen}[_{qualifier}].poem` grammar:
            // lowercase ASCII, digits, and `_` only (no dots, no empty segments);
            // generation numbers attach directly to their family without `_`, `.`, or `v`
            // (no bare-digit `_` segments like `gemma_3`, no `_v\d+` segments like
            // `deepseek_v4`/`mimo_v2`, and no zero-suffix-default tags `_dense`/`_base`/`_llm`),
            // while `_` separates compound proper names (`gpt_oss`, `fish_drama3`),
            // letter+digit sub-series (`kimi_k3`, `minimax_m3`, `f5_tts`), and
            // trailing disambiguating qualifiers (`qwen3_vl`, `glm5_next`, `gemma4_diffusion`).
            let tokens: Vec<&str> = stem.split('_').collect();
            let has_v_gen = |tok: &str| {
                let prefix = tok.trim_end_matches(|c: char| c.is_ascii_digit());
                prefix.len() < tok.len() && prefix.ends_with('v')
            };
            let ends_with_gen1 = |tok: &str| {
                let prefix = tok.trim_end_matches(|c: char| c.is_ascii_digit());
                &tok[prefix.len()..] == "1"
            };
            let canonical_tokens = !stem.is_empty()
                && !stem.contains('.')
                && tokens.iter().all(|tok| {
                    !tok.is_empty()
                        && tok
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                        && !tok.bytes().all(|b| b.is_ascii_digit())
                        && !has_v_gen(tok)
                        && !ends_with_gen1(tok)
                        && !matches!(*tok, "dense" | "base" | "llm")
                });
            if !canonical_tokens {
                violations.push(format!(
                    "{name}: invalid package filename (use `{{family}}[{{gen}}][_qualifier].poem`, e.g. `llama.poem`, `llama4.poem`, `deepseek4.poem`, `dino2.poem`, `qwen3.poem`, `gemma4_diffusion.poem`; omit `1` on first generation, no `_vN`/`vN`, bare-digit segments, dots, or `_dense`/`_base`/`_llm` suffixes)"
                ));
            }
            let text = std::fs::read_to_string(path).expect("read model file");
            let mut specs_line = None;
            let mut model_line = None;
            let mut checkpoints_line = None;
            let mut last_def_line = None;

            for (idx, line) in text.lines().enumerate() {
                let lineno = idx + 1;
                if line.starts_with(' ')
                    || line.starts_with('\t')
                    || line.starts_with('#')
                    || line.is_empty()
                {
                    continue;
                }
                if let Some(rest) = line.strip_prefix("def ") {
                    let fn_name = rest.split('(').next().unwrap_or("").trim();
                    last_def_line = Some((lineno, fn_name.to_string()));
                    if matches!(
                        fn_name,
                        "declare" | "layout" | "forward" | "formats" | "lenses"
                    ) {
                        violations.push(format!(
                            "{name}:{lineno}: forbidden legacy entry `def {fn_name}`"
                        ));
                    }
                    if fn_name.starts_with("run_") {
                        violations.push(format!(
                            "{name}:{lineno}: forbidden free function `def {fn_name}`"
                        ));
                    }
                    if fn_name == "model" {
                        model_line = Some(lineno);
                        if !rest.starts_with("model(c, deploy):") {
                            violations.push(format!("{name}:{lineno}: `model` must have signature `def model(c, deploy):`"));
                        }
                    }
                    if fn_name == "checkpoints" {
                        checkpoints_line = Some(lineno);
                        if !rest.starts_with("checkpoints(m):") {
                            violations.push(format!("{name}:{lineno}: `checkpoints` must have signature `def checkpoints(m):`"));
                        }
                    }
                } else if !line.starts_with("load(")
                    && !line.starts_with('"')
                    && !line.starts_with(')')
                    && !line.starts_with(']')
                    && let Some((lhs, _)) = line.split_once('=')
                {
                    let var = lhs.trim();
                    if var == "SPECS" {
                        specs_line = Some(lineno);
                    } else if matches!(var, "MODELS" | "CHECKPOINTS" | "LENSES") {
                        violations
                            .push(format!("{name}:{lineno}: forbidden legacy global `{var}`"));
                    } else if !(var.starts_with("TEMPLATE")
                        || var.starts_with("TOKENIZER")
                        || var == "PUBLISHED")
                    {
                        violations.push(format!(
                            "{name}:{lineno}: forbidden top-level global `{var}`"
                        ));
                    }
                }
            }

            if specs_line.is_none() {
                violations.push(format!("{name}: missing `SPECS = [...]`"));
            }
            if model_line.is_none() {
                violations.push(format!("{name}: missing `def model(c, deploy):`"));
            }
            if checkpoints_line.is_none() {
                violations.push(format!("{name}: missing `def checkpoints(m):`"));
            }
            if let (Some(s), Some(m), Some(cp)) = (specs_line, model_line, checkpoints_line) {
                if !(s < m && m < cp) {
                    violations.push(format!("{name}: section order must be SPECS ({s}) < model ({m}) < checkpoints ({cp})"));
                }
                if let Some((last_ln, last_fn)) = &last_def_line
                    && *last_ln > cp
                {
                    violations.push(format!(
                        "{name}:{last_ln}: top-level `def {last_fn}` after `def checkpoints(m)`"
                    ));
                }
            }
        }

        // Article 1.3: zero synthetic pico/micro fixtures in models/ catalog.
        for pkg in repository().packages() {
            for m in &pkg.manifest().models {
                if m.id.contains("-pico")
                    || m.id.contains("-micro")
                    || m.id.contains("uncached-bank")
                {
                    violations.push(format!(
                        "{}: synthetic test fixture `{}` must live in tests/fixtures/, not models/",
                        pkg.name(),
                        m.id
                    ));
                }
            }
        }

        assert!(
            violations.is_empty(),
            "Constitution violations ({}):\n{}",
            violations.len(),
            violations.join("\n")
        );
    }

    #[test]
    fn older_layout_artifact_advises_force_reimport() {
        use checkpoint::file::emit::{self, Object};
        use checkpoint::serving::Stamp;
        use std::collections::BTreeMap;
        use ztensor::Leaf;

        let dep = deployment("qwen3-0.6b-bf16-kv-bf16").expect("qwen3-0.6b-bf16-kv-bf16");
        let trace = dep.trace(Platform::Cuda);
        let dir = std::env::temp_dir().join(format!("pie-older-layout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1a. Pre-plane-rename artifact: holds `layers.0.attn_norm` (no `.w` suffix)
        //     instead of `layers.0.attn_norm.w`, even with matching package digest.
        let mut norm_only_trace = trace.clone();
        norm_only_trace
            .params
            .retain(|p| p.name == "layers.0.attn_norm.w");
        assert!(
            !norm_only_trace.params.is_empty(),
            "qwen3-0.6b-bf16-kv-bf16 must have layers.0.attn_norm.w"
        );
        let pre_rename = dir.join("pre_rename.zt");
        let bytes = vec![0u8; 64];
        let stamp_same =
            Stamp::of("cuda", &dep.name).with_package(dep.origin_name(), &dep.digest());
        emit::write(
            &pre_rename,
            &stamp_same,
            &BTreeMap::new(),
            4096,
            &[Object::leaf(
                "layers.0.attn_norm",
                vec![32],
                Leaf::BF16,
                &bytes,
            )],
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();
        let err = repository()
            .contract_for(&norm_only_trace, &pre_rename)
            .expect_err("pre-rename artifact must be refused");
        assert!(
            err.contains("this package was imported with an older layout; re-import with `ztensor import --force qwen3-0.6b-bf16-kv-bf16`")
                && err.contains("layers.0.attn_norm.w"),
            "unexpected pre-rename error: {err}"
        );
        // 1b. Full trace also detects the older layout even when an earlier plane misses first.
        let err = repository()
            .contract_for(&trace, &pre_rename)
            .expect_err("full trace on pre-rename artifact must be refused");
        assert!(
            err.contains("this package was imported with an older layout; re-import with `ztensor import --force qwen3-0.6b-bf16-kv-bf16`"),
            "unexpected full-trace pre-rename error: {err}"
        );

        // 2. Stale package digest artifact (older package revision) also gives the
        //    clear re-import message.
        let stale_digest = dir.join("stale_digest.zt");
        let stamp_old =
            Stamp::of("cuda", &dep.name).with_package(dep.origin_name(), "0000000000000000");
        emit::write(
            &stale_digest,
            &stamp_old,
            &BTreeMap::new(),
            4096,
            &[Object::leaf("unrelated", vec![32], Leaf::BF16, &bytes)],
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();
        let err = repository()
            .contract_for(&trace, &stale_digest)
            .expect_err("stale-digest artifact must be refused");
        assert!(
            err.contains("this package was imported with an older layout; re-import with `ztensor import --force qwen3-0.6b-bf16-kv-bf16`"),
            "unexpected stale-digest error: {err}"
        );

        // 3. Matching digest with an unrelated missing plane keeps the standard error.
        let corrupt = dir.join("corrupt.zt");
        emit::write(
            &corrupt,
            &stamp_same,
            &BTreeMap::new(),
            4096,
            &[Object::leaf("unrelated", vec![32], Leaf::BF16, &bytes)],
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();
        let err = repository()
            .contract_for(&trace, &corrupt)
            .expect_err("corrupt artifact must be refused");
        assert!(
            !err.contains("older layout"),
            "corrupt artifact with current digest must not be misclassified as older layout: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
