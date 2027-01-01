//! The catalog: programs' deployments, each under the name it is served
//! by, over the repository's `models/` ([`models_dir`]) the tests read.
//! Nothing here names a model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use checkpoint::contract::ModelContract;
pub use checkpoint::file::formats::artifact_formats;
use poem::star::{Deploy, Knobs, Model, Program, word};
use poem::{Dtype, Platform, Trace};

/// Why a model does not serve a deployment.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Refused(pub String);

/// A program and the knobs it serves a checkpoint by.
pub struct Served {
    pub program: Arc<Program>,
    pub knobs: Knobs,
    digest: String,
    /// What it serves: a release, or an artifact.
    stored: Stored,
}

impl Served {
    /// What it serves.
    #[must_use]
    pub fn stored(&self) -> Stored {
        self.stored
    }
}

/// What a program serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    /// A release, which its formats read.
    Release,
    /// A canonical artifact: each weight by its canonical name at its
    /// declared dtype, which each platform lays out, and each rank cuts its
    /// share of, at load.
    Canonical,
}

/// One deployment of one model, under the name it is served by.
#[derive(Clone)]
pub struct Deployment {
    pub name: String,
    /// The program serving it.
    pub served: Arc<Served>,
    pub model: Model,
    pub deploy: Deploy,
}

/// `{name}-{deploy}`: the deployment as a check or a log names it.
impl std::fmt::Display for Deployment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.name, self.deploy)
    }
}

impl Deployment {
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
        let program = computing(program, src).map_err(|e| said(&e.0))?;
        let parts = program
            .serving_parts(src, None, drafter)
            .map_err(|e| said(&e))?;
        let precisions = program.stored_precisions(src).map_err(|e| said(&e))?;
        let digest = program.digest().map_err(|e| said(&e))?;
        let drafters = drafters_of(&program);
        // A weightless part (a drafter's rows alone) is the model's own: a
        // deployment drafting by itself states no drafter.
        let weightless = program.weightless();
        let (served_drafters, served_parts): (Vec<String>, Vec<String>) = parts
            .iter()
            .filter(|p| !weightless.contains(*p))
            .cloned()
            .partition(|p| drafters.contains(p));
        let stored = stored_weights(&precisions);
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

    /// The program `program` importing `src` to the target `target`, under
    /// `name`: each weight the release stores at a plain float laid out as
    /// [`Program::laid`] says; each it stores quantized held as stored, and
    /// returned by its name with the precision it is held at, for the import
    /// to say so. A target no import writes, or one no weight can be held at
    /// (each contraction no whole number of the target's groups), is refused by
    /// name, with the targets the model takes. Where the import `recodes`, a
    /// weight stored quantized is the target's to lay out as one stored plain
    /// is, its products told no precision for its codes; it is returned with
    /// the one the release stores it at.
    pub fn of_program_at(
        program: Program,
        name: &str,
        src: &ztensor::Source,
        target: Dtype,
        recodes: bool,
    ) -> Result<(Deployment, BTreeMap<String, poem::Precision>), Refused> {
        let entry = program.entry().to_string();
        let said = |why: &dyn std::fmt::Display| Refused(format!("`{entry}`: {why:#}"));
        let program = if recodes {
            program
        } else {
            computing(program, src).map_err(|e| said(&e.0))?
        };
        let parts = program
            .serving_parts(src, None, None)
            .map_err(|e| said(&e))?;
        // A weight the release stores quantized is held as it is stored; one
        // stored at a plain float is the target's to lay out.
        let coded: BTreeMap<String, poem::Precision> = program
            .stored_precisions(src)
            .map_err(|e| said(&e))?
            .into_iter()
            .filter(|(_, p)| poem::compute_dtype(p.dtype) != Some(p.dtype))
            .collect();
        let kept = if recodes {
            BTreeMap::new()
        } else {
            coded.clone()
        };
        let kv = program.kv().unwrap_or(Dtype::Bf16);
        let knobs = Knobs {
            kv: Some(kv),
            precisions: kept.clone(),
            parts: Some(parts.clone()),
            recodes,
            ..Knobs::default()
        };
        let refused = |at: Dtype| -> Result<Option<String>, Refused> {
            if poem::compute_dtype(at) == Some(at) {
                return Ok(Some(format!(
                    "{at} is no quantized target: `-a dtype={at}` imports at it and \
                     computes there, and without either each weight lands as the release \
                     stores it",
                    at = word(at)
                )));
            }
            if !poem::import::encoded_on_import(at) {
                return Ok(Some(format!("no import writes a weight at {}", word(at))));
            }
            Ok(program.laid(at, &knobs).err().map(|why| format!("{why:#}")))
        };
        if let Some(why) = refused(target)? {
            let taken = takes(refused)?;
            // Codes as wide in other groups, where the model takes them.
            let codes = |at: Dtype| word(at).split_once('g').map(|(codes, _)| codes.to_string());
            let mut near = None;
            for at in (Dtype::ALL.into_iter()).filter(|at| codes(*at) == codes(target)) {
                if near.is_none() && codes(at).is_some() && refused(at)?.is_none() {
                    near = Some(format!("; in its place, {} does", word(at)));
                }
            }
            let near = near.unwrap_or_default();
            return Err(said(&format!(
                "no {} target: {why}; {taken}{near}",
                word(target)
            )));
        }
        let knobs = Knobs {
            precisions: program.laid(target, &knobs).map_err(|e| said(&e))?,
            ..knobs
        };
        let mut weights = stored_weights(&kept);
        weights.push(poem::Precision::of(target));
        weights.dedup();
        let digest = program.digest().map_err(|e| said(&e))?;
        let drafters = drafters_of(&program);
        let weightless = program.weightless();
        let (served_drafters, served_parts): (Vec<String>, Vec<String>) = parts
            .iter()
            .filter(|p| !weightless.contains(*p))
            .cloned()
            .partition(|p| drafters.contains(p));
        let deploy = Deploy {
            weights,
            kv,
            tp: 1,
            ep: 1,
            parts: served_parts,
            drafter: served_drafters.into_iter().next(),
            yarn: None,
            tap: None,
            layers: None,
            experts: None,
        };
        let served = Deployment::of_served(Arc::new(program), name, knobs, deploy, digest)
            .map_err(|e| said(&e.0))?;
        Ok((served, coded))
    }

    /// The program `program` serving the canonical artifact `src` (each
    /// weight by its canonical name, at the format `formats` states it), as
    /// its weights laid out for `platform`, each of its `tp` tensor and `ep` expert ranks cutting
    /// its share at load. A weight stored at a format in `unread`, which the
    /// engine serving it has no kernel for as stored, is held widened.
    #[allow(clippy::too_many_arguments)]
    pub fn of_canonical(
        program: Program,
        name: &str,
        src: &ztensor::Source,
        formats: &BTreeMap<String, Dtype>,
        drafter: Option<&str>,
        kv: Option<Dtype>,
        tp: u32,
        ep: u32,
        platform: Platform,
        unread: &[poem_ir::Unread],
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
        let drafters = drafters_of(&program);
        let parts: BTreeSet<String> = trunk_parts(&program, &drafters)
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
        // A weight whose object holds bare elements no weight computes in
        // (`e4m3` codes, their scales another object) is laid out as no
        // format this version reads.
        if let Some((weight, stored)) = program
            .artifact_precisions(formats, &[])
            .into_iter()
            .find(|(_, held)| poem::compute_dtype(held.dtype).is_none())
        {
            return Err(said(&format!(
                "`{weight}` is stored as bare {} elements: this artifact lays its weights out \
                 in a layout this version does not read. Import it again.",
                word(stored.dtype)
            )));
        }
        let kv = kv.or(program.kv()).unwrap_or(Dtype::Bf16);
        let digest = program.digest().map_err(|e| said(&e))?;
        let mut tried = Vec::new();
        for candidate in candidates {
            let mut serving = parts.clone();
            serving.extend(candidate.iter().cloned());
            // The joins the compiler lowers these parts by, which its
            // weights' dtypes do not move: at a nominal target.
            let nominal = Knobs {
                kv: Some(kv),
                parts: Some(serving.clone()),
                ..Knobs::default()
            };
            let traced = match program.trace(name, platform, &nominal) {
                Ok(traced) => traced,
                Err(why) => {
                    tried.push(format!("{candidate:?}: {why:#}"));
                    continue;
                }
            };
            let tables: BTreeSet<&str> =
                traced.gathered_tables().map(|p| p.name.as_str()).collect();
            let shape = |name: &str| {
                (src.tensor(name)).map_or(Vec::new(), |tensor| tensor.shape().to_vec())
            };
            let read = canonical_reads(formats, &tables, shape, platform, unread);
            // A joined weight's format is each of its legs'.
            let joins = match (platform == SHAPES_ON).then(|| traced.clone()) {
                Some(traced) => Some(traced),
                None => program.trace(name, SHAPES_ON, &nominal).ok(),
            }
            .map(|traced| poem::import::joins_in(&lowering_of(&traced, 1).joins, src))
            .unwrap_or_default();
            let mut precisions = program.artifact_precisions(&read, &joins);
            let told = program
                .computing_over(&precisions, None)
                .map_err(|e| said(&e))?;
            let (program, digest) = if told.is_empty() {
                (Arc::clone(&program), digest.clone())
            } else {
                let program = told_so(&program, &told).map_err(|e| said(&e.0))?;
                let digest = program.digest().map_err(|e| said(&e))?;
                (Arc::new(program), digest)
            };
            let halved = Knobs {
                precisions: precisions.clone(),
                ..nominal.clone()
            };
            let (program, digest) = match over_codes(&program, name, platform, &halved)? {
                None => (program, digest),
                Some(program) => {
                    // (what it stores in f16 lands at the bf16 it computes in)
                    precisions.retain(|_, held| held.dtype != Dtype::F16);
                    let digest = program.digest().map_err(|e| said(&e))?;
                    (Arc::new(program), digest)
                }
            };
            let stored = stored_weights(&precisions);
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
            Arc::get_mut(&mut served.served)
                .expect("one owner yet")
                .stored = Stored::Canonical;
            // Its tensors bound by name: one it reads and the file lacks is
            // refused by name; one it reads none of is left on disk.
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
    /// (each weight laid out as [`Program::laid`] says): its parts and drafter
    /// `deploy`'s, else, naming no drafter, drafting by itself where it can;
    /// its kv and ranks `deploy`'s; under its entry's stem. A part, precision or kv the program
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
        let drafters = drafters_of(&program);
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
            parts: Some(parts),
            layers: deploy.layers,
            yarn: deploy.yarn,
            ..Knobs::default()
        };
        let stem = Path::new(&entry)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&entry);
        let name = program_spelling(stem, program.args());
        // Naming none, it drafts by itself where it can (its weightless
        // drafter): not where a cut leaves it nothing to draft by.
        let mut knobs = knobs(parts.clone());
        if deploy.drafter.is_none() {
            let weightless = program.weightless();
            let mut drafting = parts;
            drafting.extend(drafters.iter().filter(|d| weightless.contains(*d)).cloned());
            let by_itself = Knobs {
                parts: Some(drafting),
                ..knobs.clone()
            };
            if by_itself.parts != knobs.parts && program.trace(&name, SHAPES_ON, &by_itself).is_ok()
            {
                knobs = by_itself;
            }
        }
        // A grouped target holds each weight it quantizes in whole groups: one
        // no weight contracts over any of is no target of the program, and
        // refused with the targets it takes.
        let held = |at: Dtype| -> Result<Option<String>, Refused> {
            Ok(program.laid(at, &knobs).err().map(|why| format!("{why:#}")))
        };
        if let Some(why) = held(target.dtype)? {
            let taken = takes(|at| {
                // A weight is held at a float it computes in, or at a code an
                // import writes.
                let computed = poem::compute_dtype(at);
                let float = matches!(computed, Some(Dtype::Bf16 | Dtype::F16 | Dtype::F32));
                if float && (computed == Some(at) || poem::import::encoded_on_import(at)) {
                    held(at)
                } else {
                    Ok(Some(format!("no weight is held at {}", word(at))))
                }
            })?;
            return Err(said(&format!(
                "no {:?} target: {why}; {taken}",
                target.dtype
            )));
        }
        let digest = program.digest().map_err(|e| said(&e))?;
        let knobs = Knobs {
            precisions: program.laid(target.dtype, &knobs).map_err(|e| said(&e))?,
            ..knobs
        };
        if let Some(program) = over_codes(&program, &name, SHAPES_ON, &knobs)? {
            return Deployment::of_target(program, deploy);
        }
        Deployment::of_served(program, &name, knobs, deploy, digest).map_err(|e| said(&e.0))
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
        let drafters = drafters_of(&program);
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
            .trace(name, SHAPES_ON, &knobs)
            .map_err(|e| Refused(format!("{e:#}")))?;
        let vocab = logits_width(&traced).unwrap_or(spelled);
        // A program's model is named by its entry's stem and its arguments
        // (`qwen35(size=d4b)`), as a test spells a target of it.
        let stem = Path::new(program.entry())
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(program.entry());
        let id = program_spelling(stem, program.args());
        let model = Model {
            id,
            parts: trunk_parts(&program, &drafters)
                .map(str::to_string)
                .collect(),
            drafters: drafters
                .into_iter()
                .filter(|d| !weightless.contains(d))
                .collect(),
            pinned,
            roles,
            layers: knobs.layers.or(program.depth()).unwrap_or(0),
            vocab,
        };
        Ok(Deployment {
            name: name.to_string(),
            served: Arc::new(Served {
                program,
                knobs,
                digest,
                stored: Stored::Release,
            }),
            model,
            deploy,
        })
    }

    /// This deployment deployed as `deploy`: a program serves its checkpoint
    /// as stored, so only its kv is the deployment's to change.
    #[must_use]
    pub fn with(&self, deploy: Deploy) -> Deployment {
        let knobs = Knobs {
            kv: Some(deploy.kv),
            ..self.served.knobs.clone()
        };
        Deployment {
            deploy,
            ..self.by(knobs)
        }
    }

    /// This deployment where it serves no sequence past `context`: its model's
    /// ropes turned within the original context they state
    /// ([`Knobs::context`]), or as it is where they turn alike at any.
    ///
    /// # Errors
    ///
    /// A program that does not trace.
    pub fn within(&self, context: u32, platform: Platform) -> Result<Deployment, Refused> {
        let s = &self.served;
        let turned = (s.program.turned_within(platform, &s.knobs, context))
            .map_err(|e| Refused(format!("`{}`: {e:#}", s.program.entry())))?;
        Ok(match turned {
            Some(original) => self.by(Knobs {
                context: Some(original),
                ..s.knobs.clone()
            }),
            None => self.clone(),
        })
    }

    /// This deployment with a place for adapters at each `linear` named by
    /// its path in `ranks`, of the rank there.
    #[must_use]
    pub fn adapting(&self, ranks: BTreeMap<String, u32>) -> Deployment {
        self.by(Knobs {
            adapters: ranks,
            ..self.served.knobs.clone()
        })
    }

    /// This deployment, what its adapters correct at each path of `methods`
    /// corrected by the method there and not by LoRA.
    #[must_use]
    pub fn by_methods(&self, methods: BTreeMap<String, poem::star::Method>) -> Deployment {
        self.by(Knobs {
            methods,
            ..self.served.knobs.clone()
        })
    }

    /// This deployment with a place for the adapters programs bring at each
    /// `linear` whose path ends in one of `places`' (`attn.o`), of its rank,
    /// beside those it has.
    ///
    /// # Errors
    ///
    /// A place at no `linear` of its program.
    pub fn with_places<'a>(
        &self,
        places: impl IntoIterator<Item = (&'a str, u32)>,
        platform: Platform,
    ) -> Result<Deployment, Refused> {
        let places = places.into_iter().map(|(end, rank)| (end, rank, None));
        self.with_places_by(places, platform)
    }

    /// [`Deployment::with_places`], each place with the method it is
    /// corrected by where that is not LoRA.
    ///
    /// # Errors
    ///
    /// As [`Deployment::with_places`]; two methods at one path.
    pub fn with_places_by<'a>(
        &self,
        places: impl IntoIterator<Item = (&'a str, u32, Option<&'a poem::star::Method>)>,
        platform: Platform,
    ) -> Result<Deployment, Refused> {
        let s = &self.served;
        let said = |why: String| Refused(format!("`{}`: {why}", s.program.entry()));
        let linears =
            (s.program.linears(platform, &s.knobs)).map_err(|e| said(format!("{e:#}")))?;
        let mut ranks = s.knobs.adapters.clone();
        let mut methods = s.knobs.methods.clone();
        for (end, rank, method) in places {
            let ends = |path: &&String| {
                (path.strip_suffix(end)).is_some_and(|head| head.is_empty() || head.ends_with('.'))
            };
            let mut found = linears.iter().filter(ends).peekable();
            if found.peek().is_none() {
                return Err(said(format!("it has no `linear` at a path ending `{end}`")));
            }
            for path in found {
                if ranks.contains_key(path) && methods.get(path) != method {
                    return Err(said(format!(
                        "two methods correct `{path}`: a lane's adapter is read by one"
                    )));
                }
                let most = ranks.entry(path.clone()).or_insert(rank);
                *most = rank.max(*most);
                if let Some(method) = method {
                    methods.insert(path.clone(), method.clone());
                }
            }
        }
        Ok(self.adapting(ranks).by_methods(methods))
    }

    /// This deployment served by `knobs`.
    fn by(&self, knobs: Knobs) -> Deployment {
        let s = &self.served;
        Deployment {
            name: self.name.clone(),
            served: Arc::new(Served {
                program: Arc::clone(&s.program),
                knobs,
                digest: s.digest.clone(),
                stored: s.stored,
            }),
            model: self.model.clone(),
            deploy: self.deploy.clone(),
        }
    }

    /// The program serving it.
    #[must_use]
    pub fn program(&self) -> &Served {
        &self.served
    }

    /// What serves it, as an artifact's stamp records it: the program's entry.
    #[must_use]
    pub fn origin_name(&self) -> &str {
        self.served.program.entry()
    }

    /// A digest of every file of the program serving it.
    #[must_use]
    pub fn digest(&self) -> String {
        self.served.digest.clone()
    }

    /// How it cuts a still, where it reads stills.
    pub fn image(&self) -> Result<Option<poem::star::ImageSpec>, Refused> {
        Ok(
            served_image(&self.served).map(|image| poem::star::ImageSpec {
                patch: image.patch,
                frames: image.frames,
                block: image.block,
                mrope: image.mrope,
                row_end: image.row_end,
                end: image.end,
                most: image.most,
            }),
        )
    }

    /// Its trace builds and shards.
    pub fn check(&self, platform: Platform) -> Result<(), Refused> {
        self.try_trace(platform).map(drop)
    }

    /// The trace its program records, as one rank runs it unlowered.
    pub fn recorded(&self, platform: Platform) -> Result<Trace, Refused> {
        let s = &self.served;
        s.program
            .trace(&self.name, platform, &s.knobs)
            .map_err(|why| Refused(format!("{why:#}")))
    }

    pub fn try_trace(&self, platform: Platform) -> Result<Trace, Refused> {
        let trace = self.recorded(platform)?;
        lowered(trace, &self.deploy).map_err(Refused)
    }

    /// [`Deployment::try_trace`] with no weight stored in codes: what its ops
    /// ask of `platform`, whatever its weights are laid at.
    pub fn plain_trace(&self, platform: Platform) -> Result<Trace, Refused> {
        let knobs = Knobs {
            precisions: BTreeMap::new(),
            ..self.served.knobs.clone()
        };
        let trace = (self.served.program)
            .trace(&self.name, platform, &knobs)
            .map_err(|why| Refused(format!("{why:#}")))?;
        lowered(trace, &self.deploy).map_err(Refused)
    }

    /// Why `trace`, this deployment's on `platform`, does not run there where
    /// it computes in f16 and the platform's engine has no f16 kernels: the
    /// op that does, and the arguments of the program that say so, for the
    /// import to state otherwise.
    #[must_use]
    pub fn lacks_f16(&self, platform: Platform, trace: &Trace) -> Option<String> {
        if has_f16(platform) {
            return None;
        }
        let op = trace.computes_f16()?;
        let mut why = format!("`{op}` lands f16 rows, and the platform has no f16 kernels");
        let said: Vec<String> = f16_arguments(&self.served.program)
            .map(|name| format!("-a {name}=bf16"))
            .collect();
        if !said.is_empty() {
            why.push_str(&format!(
                "; import the release for it with `{}`",
                said.join(" ")
            ));
        }
        Some(why)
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
        let s = &self.served;
        if s.stored == Stored::Canonical {
            return s.program.import_own(
                src,
                platform,
                &s.knobs,
                &self.lowering(platform),
                &poem::import::joins_in(&self.stored_joins(), src),
                self.deploy.tp,
            );
        }
        whole(self.deploy.tp)?;
        s.program
            .import_lowered(src, platform, &s.knobs, &self.lowering(platform))
    }

    /// [`contract`](Self::contract) of the checkpoint or artifact at
    /// `checkpoint`.
    ///
    /// # Errors
    ///
    /// A file that does not open, or whose tensors the import does not fit.
    pub fn contract_at(
        &self,
        checkpoint: &std::path::Path,
        platform: Platform,
    ) -> Result<ModelContract, String> {
        let source = checkpoint::file::snapshot::open(checkpoint)
            .map_err(|e| format!("open the checkpoint {checkpoint:?}: {e}"))?;
        self.contract(&source, platform).map_err(|error| {
            format!("the import contract for `{self}` does not fit {checkpoint:?}: {error}")
        })
    }

    /// How a release lands as this deployment's canonical artifact: each
    /// weight the program declares under its own name, at its declared
    /// dtype, those one rank reads joined stored as one
    /// ([`stored_joins`](Self::stored_joins)), laid out for no platform.
    pub fn canonical_contract(
        &self,
        src: &ztensor::Source,
    ) -> Result<ModelContract, poem::import::Error> {
        let s = &self.served;
        let lowering = poem::Lowering {
            joins: self.stored_joins(),
            ..poem::Lowering::default()
        };
        s.program.import_canonical(src, &s.knobs, None, &lowering)
    }

    /// The weights a canonical artifact stores joined: those one rank reads
    /// as one. A platform that joins more, or ranks that hold the legs
    /// unlike and so read them apart, lay the rest out at load. An import
    /// knows of no adapters, which may keep a load from joining some.
    #[must_use]
    pub fn stored_joins(&self) -> Vec<poem::Join> {
        let whole = Deploy {
            tp: 1,
            ep: 1,
            ..self.deploy.clone()
        };
        let Ok(mut trace) = self
            .with(whole)
            .adapting(BTreeMap::new())
            .recorded(SHAPES_ON)
        else {
            return Vec::new();
        };
        let (shape, _) = resolved(&mut trace, 1);
        crate::pack::joins_as(&trace, &shape)
    }

    /// This deployment of a release as `platform` serves the artifact an import
    /// lands of it ([`Deployment::of_canonical`]): what the release stores at a
    /// format the platform reads only widened, held at the model's own
    /// precision.
    pub fn as_landed(&self, platform: Platform) -> Result<Deployment, Refused> {
        let mut knobs = self.served.knobs.clone();
        let traced = self.recorded(platform)?;
        let tables: BTreeSet<&str> = traced.gathered_tables().map(|p| p.name.as_str()).collect();
        let declared = (self.served.program.declared_weights(&knobs, &[]))
            .map_err(|why| Refused(why.to_string()))?;
        let shape = |name: &str| {
            let of = declared.iter().find(|weight| weight.name == name);
            of.map_or(Vec::new(), |weight| weight.shape.clone())
        };
        let stored = (knobs.precisions.iter()).map(|(name, held)| (name.clone(), held.dtype));
        let read = canonical_reads(&stored.collect(), &tables, shape, platform, &[]);
        knobs.precisions.retain(|name, held| {
            let read = read.get(name);
            held.dtype = read.copied().unwrap_or(held.dtype);
            read.is_some()
        });
        Ok(self.by(knobs))
    }

    /// That the artifact `src` holds apart weights an import stores joined,
    /// said: a load joins them, in a copy where one stored joined is read as
    /// it lies.
    #[must_use]
    pub fn held_apart(&self, src: &ztensor::Source) -> Option<String> {
        let apart = |join: &&poem::Join| {
            src.get(&join.name).is_none() && join.legs.iter().all(|leg| src.get(leg).is_some())
        };
        let joins = self.stored_joins();
        let count = joins.iter().filter(apart).count();
        let first = joins.iter().find(apart)?;
        Some(format!(
            "it holds {count} weights apart that an import stores joined (`{}`, of `{}`): \
             imported again, it loads with less memory",
            first.name,
            first.legs.join("`, `")
        ))
    }

    /// The weights the artifact `src` stores as codes (`formats`) that this
    /// deployment holds as floats, its engine having no kernel for them as
    /// they lie: a line a stored format, with what they take past it.
    #[must_use]
    pub fn widened(&self, src: &ztensor::Source, formats: &BTreeMap<String, Dtype>) -> Vec<String> {
        let mut told: BTreeMap<String, (Vec<String>, u64)> = BTreeMap::new();
        for weight in self.declared_weights().unwrap_or_default() {
            let plain = poem::compute_dtype(weight.dtype) == Some(weight.dtype);
            let (Some(stored), Some(tensor)) = (formats.get(&weight.name), src.get(&weight.name))
            else {
                continue;
            };
            if !plain || poem::compute_dtype(*stored) == Some(*stored) {
                continue;
            }
            let element = crate::arena::elem_bytes(weight.dtype).unwrap_or_default();
            let landed = weight.shape.iter().product::<u64>() * element;
            let (names, added) = told.entry(poem::star::word(*stored)).or_default();
            names.push(weight.name.clone());
            *added += landed.saturating_sub(tensor.nbytes());
        }
        told.into_iter()
            .map(|(stored, (names, added))| {
                format!(
                    "{} weight(s) stored {stored} are held as floats here, {:.1} GiB more than \
                     stored: this engine has no kernel for them as they lie: {}",
                    names.len(),
                    added as f64 / f64::from(1 << 30),
                    across_layers(&names)
                )
            })
            .collect()
    }

    /// The weights this deployment's canonical artifact stores, each by its
    /// name at its declared dtype.
    pub fn declared_weights(&self) -> Result<Vec<poem::Weight>, poem::import::Error> {
        let s = &self.served;
        s.program.declared_weights(&s.knobs, &self.stored_joins())
    }

    /// What the compiler decides of this deployment's weights that its
    /// import stores so: nothing where it does not trace. It costs a trace
    /// and follows from the deployment's description alone, so each is
    /// lowered once a process, keyed by its program's content.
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

    /// What the model publishes of itself to its guests, as JSON: a
    /// program's `model(..., meta = ...)`.
    #[must_use]
    pub fn meta(&self) -> String {
        self.served.program.meta()
    }
}

/// The platform a deployment's platform-invariant facts are read off: the
/// width of its logits and whether a drafter traces beside its parts. A
/// recording needs a platform, which moves only how its attention and its
/// weights are laid out, never what its outputs are or which parts trace.
const SHAPES_ON: Platform = Platform::Cuda;

/// The drafters `program` may serve by: each of its exclusive groups'.
fn drafters_of(program: &Program) -> Vec<String> {
    program.exclusive().iter().flatten().cloned().collect()
}

/// `program`'s parts a deployment serves besides its drafter: those that are
/// no drafter and carry weights.
fn trunk_parts<'a>(program: &'a Program, drafters: &'a [String]) -> impl Iterator<Item = &'a str> {
    let weightless = program.weightless();
    program
        .parts()
        .filter(move |p| !drafters.iter().any(|d| d == p) && !weightless.contains(*p))
}

/// `program` with the precisions the release `src` computes its products in
/// stated ([`Program::computing`]).
fn computing(program: Program, src: &ztensor::Source) -> Result<Program, Refused> {
    let said = |why| Refused(format!("{why:#}"));
    let told = program.computing(src).map_err(said)?;
    if told.is_empty() {
        return Ok(program);
    }
    told_so(&program, &told)
}

/// `program` with `told` stated beside its own arguments.
fn told_so(program: &Program, told: &poem::Args) -> Result<Program, Refused> {
    let said = |why| Refused(format!("{why:#}"));
    let args = (told.iter()).fold(program.args().clone(), |args, (key, value)| {
        args.with(key, value.clone())
    });
    program.with_args(&args).map_err(said)
}

/// What a deployment storing its weights at `precisions` lists: each once, in
/// the order its name spells them.
fn stored_weights(precisions: &BTreeMap<String, poem::Precision>) -> Vec<poem::Precision> {
    let mut stored: Vec<poem::Precision> = precisions.values().copied().collect();
    stored.sort_by_key(|p| poem::star::precision_word(*p));
    stored.dedup();
    stored
}

/// The still a served program reads, where it reads one.
fn served_image(s: &Served) -> Option<poem::star::Image> {
    s.program
        .media(&s.knobs)
        .into_values()
        .map(|media| {
            let poem::star::Media::Image(image) = media;
            image
        })
        .next()
}

/// The targets a program takes, each by its word, of every dtype: those
/// `refused` names no refusal for. A refused target is told these, so the
/// one asking learns the forms that would pass.
fn takes(refused: impl Fn(Dtype) -> Result<Option<String>, Refused>) -> Result<String, Refused> {
    let mut takes = Vec::new();
    for at in Dtype::ALL {
        if refused(at)?.is_none() {
            takes.push(word(at));
        }
    }
    Ok(if takes.is_empty() {
        "it takes none".to_string()
    } else {
        format!("it takes {}", takes.join(", "))
    })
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
/// after sharding where the platform reads them so ([`crate::tile`]), its
/// joined `[gate | up]` weights interleaved where the platform's gated-unit
/// kernel reads them so ([`crate::interleave`]), and its experts across its
/// expert ranks.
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
    let trace = crate::interleave::interleave(trace, deploy.tp);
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
    let interleaved = crate::interleave::interleaved(&lowered, tp);
    let read = Some(lowered.params.iter().map(|p| p.name.clone()).collect());
    poem::Lowering {
        joins,
        tiled,
        interleaved,
        read,
        cuts,
    }
}

/// The rank counts a split is tried at.
pub const RANKS: [u32; 3] = [2, 4, 8];

/// The deployment a pipeline stage's trace (`{name}-pp{stage}of{stages}`,
/// a `-tp{n}` after where the stage cuts its own ranks) is of, and the
/// stage's tensor ranks where it states them.
#[must_use]
pub fn strip_pp_suffix(name: &str) -> (&str, Option<u32>) {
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
/// (`def model(...)`, one file at the top of the models directory): one
/// `Program::open` reads alone, never a package of the catalog. A tree holds
/// it as it holds the packages, so one written over a package replaces it.
fn is_program(files: &[(String, String)]) -> bool {
    matches!(files, [(_, text)] if poem::star::is_entry(text))
}

/// A models directory's files: its entries and families at the top (each
/// one file, by its stem), and the `lib/` helpers, spelled `//lib/` as the
/// helpers load each other.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tree {
    pub packages: Vec<(String, Vec<(String, String)>)>,
    pub library: Vec<(String, String)>,
}

pub const LIBRARY: &str = "//lib/";

/// The `lib/` helpers of the models directory `root`, spelled `//lib/` as a
/// `.poem` file loads them; none where `root` holds no `lib/`.
pub fn read_library(root: &Path) -> Result<Vec<(String, String)>, Refused> {
    let mut library = Vec::new();
    let lib = root.join("lib");
    if lib.is_dir() {
        walk(&lib, LIBRARY, &mut library)?;
    }
    library.sort();
    Ok(library)
}

impl Tree {
    pub fn read(root: &Path) -> Result<Tree, Refused> {
        let io = |what: &str, why: std::io::Error| Refused(format!("{what}: {why}"));
        let library = read_library(root)?;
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

/// Where the models shipped with pie are looked for: the directory
/// `PIE_MODELS_DIR` names alone, where it names one, else the share
/// directories (`daemon::paths::share_dirs`); nowhere in a browser.
#[must_use]
pub fn models_dirs() -> Vec<PathBuf> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::env::var_os("PIE_MODELS_DIR") {
            Some(dir) => vec![dir.into()],
            None => daemon::paths::share_dirs("models"),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        Vec::new()
    }
}

/// The `models/` the tests and the tuners read: the directory
/// `PIE_MODELS_DIR` names, else that of the checkout this crate is built in
/// ([`checkout_models`]), else the first of [`models_dirs`] that is one. The
/// checkout comes before an installed share: an edit to its `models/*.poem`
/// is what its tests check.
///
/// # Panics
///
/// Where none of those is a directory: the message names each place looked.
#[must_use]
pub fn models_dir() -> &'static Path {
    static DIR: LazyLock<PathBuf> = LazyLock::new(|| {
        let looked: Vec<PathBuf> = match std::env::var_os("PIE_MODELS_DIR") {
            Some(_) => models_dirs(),
            None => checkout_models().into_iter().chain(models_dirs()).collect(),
        };
        match looked.iter().find(|dir| dir.is_dir()) {
            Some(dir) => dir.clone(),
            None => panic!(
                "no models: none of {looked:?} is a directory, and PIE_MODELS_DIR names none"
            ),
        }
    });
    &DIR
}

/// The `models/` of the checkout this crate is built in. An optimized build
/// that no test is part of names none: one distributed would name its
/// builder's ([`models_dirs`] finds a checkout its executable lies in).
fn checkout_models() -> Option<PathBuf> {
    #[cfg(any(test, debug_assertions, feature = "test-support"))]
    {
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
    }
    #[cfg(not(any(test, debug_assertions, feature = "test-support")))]
    {
        None
    }
}

/// The deployment `name` names: a program's target.
#[must_use]
pub fn deployment(name: &str) -> Option<&'static Deployment> {
    target_spelled(name).or_else(|| spelled(name).ok())
}

/// The target `name` spells, where its stem is an entry ([`entries`]) whose
/// program admits it.
fn target_spelled(name: &str) -> Option<&'static Deployment> {
    let (stem, rest) = name.split_once('-')?;
    let (file, _) = spelled_program(stem)?;
    entries().iter().find(|entry| *entry == file)?;
    let deploy = spelled_deploy(stem, rest).ok()?;
    spelled_target(name, stem, deploy).ok()
}

static SPELLED: LazyLock<std::sync::Mutex<std::collections::HashMap<String, &'static Deployment>>> =
    LazyLock::new(Default::default);

/// The test spelling of a target, not a slug: `{entry stem}-{deploy}`, the
/// repository's program `models/{entry stem}.poem` imported to the
/// [`Deploy`] its [`Display`](std::fmt::Display) spells
/// ([`Deployment::of_target`]), under that name. For a caller naming a
/// traced model by a string; a server serves a bare entry, never this.
/// Refused, with why, where `name` spells no program's target.
fn spelled(name: &str) -> Result<&'static Deployment, Refused> {
    if let Some(d) = SPELLED
        .lock()
        .expect("the spellings' lock is poisoned")
        .get(name)
    {
        return Ok(d);
    }
    let (stem, rest) = name
        .split_once('-')
        .ok_or_else(|| Refused(format!("`{name}` is no `{{entry}}-{{deploy}}`")))?;
    let (file, _) =
        spelled_program(stem).ok_or_else(|| Refused(format!("`{stem}` names no program")))?;
    if !models_dir().join(format!("{file}.poem")).is_file() {
        return Err(Refused(format!("no models/{file}.poem")));
    }
    let deploy = spelled_deploy(stem, rest)?;
    Ok(spelled_target(name, stem, deploy)
        .unwrap_or_else(|why| panic!("`{name}` spells a target its program refuses: {}", why.0)))
}

/// [`target`] under its test spelling, `name`, once a process.
pub(crate) fn spelled_target(
    name: &str,
    stem: &str,
    deploy: Deploy,
) -> Result<&'static Deployment, Refused> {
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

/// The entry's stem and the arguments a program's spelling names:
/// `qwen35(drafter=dflash,size=d9b)`, its entry `qwen35.poem` called with
/// `size = "d9b", drafter = "dflash"`; a bare stem, with none. A value holds
/// no `,`, `)` or `-`, which ends a spelling's program.
#[must_use]
pub fn spelled_program(spelling: &str) -> Option<(&str, poem::Args)> {
    let Some((stem, args)) = spelling.split_once('(') else {
        return Some((spelling, poem::Args::new()));
    };
    let args = args.strip_suffix(')')?;
    let args = if args.is_empty() {
        poem::Args::new()
    } else {
        poem::Args::parse(args.split(',')).ok()?
    };
    Some((stem, args))
}

/// The program `entry` spells under `source`: an entry's file
/// (`qwen35.poem`), or a program's spelling ([`spelled_program`]),
/// `.poem` after it or not (`qwen35(size=d9b)`).
///
/// # Errors
///
/// It spells no program, or the program does not open.
pub fn open_spelled(source: &poem::star::Source, entry: &str) -> Result<Program, Refused> {
    let spelling = entry.strip_suffix(".poem").unwrap_or(entry);
    let (stem, args) =
        spelled_program(spelling).ok_or_else(|| Refused(format!("`{entry}` spells no program")))?;
    Program::open_with_args(source, &format!("{stem}.poem"), &args)
        .map_err(|e| Refused(format!("`{entry}`: {e:#}")))
}

/// [`open_spelled`], a release read onto the program by its family's
/// importer under `importers` (`importers/<stem>.poem`): for a family held
/// in memory, rewritten by a test, which has no importer beside it.
///
/// # Errors
///
/// It spells no program, or the program does not open.
pub fn open_spelled_with(
    source: &poem::star::Source,
    entry: &str,
    importers: &Path,
) -> Result<Program, Refused> {
    let spelling = entry.strip_suffix(".poem").unwrap_or(entry);
    let (stem, args) =
        spelled_program(spelling).ok_or_else(|| Refused(format!("`{entry}` spells no program")))?;
    Program::open_with_importers(
        source,
        &format!("{stem}.poem"),
        &args,
        &[importers.to_path_buf()],
    )
    .map_err(|e| Refused(format!("`{entry}`: {e:#}")))
}

/// How `stem`'s entry called with `args` is spelled ([`spelled_program`]).
#[must_use]
pub fn program_spelling(stem: &str, args: &poem::Args) -> String {
    if args.is_empty() {
        return stem.to_string();
    }
    let args: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("{stem}({})", args.join(","))
}

/// The programs `models/` holds, each by its entry's stem, in order: every
/// file at its top that is an entry, opened with no arguments.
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

/// The [`Deploy`] `rest` spells of the program `stem`, by its model's parts
/// and drafters.
///
/// # Errors
///
/// The program refuses its plain bf16 target, or `rest` spells none of its
/// deployments.
pub fn spelled_deploy(stem: &str, rest: &str) -> Result<Deploy, Refused> {
    let plain = target(stem, one_rank(Dtype::Bf16, Dtype::Bf16))
        .map_err(|why| Refused(format!("`{stem}` at bf16: {}", why.0)))?;
    plain
        .model
        .parse(rest)
        .ok_or_else(|| Refused(format!("`{rest}` spells no deployment of `{stem}`")))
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
    let held = || {
        let programs = PROGRAMS.lock().expect("the programs' lock is poisoned");
        programs.get(entry).cloned()
    };
    if let Some(program) = held() {
        return Ok(program);
    }
    let (stem, args) =
        spelled_program(entry).ok_or_else(|| Refused(format!("`{entry}` spells no program")))?;
    let file = format!("{stem}.poem");
    let mut shelf = SHELF.lock().expect("the shelf's lock is poisoned");
    // (another thread may have opened it while this one waited for the shelf)
    if let Some(program) = held() {
        return Ok(program);
    }
    let program = shelf
        .open_with_args(&file, &args)
        .map_err(|e| Refused(format!("`{entry}` does not open: {e:#}")))?;
    Ok(PROGRAMS
        .lock()
        .expect("the programs' lock is poisoned")
        .entry(entry.to_string())
        .or_insert_with(|| Arc::new(program))
        .clone())
}

/// The deployment `name` spells: the test spelling of a program's target
/// ([`deployment`]).
#[must_use]
pub fn parse(name: &str) -> Option<Deployment> {
    deployment(name).cloned()
}

/// `model` deployed as `deploy`, traced as recorded under `name`: the
/// repository's program by its entry stem (its target as [`deployment`]
/// spells it).
pub fn traced(
    model: &str,
    deploy: &Deploy,
    name: &str,
    platform: Platform,
) -> Result<Trace, Refused> {
    let spelling = format!("{model}-{deploy}");
    let d = spelled(&spelling)
        .map_err(|why| Refused(format!("no program holds `{model}`: {}", why.0)))?;
    let s = d.program();
    s.program
        .trace(name, platform, &s.knobs)
        .map_err(|why| Refused(format!("{why:#}")))
}

/// The model `id` traced with every plane at `w` and its kv at `kv`: the
/// repository's program by its entry stem.
#[must_use]
pub fn trace_of(id: &str, w: Dtype, kv: Dtype, platform: Platform) -> Trace {
    traced(id, &one_rank(w, kv), id, platform)
        .unwrap_or_else(|why| panic!("`{id}` does not trace: {}", why.0))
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

/// The weights `names`, each once, a layer's number as `*`.
#[must_use]
pub fn across_layers(names: &[String]) -> String {
    let layers = |name: &String| {
        let parts = name.split('.').map(|part| match part.parse::<u32>() {
            Ok(_) => "*",
            Err(_) => part,
        });
        parts.collect::<Vec<_>>().join(".")
    };
    let which: BTreeSet<String> = names.iter().map(layers).collect();
    which.into_iter().collect::<Vec<_>>().join(", ")
}

/// Whether the engine of `platform` has f16 kernels.
fn has_f16(platform: Platform) -> bool {
    match platform {
        Platform::Vulkan | Platform::Wgpu | Platform::Xla | Platform::Cerebras => false,
        Platform::Cuda | Platform::Metal => true,
    }
}

/// The arguments of `program` that say it computes in f16.
fn f16_arguments(program: &Program) -> impl Iterator<Item = &str> {
    program
        .arguments()
        .filter(|(name, value)| {
            name.ends_with("dtype") && matches!(value, poem::Arg::Str(said) if said == "f16")
        })
        .map(|(name, _)| name)
}

/// The arguments by which `program` computes in f16 of its own accord, none
/// stating so, on a `platform` whose engine has no f16 kernels: it is served
/// there computing in bf16.
#[must_use]
pub fn f16_unstated(program: &Program, platform: Platform) -> Vec<String> {
    if has_f16(platform) {
        return Vec::new();
    }
    f16_by_default(program)
}

/// The arguments by which `program` computes in f16 of its own accord, none
/// stating so.
#[must_use]
pub fn f16_by_default(program: &Program) -> Vec<String> {
    f16_arguments(program)
        .filter(|name| program.args().get(name).is_none())
        .map(str::to_string)
        .collect()
}

/// `program` computing in bf16, where a product it computes in f16 of its own
/// accord reads a weight `knobs` hold in codes, which no engine decodes to
/// f16; `None` where no such product is.
///
/// # Errors
///
/// Where an argument states the f16, by the weight, with the two ways out.
fn over_codes(
    program: &Program,
    name: &str,
    platform: Platform,
    knobs: &Knobs,
) -> Result<Option<Program>, Refused> {
    let halves: Vec<String> = f16_arguments(program).map(str::to_string).collect();
    if halves.is_empty() || !has_f16(platform) {
        return Ok(None);
    }
    let entry = program.entry();
    let trace = (program.trace(name, platform, knobs))
        .map_err(|why| Refused(format!("`{entry}`: {why:#}")))?;
    let reads =
        |compute, stored| compute != Dtype::F16 || poem::compute_dtype(stored) == Some(stored);
    let Some((weight, _, stored)) = trace.unserved_product(reads) else {
        return Ok(None);
    };
    let unstated = f16_by_default(program);
    if unstated.len() < halves.len() {
        let bf16: Vec<String> = halves.iter().map(|arg| format!("-a {arg}=bf16")).collect();
        return Err(Refused(format!(
            "`{entry}` is told to compute in f16, and `{weight}` is stored in {}, which no \
             engine reads in f16: compute in bf16 (`{}`), or import the release again without \
             `--precision`, its weights in f16",
            word(stored),
            bf16.join(" ")
        )));
    }
    let told = (unstated.iter()).fold(poem::Args::new(), |args, arg| {
        args.with(arg, poem::Arg::Str("bf16".into()))
    });
    told_so(program, &told).map(Some)
}

/// The dtype each of a canonical artifact's objects (`formats`, each of
/// `shape(name)`) is read as on `platform`, those it reads only widened
/// left out, to land at the model's own precision: a format the platform,
/// or (`unread`) the engine serving it, has no kernel for as stored, and a
/// table (`tables`) at one its row gather does not read. A head tied to
/// such a table lands widened with it.
fn canonical_reads(
    formats: &BTreeMap<String, Dtype>,
    tables: &BTreeSet<&str>,
    shape: impl Fn(&str) -> Vec<u64>,
    platform: Platform,
    unread: &[poem_ir::Unread],
) -> BTreeMap<String, Dtype> {
    formats
        .iter()
        .filter_map(|(name, dtype)| {
            let shape = shape(name);
            let read = (platform.reads_stored(*dtype, shape.len()))
                .filter(|read| platform.reads_extents(*read, &shape))
                .filter(|_| !unread.iter().any(|unread| unread.holds(*dtype, &shape)))?;
            let gathered = !tables.contains(name.as_str()) || platform.gathers_stored(read);
            gathered.then(|| (name.clone(), read))
        })
        .collect()
}

#[cfg(test)]
mod canonical_reads_tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    use poem::star::{Knobs, Program, Source};
    use poem::{Dtype, Platform};

    use super::{Deployment, one_rank};

    /// Qwen3 0.6B one layer deep, its table tied as its head.
    fn program() -> Program {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let args = poem::Args::parse(["size=0p6b", "layers=1"]).expect("the arguments parse");
        Program::open_with_args(&Source::dir(models), "qwen3.poem", &args).expect("qwen3 opens")
    }

    /// The dtype `weight` lands as when the artifact stores the table and a
    /// projection as Q2_K blocks, everything else bf16.
    fn landed(platform: Platform, weight: &str) -> Dtype {
        let program = program();
        let nominal = Knobs {
            kv: Some(Dtype::Bf16),
            ..Knobs::default()
        };
        let traced = program.trace("probe", platform, &nominal).expect("traces");
        let tables: BTreeSet<&str> = traced.gathered_tables().map(|p| p.name.as_str()).collect();
        assert_eq!(
            tables,
            BTreeSet::from(["embed"]),
            "the table the gather reads"
        );
        let formats: BTreeMap<String, Dtype> = traced
            .params
            .iter()
            .map(|p| {
                let q2k = p.name == "embed" || p.name == "layers.0.mlp.down";
                (p.name.clone(), if q2k { Dtype::U2g16k } else { p.dtype })
            })
            .collect();
        assert_eq!(
            formats.get("layers.0.mlp.down"),
            Some(&Dtype::U2g16k),
            "{formats:?}"
        );
        let read = super::canonical_reads(&formats, &tables, |_| vec![1, 1], platform, &[]);
        let knobs = Knobs {
            kv: Some(Dtype::Bf16),
            precisions: program.artifact_precisions(&read, &[]),
            ..Knobs::default()
        };
        let traced = program
            .trace("probe", platform, &knobs)
            .expect("traces as landed");
        let param = traced.params.iter().find(|p| p.name == weight);
        param
            .unwrap_or_else(|| panic!("the trace holds `{weight}`"))
            .dtype
    }

    /// On XLA, whose row gather decodes no K-quant block, a Q2_K table lands
    /// at the model's precision, and the gather then reads it; a Q2_K
    /// projection beside it stays stored. CUDA's gather reads the table as
    /// stored.
    #[test]
    fn a_table_at_a_format_its_gather_does_not_read_lands_widened() {
        assert_eq!(landed(Platform::Xla, "embed"), Dtype::Bf16);
        assert!(Platform::Xla.gathers_stored(Dtype::Bf16));
        assert_eq!(landed(Platform::Xla, "layers.0.mlp.down"), Dtype::U2g16k);
        assert_eq!(landed(Platform::Cuda, "embed"), Dtype::U2g16k);
        assert_eq!(landed(Platform::Cuda, "layers.0.mlp.down"), Dtype::U2g16k);
    }

    /// A model that computes in f16 by an argument of its own is refused
    /// where no f16 kernel is by the argument that says so.
    #[test]
    fn a_program_computing_in_f16_names_the_argument_that_says_so() {
        let entry = r#"
def forward(s, inputs):
    x = inputs.input("x", "row", 16, dtype.f32).cast(getattr(dtype, s.held))
    output("y", s.proj(x).cast(dtype.f32))

def model(compute_dtype = "f16"):
    held = getattr(dtype, compute_dtype)
    return program(struct(proj = linear(16, 8, held), held = compute_dtype), forward, compute = held)
"#;
        let source = poem::star::Source::files([("half.poem", entry.to_string())]).unwrap();
        let lacks = |args: &poem::Args, platform| {
            let program = Program::open_with_args(&source, "half.poem", args).unwrap();
            let target = one_rank(Dtype::Bf16, Dtype::Bf16);
            let served = Deployment::of_target(program, target).unwrap();
            served.lacks_f16(platform, &served.trace(platform))
        };
        let as_released = poem::Args::new();
        let why = lacks(&as_released, Platform::Vulkan).expect("no f16 kernel is Vulkan's");
        assert!(why.contains("`-a compute_dtype=bf16`"), "{why}");
        assert_eq!(lacks(&as_released, Platform::Cuda), None);
        let half = as_released.with("compute_dtype", poem::Arg::Str("bf16".into()));
        assert_eq!(lacks(&half, Platform::Vulkan), None);
    }
}
