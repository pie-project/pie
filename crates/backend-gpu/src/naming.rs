//! A load's own kernels, named before any is built: the walk a fire makes,
//! run against a sink that fires nothing. Each kernel a dispatch asks for is
//! one name; a host that picks by the fire's rows names every kernel its
//! widths allow ([`crate::kernels_slang::Naming`]), so the set a load's walks leave
//! is every pipeline a fire of it can ask for.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::kernels_slang::{ArgValue, Error, Fire, Target, elements};

/// One kernel as a pipeline is built from it: the unit its module is
/// compiled from and its key at the tier it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Kernel {
    pub unit: &'static str,
    pub key: &'static str,
}

impl Kernel {
    /// The kernel `fire` asks for; refused where it is not instantiated at
    /// the fire's tier, in the words a backend's sink refuses it.
    pub fn of(fire: Fire) -> Result<Kernel, Error> {
        let key = crate::kernels_slang::key(fire.entrypoint, fire.tier).ok_or_else(|| {
            Error::Backend {
                op: fire.entrypoint,
                detail: format!("not instantiated at the {} tier", fire.tier.name()),
            }
        })?;
        Ok(Kernel {
            unit: fire.file,
            key,
        })
    }
}

/// The ways one host goes, open: the dispatches before it, and the longest
/// way closed so far.
#[derive(Debug)]
struct Fork {
    before: u32,
    longest: u32,
}

#[derive(Debug, Default)]
struct Named {
    kernels: BTreeSet<Kernel>,
    /// The dispatches of the walk so far, a forked host at its open way.
    dispatches: u32,
    forks: Vec<Fork>,
}

/// The naming sink and the set it leaves.
#[derive(Debug)]
pub struct Names {
    target: Target,
    named: RefCell<Named>,
    /// The most rows a fire of the load may bring ([`Names::bound_rows`]).
    most_rows: std::cell::Cell<u32>,
    /// Whether the device the walk names for binds overlapping views
    /// ([`crate::kernels_slang::Encode::binds_overlap`]), its sink states it.
    pub(crate) binds_overlap: std::cell::Cell<bool>,
    /// The most workgroups a dispatch of the walk launches on each axis,
    /// where it is held to them, as a fire's own sink holds it.
    pub(crate) max_groups: std::cell::Cell<Option<[u32; 3]>>,
}

impl Names {
    #[must_use]
    pub fn new(target: Target) -> Names {
        Names {
            target,
            named: RefCell::new(Named::default()),
            most_rows: std::cell::Cell::new(0),
            binds_overlap: std::cell::Cell::new(true),
            max_groups: std::cell::Cell::new(None),
        }
    }

    /// States the most rows a fire of the load may bring, which a host
    /// whose dispatches grow with the rows counts at.
    pub fn bound_rows(&self, rows: u32) {
        self.most_rows.set(rows);
    }

    /// `fire`'s kernel, `args` held to the elements it reads and its
    /// workgroups to the limit stated.
    fn launched(&self, fire: Fire, args: &[ArgValue]) -> Result<Kernel, Error> {
        let kernel = Kernel::of(fire)?;
        crate::kernels_slang::reads(fire, elements(self.target, kernel.key)?, args)?;
        if let Some(limit) = self.max_groups.get() {
            crate::workgroups(kernel.key, fire.groups, limit).map_err(|refused| {
                Error::Backend {
                    op: fire.entrypoint,
                    detail: refused.to_string(),
                }
            })?;
        }
        Ok(kernel)
    }

    /// Every kernel named so far, in order.
    #[must_use]
    pub fn kernels(&self) -> Vec<Kernel> {
        self.named.borrow().kernels.iter().copied().collect()
    }

    #[must_use]
    pub fn holds(&self, unit: &str, key: &str) -> bool {
        self.named
            .borrow()
            .kernels
            .iter()
            .any(|kernel| kernel.unit == unit && kernel.key == key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.named.borrow().kernels.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.named.borrow().kernels.is_empty()
    }

    /// Names `fire`'s kernel beside the walks': one a fire makes outside its
    /// walk.
    pub fn name(&self, fire: Fire) -> Result<(), Error> {
        self.named.borrow_mut().kernels.insert(Kernel::of(fire)?);
        Ok(())
    }

    /// The dispatches made since the last take: one walk's, each forked
    /// host at its longest way.
    pub fn take_dispatches(&self) -> u32 {
        let mut named = self.named.borrow_mut();
        debug_assert!(named.forks.is_empty(), "a walk ended inside a forked host");
        std::mem::take(&mut named.dispatches)
    }

    /// Drops what a walk that a host refused left: its dispatches and the
    /// ways it had open.
    pub fn abandon(&self) {
        let mut named = self.named.borrow_mut();
        named.forks.clear();
        named.dispatches = 0;
    }

    /// The dispatches made since the last take, the walk still going: read
    /// between hosts, where none is forked.
    #[must_use]
    pub fn dispatched(&self) -> u32 {
        let named = self.named.borrow();
        debug_assert!(named.forks.is_empty(), "read inside a forked host");
        named.dispatches
    }
}

impl crate::kernels_slang::Encode for Names {
    fn fire(&self, fire: Fire, args: &[ArgValue]) -> Result<(), Error> {
        let kernel = self.launched(fire, args)?;
        let mut named = self.named.borrow_mut();
        named.kernels.insert(kernel);
        named.dispatches += 1;
        Ok(())
    }

    fn absent(&self) -> Result<ArgValue, Error> {
        Ok(ArgValue::Buffer(crate::handles::NIL, None))
    }

    fn target(&self) -> Target {
        self.target
    }

    fn naming(&self) -> Option<&dyn crate::kernels_slang::Naming> {
        Some(self)
    }

    fn binds_overlap(&self) -> bool {
        self.binds_overlap.get()
    }
}

impl crate::kernels_slang::Naming for Names {
    fn either(&self, alternatives: &[Fire], planes: &[ArgValue]) -> Result<(), Error> {
        let kernels = alternatives
            .iter()
            .map(|&fire| self.launched(fire, planes))
            .collect::<Result<Vec<Kernel>, Error>>()?;
        let mut named = self.named.borrow_mut();
        // A fire makes one of them.
        named.dispatches += u32::from(!kernels.is_empty());
        named.kernels.extend(kernels);
        Ok(())
    }

    fn fork(&self) {
        let mut named = self.named.borrow_mut();
        let before = named.dispatches;
        named.forks.push(Fork { before, longest: 0 });
    }

    fn or(&self) {
        let mut named = self.named.borrow_mut();
        let at = named.dispatches;
        let fork = named
            .forks
            .last_mut()
            .expect("a way ends inside the fork that opened it");
        fork.longest = fork.longest.max(at - fork.before);
        named.dispatches = fork.before;
    }

    fn most_rows(&self) -> u32 {
        self.most_rows.get()
    }

    fn join(&self) {
        self.or();
        let mut named = self.named.borrow_mut();
        let fork = named.forks.pop().expect("`or` just read the open fork");
        named.dispatches = fork.before + fork.longest;
    }
}

/// A class of lanes the kernels refuse a fire of: the load's naming fire of
/// the class alone was refused, in `why`. The load says it once and stands;
/// no fire of the class is served, so a bind whose lane only such classes
/// serve is refused ([`refuses`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unservable {
    pub class: usize,
    /// The class in a request's own terms ([`plainly`]).
    pub what: String,
    pub why: String,
}

impl Unservable {
    /// What a request that needs the class is told.
    #[must_use]
    pub fn told(&self) -> String {
        format!(
            "[{}] this deployment cannot serve {}: {}",
            engine::UNSERVED,
            self.what,
            self.why
        )
    }
}

/// The class of `words` that writes `outputs`, as a request asks for it: the
/// switches and the parts of a request that every lane of it states.
#[must_use]
pub fn plainly(facts: &poem_ir::Facts, words: &[u64], outputs: &[poem_ir::OutputDecl]) -> String {
    use poem_ir::{Builtin, Fact};
    let states: Vec<String> = (facts.table.iter().enumerate())
        .filter(|&(bit, _)| !words.is_empty() && words.iter().all(|word| (word >> bit) & 1 == 1))
        .filter_map(|(_, fact)| match fact {
            Fact::Switch { name, value } => Some(format!("`{name}` = `{value}`")),
            Fact::Builtin(builtin) => Some(
                match builtin {
                    Builtin::Masked => "an attention mask",
                    Builtin::Adapted => "an adapter",
                    Builtin::Media => "a picture or a clip",
                    Builtin::SingleToken => "one token",
                    Builtin::Drafts => "drafted tokens",
                    Builtin::Scores => "its attention scores read",
                    Builtin::Encode => "an encoder's rows",
                    Builtin::Fresh => "a fresh state",
                }
                .to_string(),
            ),
            Fact::ScalarInterval { .. } => None,
        })
        .collect();
    let mut said = "a pass".to_string();
    if !states.is_empty() {
        said = format!("{said} with {}", states.join(", "));
    }
    if !outputs.is_empty() {
        let names: Vec<String> = (outputs.iter())
            .map(|output| format!("`{}`", output.name))
            .collect();
        said = format!("{said}, which writes {}", names.join(", "));
    }
    said
}

/// Whether a request may ask for the class of `words`: not where every one
/// of them holds the fact a backend alone states, of the prompt rows it sends
/// through an encoder ([`poem_ir::Builtin::Encode`]). A program's own switch
/// is a request's to state, whatever its name.
#[must_use]
pub fn asked_for(facts: &poem_ir::Facts, words: &[u64]) -> bool {
    let encode = poem_ir::Builtin::Encode;
    words.is_empty() || !words.iter().all(|&word| facts.holds(word, encode))
}

/// The refused class where the load can serve no request at all: every class
/// that writes an output is one the kernels refuse. Where another writes
/// one, a request may be served by it, as far as the program states (what it
/// reads may be a refused class's, which no program says), and the load
/// stands.
#[must_use]
pub fn serves_none<'a>(
    unservable: &'a [Unservable],
    classes: &poem_ir::LaneClasses,
) -> Option<&'a Unservable> {
    let held = |class: usize| unservable.iter().find(|held| held.class == class);
    let mut writers =
        (0..classes.classes.len()).filter(|&class| !classes.classes[class].outputs.is_empty());
    let first = held(writers.next()?)?;
    writers.all(|class| held(class).is_some()).then_some(first)
}

/// Why an instance that reads `reads` (each an output and the lane of its
/// attachment that reads it) is not bound, where the load's `unservable`
/// classes are why. A lane's fire lands it in a class that writes every
/// output it reads; where each such class of `classes` is one the kernels
/// refuse, its first fire would be refused as the load's naming fire was,
/// and the bind is refused instead: by the lane, its outputs, the classes
/// and the kernels' own words.
#[must_use]
pub fn refuses(
    unservable: &[Unservable],
    classes: &poem_ir::LaneClasses,
    reads: &[(String, u32)],
) -> Option<String> {
    let mut lanes: Vec<u32> = reads.iter().map(|(_, lane)| *lane).collect();
    lanes.sort_unstable();
    lanes.dedup();
    lanes.into_iter().find_map(|lane| {
        let names: Vec<&str> = reads
            .iter()
            .filter(|(_, of)| *of == lane)
            .map(|(name, _)| name.as_str())
            .collect();
        let writers: Vec<usize> = (0..classes.classes.len())
            .filter(|&class| {
                let outputs = &classes.classes[class].outputs;
                names
                    .iter()
                    .all(|name| outputs.iter().any(|decl| decl.name == *name))
            })
            .collect();
        let refused: Vec<&Unservable> = writers
            .iter()
            .filter_map(|class| unservable.iter().find(|held| held.class == *class))
            .collect();
        let first = refused.first()?;
        (refused.len() == writers.len()).then(|| {
            format!(
                "lane {lane} reads {names:?}, which only the lane classes {writers:?} write, \
                 and the kernels refuse a fire of each: {}",
                first.told()
            )
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn class(outputs: &[&str]) -> poem_ir::LaneClass {
        poem_ir::LaneClass {
            words: Vec::new(),
            reads_kv: false,
            reads_state: false,
            recordless: false,
            pageless: false,
            frames: None,
            embeds: true,
            wide: false,
            voxel_rows: None,
            positions: None,
            positions_less: None,
            tokens: None,
            most: None,
            whole: false,
            reads_out_whole: false,
            reaches: Vec::new(),
            fire_rows: None,
            outputs: outputs
                .iter()
                .map(|name| poem_ir::OutputDecl {
                    name: (*name).to_string(),
                    axis: poem_ir::InputAxis::Lane,
                    width: 1,
                    dtype: poem_ir::Dtype::F32,
                    layers: 1,
                    readout: false,
                    tail: 0,
                    planes: Vec::new(),
                })
                .collect(),
            patch: None,
        }
    }

    /// A kernel whose work grows with the rows and with something beside them
    /// rides a second axis where one does not launch it, at the most rows a
    /// fire brings.
    #[test]
    fn no_flat_kernel_passes_an_axis_at_the_widest_fire() {
        use crate::kernels_slang::{Tensor, attn::mla, elemwise::hc_project, linear, ssm::RowSpan};
        use poem_ir::Dtype::{Bf16, F32};
        let names = Names::new(Target::Wgsl);
        names.max_groups.set(Some([65_535; 3]));
        let (rows, width) = (10_240, 8_192);
        let at = |rows, width, dtype| Tensor::new(0, rows, width, dtype);
        let y = at(rows, width, Bf16);
        let fires: [(&str, Result<(), Error>); 9] = [
            (
                "clamped glu",
                linear::glu::swiglu_clamp_split(&names, y.into(), y.into(), 7.0, y.into()),
            ),
            (
                "alpha glu",
                linear::glu::swiglu_clamp_alpha_split(
                    &names,
                    y.into(),
                    y.into(),
                    7.0,
                    1.7,
                    y.into(),
                ),
            ),
            (
                "situ",
                linear::glu::situ_split(&names, y.into(), y.into(), 2.0, None, y.into()),
            ),
            (
                "geglu",
                linear::glu::geglu_tanh(&names, y.into(), y.into(), y.into()),
            ),
            ("gelu", linear::glu::gelu_tanh(&names, y.into(), y.into())),
            (
                "routed sum",
                linear::moe::combine::weighted_sum(
                    &names,
                    at(2 * rows, width, Bf16),
                    at(rows, 2, F32),
                    y,
                    0,
                ),
            ),
            (
                "shared expert",
                linear::moe::combine::sigmoid_gate_add(
                    &names,
                    y,
                    y,
                    at(rows, 1, Bf16),
                    y,
                    RowSpan::whole(y),
                ),
            ),
            (
                "mla split",
                mla::split_q_b(
                    &names,
                    y,
                    32,
                    128,
                    128,
                    at(rows, 4_096, Bf16),
                    at(rows, 4_096, Bf16),
                    RowSpan::whole(y),
                ),
            ),
            (
                "stream mix",
                hc_project::project(
                    &names,
                    at(rows, width, F32).into(),
                    at(24, width, F32),
                    4,
                    at(rows, 24, F32).into(),
                ),
            ),
        ];
        for (what, fired) in fires {
            fired.unwrap_or_else(|why| panic!("{what}: {why:?}"));
        }
    }

    /// A load is refused where every class that writes an output is refused,
    /// and stands where one is not: a text side beside a tower, or a half
    /// that may only feed a refused one, which no program says. The refused
    /// class is named in the request's terms.
    #[test]
    fn a_load_no_class_of_which_can_answer_is_refused() {
        let classes = |outputs: &[&[&str]]| poem_ir::LaneClasses {
            mask: 0,
            classes: outputs.iter().map(|names| class(names)).collect(),
        };
        let held = |of: &[usize]| -> Vec<Unservable> {
            of.iter()
                .map(|&class| Unservable {
                    class,
                    what: String::new(),
                    why: "refused".to_string(),
                })
                .collect()
        };
        let refused = |of: &[usize], outputs: &[&[&str]]| {
            serves_none(&held(of), &classes(outputs)).map(|held| held.class)
        };
        assert_eq!(refused(&[0, 2], &[&["logits"], &[], &["hidden"]]), Some(0));
        assert_eq!(refused(&[1], &[&["hidden"], &["logits"]]), None);
        assert_eq!(refused(&[1], &[&["logits"], &[]]), None);
        assert_eq!(refused(&[], &[&["logits"]]), None);
        assert_eq!(refused(&[0], &[&[]]), None);

        let mut facts = poem_ir::Facts::default();
        facts
            .declare("reading", &["encode", "decode"])
            .expect("a switch");
        let _ = facts.switch("reading", "encode");
        let _ = facts.switch("reading", "decode");
        let _ = facts.builtin(poem_ir::Builtin::SingleToken);
        assert_eq!(
            plainly(&facts, &[0b010, 0b110], &class(&["logits"]).outputs),
            "a pass with `reading` = `decode`, which writes `logits`"
        );
    }

    /// A bind is refused where every class that writes what a lane of it
    /// reads is one the load holds unservable: by the lane, its outputs,
    /// the classes and the kernel's words. A lane that a class the kernels
    /// admit serves is bound, whatever else the load refused.
    #[test]
    fn a_bind_only_unservable_classes_serve_is_refused_by_name() {
        let classes = poem_ir::LaneClasses {
            mask: 0,
            classes: vec![
                class(&["logits"]),
                class(&["logits", "attn.scores"]),
                class(&["logits", "attn.scores"]),
            ],
        };
        let why = "`attn.score_capture` would not enqueue: the 512-wide head is wider than \
                   the 256-wide dot this kernel is stamped for";
        let held = |of: &[usize]| -> Vec<Unservable> {
            of.iter()
                .map(|&class| Unservable {
                    class,
                    what: "a pass with `reading` = `score`".to_string(),
                    why: why.to_string(),
                })
                .collect()
        };
        let reads = |of: &[(&str, u32)]| -> Vec<(String, u32)> {
            of.iter()
                .map(|(name, lane)| ((*name).to_string(), *lane))
                .collect()
        };
        let scores = held(&[1, 2]);

        // The lane of the attachment that reads the scores is the one named.
        assert_eq!(
            refuses(
                &scores,
                &classes,
                &reads(&[("logits", 0), ("attn.scores", 1)])
            ),
            Some(format!(
                "lane 1 reads [\"attn.scores\"], which only the lane classes [1, 2] write, \
                 and the kernels refuse a fire of each: [unserved] this deployment cannot serve \
                 a pass with `reading` = `score`: {why}"
            ))
        );
        // A lane that reads them beside what every class writes lands in
        // the same classes.
        assert!(
            refuses(
                &scores,
                &classes,
                &reads(&[("logits", 0), ("attn.scores", 0)])
            )
            .is_some()
        );
        // A class the kernels admit writes these.
        assert_eq!(refuses(&scores, &classes, &reads(&[("logits", 0)])), None);
        assert_eq!(
            refuses(&held(&[2]), &classes, &reads(&[("attn.scores", 0)])),
            None
        );
        // No class refused, and an output no class writes: neither is this
        // refusal's.
        assert_eq!(refuses(&[], &classes, &reads(&[("attn.scores", 0)])), None);
        assert_eq!(refuses(&scores, &classes, &reads(&[("hidden", 0)])), None);
    }
}
