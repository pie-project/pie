//! The composer: a program's blocks from what its layers need, not from the model's name. Each
//! phase of the layer program ([`poem_compiler::spatial::layer`]) asks for the blocks that run
//! it (units, mixer segments, side-input storage, shared caches' line, head, token loop); the
//! partition sizes them. The role kernels' copies follow their set ([`copies`]); what the kernels
//! do not run is refused by name ([`refuse`]).

pub mod copies;

use poem_compiler::spatial::layer::{LayerProgram, Mixer, Phase};
use poem_ir::GluAct;

use crate::kernels_cerebras::compile::block::Block;
use crate::kernels_cerebras::compile::block::band::Band;
use crate::kernels_cerebras::compile::block::eta_sockets::EtaSockets;
use crate::kernels_cerebras::compile::block::eta_vm::EtaVm;
use crate::kernels_cerebras::compile::block::gdn::Gdn;
use crate::kernels_cerebras::compile::block::head::{HeadCopies, HeadEast};
use crate::kernels_cerebras::compile::block::head_groups::HeadGroups;
use crate::kernels_cerebras::compile::block::moe::{MoeCopies, Router};
use crate::kernels_cerebras::compile::block::ple::Ple;
use crate::kernels_cerebras::compile::block::row_runs::RunCopies;
use crate::kernels_cerebras::compile::block::seats::Seats;
use crate::kernels_cerebras::compile::block::segments::{Onorm, Scores};
use crate::kernels_cerebras::compile::block::shared_kv::SharedKv;
use crate::kernels_cerebras::compile::block::units::{UnitCopies, Units, UnitsCopies};
use crate::kernels_cerebras::compile::floorplan::{Aux, Floorplan, HeadAt, Segment};
use crate::kernels_cerebras::compile::kernels::KernelSet;
use crate::kernels_cerebras::compile::plan::{Act, Plan, Shape};

type R<T> = Result<T, String>;

/// What a model's layers ask the program to place, read off its layer program ([`Needs::of`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    /// Attention over a layer's own cache.
    pub attention: bool,
    /// The gated delta rule.
    pub gdn: bool,
    /// Attention over the last positions only.
    pub sliding: bool,
    /// Attention over a cache another layer appends.
    pub shared_cache: bool,
    /// A per-token side input.
    pub side_in: bool,
    /// A routed bank of experts.
    pub experts: bool,
    /// A norm on a mixer's or the MLP's output before its residual add (sandwich norms): the
    /// next input norm waits on its scalar.
    pub deferred_norm: bool,
    /// Attention sinks: a per-head logit in every softmax's sum.
    pub sinks: bool,
    /// RMSNorms over each q / k head.
    pub qk_norm: bool,
    /// Biases on the q / k / v projections.
    pub attn_bias: bool,
    /// A bias on the output projection.
    pub o_bias: bool,
    /// A bias on the router's logits.
    pub router_bias: bool,
    /// Biases on the experts' legs.
    pub expert_bias: bool,
}

/// What a bias (`elemwise.add_bias`) of the param named `name` is on, by the param's last name:
/// the q / k / v projections, the output projection, the router; `None`: none the kernels know.
#[must_use]
pub fn bias_on(name: &str) -> Option<BiasOn> {
    let mut parts = name.rsplit('.');
    let last = parts.next().unwrap_or(name);
    let owner = if last == "bias" {
        parts.next()
    } else {
        last.strip_suffix("_bias")
    };
    let qkv = |o: &str| matches!(o, "q" | "k" | "v" | "qkv" | "q_proj" | "k_proj" | "v_proj");
    let owner = owner?;
    // (a packed projection's: its parts' names joined, q_proj_k_proj_v_proj)
    if !qkv(owner)
        && ["q_proj", "k_proj", "v_proj"]
            .iter()
            .all(|p| owner.contains(p))
    {
        return Some(BiasOn::Qkv);
    }
    match owner {
        "q" | "k" | "v" | "qkv" | "q_proj" | "k_proj" | "v_proj" => Some(BiasOn::Qkv),
        "o" | "o_proj" => Some(BiasOn::O),
        "router" => Some(BiasOn::Router),
        _ => None,
    }
}

/// The projections a bias is on ([`bias_on`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasOn {
    Qkv,
    O,
    Router,
}

/// Whether the param named `name` is a q / k head norm's weight, by its last name.
#[must_use]
pub fn head_norm(name: &str) -> bool {
    name.rsplit('.')
        .find(|p| *p != "w" && *p != "weight")
        .is_some_and(|p| matches!(p, "q_norm" | "k_norm"))
}

impl Needs {
    /// The needs of a layer program's phases.
    #[must_use]
    pub fn of(program: &LayerProgram) -> Needs {
        let mut n = Needs::default();
        for p in program.bodies.iter().flat_map(|b| &b.phases) {
            match p {
                Phase::Mixer {
                    mixer:
                        Mixer::Attn {
                            window,
                            shared_from,
                            ..
                        },
                    ops,
                } => {
                    n.sinks |= ops.iter().any(|o| o.op == "attn.sink");
                    n.attention |= shared_from.is_none();
                    n.shared_cache |= shared_from.is_some();
                    n.sliding |= window.is_some();
                }
                Phase::Mixer {
                    mixer: Mixer::Gdn { .. },
                    ..
                } => n.gdn = true,
                Phase::SideIn { ops } => {
                    for o in ops {
                        if o.op == "gather.embed" && o.params.iter().any(|p| p.ends_with("bias")) {
                            n.expert_bias = true;
                        } else if matches!(o.op, "gather.slice" | "gather.embed") {
                            n.side_in = true;
                        }
                    }
                }
                Phase::Matvec {
                    experts: Some(_),
                    weights,
                    ..
                } => {
                    n.experts = true;
                    // a routed leg's bias rides in its select
                    n.expert_bias |= weights
                        .iter()
                        .any(|w| w.params.iter().any(|p| p.ends_with("bias")));
                }
                Phase::Root { ops, .. } => {
                    for o in ops {
                        match o.op {
                            "elemwise.binary" => {
                                for b in o.params.iter().filter_map(|p| bias_on(p)) {
                                    match b {
                                        BiasOn::Qkv => n.attn_bias = true,
                                        BiasOn::O => n.o_bias = true,
                                        BiasOn::Router => n.router_bias = true,
                                    }
                                }
                                n.qk_norm |= o.params.iter().any(|p| head_norm(p));
                            }
                            "elemwise.cast" | "elemwise.rmsnorm" => {
                                n.qk_norm |= o.params.iter().any(|p| head_norm(p));
                            }
                            _ => {}
                        }
                    }
                    let at = |op: &str| ops.iter().position(|o| o.op == op);
                    let add = ops
                        .iter()
                        .position(|o| o.op == "elemwise.binary" && o.params.is_empty());
                    if let (Some(norm), Some(add)) = (at("elemwise.rmsnorm"), add) {
                        n.deferred_norm |= norm < add;
                    } else if let Some(red) = at("elemwise.reduce")
                        && let Some(w_off) = ops[red + 1..].iter().position(|o| {
                            !o.params.is_empty()
                                && o.params
                                    .iter()
                                    .all(|p| !head_norm(p) && bias_on(p).is_none())
                        })
                        && let Some(cast_off) = ops[red + 1 + w_off + 1..]
                            .iter()
                            .position(|o| o.op == "elemwise.cast")
                    {
                        let after_norm = red + 1 + w_off + 1 + cast_off + 1;
                        n.deferred_norm |= ops[after_norm..]
                            .iter()
                            .any(|o| o.op == "elemwise.binary" && o.params.is_empty());
                    }
                }
                _ => {}
            }
        }
        n
    }
}

/// Refuses, by name, what `shape` needs that its set's role kernels do not run (else the program
/// would silently run the model without it).
pub fn refuse(shape: &Shape) -> R<()> {
    let set = KernelSet::of_shape(shape);
    let a = &shape.attn;
    let (unmet, kernels): (Vec<(bool, &str)>, &str) = if set == KernelSet::Experts {
        (
            vec![
                (a.output_gate, "an attention output gate"),
                (
                    !matches!(shape.mlp.act, Act::SwigluOai | Act::Silu),
                    "an expert activation other than the clamped SwiGLU or SiLU's",
                ),
                (shape.ple.is_some(), "per-layer inputs"),
                (shape.norm.sandwich, "sandwich norms"),
                (shape.head.final_softcap.is_some(), "a final logit softcap"),
            ],
            "MoE",
        )
    } else {
        (
            vec![
                (
                    a.bias && set != KernelSet::Own,
                    "q / k / v projection biases",
                ),
                (a.o_bias, "an output projection bias"),
                (a.sinks, "attention sinks"),
            ],
            set.name(),
        )
    };
    match unmet.iter().find(|(on, _)| *on) {
        Some((_, what)) => Err(format!("the {kernels} kernels run no {what}")),
        None => Ok(()),
    }
}

/// The role kernels' layer phases (the comptime `NRM`, `MIXK`, `ACT`, `PLE`, `KVS`, ...), from
/// what the layer program needs; one image a role over every layer program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Schedule {
    /// The input phases' norm: 0 direct, 1 deferred (sandwich norms), 2 scaled (attention / MoE
    /// halves).
    pub nrm: u32,
    /// The mixer kind: 0 own-cache attention / GDN, 1 sliding / global and shared caches, 2 an
    /// attention half's (its MoE half's is [`Schedule::moe`]).
    pub mixk: u32,
    /// The MLP's activation: 0 SiLU, 1 GELU-tanh (a MoE half's is its own).
    pub act: u32,
    /// 1: a per-layer embedding phase after the MLP.
    pub ple: u32,
    /// 1: the shared caches' KVS line.
    pub kvs: u32,
    /// 1: x leaves the last unit for the head by row groups ([`HeadAt::Groups`]).
    pub hg: u32,
    /// (attention halves) 1: the q / k / v biases; 1: the sinks; 1: the q / k head norms.
    pub qb: u32,
    pub snk: u32,
    pub qkn: u32,
    /// (MoE halves) 1: the output projection's bias; 1: the router's bias; 1: the experts' biases.
    pub ob: u32,
    pub rb: u32,
    pub xb: u32,
    /// (MoE halves) the experts' GLU: 0 the clamped SwiGLU, 1 SiLU's.
    pub glu: u32,
    /// (windowed rows) 1: a global layer projects q | raw k and takes v as k's unscaled norm
    /// (Gemma 4's k = v checkpoints).
    pub kev: u32,
}

impl Schedule {
    /// The phases of `program`'s layers laid as `fp`.
    #[must_use]
    pub fn of(program: &LayerProgram, fp: &Floorplan) -> Schedule {
        let needs = &Needs::of(program);
        let set = KernelSet::of(needs);
        let gelu = program
            .bodies
            .iter()
            .any(|b| b.glu == Some(GluAct::GegluTanh));
        Schedule {
            nrm: if needs.experts {
                2
            } else {
                u32::from(needs.deferred_norm)
            },
            mixk: if needs.experts {
                2
            } else {
                u32::from(needs.sliding || needs.shared_cache)
            },
            act: u32::from(gelu),
            ple: u32::from(needs.side_in),
            kvs: u32::from(needs.shared_cache),
            hg: u32::from(fp.head.at == HeadAt::Groups),
            qb: u32::from(needs.attn_bias),
            snk: u32::from(needs.sinks),
            qkn: u32::from(needs.qk_norm),
            ob: u32::from(needs.o_bias),
            rb: u32::from(needs.router_bias),
            xb: u32::from(needs.expert_bias),
            glu: u32::from(program.bodies.iter().any(|b| b.glu == Some(GluAct::Swiglu))),
            kev: u32::from(set == KernelSet::Windows),
        }
    }

    /// A MoE half's mixer kind.
    #[must_use]
    pub fn moe(&self) -> u32 {
        self.mixk + 1
    }
}

/// What the role kernels read off the PEs of the blocks the composer places: the copies onto
/// each kind ([`copies::of`]). A kind with no copies is one the kernels do not run.
#[derive(Default)]
pub struct KernelCopies {
    pub units: Option<UnitCopies>,
    pub runs: Option<RunCopies>,
    pub moe: Option<MoeCopies>,
    pub head: Option<HeadCopies>,
}

fn take<T>(c: Option<T>, what: &str) -> R<T> {
    c.ok_or_else(|| format!("compose: the kernels place no {what}"))
}

/// The blocks of `plan`'s floorplan, in order: the units, the segments over them, the feature
/// blocks beside them (side-input storage, shared caches' line), the head, the token loop, the
/// seats.
pub fn blocks(plan: &Plan, set: KernelSet, fp: &Floorplan) -> R<Vec<Box<dyn Block>>> {
    let copies = copies::of(plan, set)?;
    let shape = &fp.units.shape;
    let mut out: Vec<Box<dyn Block>> = Vec::new();
    let unit_copies = match (copies.units, copies.runs, copies.moe) {
        (_, _, Some(c)) => UnitsCopies::Halves(c),
        (_, Some(c), None) => UnitsCopies::Runs(c),
        (c, None, None) => UnitsCopies::Plain(take(c, "units")?),
    };
    out.push(Box::new(Units {
        grid: fp.units.grid(),
        halves: shape.halves(),
        copies: unit_copies,
    }));
    for s in &fp.segments {
        match *s {
            Segment::Scores { width } => out.push(Box::new(Scores {
                width,
                rows: shape.attn_rows().collect(),
                cols: shape.attn_cols(),
            })),
            Segment::Router { width } => out.push(Box::new(Router { width })),
            Segment::Gdn => out.push(Box::new(
                Gdn::of(plan).ok_or("compose: GDN segments with no GDN layer")?,
            )),
            Segment::Onorm { width } => out.push(Box::new(Onorm { width })),
        }
    }
    for a in &fp.aux {
        match a {
            Aux::Store(columns) => out.push(Box::new(Ple {
                columns: columns.clone(),
            })),
            Aux::KvLine => out.push(Box::new(SharedKv)),
        }
    }
    let h = fp.head;
    match h.at {
        HeadAt::East => {
            out.push(Box::new(HeadEast {
                cols: h.cols,
                rows: h.rows,
                token_loop: fp.token_loop,
                copies: take(copies.head, "head")?,
            }));
            if fp.token_loop {
                out.push(Box::new(EtaVm { at: h.at }));
            }
            if plan.eta {
                out.push(Box::new(EtaSockets));
            }
        }
        HeadAt::Groups => {
            out.push(Box::new(HeadGroups {
                cols: h.cols,
                rows: h.rows,
                copies: take(copies.head, "head")?,
            }));
            out.push(Box::new(EtaVm { at: h.at }));
        }
        HeadAt::Band => {
            out.push(Box::new(Band {
                cols: h.cols,
                rows: h.rows,
                vocab_rows: h.vocab_rows,
            }));
            if fp.token_loop {
                out.push(Box::new(EtaVm { at: h.at }));
            }
        }
    }
    let ple = fp.aux.iter().any(|a| matches!(a, Aux::Store(_)));
    out.push(Box::new(Seats { m: plan.seats, ple }));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_cerebras::compile::program::Program;
    use crate::kernels_cerebras::compile::target::{SHIPPING, searched};

    fn trace(name: &str) -> poem_ir::Trace {
        poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Cerebras)
    }

    fn program(t: &poem_ir::Trace) -> LayerProgram {
        let a = poem_compiler::analysis::analyze(t).unwrap();
        poem_compiler::spatial::layer::lower(t, &a, &|g| {
            poem_compiler::spatial::layer::single_token(t, g)
        })
        .unwrap()
    }

    /// The schedule of `name`'s plan (the search's).
    fn schedule(name: &str) -> Schedule {
        let p = searched(name).plan;
        let sc = Program::of(p.clone()).unwrap().schedule;
        let fp = Floorplan::of(
            &p,
            &crate::kernels_cerebras::compile::floorplan::Requests::of(&Needs::of(&program(
                &trace(name),
            ))),
        );
        assert_eq!(
            Schedule::of(&program(&trace(name)), &fp.unwrap()),
            sc,
            "{name}"
        );
        sc
    }

    /// The role kernels' phases read off each shipping model's layer program and floorplan: what
    /// its kernels were built with.
    #[test]
    fn a_layer_program_schedules_its_kernels() {
        for (name, nrm, mixk, act, ple, kvs, hg) in [
            ("qwen35(size=d9b)-bf16-kv-bf16", 0, 0, 0, 0, 0, 0),
            ("llama3(size=8b)-bf16-kv-bf16", 0, 0, 0, 0, 0, 0),
            ("gemma4(size=e4b)-bf16-kv-bf16", 1, 1, 1, 1, 1, 0),
            ("gemma4(size=12b)-bf16-kv-bf16", 1, 1, 1, 0, 0, 1),
            (
                "gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
                2,
                2,
                0,
                0,
                0,
                0,
            ),
        ] {
            let sc = schedule(name);
            assert_eq!(
                (sc.nrm, sc.mixk, sc.act, sc.ple, sc.kvs, sc.hg),
                (nrm, mixk, act, ple, kvs, hg),
                "{name}"
            );
        }
        // the MoE halves' variants: gpt-oss's biases and sinks, the mini's head norms and SiLU
        for (name, want) in [
            (
                "gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
                (1, 1, 0, 1, 1, 1, 0),
            ),
            (
                "qwen3_moe(experts=16,layers=4,size=30b_a3b)-bf16-kv-bf16",
                (0, 0, 1, 0, 0, 0, 1),
            ),
        ] {
            let sc = schedule(name);
            assert_eq!(
                (sc.qb, sc.snk, sc.qkn, sc.ob, sc.rb, sc.xb, sc.glu),
                want,
                "{name}"
            );
        }
    }

    /// Every shipping model's plan composes and builds, each class in its block's preferred
    /// colour.
    #[test]
    fn every_shipping_plan_composes() {
        // ... and keeps every class's preferred colour: the colouring changes no shipping palette
        let check = |p: crate::kernels_cerebras::compile::plan::Plan, what: &str| {
            let prog = Program::of(p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let declared = crate::kernels_cerebras::compile::fabric::Palette::of(
                prog.blocks.iter().flat_map(|b| b.colours()),
            );
            assert_eq!(prog.palette.map, declared.map, "{what}");
        };
        for name in SHIPPING {
            check(searched(name).plan, name);
        }
    }

    /// A reduction group need not divide its chain: the last group of each half is short.
    #[test]
    fn a_short_last_reduction_group_composes() {
        for (name, set) in [
            ("qwen35(size=d9b)-bf16-kv-bf16", "G2=5"),
            ("qwen35(size=d9b)-bf16-kv-bf16", "G2Y=5"),
            ("gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4", "G2=5"),
        ] {
            let p = searched(name);
            let preset = p.preset.set(set).unwrap();
            crate::kernels_cerebras::compile::floorplan::plan(&p.plan.shape, &preset)
                .and_then(Program::of)
                .unwrap_or_else(|e| panic!("{name} {set}: {e}"));
        }
    }

    /// The EtaVm's sockets compose east of the head and emit (`ETA=1`).
    #[test]
    fn the_eta_sockets_compose() {
        for name in [
            "llama3(size=8b)-bf16-kv-bf16",
            "qwen3(size=8b)-bf16-kv-bf16",
        ] {
            let p = searched(name);
            let preset = p.preset.set("ETA=1").unwrap();
            let prog = crate::kernels_cerebras::compile::floorplan::plan(&p.plan.shape, &preset)
                .and_then(Program::of)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let e = prog
                .floor
                .eta
                .unwrap_or_else(|| panic!("{name}: no sockets"));
            assert_eq!(
                e.x,
                prog.floor.head.rect.x + prog.floor.head.rect.w,
                "{name}"
            );
            let levers =
                crate::kernels_cerebras::compile::emit::params::Levers::of(&prog.plan.levers, "")
                    .unwrap();
            let dir =
                std::env::temp_dir().join(format!("eta-sockets-{}-{name}", std::process::id()));
            crate::kernels_cerebras::compile::build::emit(
                &prog,
                &levers,
                None,
                &dir,
                &crate::kernels_cerebras::compile::build::EMITS,
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
