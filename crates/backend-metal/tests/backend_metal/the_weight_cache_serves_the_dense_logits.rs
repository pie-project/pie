#![cfg(target_vendor = "apple")]

//! The weight cache's streamed weights (`backend_metal::store::streamed`:
//! token-id-gathered table rows, routed experts) land the same logits, bit
//! for bit, wherever their atoms are read from: the weight in place (nothing
//! named), every atom in a pool slot, every other atom in one, the whole set
//! held (the weights' own copies given back), and every atom in a slot whose
//! chunks are evacuated mid-decode; each against the load that states no
//! weight shape at all (the contiguous weights). The
//! use record counts one row read a token and whole routes of experts, and
//! a seat-addressed fire refuses to run over a weight slot in the seats' own
//! chunks.

use backend_metal::serve::Seated;
use backend_metal::{Boot, Lane, Shell};
use engine::chunk::{Evacuation, ResidentWeight, WeightAtom, WeightKind, WeightResidency};
use poem_compiler::Budget;

use super::a_scattered_pool_serves_the_same_logits::{Fixture, argmax, fixture_of, same, word};

const PAGE: u32 = 16;
const CONTEXT: u32 = 256;
const SEATS: u32 = 4;
const STEPS: usize = 12;

fn load(fixture: &Fixture, whole: bool) -> Shell {
    load_as(fixture, whole, false, &fixture.container)
}

/// The shell over `checkpoint`, told the runtime holds its weights where
/// `held`.
fn load_as(fixture: &Fixture, whole: bool, held: bool, checkpoint: &std::path::Path) -> Shell {
    let residency = backend_metal::ResidencyPlan::default().with_weights_held(held);
    load_planned(
        fixture,
        if whole {
            residency.with_whole_weights()
        } else {
            residency
        },
        checkpoint,
    )
}

/// The shell over `checkpoint` under `residency`.
fn load_planned(
    fixture: &Fixture,
    residency: backend_metal::ResidencyPlan,
    checkpoint: &std::path::Path,
) -> Shell {
    Shell::load(Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint,
        budget: Budget::new(SEATS, 256),
        patches: None,
        voxels: None,
        profile: None,
        page_size: PAGE,
        context: CONTEXT,
        context_fits: false,
        slots: SEATS,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        runahead: engine::runahead::Runahead::F1,
        residency,
        profiles: None,
        top: backend_metal::Top::EveryRung,
        measure: engine::rates::Measuring::Time,
    })
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    .unwrap_or_else(|why| panic!("the shell loads: {why}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// No weight shape stated: the contiguous table.
    Whole,
    /// Shapes stated, nothing named: every block read in place.
    Host,
    /// Every block in a slot.
    Resident,
    /// Every other block in a slot.
    Mixed,
    /// Every block in a slot, held: the tables' own copies go.
    Held,
    /// Every block in a slot, the slots' chunks evacuated mid-decode.
    Evacuated,
    /// Told held: the load seats every atom itself (out of a serving
    /// artifact's file where `warm`) and the runtime adopts the seating.
    Seated { warm: bool },
    /// Told held, warm: the runtime names every atom another slot.
    Reseated,
}

/// Whether the fixture's container is a serving artifact already (a
/// quantized deployment's: it loads from nothing else).
fn is_serving(fixture: &Fixture) -> bool {
    fixture.container.to_string_lossy().ends_with(".serving.zt")
}

/// The fixture's planes as a serving artifact beside its checkpoint.
fn serving(fixture: &Fixture) -> std::path::PathBuf {
    if is_serving(fixture) {
        return fixture.container.clone();
    }
    let path = fixture.container.with_extension("serving.zt");
    if !path.exists() {
        super::a_scattered_pool_serves_the_same_logits::write_serving(&path, &fixture.trace);
    }
    path
}

/// The slot refs every block of every stated shape takes from chunk
/// `first` on, shape after shape; and the chunks they span.
fn lay(shell: &Shell, first: u32, keep: impl Fn(u32) -> bool) -> (Vec<ResidentWeight>, u32) {
    let facts = shell.pool_chunk_facts();
    let mut chunk = first;
    let mut named = Vec::new();
    for shape in &facts.weights {
        named.extend(
            (0..shape.count)
                .filter(|&atom| keep(atom))
                .map(|atom| ResidentWeight {
                    atom: WeightAtom {
                        shape: shape.id,
                        atom,
                    },
                    slot: chunk * shape.slots_per_chunk + atom,
                }),
        );
        chunk += shape.count.div_ceil(shape.slots_per_chunk);
    }
    (named, chunk - first)
}

/// A 150-token prefill and `STEPS` greedy decodes on seat 0: every logit
/// row, and the tokens fed.
fn serve(fixture: &Fixture, mode: Mode) -> (Vec<Vec<f32>>, u64) {
    let told = matches!(mode, Mode::Seated { .. } | Mode::Reseated);
    let warm = matches!(mode, Mode::Seated { warm: true } | Mode::Reseated);
    let mut shell = if told {
        let checkpoint = if warm {
            serving(fixture)
        } else {
            fixture.container.clone()
        };
        load_as(fixture, false, true, &checkpoint)
    } else {
        load(fixture, mode == Mode::Whole)
    };
    assert_eq!(
        shell.weights_warm(),
        warm || is_serving(fixture),
        "{mode:?}: the road the load took"
    );
    let facts = shell.pool_chunk_facts();
    for shape in &facts.weights {
        assert_eq!(
            shape.seated.is_some(),
            told,
            "{mode:?}: shape {} states the load's seating only where told held",
            shape.id
        );
    }
    facts.validate().expect("the facts hang together");
    // A load told held reads its token-id tables in place (unified memory:
    // no pool copy); a miniature that streams only such tables then states
    // no shape and serves as the whole load does.
    let in_place = told && facts.weights.is_empty();
    if mode == Mode::Whole || in_place {
        assert!(facts.weights.is_empty(), "a whole-weights load states none");
    } else {
        assert!(
            !facts.weights.is_empty(),
            "this miniature streams a table by its rows"
        );
    }
    // The weight slots from the first segment above the seats' runs, so a
    // seat-addressed fire never writes them.
    let segment = facts.segment_chunks;
    let first = shell.pool_layout().free_chunk().div_ceil(segment) * segment;
    let (all, span) = lay(&shell, first, |_| true);
    // Room for the slots twice over: the evacuation's targets above them.
    let commit = (first + 2 * span).div_ceil(segment);
    shell.commit_segments(commit).expect("the segments commit");
    let named = match mode {
        _ if in_place => None,
        Mode::Seated { .. } => Some((
            facts
                .weights
                .iter()
                .flat_map(|shape| {
                    let seated = shape.seated.expect("seated");
                    (0..shape.count).map(move |atom| ResidentWeight {
                        atom: WeightAtom {
                            shape: shape.id,
                            atom,
                        },
                        slot: seated + atom,
                    })
                })
                .collect(),
            true,
        )),
        // Past the load's seating: every atom moves.
        Mode::Reseated => {
            let last = facts
                .weights
                .iter()
                .map(|shape| {
                    (shape.seated.expect("seated") + shape.count - 1) / shape.slots_per_chunk
                })
                .max()
                .unwrap_or(0);
            Some((lay(&shell, last + 1, |_| true).0, true))
        }
        Mode::Whole | Mode::Host => None,
        Mode::Resident | Mode::Evacuated => Some((all.clone(), false)),
        Mode::Held => Some((all.clone(), true)),
        Mode::Mixed => Some((lay(&shell, first, |atom| atom % 2 == 0).0, false)),
    };
    if let Some((resident, held)) = named {
        let count = resident.len() as u64;
        shell
            .weight_residency(&WeightResidency {
                staging: Vec::new(),
                resident,
                held,
            })
            .expect("the residency lands");
        assert_eq!(shell.weight_atoms().0, count, "{mode:?}: the blocks named");
        assert_eq!(
            shell.weights_given_back(),
            mode == Mode::Held || (told && !in_place),
            "{mode:?}: the tables' own copies go only under a held set naming every block"
        );
    }
    let prompt: Vec<u32> = (0..150u32).map(|at| (at * 37 + 11) % 256).collect();
    let mut held = 0u32;
    let mut fed = prompt;
    let mut tokens = 0u64;
    let mut rows = Vec::new();
    for step in 0..=STEPS {
        if mode == Mode::Evacuated && step == STEPS / 2 {
            let moves = (0..span)
                .map(|at| (first + at, first + span + at))
                .collect();
            shell
                .evacuate(&Evacuation { moves })
                .expect("the evacuation lands");
        }
        let seated = Seated {
            replay_stated: None,
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, fed.len() as u32),
                tokens: &fed,
            })
        };
        let got = shell.fire_seated(&[seated]).expect("the fire lands");
        held += fed.len() as u32;
        tokens += fed.len() as u64;
        fed = vec![argmax(&got[0])];
        rows.extend(got);
    }
    if mode != Mode::Whole {
        let hashed: Vec<&str> = backend_metal::store::streamed::mxfp8_rows(&fixture.trace)
            .into_iter()
            .map(|p| fixture.trace.params[p].name.as_str())
            .collect();
        let uses = shell.weight_uses().expect("the use record reads");
        for shape in &facts.weights {
            let reads: u64 = uses
                .uses
                .iter()
                .filter(|(atom, _)| atom.shape == shape.id)
                .map(|(_, n)| u64::from(*n))
                .sum();
            match shape.kind {
                // An Engram table reads a row of each of its hashed ids a
                // token.
                WeightKind::Rows if hashed.iter().any(|name| shape.name.contains(name)) => {
                    assert!(
                        reads > tokens && reads.is_multiple_of(tokens),
                        "{mode:?}: {reads} hashed row reads over {tokens} tokens"
                    );
                }
                // One read a token, at the shape's first table.
                WeightKind::Rows => assert_eq!(reads, tokens, "{mode:?}: the row reads counted"),
                // Each route a token takes reads an expert of each layer.
                WeightKind::Expert => {
                    assert!(
                        reads >= tokens && reads.is_multiple_of(tokens),
                        "{mode:?}: {reads} expert reads over {tokens} tokens"
                    );
                }
            }
        }
        let resident: u32 = uses.held.iter().map(|h| h.resident).sum();
        assert_eq!(u64::from(resident), shell.weight_atoms().0);
        let again = shell.weight_uses().expect("the use record reads");
        assert!(again.uses.is_empty(), "a read record is zeroed");
    }
    if mode == Mode::Held {
        // A held set is the load's for life.
        let moved = lay(&shell, first + span, |_| true).0;
        assert!(
            shell
                .weight_residency(&WeightResidency {
                    staging: Vec::new(),
                    resident: moved,
                    held: true,
                })
                .is_err(),
            "a held block named a new slot after its table went"
        );
        assert!(
            shell
                .weight_residency(&WeightResidency {
                    staging: Vec::new(),
                    resident: all,
                    held: false,
                })
                .is_err(),
            "a set that is not held after a held one"
        );
    }
    if mode == Mode::Host {
        // A weight slot in the seats' runs (past the null chunk and the
        // tables run): a seat-addressed fire refuses.
        let (seat_named, _) = lay(&shell, 1 + shell.pool_layout().tables, |atom| atom == 0);
        shell
            .weight_residency(&WeightResidency {
                staging: Vec::new(),
                resident: seat_named,
                held: false,
            })
            .expect("the residency lands");
        let seated = Seated {
            replay_stated: None,
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, 1),
                tokens: &fed,
            })
        };
        assert!(
            shell.fire_seated(&[seated]).is_err(),
            "a seat-addressed fire over a weight slot in a seat run"
        );
    }
    (rows, tokens)
}

fn check(model: &str) {
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    check_fixture(model, &fixture_of(model, None));
}

fn check_fixture(model: &str, fixture: &Fixture) {
    let (whole, _) = serve(fixture, Mode::Whole);
    for mode in [
        Mode::Host,
        Mode::Resident,
        Mode::Mixed,
        Mode::Held,
        Mode::Evacuated,
        Mode::Seated { warm: false },
        Mode::Seated { warm: true },
        Mode::Reseated,
    ] {
        let (got, _) = serve(fixture, mode);
        // A dropped shell gives the device back what it held, its
        // weight-cache tables in the residency set too: the next load
        // measures what the device holds before it as held outside.
        let left = backend_metal::Context::bind()
            .expect("a device")
            .allocated();
        assert!(
            left <= 16 << 20,
            "{model}: {mode:?}: the dropped shell leaves {} MiB allocated",
            left >> 20
        );
        same(
            &format!("{model}: rows {mode:?} against whole"),
            &got,
            &whole,
        );
    }
}

#[test]
fn a_row_streamed_per_layer_table_serves_the_dense_logits() {
    let _device = crate::device_alone();
    check("gemma4(layers=1,size=e4b,vision=false)");
}

#[test]
fn a_row_streamed_embedding_serves_the_dense_logits() {
    let _device = crate::device_alone();
    check("deepseek4(experts=16,layers=5,size=v4_flash)");
}

/// Six layers' per-layer tables gathered alike: one rows shape whose slot
/// holds a block of each, table after table.
#[test]
fn row_streamed_tables_gathered_alike_serve_the_dense_logits() {
    let _device = crate::device_alone();
    check("gemma4(layers=6,size=e4b,vision=false)");
}

/// A mixture's dense routed banks, an expert at a time.
fn experts(model: &str) {
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    experts_of(model, &fixture_of(model, None));
}

/// [`experts`] over `fixture`, served as `model`.
fn experts_of(model: &str, fixture: &Fixture) {
    let shell = load(fixture, false);
    let facts = shell.pool_chunk_facts();
    drop(shell);
    assert!(
        facts
            .weights
            .iter()
            .any(|shape| shape.kind == WeightKind::Expert),
        "{model} streams no routed bank an expert at a time: {:?}",
        facts
            .weights
            .iter()
            .map(|shape| (shape.id, shape.kind, &shape.name))
            .collect::<Vec<_>>()
    );
    check_fixture(model, fixture);
}

/// Qwen 3.8 Flash Next cut to four layers and sixteen experts, its n-gram
/// table at widths of its own (the release's too wide to seed): the family
/// held in memory with that size, `cut`, added.
const FLASH_NEXT_CUT: &str = r#"
SIZES["cut"] = struct(family = "Qwen 3.8 Flash Next", **dict(FLASH_NEXT, layers = 4, experts = 16, ple_base_vocab = 1250000, ple_split_parts = 8))
"#;

/// The trace of [`FLASH_NEXT_CUT`] deployed as `rest` spells
/// (`bf16-kv-bf16`).
fn flash_next_cut(rest: &str) -> poem::Trace {
    use poem_compiler::catalog::{Deployment, one_rank, open_spelled};
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let family = std::fs::read_to_string(models.join("qwen4.poem")).expect("the family is read");
    files.retain(|(name, _)| name != "qwen4.poem");
    files.push(("qwen4.poem".to_string(), family + FLASH_NEXT_CUT));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = std::sync::Arc::new(
        open_spelled(&source, "qwen4(size=cut)").unwrap_or_else(|why| panic!("{}", why.0)),
    );
    let plain = Deployment::of_target(
        program.clone(),
        one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
    )
    .unwrap_or_else(|why| panic!("{}", why.0));
    let deploy = plain
        .model
        .parse(rest)
        .unwrap_or_else(|| panic!("`{rest}` spells a deployment"));
    Deployment::of_target(program, deploy)
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace(poem::Platform::Metal)
}

// The other miniatures with dense routed banks do not serve on this engine
// today, for reasons apart from the cache: dots3_note(experts=16,layers=6) needs MLA
// prefill, and mimo2(experts=8,layers=6,size=flash)'s layout reads an
// experts dtype the bf16 fixture does not state.

/// A Mamba2 hybrid: its convs feed no deferred recurrence, so the shell
/// buffers none in an rs list (as the recipe keeps none).
#[test]
fn a_mixtures_dense_experts_serve_the_dense_logits_nemotron() {
    let _device = crate::device_alone();
    experts("nemotron_h(experts=16,layers=6,size=nano)");
}

/// A gated-delta hybrid with a conv no deferred recurrence reads.
#[test]
fn a_mixtures_dense_experts_serve_the_dense_logits_qwen4_3p8_flash_next() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let name = "qwen4(size=cut)-bf16-kv-bf16";
    let fixture = super::a_scattered_pool_serves_the_same_logits::fixture_from(
        flash_next_cut("bf16-kv-bf16"),
        name,
    );
    experts_of(name, &fixture);
}

#[test]
fn a_mixtures_dense_experts_serve_the_dense_logits_minimax() {
    let _device = crate::device_alone();
    experts("minimax_m3(experts=8,layers=6,size=m3)");
}

#[test]
fn a_mixtures_dense_experts_serve_the_dense_logits_qwen3() {
    let _device = crate::device_alone();
    experts("qwen3_moe(experts=16,layers=4,size=30b_a3b)");
}

/// Experts the recipe cuts into 27 pieces on their output axis.
#[test]
fn a_mixtures_dense_experts_serve_the_dense_logits_dsv4() {
    let _device = crate::device_alone();
    experts("deepseek4(experts=16,layers=5,size=v4_flash)");
}

/// A quantized deployment's routed banks (their codes, scales, zero points
/// and expert biases, an expert at a time) or tables (a block of rows at a
/// time), out of the test kit's serving artifact.
fn quantized(name: &str, kind: WeightKind) {
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    quantized_of(
        name,
        &super::a_scattered_pool_serves_the_same_logits::deployed_fixture(name),
        kind,
    );
}

/// [`quantized`] over `fixture`, served as `name`.
fn quantized_of(name: &str, fixture: &Fixture, kind: WeightKind) {
    let shell = load(fixture, false);
    let facts = shell.pool_chunk_facts();
    drop(shell);
    assert!(
        facts.weights.iter().any(|shape| shape.kind == kind),
        "{name} streams no {kind:?} shape: {:?}",
        facts
            .weights
            .iter()
            .map(|shape| (shape.id, shape.kind, &shape.name))
            .collect::<Vec<_>>()
    );
    check_fixture(name, fixture);
}

/// Affine u4/64 experts (and dense planes).
#[test]
fn a_mixtures_quantized_experts_serve_the_whole_logits_affine() {
    let _device = crate::device_alone();
    quantized(
        "qwen3_moe(experts=16,layers=4,size=30b_a3b)-u4g64-kv-bf16",
        WeightKind::Expert,
    );
}

/// MXFP4 experts (bf16 dense planes).
#[test]
fn a_mixtures_quantized_experts_serve_the_whole_logits_mxfp4() {
    let _device = crate::device_alone();
    quantized(
        "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        WeightKind::Expert,
    );
}

/// MXFP4 experts with expert biases (gpt-oss: the gate-up's read by the
/// select, the down's added by a route-weighted gather, read in place).
#[test]
fn a_mixtures_quantized_experts_serve_the_whole_logits_mxfp4_biased() {
    let _device = crate::device_alone();
    quantized(
        "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        WeightKind::Expert,
    );
}

/// MXFP4 experts as released beside u4g64 projections (widened from the
/// release's fp8), the Engram tables MXFP8 rows: stated as rows shapes held
/// or not, they land the logits the contiguous table does.
#[test]
fn a_mixtures_released_experts_and_mxfp8_tables_serve_the_whole_logits() {
    let _device = crate::device_alone();
    const NAME: &str = "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@proj=u4g64,dense=u4g64,experts=mxfp4,table=mxfp8";
    if backend_metal::device::present() {
        let fixture = super::a_scattered_pool_serves_the_same_logits::deployed_fixture(NAME);
        for held in [false, true] {
            let shell = load_as(&fixture, false, held, &fixture.container);
            let facts = shell.pool_chunk_facts();
            drop(shell);
            assert!(
                facts
                    .weights
                    .iter()
                    .any(|shape| shape.kind == WeightKind::Rows && shape.name.contains(".engram.")),
                "held {held}: no Engram table streams by its rows: {:?}",
                facts
                    .weights
                    .iter()
                    .map(|shape| (shape.kind, &shape.name))
                    .collect::<Vec<_>>()
            );
        }
    }
    quantized(NAME, WeightKind::Expert);
    quantized(NAME, WeightKind::Rows);
}

/// Affine 4-bit per-layer tables, their rows a block at a time.
#[test]
fn quantized_per_layer_tables_serve_the_whole_logits() {
    let _device = crate::device_alone();
    quantized(
        "gemma4(layers=6,size=e4b,vision=false)-u4g64-kv-bf16",
        WeightKind::Rows,
    );
}

/// Affine u2/128 experts (and a u4/32 n-gram table, u4/64 and u8/64 dense
/// planes).
#[test]
fn a_mixtures_quantized_experts_serve_the_whole_logits_affine_u2() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let rest = "u4g64-u2g128-kv-bf16";
    let name = format!("qwen4(size=cut)-{rest}");
    let fixture = super::a_scattered_pool_serves_the_same_logits::deployed_fixture_of(
        flash_next_cut(rest),
        &name,
    );
    quantized_of(&name, &fixture, WeightKind::Expert);
}

/// A 150-token prefill and `STEPS` greedy decodes on seat 0 of `shell`,
/// nothing named resident: every logit row.
fn decoded(fixture: &Fixture, mut shell: Shell) -> Vec<Vec<f32>> {
    let facts = shell.pool_chunk_facts();
    let segment = facts.segment_chunks;
    let first = shell.pool_layout().free_chunk().div_ceil(segment) * segment;
    let (_, span) = lay(&shell, first, |_| true);
    shell
        .commit_segments((first + 2 * span).div_ceil(segment))
        .expect("the segments commit");
    decode(fixture, &mut shell)
}

/// [`decoded`] on `shell` as it stands, its segments committed already.
fn decode(fixture: &Fixture, shell: &mut Shell) -> Vec<Vec<f32>> {
    let mut held = 0u32;
    let mut fed: Vec<u32> = (0..150u32).map(|at| (at * 37 + 11) % 256).collect();
    let mut rows = Vec::new();
    for _ in 0..=STEPS {
        let seated = Seated {
            replay_stated: None,
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, fed.len() as u32),
                tokens: &fed,
            })
        };
        let got = shell.fire_seated(&[seated]).expect("the fire lands");
        held += fed.len() as u32;
        fed = vec![argmax(&got[0])];
        rows.extend(got);
    }
    rows
}

/// A quantized weight the warm load keeps apart for the weight cache and no
/// cache shape takes is read whole, in place, out of its own window: its
/// codes and its scales and zero points alike (each bound through its own
/// row's handle), landing the logits the cache-read load does, bit for bit.
/// An affine u4/64 bank, an MXFP4 bank, and MXFP8 Engram rows.
#[test]
fn an_unclaimed_quantized_weight_is_read_whole_in_place() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    for (name, kind) in [
        (
            "qwen3_moe(experts=16,layers=4,size=30b_a3b)-u4g64-kv-bf16",
            WeightKind::Expert,
        ),
        (
            "deepseek4(size=v4p1_flash_mini)-bf16-mxfp4-kv-bf16@experts=mxfp4",
            WeightKind::Expert,
        ),
        (
            "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@proj=u4g64,dense=u4g64,experts=mxfp4,table=mxfp8",
            WeightKind::Rows,
        ),
    ] {
        let fixture = super::a_scattered_pool_serves_the_same_logits::deployed_fixture(name);
        assert!(
            is_serving(&fixture),
            "{name}: the warm road keeps weights apart"
        );
        let claimed = load_planned(
            &fixture,
            backend_metal::ResidencyPlan::default(),
            &fixture.container,
        );
        assert!(
            claimed
                .pool_chunk_facts()
                .weights
                .iter()
                .any(|shape| shape.kind == kind),
            "{name}: the cache takes a {kind:?} shape"
        );
        let claimed = decoded(&fixture, claimed);
        let unclaimed = load_planned(
            &fixture,
            backend_metal::ResidencyPlan::default().with_unclaimed_weights(),
            &fixture.container,
        );
        assert!(
            unclaimed.pool_chunk_facts().weights.is_empty(),
            "{name}: no cache shape takes a weight"
        );
        let unclaimed = decoded(&fixture, unclaimed);
        same(
            &format!("{name}: read whole in place against the cache"),
            &unclaimed,
            &claimed,
        );
    }
}

/// A weight read in place past what one buffer binds is cut into windows of
/// whole cache entries, and every miss reads its entry through the window
/// that holds it: under a window ceiling a quarter of the largest such
/// weight, a miniature's routed banks and MXFP8 Engram rows are each read
/// through several windows, landing the logits one window a weight does,
/// bit for bit.
#[test]
fn a_weight_read_in_place_through_several_windows_serves_the_same_logits() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    for name in [
        "qwen3_moe(experts=16,layers=4,size=30b_a3b)-u4g64-kv-bf16",
        "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@proj=u4g64,dense=u4g64,experts=mxfp4,table=mxfp8",
    ] {
        let fixture = super::a_scattered_pool_serves_the_same_logits::deployed_fixture(name);
        assert!(
            is_serving(&fixture),
            "{name}: the warm road keeps weights apart"
        );
        let whole = load_planned(
            &fixture,
            backend_metal::ResidencyPlan::default(),
            &fixture.container,
        );
        let read = whole.read_in_place();
        assert!(
            read.iter().all(|(_, _, windows)| *windows <= 1),
            "{name}: a weight within a buffer is read through one window: {read:?}"
        );
        let largest = read
            .iter()
            .filter(|(_, _, windows)| *windows == 1)
            .map(|(_, bytes, _)| *bytes)
            .max()
            .unwrap_or_else(|| panic!("{name}: a miss reads a weight in place: {read:?}"));
        let whole = decoded(&fixture, whole);
        // A window spans the pages around its bytes: a page either side.
        let ceiling = largest / 4 + 2 * 16384;
        let cut = load_planned(
            &fixture,
            backend_metal::ResidencyPlan::default().with_window_ceiling(ceiling),
            &fixture.container,
        );
        let read = cut.read_in_place();
        assert!(
            read.iter().any(|(_, _, windows)| *windows >= 3),
            "{name}: under a {ceiling}-byte ceiling the largest weight is cut: {read:?}"
        );
        let cut = decoded(&fixture, cut);
        same(
            &format!("{name}: several windows a weight against one"),
            &cut,
            &whole,
        );
    }
}

/// A held load whose pool cannot seat every atom beside the seats fills a
/// ring of its own slots instead of reading weights in place, states each
/// ring-filled shape lendable (its floor what one fire reads, held in its
/// own slots; no atom the runtime names), and lands the seated load's logits from its floor alone.
#[test]
fn a_held_load_its_pool_cannot_seat_is_ring_filled_and_states_its_rings_lendable() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, want, mut ringed) = ring_filled(DSV41);
    let facts = ringed.pool_chunk_facts();
    let lendable: Vec<_> = facts.weights.iter().filter(|w| w.lendable > 0).collect();
    assert!(
        !lendable.is_empty(),
        "a ring-filled shape is stated lendable"
    );
    let rings = ringed.weight_rings();
    assert!(!rings.is_empty() && rings.iter().all(|&(_, lent)| lent == 0));
    assert!(lendable.iter().all(|w| w.seated.is_none()
        && w.floor_slots > 0
        && rings.iter().any(|&(floor, _)| floor == w.floor_slots)));
    same("a ring at its floor", &decode(&fixture, &mut ringed), &want);
}

/// A ring-filled load under the kernel profile, which waits for the GPU to
/// run each dispatch as it fires: each held fill lands before its await is
/// fired (the await finds it landed and runs on), landing the seated load's
/// logits. Fired before the fill, the await spun on a landing only the
/// waiting thread stores until it gave up, and every fire after it failed.
#[test]
fn a_ring_filled_load_under_the_kernel_profile_lands_its_fills() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    struct Profiled;
    impl Drop for Profiled {
        fn drop(&mut self) {
            backend_metal::encode::profile_kernels(false);
            backend_metal::reset_kernel_profile();
        }
    }
    let (fixture, want, mut ringed) = ring_filled(DSV41);
    assert!(!ringed.weight_rings().is_empty(), "the load ring-fills");
    let _ = ringed.take_host_bridged();
    let _profiled = Profiled;
    backend_metal::encode::profile_kernels(true);
    let got = decode(&fixture, &mut ringed);
    let (held, _) = ringed.take_host_bridged();
    assert!(held > 0, "the profiled fires held their fills");
    same("a ring under the kernel profile", &got, &want);
}

/// A held set naming the atoms a load seated whole takes no memory beside
/// the pool's chunks though a ring-filled cache beside them is never whole:
/// each cache's own copy goes on its own, none opened for a table read only
/// from its slots.
#[test]
fn a_ring_beside_a_table_held_whole_keeps_no_copy_of_the_table() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, want, mut ringed) = ring_filled(DSV41);
    let facts = ringed.pool_chunk_facts();
    let seated: Vec<ResidentWeight> = facts
        .weights
        .iter()
        .filter_map(|shape| shape.seated.map(|at| (shape, at)))
        .flat_map(|(shape, at)| {
            (0..shape.count).map(move |atom| ResidentWeight {
                atom: WeightAtom {
                    shape: shape.id,
                    atom,
                },
                slot: at + atom,
            })
        })
        .collect();
    assert!(
        !seated.is_empty() && facts.weights.iter().any(|w| w.lendable > 0),
        "the load seats a table whole beside a ring"
    );
    let allocated = || {
        backend_metal::Context::bind()
            .expect("a device")
            .allocated()
    };
    let before = allocated();
    ringed
        .weight_residency(&WeightResidency {
            staging: Vec::new(),
            resident: seated,
            held: true,
        })
        .expect("the held set lands");
    let after = allocated();
    assert!(
        after <= before,
        "a held set naming the atoms the load seated takes no memory beside the pool's \
         chunks: {before} bytes allocated before it, {after} after"
    );
    same(
        "the table read from its slots alone",
        &decode(&fixture, &mut ringed),
        &want,
    );
}

/// A ring lent slots of the pool's chunks grows into them and seats the
/// atoms its commits read there, landing the seated load's logits; once the
/// chunks are taken back, an atom that lay in one is filled again on its
/// next read, and the logits stay the same.
#[test]
fn a_ring_grows_into_lent_chunks_and_an_atom_in_a_returned_chunk_is_refilled() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, want, mut ringed) = ring_filled(DSV41);
    let facts = ringed.pool_chunk_facts();
    let segment = facts.segment_chunks.max(1);
    let first = ringed.pool_layout().free_chunk().div_ceil(segment) * segment;
    let act = facts
        .act_chunks
        .iter()
        .map(|&(_, chunks)| chunks)
        .max()
        .unwrap_or(0)
        .max(facts.act_span_chunks.unwrap_or(0));
    let top = facts.total_chunks.saturating_sub(act);
    // Lend each lendable shape slots of chunks from `first` on, shape after
    // shape, within half of what the pool's state reaches (the rest is the
    // decode's).
    let mut chunk = first;
    let mut staging = Vec::new();
    for shape in facts.weights.iter().filter(|w| w.lendable > 0) {
        let spc = shape.slots_per_chunk.max(1);
        let chunks = shape
            .lendable
            .div_ceil(spc)
            .min(top.saturating_sub(chunk) / 2);
        let slots: Vec<u32> = (chunk..chunk + chunks)
            .flat_map(|c| (0..spc).map(move |k| c * spc + k))
            .take(shape.lendable as usize)
            .collect();
        chunk += chunks;
        staging.push((shape.id, slots));
    }
    assert!(chunk > first, "the pool has chunks to lend: {first}..{top}");
    ringed
        .commit_segments(chunk.div_ceil(segment))
        .expect("the lent chunks' segments commit");
    let lend = |staging| WeightResidency {
        staging,
        resident: Vec::new(),
        held: true,
    };
    ringed
        .weight_residency(&lend(staging.clone()))
        .expect("the rings take the lent slots");
    let rings = ringed.weight_rings();
    assert!(
        rings.iter().any(|&(_, lent)| lent > 0),
        "a ring grew into its lent slots: {rings:?}"
    );
    same(
        "a ring grown into lent chunks",
        &decode(&fixture, &mut ringed),
        &want,
    );
    // Every lent chunk taken back: the atoms in them are unseated and filled
    // again, into the floor, on their next read.
    let returned: Vec<_> = staging.iter().map(|(id, _)| (*id, Vec::new())).collect();
    ringed
        .weight_residency(&lend(returned))
        .expect("the rings give their lent slots back");
    assert!(ringed.weight_rings().iter().all(|&(_, lent)| lent == 0));
    same(
        "the lent chunks taken back",
        &decode(&fixture, &mut ringed),
        &want,
    );
    // Lent again, every other slot: the rings take them anew.
    let halves: Vec<_> = staging
        .iter()
        .map(|(id, slots)| (*id, slots.iter().copied().step_by(2).collect()))
        .collect();
    ringed
        .weight_residency(&lend(halves))
        .expect("the rings take the slots lent again");
    same("lent again", &decode(&fixture, &mut ringed), &want);
}

/// A ring-filled gpt-oss miniature (MXFP4 experts with expert biases, its
/// banks cut into pieces, a ring smaller than one decode's atoms) lands
/// the logits of its load seating every atom, bit for bit, decode after
/// decode.
#[test]
fn a_ring_filled_biased_mxfp4_load_lands_the_seated_logits() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, want, mut ringed) =
        ring_filled("gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4");
    assert!(
        ringed
            .pool_chunk_facts()
            .weights
            .iter()
            .any(|w| w.kind == WeightKind::Expert && w.lendable > 0),
        "the experts ring-fill"
    );
    // Its decodes refill a slot an earlier layer of the same fire read: a
    // fill that landed after the reads of its slots were committed was
    // read stale in about half of a fresh load's decodes.
    for round in 0..4 {
        same(
            &format!("a ring of biased MXFP4 experts, decode {round}"),
            &decode(&fixture, &mut ringed),
            &want,
        );
    }
}

const DSV41: &str = "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@proj=u4g64,dense=u4g64,experts=mxfp4,table=mxfp8";

/// Miniature `name` held twice: its pool seating every atom (the logits it
/// lands), and its pool cut to the seats and half the atoms' chunks, so it
/// ring-fills.
fn ring_filled(name: &str) -> (Fixture, Vec<Vec<f32>>, Shell) {
    let fixture = super::a_scattered_pool_serves_the_same_logits::deployed_fixture(name);
    let boot = |kv_budget: Option<u64>| Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: Budget::new(SEATS, 256),
        patches: None,
        voxels: None,
        profile: None,
        page_size: PAGE,
        context: CONTEXT,
        context_fits: false,
        slots: SEATS,
        kv_budget,
        allowance: engine::Allowance::WHOLE,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_metal::ResidencyPlan::default().with_weights_held(true),
        profiles: None,
        top: backend_metal::Top::EveryRung,
        measure: engine::rates::Measuring::Time,
    };
    // Room for every atom: seated by the load, no ring.
    let mut seated = Shell::load(boot(None))
        .and_then(|mut shell| shell.raise_whole().map(|()| shell))
        .unwrap_or_else(|why| panic!("{name} loads: {why}"));
    let facts = seated.pool_chunk_facts();
    let layout = seated.pool_layout();
    let atoms: u32 = facts
        .weights
        .iter()
        .map(|shape| shape.count.div_ceil(shape.slots_per_chunk.max(1)))
        .sum();
    assert!(atoms > 2, "{name}: its weight shapes take chunks: {atoms}");
    assert!(
        seated.weight_rings().is_empty(),
        "{name}: seated whole, no ring"
    );
    let want = decode(&fixture, &mut seated);
    drop(seated);
    // Room for the seats and half the atoms' chunks: the pool cannot seat
    // them all.
    let room = layout.chunk_bytes * u64::from(layout.free_chunk() + atoms / 2);
    let ringed = Shell::load(boot(Some(room)))
        .and_then(|mut shell| shell.raise_whole().map(|()| shell))
        .unwrap_or_else(|why| panic!("{name}: a ring-filled load serves: {why}"));
    (fixture, want, ringed)
}
