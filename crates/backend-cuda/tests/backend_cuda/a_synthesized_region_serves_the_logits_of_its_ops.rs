#![cfg(feature = "device")]

//! A model served with `compiler.synth_regions` on (CUDA's default), each
//! chain of elementwise and row ops one generated kernel, answers the
//! logits it answers with the flag off, where the chain's ops run as their
//! hand kernels: a prefill and the decode steps after it, armed and
//! captured. Qwen3's residual norms; Gemma 4's sandwich norms with their
//! layer scale, its scaled per-layer embedding and its q's norm and split
//! turn (a 512-wide global head's pair-packed); dots3's k row's norm and
//! turn. CUDA forms no hand fused op for any of them.
//!
//! Close, not bit for bit. A chain rounds every value it defines where the
//! unfused ops store it, its stream among them (read on by the norm as
//! stored, even where nothing past the chain reads it), and sums a norm in
//! its own order (`backend_cuda::kernels_cuda`'s `elemwise::synth` tests hold it to the
//! poem-loop interpreter within each op's tolerance). Both runs decode one
//! sequence, the reference's greedy picks, and each step's logits stay
//! within a share of their spread or of the ops' own carry ([`close`]).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use backend_cuda::{Boot, Lane, Shell};
use checkpoint::contract::ModelContract;
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

const PAGE: u32 = 16;

/// Each chain's ops as their own kernels, and each matmul's epilogue.
const OPS: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn serialized() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().expect("one at a time lock poisoned")
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fnv(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A bf16 (f32 where the plan states one) checkpoint of `trace`'s own
/// planes, seeded by name: norms near one, the rest small.
fn write_checkpoint(path: &Path, trace: &Trace) {
    let mut writer =
        ztensor::Writer::create(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("`{}` is {other:?}, neither bf16 nor f32", param.name),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * if wide { 4 } else { 2 });
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            if wide {
                bytes.extend_from_slice(&value.to_le_bytes());
            } else {
                bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                if wide {
                    ztensor::Leaf::F32
                } else {
                    ztensor::Leaf::BF16
                },
                &bytes,
            )
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer
        .finish()
        .unwrap_or_else(|why| panic!("{}: {why}", path.display()));
}

/// A catalog model's trace and a seeded checkpoint of its planes.
struct Fixture {
    model: &'static str,
    trace: Trace,
    contract: ModelContract,
    container: PathBuf,
    _dir: Scratch,
}

fn fixture(model: &'static str) -> Fixture {
    fixture_of(
        model,
        poem_compiler::catalog::trace_of(model, Dtype::Bf16, Dtype::Bf16, Platform::Cuda),
    )
}

/// [`fixture`] of the trace packed as a deployment's is (`pack::pack_as`):
/// q, k and v one product, a gate and an up one packed bank.
#[cfg(feature = "cuda")]
fn packed_fixture(model: &'static str) -> Fixture {
    packed_fixture_kv(model, Dtype::Bf16)
}

/// [`packed_fixture`] with its KV cache stored as `kv` (bf16, or e4m3 under
/// a unit scale).
#[cfg(feature = "cuda")]
fn packed_fixture_kv(model: &'static str, kv: Dtype) -> Fixture {
    let trace = poem_compiler::catalog::trace_of(model, Dtype::Bf16, kv, Platform::Cuda);
    let shape = poem_compiler::pack::shape(&trace);
    fixture_of(model, poem_compiler::pack::pack_as(trace, &shape))
}

fn fixture_of(model: &'static str, trace: Trace) -> Fixture {
    let dir = std::env::temp_dir().join(format!("pie-synth-{model}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // Owned from before its first byte is written: a checkpoint write that
    // panics (a full disk) or a contract that does not read unwinds through
    // this guard and takes the directory, ~10 GB for the largest models,
    // with it.
    let scratch = Scratch(dir.clone());
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    let container = dir.join("model.zt");
    write_checkpoint(&container, &trace);
    let source = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by the plan's own names");
    drop(source);
    Fixture {
        model,
        trace,
        contract,
        container,
        _dir: scratch,
    }
}

/// The model loaded for one lane of `tokens` a fire, graphs on, under the
/// profile `overrides` states.
fn load(fixture: &Fixture, overrides: &str, tokens: u32) -> Shell {
    Shell::load(boot_of(fixture, overrides, tokens))
        .unwrap_or_else(|why| panic!("{} loads under {overrides:?}: {why}", fixture.model))
}

/// [`load`] with its kv pool kept in one run from its base, so its pages
/// can be read where they lie ([`layer0_cells`]).
#[cfg(feature = "cuda")]
fn load_exporting(fixture: &Fixture, overrides: &str, tokens: u32) -> Shell {
    let mut staged = Shell::stage(boot_of(fixture, overrides, tokens))
        .unwrap_or_else(|why| panic!("{} stages under {overrides:?}: {why}", fixture.model));
    staged.shell.keep_contiguous();
    staged
        .finish()
        .unwrap_or_else(|why| panic!("{} loads under {overrides:?}: {why}", fixture.model))
}

/// What [`load`] boots.
fn boot_of<'a>(fixture: &'a Fixture, overrides: &str, tokens: u32) -> Boot<'a> {
    Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: Budget::new(1, tokens),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: 2 * tokens,
        slots: 1,
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(crate::POOL)),
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        // The fixture's own profile directory: the first load times each
        // decode product's kernels and keeps its picks there, and every
        // later load of the model serves them. Unkept, each load picks
        // again by times a few percent apart, and a product another kernel
        // runs rounds its sums another way.
        knobs: backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile(overrides)),
            profiles: Some(fixture._dir.0.clone()),
            ..backend_cuda::Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let (at, _) = logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(at, best), (i, &v)| {
            if v > best { (i, v) } else { (at, best) }
        });
    u32::try_from(at).expect("a vocab index")
}

/// `tokens` fired as slot 0's next step: its logits.
fn step(shell: &mut Shell, trace: &Trace, tokens: &[u32]) -> Vec<f32> {
    let word = trace.facts.word(&Request::new(
        u32::try_from(tokens.len()).expect("a count"),
        false,
    ));
    let mut rows = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens,
        }])
        .expect("the step fires");
    rows.swap_remove(0)
}

fn prompt(tokens: u32) -> Vec<u32> {
    (0..tokens).map(|t| (t * 7 + 11) % 1000).collect()
}

/// `got` is `want` bit for bit, step by step.
#[cfg(feature = "cuda")]
fn bit_for_bit(got: &[Vec<f32>], want: &[Vec<f32>], against: &str) {
    assert_eq!(got.len(), want.len());
    for (step, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.len(), want.len(), "step {step}: the logits' width");
        let apart: Vec<usize> = (0..got.len())
            .filter(|&at| got[at].to_bits() != want[at].to_bits())
            .collect();
        assert!(
            apart.is_empty(),
            "step {step}: {} of {} logits are not {against}'s, the first at {}: {} and {}",
            apart.len(),
            got.len(),
            apart[0],
            got[apart[0]],
            want[apart[0]]
        );
    }
}

/// How far apart two runs' logits are at each step: the largest
/// deviation of a logit, and the reference's spread (its largest logit
/// less its least).
fn deviations(got: &[Vec<f32>], want: &[Vec<f32>]) -> Vec<(f32, f32)> {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(got, want)| {
            assert_eq!(got.len(), want.len(), "the logits' width");
            let (lo, hi) = want
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            let deviation = got
                .iter()
                .zip(want)
                .fold(0f32, |most, (g, w)| most.max((g - w).abs()));
            (deviation, hi - lo)
        })
        .collect()
}

/// A generated kernel sums its rows in its own order, so its logits are
/// the unfused ops' up to how the model carries a last-bit difference: a
/// deep random-weight miniature, or a routed one picking an expert apart,
/// carries one far. That carry is measured on the ops themselves, served
/// again in another order of their own (the norms' register forms,
/// `kernel.elemwise.rows_vec`). Each step's logits then stay within
/// [`SPREAD`] of the reference's spread, or twice the ops' own carry where
/// that is wider, and the top token is the reference's unless the
/// reference's gap to it is within twice the deviation: the two tokens'
/// logits may each move by it, so a near tie that close either run may
/// break. (Each run's products are the GEMM tuner's timed picks, so which
/// near ties break differs from one process to the next, though a process
/// lands the same logits every time.)
fn close(got: &[Vec<f32>], want: &[Vec<f32>], carry: &[Vec<f32>], against: &str) {
    close_within(got, want, carry, against, SPREAD);
}

/// [`close`] within `share` of each step's spread.
fn close_within(
    got: &[Vec<f32>],
    want: &[Vec<f32>],
    carry: &[Vec<f32>],
    against: &str,
    share: f32,
) {
    let carried = deviations(carry, want);
    for (step, (((deviation, spread), (own, _)), (got, want))) in deviations(got, want)
        .into_iter()
        .zip(carried)
        .zip(got.iter().zip(want))
        .enumerate()
    {
        let bound = (share * spread).max(2.0 * own);
        eprintln!(
            "{against}, step {step}: logits at most {deviation} apart over a spread of {spread}; \
             the ops in another order {own} apart"
        );
        assert!(
            deviation <= bound,
            "step {step}: a logit {deviation} from {against}'s (spread {spread}, the ops' own \
             carry {own})"
        );
        let (top, picked) = (argmax(want), argmax(got));
        let gap = want[top as usize] - want[picked as usize];
        assert!(
            top == picked || gap <= 2.0 * deviation,
            "step {step}: token {picked} tops the logits, {against} token {top} by {gap}"
        );
    }
}

/// A step's logits within this share of their spread of the reference's.
const SPREAD: f32 = 2e-2;

/// E4m3's unit roundoff: half a place of its 3 mantissa bits, 2^-4. A
/// cached element a bf16 place apart before the cache (the epilogue's own
/// order) can round to the neighbouring e4m3 value, one such roundoff of
/// its magnitude apart beyond what bf16 kept.
#[cfg(feature = "cuda")]
const E4M3_ROUNDOFF: f32 = 1.0 / (1 << (3 + 1)) as f32;

/// [`SPREAD`] over an e4m3 cache: the bf16 rule's share, and the cache's
/// own roundoff carried to the logits. A cached key or value
/// [`E4M3_ROUNDOFF`] of its magnitude apart moves the attention output it
/// feeds by at most that share of the output (a convex mix of the values;
/// a score's move is renormalized by the softmax), and each later norm
/// rescales what follows, so to first order a step's logits move by at most
/// that share of their spread.
#[cfg(feature = "cuda")]
const SPREAD_FP8: f32 = SPREAD + E4M3_ROUNDOFF;

/// The norms' register forms: the unfused ops summing in another order.
#[cfg(feature = "cuda")]
const NUDGED: &str = "[kernel]\nelemwise.rows_vec = true\n";
/// The prefill's projections on the batch engine rather than hipBLASLt:
/// the unfused ops summing their contractions in another order (ROCm's
/// norms have one form a shape, so they carry nothing apart).
#[cfg(feature = "rocm")]
const NUDGED: &str = "[kernel]\ndense.batch_until = 64\ndense.batch_weight_mi = 0\ndense.batch_weight_max_mi = 65536\n";

const TOKENS: u32 = 256;
const DECODES: usize = 4;

/// The models served: Qwen3's residual norms, Gemma 4's sandwich norms.
const MODELS: [&str; 5] = [
    "qwen3(layers=2,size=0p6b)",
    "gemma4(layers=1,size=e4b,vision=false)",
    "dots3_note(experts=16,layers=6)",
    "gemma4(layers=30,size=e4b,vision=false)",
    "gemma4(layers=36,size=e4b,vision=false)",
];

/// `fixture` served under `overrides`: a prefill's logits, then each greedy
/// decode step's after it; `generates` whether the load generates a kernel.
fn served(fixture: &Fixture, overrides: &str, generates: bool) -> Vec<Vec<f32>> {
    served_along(fixture, overrides, generates, None)
}

/// [`served`], each decode step fed the token `along`'s step before it
/// picks where given (a reference's, so two kernels decode one sequence).
fn served_along(
    fixture: &Fixture,
    overrides: &str,
    generates: bool,
    along: Option<&[Vec<f32>]>,
) -> Vec<Vec<f32>> {
    served_from(fixture, overrides, generates, along, 37)
}

/// [`served_along`] from a prompt of `prompted` tokens.
fn served_from(
    fixture: &Fixture,
    overrides: &str,
    generates: bool,
    along: Option<&[Vec<f32>]>,
    prompted: u32,
) -> Vec<Vec<f32>> {
    let mut shell = load(fixture, overrides, TOKENS);
    served_on(
        &mut shell,
        fixture,
        overrides,
        generates,
        along,
        prompted,
        |_| (),
    )
}

/// [`served_from`], and layer 0's cache cells as the prompt left them
/// ([`layer0_cells`]), read before any decode step writes a row.
#[cfg(feature = "cuda")]
fn served_with_cells(
    fixture: &Fixture,
    overrides: &str,
    generates: bool,
    along: Option<&[Vec<f32>]>,
    prompted: u32,
) -> (Vec<Vec<f32>>, Option<Cells>) {
    let mut shell = load_exporting(fixture, overrides, TOKENS);
    let mut cells = None;
    let steps = served_on(
        &mut shell,
        fixture,
        overrides,
        generates,
        along,
        prompted,
        |shell| {
            cells = layer0_cells(shell, &fixture.trace, prompted);
        },
    );
    (steps, cells)
}

/// The prompt and the decode steps on `shell`, `prompted` run once the
/// prompt has fired.
fn served_on(
    shell: &mut Shell,
    fixture: &Fixture,
    overrides: &str,
    generates: bool,
    along: Option<&[Vec<f32>]>,
    prompted: u32,
    mut after_prompt: impl FnMut(&mut Shell),
) -> Vec<Vec<f32>> {
    let model = fixture.model;
    assert_eq!(
        !shell.regions().is_empty(),
        generates,
        "{model} under {overrides:?}: the load generates a kernel exactly where a chain folds"
    );
    shell.open(0).expect("slot 0 opens");
    let mut steps = vec![step(shell, &fixture.trace, &prompt(prompted))];
    after_prompt(shell);
    for at in 0..DECODES {
        let next = argmax(along.map_or_else(|| steps.last().expect("a step"), |along| &along[at]));
        steps.push(step(shell, &fixture.trace, &[next]));
    }
    steps
}

/// Layer 0's key cells and value cells, each plane's bytes over the
/// prompt's full pages, as the cache holds them.
#[cfg(feature = "cuda")]
struct Cells {
    dtype: Dtype,
    planes: [Vec<u8>; 2],
}

/// Layer 0's cells of a prompt of `prompted` rows on slot 0, read where
/// they lie: none where the load keeps any windowed layer (its pages are
/// named by its own window list, and the export does not list it). With one slot
/// the slot's pages are the pool's first, in order; the caller's checks
/// catch any other layout, its cells then not the prompt's.
#[cfg(feature = "cuda")]
fn layer0_cells(shell: &mut Shell, trace: &Trace, prompted: u32) -> Option<Cells> {
    use cudarc::driver::sys as dr;
    // The export lists the full-attention rows alone: past a windowed
    // layer its first row is not layer 0's.
    let windowed = trace.caches.iter().any(|row| {
        matches!(
            row,
            poem_ir::CacheRow::Kv {
                window: Some(_),
                ..
            }
        )
    });
    if windowed {
        return None;
    }
    let handle = shell.export_kv(backend_cuda::World::default()).ok()?;
    let layout = &handle.layout;
    let element = match layout.dtype {
        Dtype::Bf16 => 2,
        Dtype::E4m3 => 1,
        other => panic!("a {other:?} kv cache"),
    };
    let page = u64::from(layout.page_size)
        * u64::from(layout.num_kv_heads)
        * u64::from(layout.head_dim)
        * element;
    let pages = u64::from(prompted / layout.page_size);
    assert!(pages > 0, "a prompt of {prompted} rows fills no page");
    let stream: dr::CUstream = shell.stream().cast();
    let planes = [0usize, 1].map(|plane| {
        let region = &handle.regions[plane];
        assert!(
            page <= region.page_stride,
            "a page's cells ({page} bytes) past the stride between pages ({})",
            region.page_stride
        );
        let mut bytes = vec![0u8; usize::try_from(page * pages).expect("a host size")];
        for (at, chunk) in bytes
            .chunks_mut(usize::try_from(page).expect("a host size"))
            .enumerate()
        {
            let from = region.base + u64::try_from(at).expect("a page index") * region.page_stride;
            // On the shell's own stream, behind the fires that wrote it: a
            // copy on the legacy stream would wait on every stream, and is
            // refused while another test's load captures a graph.
            #[allow(unsafe_code)]
            // SAFETY: `from` lies in the exported region, `page` bytes of it
            // within the stride; `chunk` is that many host bytes, live until
            // the stream's sync below has landed the copy.
            let code = unsafe {
                dr::cuMemcpyDtoHAsync_v2(chunk.as_mut_ptr().cast(), from, chunk.len(), stream)
            };
            assert_eq!(code, dr::CUresult::CUDA_SUCCESS, "reading layer 0's cells");
        }
        backend_cuda::device::ctx::sync(stream.cast()).expect("layer 0's cells land");
        bytes
    });
    Some(Cells {
        dtype: layout.dtype,
        planes,
    })
}

/// The e4m3 cache each run wrote at layer 0 is its own bf16 keys and values
/// rounded: each cell `e4m3(x)` of the bf16 `x` its run lands at a bf16
/// cache (the weights and the prompt the same, layer 0 reads nothing either
/// cache held), and the two runs' bf16 cells at most [`EPILOGUE_ULPS`]
/// apart, so a cell the two e4m3 caches hold apart is one whose bf16
/// inputs straddle an e4m3 rounding midpoint, and no other.
#[cfg(feature = "cuda")]
fn cells_round_their_inputs(
    (paged, ops): (&Cells, &Cells),
    (paged16, ops16): (&Cells, &Cells),
    against: &str,
) {
    use poem_loop::minifloat::{decode_e4m3, encode_e4m3};
    assert_eq!((paged.dtype, ops.dtype), (Dtype::E4m3, Dtype::E4m3));
    assert_eq!((paged16.dtype, ops16.dtype), (Dtype::Bf16, Dtype::Bf16));
    let bf16 = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect()
    };
    let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    // A bf16's place in the order of every finite value, so two values'
    // difference is the ulps between them across zero.
    let ordinal = |bits: u16| -> i32 {
        if bits & 0x8000 != 0 {
            -i32::from(bits & 0x7fff)
        } else {
            i32::from(bits)
        }
    };
    for (plane, name) in [(0, "key"), (1, "value")] {
        let (want16, got16) = (bf16(&ops16.planes[plane]), bf16(&paged16.planes[plane]));
        let (want8, got8) = (&ops.planes[plane], &paged.planes[plane]);
        assert_eq!(
            want16.len(),
            want8.len(),
            "{against}: layer 0's {name} cells"
        );
        assert_eq!(got16.len(), got8.len(), "{against}: layer 0's {name} cells");
        assert!(
            want16.iter().any(|&bits| bits & 0x7fff != 0),
            "{against}: layer 0's {name} cells are all zero: not the prompt's"
        );
        let mut straddles = 0usize;
        for at in 0..want16.len() {
            let (a, b) = (want16[at], got16[at]);
            let apart = (ordinal(a) - ordinal(b)).unsigned_abs();
            assert!(
                apart <= EPILOGUE_ULPS,
                "{against}: layer 0's {name} cell {at} is {} at a bf16 cache, the ops' {}: \
                 {apart} ulps apart",
                widen(b),
                widen(a)
            );
            for (run, x, cell) in [("the ops'", a, want8[at]), ("its", b, got8[at])] {
                assert!(
                    decode_e4m3(cell) == decode_e4m3(encode_e4m3(widen(x))),
                    "{against}: layer 0's {name} cell {at} holds {} in {run} e4m3 cache, not \
                     e4m3({}) of its bf16 cell",
                    decode_e4m3(cell),
                    widen(x)
                );
            }
            straddles += usize::from(decode_e4m3(want8[at]) != decode_e4m3(got8[at]));
        }
        eprintln!(
            "{against}: layer 0's {} {name} cells round their bf16 cells; {straddles} straddle an \
             e4m3 midpoint",
            want16.len()
        );
    }
}

/// The bf16 places an epilogue's result lands from the unfused leg's: its
/// own order of the same sums (`linear::skeleton`'s bound on an epilogue of
/// one product).
#[cfg(feature = "cuda")]
const EPILOGUE_ULPS: u32 = 3;

/// Each step's logits within `share` of their spread, or twice the ops'
/// own carry where that is wider; a routed model's at most a minority of
/// steps past it ([`close_past_routing`]). No top-1 rule: at an e4m3 cache
/// a cell its run rounds the other way moves a logit by the cache's
/// roundoff, which no reordering of the ops carries, and the cells
/// themselves are held to their rounding ([`cells_round_their_inputs`]).
#[cfg(feature = "cuda")]
fn within_spread(
    got: &[Vec<f32>],
    want: &[Vec<f32>],
    carry: &[Vec<f32>],
    against: &str,
    share: f32,
    routed: bool,
) {
    let carried = deviations(carry, want);
    let mut apart = 0usize;
    for (step, ((deviation, spread), (own, _))) in
        deviations(got, want).into_iter().zip(carried).enumerate()
    {
        let bound = (share * spread).max(2.0 * own);
        eprintln!(
            "{against}, step {step}: logits at most {deviation} apart over a spread of {spread}; \
             the ops in another order {own} apart"
        );
        if deviation > bound {
            assert!(
                routed,
                "step {step}: a logit {deviation} from {against}'s (spread {spread}, the ops' \
                 own carry {own})"
            );
            eprintln!("note: {against}, step {step}: {deviation} apart, past {bound}");
            apart += 1;
        }
    }
    assert!(
        apart * 2 < got.len(),
        "{apart} of {} steps past the bound: more than a routing tie apart",
        got.len()
    );
}

#[test]
fn a_synthesized_region_serves_the_logits_of_its_ops() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    for model in MODELS {
        let fixture = fixture(model);
        let ops = served(&fixture, OPS, false);
        let carry = served_along(&fixture, &format!("{OPS}{NUDGED}"), false, Some(&ops));
        let synth = served_along(&fixture, "", true, Some(&ops));
        let against = format!("{model}'s unfused ops");
        // dots3 routes: at one decode step of five its eighth expert is not
        // the ops', and that step alone is past `close`'s bound.
        if model == "dots3_note(experts=16,layers=6)" {
            close_past_routing(&synth, &ops, &carry, &against);
        } else {
            close(&synth, &ops, &carry, &against);
        }
    }
}

/// Each matmul and the pointwise ops over its product served as one
/// anchored region (`compiler.synth_anchors`, the hand rules
/// `fuse.matmul_bias`, `fuse.matmul_softcap` and `fuse.matmul_glu` gone
/// from CUDA's list), its product read by the epilogue as it is summed,
/// against the products and their ops as their own kernels, the row chains
/// off in both: GLM-4.5's and GLM-4.7's biased projections (and the
/// residual adds after their outputs), Gemma 4's GEGLU and soft-capped
/// logits, and Qwen3's attention prologue (its packed qkv product split, q's
/// and k's heads normed and turned, each piece landing its own plane: an
/// epilogue of one head's span), its SwiGLU and the residual adds after its
/// output and down projections. Each model packed as its deployment is. A
/// prefill of a few rows (the contraction skeletons, as the tuner picks) and one past every skeleton's (cuBLASLt's bias, the unfused leg),
/// then the decode steps (the gemv), held as a routed model's logits are
/// ([`close_past_routing`]).
// No contraction skeleton on ROCm yet.
#[cfg(feature = "cuda")]
#[test]
fn an_anchored_region_serves_the_logits_of_its_ops() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    const ROWS_OFF: &str = "[compiler]\nsynth_regions = false\n";
    for (model, prompts, routed) in ANCHORED {
        let fixture = packed_fixture(model);
        for &prompted in prompts {
            let ops = served_from(&fixture, OPS, false, None, prompted);
            let carry = served_from(
                &fixture,
                &format!("{OPS}{REORDERED}"),
                false,
                Some(&ops),
                prompted,
            );
            let anchored = served_from(&fixture, ROWS_OFF, true, Some(&ops), prompted);
            let against = format!("{model}'s unfused products ({prompted} rows)");
            if routed {
                close_past_routing(&anchored, &ops, &carry, &against);
            } else {
                close(&anchored, &ops, &carry, &against);
            }
        }
    }
}

/// Each KV append an epilogue pages into the cache (poem-loop's `Paged`:
/// the qkv write's k and v, at their pages and slots, from the epilogue's
/// own registers) served against the products, their ops and the cache's
/// own append as their own kernels, over a bf16 cache and an e4m3 one (each
/// element rounded to bf16 and then to e4m3, as the hand append rounds the
/// bf16 row it is handed; its logits held within [`SPREAD_FP8`]): Gemma
/// 4's qkv write (its hand rule retired on
/// CUDA, its k and v normed, the v scaleless), GLM-4.5's biased qkv with
/// its partial turn, and Qwen 3.5's gated q (its q and gate interleaved a
/// head, each a head-major window of the product; its hand rule retired),
/// over a bf16 cache alone: its miniature's logits span some 3, and its
/// epilogue's one rounding of q's and k's norm and turn lands a step's
/// logits 4.3% of that apart over an e4m3 cache. A prefill past every
/// skeleton's rows (the unfused leg) and one of a few, then the decode
/// steps, each step's logits within [`close`]'s bound (and a routed
/// model's within [`close_past_routing`]'s).
// No contraction skeleton on ROCm yet.
#[cfg(feature = "cuda")]
#[test]
fn a_paged_epilogue_serves_the_logits_of_its_kv_append() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    const ROWS_OFF: &str = "[compiler]\nsynth_regions = false\n";
    for (model, routed, kvs) in [
        (
            "gemma4(layers=1,size=e4b,vision=false)",
            false,
            &[Dtype::Bf16, Dtype::E4m3][..],
        ),
        (
            "glm4(experts=16,layers=4,size=v4p5_air)",
            true,
            &[Dtype::Bf16, Dtype::E4m3],
        ),
        ("qwen3(layers=2,size=0p6b)", false, &[Dtype::Bf16]),
    ] {
        // Layer 0's bf16 cells of each prompt, the ops' and the paged
        // epilogue's: what an e4m3 cache's cells round.
        let mut bf16_cells: Vec<(u32, Option<(Cells, Cells)>)> = Vec::new();
        for &kv in kvs {
            let fixture = packed_fixture_kv(model, kv);
            for prompted in [37u32, 100] {
                let (ops, ops_cells) = served_with_cells(&fixture, OPS, false, None, prompted);
                let carry = served_from(
                    &fixture,
                    &format!("{OPS}{REORDERED}"),
                    false,
                    Some(&ops),
                    prompted,
                );
                let (paged, paged_cells) =
                    served_with_cells(&fixture, ROWS_OFF, true, Some(&ops), prompted);
                let against = format!("{model}'s unfused ops, a {kv:?} cache ({prompted} rows)");
                let cells = paged_cells.zip(ops_cells);
                if kv == Dtype::Bf16 {
                    bf16_cells.push((prompted, cells));
                    if routed {
                        close_past_routing(&paged, &ops, &carry, &against);
                    } else {
                        close(&paged, &ops, &carry, &against);
                    }
                    continue;
                }
                let inputs = bf16_cells
                    .iter()
                    .find(|(rows, _)| *rows == prompted)
                    .and_then(|(_, cells)| cells.as_ref());
                match (cells.as_ref(), inputs) {
                    // The cells held to their rounding, the logits to the
                    // spread their roundoff moves them by.
                    (Some((paged8, ops8)), Some((paged16, ops16))) => {
                        cells_round_their_inputs((paged8, ops8), (paged16, ops16), &against);
                        within_spread(&paged, &ops, &carry, &against, SPREAD_FP8, routed);
                    }
                    // A cache whose cells no export reads (a windowed
                    // layer 0) is held as its logits are, top token too.
                    _ if routed => {
                        close_past_routing_within(&paged, &ops, &carry, &against, SPREAD_FP8);
                    }
                    _ => close_within(&paged, &ops, &carry, &against, SPREAD_FP8),
                }
            }
        }
    }
}

/// [`close`] for a routed model, whose experts a last-bit difference may
/// pick apart: the top token is the reference's at every step (or its
/// runner-up within twice what the ops in another order move a logit, a tie
/// the ops break themselves), and the logits stay within [`close`]'s bound at
/// most steps. A step answers for one row (the prompt's last, or the token
/// decoded), and a last-bit difference may route that row to other experts
/// than the reference's: a step past the bound with the reference's top
/// token is let through with a note, a minority of them.
fn close_past_routing(got: &[Vec<f32>], want: &[Vec<f32>], carry: &[Vec<f32>], against: &str) {
    close_past_routing_within(got, want, carry, against, SPREAD);
}

/// [`close_past_routing`] within `share` of each step's spread.
fn close_past_routing_within(
    got: &[Vec<f32>],
    want: &[Vec<f32>],
    carry: &[Vec<f32>],
    against: &str,
    share: f32,
) {
    let carried = deviations(carry, want);
    let mut routed_apart = 0usize;
    for (step, (((deviation, spread), (own, _)), (got, want))) in deviations(got, want)
        .into_iter()
        .zip(carried)
        .zip(got.iter().zip(want))
        .enumerate()
    {
        let bound = (share * spread).max(2.0 * own);
        let (top, picked) = (argmax(want), argmax(got));
        eprintln!(
            "{against}, step {step}: logits at most {deviation} apart over a spread of {spread}; \
             the ops in another order {own} apart; top-1 {}",
            if top == picked { "agrees" } else { "differs" }
        );
        // A tie the ops break themselves is no disagreement: the
        // reference's own top two within what the bound grants each logit
        // past the spread's share, twice what the ops in another order move
        // one (each of the two may move so, the one up and the other down).
        let gap = want[top as usize] - want[picked as usize];
        assert!(
            top == picked || gap <= 2.0 * own,
            "step {step}: token {picked} tops the logits, {against} token {top} by {gap} (the \
             ops' own carry {own})"
        );
        if deviation > bound {
            eprintln!(
                "note: {against}, step {step}: its row {deviation} apart, past {bound}, the top \
                 token the reference's: it routes to other experts than the reference's"
            );
            routed_apart += 1;
        }
    }
    assert!(
        routed_apart * 2 < got.len(),
        "{routed_apart} of {} steps past the bound: more than a routing tie apart",
        got.len()
    );
}

/// The unfused ops summing in another order, their products too: an
/// anchored region's product is a contraction skeleton's or cuBLASLt's own
/// algorithm's, each its own order, so its carry is measured on the ops'
/// products in another algorithm's (one cuBLASLt heuristic, a smaller
/// workspace).
#[cfg(feature = "cuda")]
const REORDERED: &str =
    "[kernel]\nelemwise.rows_vec = true\ngemm.heuristics = 1\ngemm.workspace_mb = 4\n";

/// The models served by [`an_anchored_region_serves_the_logits_of_its_ops`],
/// each from a few rows (the contraction skeletons) and past every skeleton's,
/// and whether it routes its rows to experts.
#[cfg(feature = "cuda")]
const ANCHORED: [(&str, &[u32], bool); 4] = [
    ("glm4(experts=16,layers=4,size=v4p5_air)", &[37, 100], true),
    ("glm4(experts=16,layers=5,size=v4p7)", &[37, 100], true),
    ("gemma4(layers=1,size=e4b,vision=false)", &[37, 100], false),
    ("qwen3(layers=2,size=0p6b)", &[37, 100], false),
];

/// Two models loaded and served at once in one process, a thread each, as a
/// server holding two models serves them: each answers, bit for bit, what
/// it answers served alone. Their generated kernels are keyed apart (body,
/// width, the planes they read) and each load arms and captures its own
/// graphs while the other's fire. A load's synchronous copies run on its
/// thread's own stream, not the legacy one, which waits on every blocking
/// stream of the context, one the other thread is capturing into among
/// them, and so would invalidate that capture
/// (`cudaErrorStreamCaptureInvalidated`, 901; the copy itself
/// `cudaErrorStreamCaptureImplicit`, 906).
/// CUDA only: ROCm backs each arena flat, the first load's pool taking
/// the device whatever its share, so a second model does not load beside it.
#[cfg(feature = "cuda")]
#[test]
fn two_models_served_at_once_answer_what_each_answers_alone() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    let fixtures: Vec<Fixture> = MODELS[..2].iter().copied().map(fixture).collect();
    let alone: Vec<Vec<Vec<f32>>> = fixtures.iter().map(|f| served(f, "", true)).collect();
    // Each loaded and served again and again, so one's loads (its weights'
    // uploads) land beside the other's arming (its captures) and its fires.
    const ROUNDS: usize = 4;
    let together: Vec<Vec<Vec<Vec<f32>>>> = std::thread::scope(|scope| {
        let serving: Vec<_> = fixtures
            .iter()
            .map(|f| scope.spawn(move || (0..ROUNDS).map(|_| served(f, "", true)).collect()))
            .collect();
        serving
            .into_iter()
            .map(|thread| thread.join().expect("the model serves"))
            .collect()
    });
    for ((fixture, alone), rounds) in fixtures.iter().zip(&alone).zip(&together) {
        for (round, together) in rounds.iter().enumerate() {
            bit_for_bit(
                together,
                alone,
                &format!("{} served alone (round {round})", fixture.model),
            );
        }
    }
}

/// What a load measures it keeps, and the next load of the same model on
/// the same device reads: no decode product is timed twice.
#[cfg(feature = "cuda")]
#[test]
fn a_second_load_times_no_decode_product_again() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    // One of each family: dots3's loads time none.
    for &model in &MODELS[..2] {
        let fixture = fixture(model);
        let timed = |shell: &Shell| -> Vec<String> {
            shell
                .measured_at_load()
                .iter()
                .filter(|what| what.starts_with("product_ns"))
                .cloned()
                .collect()
        };
        let first = timed(&load(&fixture, "", TOKENS));
        assert_eq!(first.len(), 1, "{model}: a first load times its products");
        let second = timed(&load(&fixture, "", TOKENS));
        assert!(second.is_empty(), "{model}: timed again: {second:?}");
    }
}
