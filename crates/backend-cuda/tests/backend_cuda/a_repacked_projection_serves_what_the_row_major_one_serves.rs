use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use checkpoint::contract::ModelContract;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::{TILED_BAND, TILED_STEP, Trace};

const VOCAB: u32 = 1000;

const HIDDEN: u64 = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    RowMajor,
    Tiled,
}

impl Arm {
    fn dtype(self) -> Dtype {
        match self {
            Arm::RowMajor => Dtype::U4g64,
            Arm::Tiled => Dtype::U4g64tiled,
        }
    }
}

struct Micro {
    embed: Weight,
    proj: Weight,
    head: Weight,
}

impl Micro {
    fn new(arm: Arm) -> Micro {
        let w = arm.dtype();
        Micro {
            embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
            proj: Weight::sym("proj", [HIDDEN, HIDDEN], w),
            head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], w),
        }
    }

    fn load(&self, src: &ztensor::Source) -> ModelContract {
        let mut b = poem::import::Builder::new(src, 1, poem::Platform::Cuda);
        for w in [&self.embed, &self.proj, &self.head] {
            b.read_own(w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build()
    }
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let h = ops::linear::matmul(&x, &self.proj);
        let logits = ops::linear::lm_head(&h, &self.head);
        poem::output("logits", &logits, None);
    }
}

fn trace(arm: Arm) -> (Micro, Trace) {
    let m = Micro::new(arm);
    let trace = trace_hybrid("tiled-micro", &m, Platform::Cuda);
    (m, trace)
}

const GROUP: usize = 64;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn code(&mut self) -> u8 {
        ((self.next() >> 33) & 0xF) as u8
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
}

struct Planes {
    codes: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

fn planes(rows: usize, seed: u64) -> Planes {
    let mut rng = Lcg(seed);
    let mut codes = vec![0u8; rows * HIDDEN as usize / 2];
    for at in 0..(rows * HIDDEN as usize) {
        codes[at / 2] |= rng.code() << (4 * (at % 2));
    }
    let groups = HIDDEN as usize / GROUP;
    let mut scales = Vec::with_capacity(rows * groups * 2);
    let mut biases = Vec::with_capacity(rows * groups * 2);
    for _ in 0..(rows * groups) {
        scales.extend_from_slice(&bf16_bits(0.06 * (rng.unit() + 0.6)).to_le_bytes());
        biases.extend_from_slice(&bf16_bits(0.2 * rng.unit()).to_le_bytes());
    }
    Planes {
        codes,
        scales,
        biases,
    }
}

fn repack(codes: &[u8], rows: usize) -> Vec<u8> {
    let band = TILED_BAND as usize;
    let quad = (TILED_STEP / TILED_BAND) as usize;
    let k = HIDDEN as usize;
    let row_bytes = k / 2;
    let bands = rows.div_ceil(band);
    let quads = (k / band) / quad;
    let mut out = vec![0u8; bands * band * row_bytes];
    let mut at = 0usize;
    for b in 0..bands {
        for kq in 0..quads {
            for lane in 0..32usize {
                for word in 0..quad {
                    let kt = kq * quad + word;
                    let col_of = lane / 4;
                    let k_base = kt * band + 2 * (lane % 4);
                    let mut res = 0u32;
                    for s in 0..4usize {
                        let col = b * band + col_of + if s >= 2 { 8 } else { 0 };
                        if col >= rows {
                            continue;
                        }
                        for h in 0..2usize {
                            let kk = k_base + if s % 2 == 1 { 8 } else { 0 } + h;
                            let flat = col * k + kk;
                            let byte = codes[flat / 2];
                            let code = if flat.is_multiple_of(2) {
                                u32::from(byte & 0xF)
                            } else {
                                u32::from(byte >> 4)
                            };
                            res |= code << (4 * (s + 4 * h));
                        }
                    }
                    out[at * 4..at * 4 + 4].copy_from_slice(&res.to_le_bytes());
                    at += 1;
                }
            }
        }
    }
    out
}

fn repack_factors(factors: &[u8], rows: usize) -> Vec<u8> {
    let band = TILED_BAND as usize;
    let groups = HIDDEN as usize / GROUP;
    let padded = rows.div_ceil(band) * band;
    let mut out = vec![0u8; padded * groups * 2];
    for (at, slot) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let j = at % band;
        let rest = at / band;
        let g = rest % groups;
        let row = rest / groups * band + j;
        if row < rows {
            let from = (row * groups + g) * 2;
            slot.copy_from_slice(&factors[from..from + 2]);
        }
    }
    out
}

fn write_checkpoint(path: &Path, arm: Arm) {
    let mut writer =
        ztensor::Writer::create(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));

    let mut rng = Lcg(0xe1b_e11);
    let mut embed = Vec::with_capacity(VOCAB as usize * HIDDEN as usize * 2);
    for _ in 0..(u64::from(VOCAB) * HIDDEN) {
        embed.extend_from_slice(&bf16_bits(0.08 * rng.unit()).to_le_bytes());
    }
    writer
        .add(
            "embed",
            vec![u64::from(VOCAB), HIDDEN],
            ztensor::Leaf::BF16,
            &embed,
        )
        .expect("the table lands");

    affine_tensor(&mut writer, "lm_head", VOCAB as usize, arm, 0x4ead);
    affine_tensor(&mut writer, "proj", HIDDEN as usize, arm, 0x9401);

    writer
        .finish()
        .unwrap_or_else(|why| panic!("{}: {why}", path.display()));
}

fn affine_tensor(writer: &mut ztensor::Writer, name: &str, rows: usize, arm: Arm, seed: u64) {
    let drawn = planes(rows, seed);
    let (codes, scales, biases, stated) = match arm {
        Arm::RowMajor => (drawn.codes, drawn.scales, drawn.biases, rows),
        Arm::Tiled => (
            repack(&drawn.codes, rows),
            repack_factors(&drawn.scales, rows),
            repack_factors(&drawn.biases, rows),
            rows.div_ceil(TILED_BAND as usize) * TILED_BAND as usize,
        ),
    };
    let groups = HIDDEN as usize / GROUP;
    assert_eq!(codes.len(), stated * HIDDEN as usize / 2);
    assert_eq!(scales.len(), stated * groups * 2);

    let term =
        ztensor::Term::parse(&format!("g{GROUP}_u4_bf16_b_bf16")).expect("the affine term parses");
    let shape = vec![stated as u64, HIDDEN];
    let blob = canonical_blob(&term, &shape, [&codes, &scales, &biases]);
    writer
        .object(name, |o| {
            let o = o.shape(shape.clone()).term(term.clone());
            match arm {
                Arm::RowMajor => o.planes([codes.as_slice(), scales.as_slice(), biases.as_slice()]),
                Arm::Tiled => o
                    .layout(checkpoint::serving::MMA_TILED)
                    .attr("band", u64::from(TILED_BAND))
                    .attr("step", u64::from(TILED_STEP))
                    .bytes(&blob),
            }
        })
        .unwrap_or_else(|why| panic!("`{name}`: {why}"));
}

fn canonical_blob(term: &ztensor::Term, shape: &[u64], planes: [&Vec<u8>; 3]) -> Vec<u8> {
    let laid = term.planes(shape).expect("the term lays out this shape");
    assert_eq!(laid.len(), planes.len());
    let total = term
        .canonical_size(shape)
        .expect("the term sizes this shape");
    let mut blob = vec![0u8; total as usize];
    for (plane, bytes) in laid.iter().zip(planes) {
        assert_eq!(plane.len as usize, bytes.len(), "plane `{}`", plane.path);
        blob[plane.range()].copy_from_slice(bytes);
    }
    blob
}

fn scratch(what: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie-j4b-{what}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    dir
}

#[test]
fn a_tiled_declaration_bands_the_rows_on_both_sides() {
    let (_, row_major) = trace(Arm::RowMajor);
    let (_, tiled) = trace(Arm::Tiled);
    let plane = |t: &Trace, name: &str| {
        t.params
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("the trace interns `{name}`"))
            .shape
            .clone()
    };
    let padded = u64::from(VOCAB).div_ceil(u64::from(TILED_BAND)) * u64::from(TILED_BAND);
    assert_eq!(plane(&row_major, "lm_head"), vec![u64::from(VOCAB), HIDDEN]);
    assert_eq!(plane(&tiled, "lm_head"), vec![padded, HIDDEN]);
    assert_eq!(plane(&tiled, "lm_head.scales"), vec![padded, HIDDEN / 64]);
    assert_eq!(plane(&tiled, "proj"), vec![HIDDEN, HIDDEN]);

    let dir = scratch("bands");
    let container = dir.join("micro.zt");
    write_checkpoint(&container, Arm::Tiled);
    let src = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = Micro::new(Arm::Tiled).load(&src);
    let claimed = contract
        .tensors
        .iter()
        .find(|t| t.name == "lm_head.scales")
        .expect("the contract claims the head's scales");
    assert_eq!(
        claimed.shape.as_deref(),
        Some(&[padded as i64, (HIDDEN / 64) as i64][..]),
        "the contract claims the rectangle the trace interned"
    );
    drop(src);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The micro's logits, its projections stored as `arm` lays them.
#[cfg(feature = "cuda")]
fn logits(arm: Arm, prompt: &[u32]) -> Vec<f32> {
    let (micro, trace) = trace(arm);
    let dir = scratch(&format!("serve-{arm:?}"));
    let container = dir.join("micro.zt");
    write_checkpoint(&container, arm);
    let src = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = micro.load(&src);
    drop(src);
    let staged = backend_cuda::Shell::stage(crate::common::boot(
        trace.clone(),
        &contract,
        &container,
        poem_compiler::Budget::new(1, 256),
        256,
        1,
    ))
    .expect("the micro loads");
    let mut shell = staged.finish().expect("the micro arms");
    shell.open(0).unwrap();
    let word = trace
        .facts
        .word(&poem::Request::new(prompt.len() as u32, false));
    let mut out = shell
        .fire(&[backend_cuda::Lane {
            slot: 0,
            word,
            tokens: prompt,
        }])
        .unwrap();
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    out.remove(0)
}

/// The same u4 projections stored tiled answer what they answer row-major:
/// the tiled arm reads them on the matrix core, the row-major one decodes
/// them a lane a row, and both sum in f32.
#[cfg(feature = "cuda")]
#[test]
fn a_tiled_projection_answers_what_the_row_major_one_answers() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let prompt: Vec<u32> = (0..23).map(|t| (t * 37 + 5) % VOCAB).collect();
    let row_major = logits(Arm::RowMajor, &prompt);
    let tiled = logits(Arm::Tiled, &prompt);
    let spread = row_major.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - row_major.iter().copied().fold(f32::INFINITY, f32::min);
    let worst = row_major
        .iter()
        .zip(&tiled)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("tiled vs row-major: worst gap {worst} over a spread of {spread}");
    assert!(spread > 1e-3, "the logits are a rectangle nothing wrote");
    assert!(
        worst <= 0.015 * spread,
        "worst gap {worst} over a spread of {spread}"
    );
}

/// M7b Live Load Path Gate: executing a `U4g64` -> `U4g64tiled` repack plan
/// through `checkpoint::executor::Execution` populates `$PIE_HOME/cache/blobs`
/// on boot 1 (`cache_misses > 0, cache_hits == 0`) and hits the blob cache on
/// boot 2 (`cache_hits > 0, cache_misses == 0`) with bitwise-identical planes.
#[cfg(feature = "cuda")]
#[test]
fn tiled_repack_load_populates_and_hits_blob_cache_on_second_boot() {
    let dir = scratch("blob-cache-boot");
    let container = dir.join("micro_rowmajor.zt");
    write_checkpoint(&container, Arm::RowMajor);

    let meta = checkpoint::file::zt::parse(&container).expect("parse zt metadata");
    let src = ztensor::Source::open(&container).expect("open zt");
    let micro = Micro::new(Arm::Tiled);
    let mut b = poem::import::Builder::new(&src, 1, poem::Platform::Cuda);
    b.read_own(&micro.embed).expect("read embed");
    b.read_own(&micro.proj).expect("read proj");
    let mut contract = b.build();
    drop(src);
    // Express the on-arrival `U4g64 -> U4g64tiled` repack (codes + factors),
    // identical to what `poem::import` emits when loading an untiled 4-bit
    // checkpoint onto CUDA.
    for t in &mut contract.tensors {
        if t.name == "proj" {
            let to = checkpoint::contract::TensorType::new(
                vec![HIDDEN as i64, HIDDEN as i64],
                t.encoding.clone(),
            );
            t.expr = t
                .expr
                .clone()
                .repack(checkpoint::types::RepackLayout::TiledAffineU4Weight, to);
        } else if t.name == "proj.scales" || t.name == "proj.biases" {
            let to = checkpoint::contract::TensorType::new(
                vec![HIDDEN as i64, (HIDDEN / 64) as i64],
                t.encoding.clone(),
            );
            t.expr = t
                .expr
                .clone()
                .repack(checkpoint::types::RepackLayout::TiledAffineFactor, to);
        }
    }
    let mut target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    target.tile_map_mask |= checkpoint::plan::TILE_MAP_REPACK;
    let plan = checkpoint::plan::compile_streaming(&meta, &contract, target)
        .expect("compile tiled repack streaming plan");

    let blob_dir = dir.join("blobs");
    let store1 =
        checkpoint::blobs::BlobStore::open(&blob_dir, 64 * 1024 * 1024).expect("open blob store");
    let mut stats1 = checkpoint::executor::BlobStats::default();
    let host1 = checkpoint::executor::Execution::new(&plan, &dir)
        .streaming()
        .blob_store(store1)
        .blob_stats(&mut stats1)
        .run()
        .expect("boot 1 run");
    assert!(
        stats1.cache_misses > 0 && stats1.cache_hits == 0,
        "boot 1 must populate blob cache: {stats1:?}"
    );
    assert!(
        stats1.zero_copy_slices > 0,
        "boot 1 must track zero-copy direct slices: {stats1:?}"
    );

    let store2 =
        checkpoint::blobs::BlobStore::open(&blob_dir, 64 * 1024 * 1024).expect("reopen blob store");
    let mut stats2 = checkpoint::executor::BlobStats::default();
    let host2 = checkpoint::executor::Execution::new(&plan, &dir)
        .streaming()
        .blob_store(store2)
        .blob_stats(&mut stats2)
        .run()
        .expect("boot 2 run");
    assert_eq!(
        stats2.cache_hits, stats1.cache_misses,
        "boot 2 must hit every cached repack blob: boot1={stats1:?} boot2={stats2:?}"
    );
    assert_eq!(stats2.cache_misses, 0, "boot 2 must have 0 cache misses");
    assert_eq!(
        host1.tensors, host2.tensors,
        "boot 2 cached weights must be bitwise-identical to boot 1"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
