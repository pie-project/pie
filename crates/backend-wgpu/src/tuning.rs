//! The hardware-dependent decisions backend-wgpu reads when it fires
//! kernels-slang's entries, and [`Tuning`], the values one load runs under.

use backend_gpu::tuning::{DecodeSplitMinKeys, MoeTileRows, SdpaTileRowsPerRequest};
use profile::{Decision, Domain, Profile, Registry, Var};

pub const FACTS: &[Var] = &[
    Var::fixed("vendor", Domain::Enum(profile::vendor::NAMES)),
    // Absent without the subgroup feature.
    Var::fixed("subgroup_min", Domain::COUNT),
    Var::fixed("cores", Domain::COUNT),
    Var::fixed("f16", Domain::Bool),
];

pub const AXES: &[&str] = &["rows"];

/// The kernel a dense affine-quantised matmul runs: the first rung whose
/// shape it fits that can run. `fill` is how full the device is: eighths of
/// what it holds at once that the output takes at 32x64 a tile, a part-filled
/// tile by its part. The tile runs from three eighths on: a smaller launch
/// leaves the device idle, and took up to 5 times the vector kernel's time on
/// an L40S.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.qmm",
    shape(rows, fill: derived; n, k, bits, group),
    default = r#"[
        { when = "rows >= 24 and fill >= 3", use = "tiled", crossover_tg = 32 },
        "qmv",
    ]"#,
    fits = Qmm::fits_shape,
    tune = search
)]
pub enum Qmm {
    /// The tiled kernel, through workgroup memory.
    #[partial]
    Tiled {
        /// Workgroups a tiling must fill before a 32-wide column tile pays;
        /// 0: as the device holds at once ([`Tuning::crossover`]).
        #[constant(range(0..=1_000_000), default = 0)]
        crossover_tg: u32,
    },
    /// The vector kernel.
    Qmv,
}

impl Qmm {
    fn fits_shape(&self, at: &QmmAt) -> bool {
        match self {
            Qmm::Tiled { .. } => {
                at.k % i64::from(backend_gpu::kernels_slang::linear::qmm::TILE_K) == 0
            }
            Qmm::Qmv => true,
        }
    }
}

/// How many workgroups a decode row's keys may split across, as on Vulkan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.sdpa.decode.split",
    default = r#"{ use = "per_core", per = 1 }"#,
    tune = search
)]
pub enum DecodeSplit {
    /// A fixed workgroup count.
    Fixed {
        #[constant(range(1..=65_536), default = 128)]
        groups: u32,
    },
    /// `per` times the workgroups the device holds at once, as its rates
    /// step measured them (WebGPU reports no count of an adapter's compute
    /// units: `profile::rates::RESIDENT_WORKGROUPS`).
    PerCore {
        #[constant(range(1..=64), default = 1)]
        per: u32,
    },
}

pub fn register(registry: &mut Registry) {
    registry
        .add::<Qmm>()
        .add::<MoeTileRows>()
        .add::<SdpaTileRowsPerRequest>()
        .add::<DecodeSplit>()
        .add::<DecodeSplitMinKeys>();
}

#[derive(Clone, Debug)]
pub struct Tuning {
    profile: Profile,
    /// The workgroups the device holds at once, as its profile states
    /// them (`[rates] resident_workgroups`, measured at the first load).
    resident: Option<u32>,
    /// The decodes (head width, LSE) whose split walk the adapter binds,
    /// as the load held them ([`Tuning::hold_decodes`]).
    splits: Vec<(u32, bool)>,
    /// The workgroup memory the adapter states a kernel may take.
    workgroup_bytes: u32,
}

/// The workgroup memory every WebGPU adapter allows
/// (`maxComputeWorkgroupStorageSize`'s floor).
pub const WORKGROUP_BYTES_FLOOR: u32 = 16 << 10;

impl Tuning {
    #[must_use]
    pub fn new(profile: Profile) -> Tuning {
        let resident = profile
            .rates()
            .resident_workgroups
            .map(|workgroups| workgroups.round().clamp(1.0, f64::from(u32::MAX)) as u32);
        Tuning {
            profile,
            resident,
            splits: Vec::new(),
            workgroup_bytes: WORKGROUP_BYTES_FLOOR,
        }
    }

    /// This tuning over `profile` (another resolution of the device's, its
    /// rates or curves joined): what the load held stays (the decodes whose
    /// split walk the adapter binds, the workgroup memory it states), so the
    /// kernels a load names are the same whether its curves were timed this
    /// load or read from a profile.
    #[must_use]
    pub fn with_profile(&self, profile: Profile) -> Tuning {
        let stated = Tuning::new(profile);
        Tuning {
            resident: stated.resident.or(self.resident),
            splits: self.splits.clone(),
            workgroup_bytes: self.workgroup_bytes,
            ..stated
        }
    }

    /// This tuning on a device that holds `resident` workgroups at once, as a
    /// load that measures nothing else timed them, no layer stating them.
    #[must_use]
    pub fn with_resident(self, resident: u32) -> Tuning {
        Tuning {
            resident: Some(resident),
            ..self
        }
    }

    /// The workgroups the device holds at once, as its profile states them or
    /// the load timed them; `None` before its rates step has.
    #[must_use]
    pub fn resident(&self) -> Option<u32> {
        self.resident
    }

    /// What sizes work to the device: the workgroups it holds at once; one
    /// before the rates step has measured them, in that step's own tuning,
    /// whose timed kernels read neither the qmm's fill nor a decode's split
    /// (a load's tuning states them, [`crate::rates::at_load`]).
    fn sized(&self) -> u32 {
        self.resident.unwrap_or(1)
    }

    /// The invocations a decode workgroup walks a row's keys with: 256, or
    /// 128 where 256 would pass the workgroup memory the adapter states. A
    /// walker of 32 lanes shares its sum of a head, its maximum, its total
    /// and its lanes' partials; the workgroup two words more, 16 bytes each
    /// as WebGPU counts them.
    fn sdpa_decode_threads(&self, head_dim: u32) -> u32 {
        let need = |threads: u32| (threads / 32) * (4 * head_dim + 8 + 4 * 32) + 2 * 16;
        if need(256) > self.workgroup_bytes {
            128
        } else {
            256
        }
    }

    /// With the workgroup memory the adapter states.
    #[must_use]
    pub fn with_workgroup_bytes(mut self, bytes: u32) -> Tuning {
        self.workgroup_bytes = bytes;
        self
    }

    /// Holds the decodes a load walks (`decodes`: head width, LSE) to
    /// `limit`, the storage buffers the adapter binds a shader stage, each
    /// kernel's count read from the module it is compiled from. A decode
    /// whose walk of a row's keys whole does not bind refuses the load by
    /// that kernel, its buffers and the limit; its split walk is taken
    /// where that binds too, which the load states.
    #[cfg(feature = "wgpu")]
    pub fn hold_decodes(
        &mut self,
        tier: backend_gpu::kernels_slang::Tier,
        decodes: &[(u32, bool)],
        windowed: &[(u32, bool)],
        limit: u32,
    ) -> backend_gpu::Result<()> {
        use backend_gpu::backend::Tactics as _;
        self.splits.clear();
        // A windowed decode's ring form binds one table more: held as the
        // plain form is, its split taken only where both forms' bind.
        let forms = decodes
            .iter()
            .map(|&decode| (decode, false))
            .chain(windowed.iter().map(|&decode| (decode, true)));
        let mut unsplit: Vec<(u32, bool)> = Vec::new();
        for ((head_dim, lse), ring) in forms {
            let [whole, split] = backend_gpu::kernels_slang::attn::sdpa::decode_kernels(
                backend_gpu::kernels_slang::Target::Wgsl,
                self.sdpa(tier, head_dim),
                head_dim,
                lse,
                ring,
            )?
            .map(|fire| {
                let key = backend_gpu::kernels_slang::key(fire.entrypoint, fire.tier).ok_or(
                    backend_gpu::Fault::Shader {
                        file: fire.file,
                        entrypoint: fire.entrypoint,
                        why: format!("not instantiated at the {} tier", fire.tier.name()),
                    },
                )?;
                let (own, pool) = crate::device::pipelines::storage(
                    fire.file,
                    key,
                    crate::device::pipelines::one_segment(limit),
                )?;
                Ok::<_, backend_gpu::Fault>((key, own, pool))
            });
            let (key, own, pool) = whole?;
            backend_gpu::storage_buffers(key, own, pool, limit)?;
            let (key, own, pool) = split?;
            let binds = backend_gpu::storage_buffers(key, own, pool, limit).is_ok();
            tracing::info!(
                kernel = key,
                own,
                pool,
                limit,
                split = binds,
                "a decode splits a row's keys where the adapter binds the split walk's storage \
                 buffers"
            );
            if !binds {
                unsplit.push((head_dim, lse));
            } else if !ring && !self.splits.contains(&(head_dim, lse)) {
                self.splits.push((head_dim, lse));
            }
        }
        self.splits.retain(|decode| !unsplit.contains(decode));
        Ok(())
    }

    #[must_use]
    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    #[must_use]
    pub fn qmm_at(&self, rows: u32, n: u32, k: u32, bits: u32, group: u32) -> QmmAt {
        let outputs = u64::from(rows) * u64::from(n);
        QmmAt {
            rows: i64::from(rows),
            fill: i64::try_from(outputs / (32 * 64 / 8) / u64::from(self.sized()))
                .unwrap_or(i64::MAX),
            n: i64::from(n),
            k: i64::from(k),
            bits: i64::from(bits),
            group: i64::from(group),
        }
    }

    #[must_use]
    pub fn qmm(&self, at: &QmmAt) -> Vec<Qmm> {
        self.profile
            .ladder::<Qmm>()
            .candidates(at)
            .copied()
            .collect()
    }

    /// Every rung a batch between the shapes `first` and `last` (one row
    /// and the most a fire holds, the other widths the same) reaches: its
    /// region meets the shapes between them and it fits one of the two,
    /// since no rung tells rows apart ([`Qmm::fits_shape`]).
    #[must_use]
    pub fn qmm_between(&self, first: &QmmAt, last: &QmmAt) -> Vec<Qmm> {
        use profile::Point as _;
        let cell: Vec<profile::Set> = (0..Qmm::spec().vars.len())
            .map(|var| match (first.coord(var), last.coord(var)) {
                (Some(lo), Some(hi)) => profile::Set::span(lo, hi),
                _ => unreachable!("a `kernel.qmm` point states every variable"),
            })
            .collect();
        self.profile
            .ladder::<Qmm>()
            .meeting(&cell)
            .filter(|rung| rung.fits(first) || rung.fits(last))
            .copied()
            .collect()
    }

    #[must_use]
    pub fn sdpa_split_groups(&self) -> u32 {
        match *self.profile.get::<DecodeSplit>() {
            DecodeSplit::Fixed { groups } => groups,
            DecodeSplit::PerCore { per } => self.sized().saturating_mul(per).max(1),
        }
    }
}

/// WGSL has no subgroup tier; four strips a workgroup (kernels-slang.md §15).
const KQUANT: backend_gpu::kernels_slang::linear::kquant::Tactic =
    backend_gpu::kernels_slang::linear::kquant::Tactic {
        tier: backend_gpu::kernels_slang::Tier::Baseline,
        slices: 4,
    };

/// A tab's prefill dispatches, in rows times keys. A GPU cannot leave a
/// dispatch to draw the screen, and macOS ends a command buffer once that has
/// gone on for about 20 seconds (`Impacting Interactivity`), which costs the
/// tab its device. Smaller command buffers do not help: on an M2 Max,
/// dispatches of 95 ms are ended and these, of 48 ms, are not. A browser hides
/// its adapter from wgpu, so every tab pays for them, about 3% of a prefill.
const TAB_PREFILL_WORK: u64 = 1 << 19;

/// The crossover where nothing states what the device holds.
const CROSSOVER_UNHELD: u32 = 160;

impl Tuning {
    /// The workgroups a tiling must fill before a 32-wide column tile pays
    /// where the profile leaves it to the device: three fifths of what it
    /// holds at once. Fewer, wider tiles share more of a row's codes, and pay
    /// once they still keep the device busy: an M5 of 8 cores (some 25 held)
    /// reads a prompt 23% faster at 128 rows a fire than under a card's 160,
    /// and loses at no row count; a card holding 265 keeps that 160.
    fn crossover(&self) -> u32 {
        self.resident.map_or(CROSSOVER_UNHELD, |held| {
            u32::try_from(u64::from(held) * 3 / 5)
                .unwrap_or(u32::MAX)
                .max(1)
        })
    }

    /// `rung` for a batch of `rows`: the vector kernel reads as many rows a
    /// workgroup as the batch brings, to its eight.
    fn qmm_rung(&self, rung: Qmm, rows: u32) -> backend_gpu::kernels_slang::linear::qmm::Qmm {
        use backend_gpu::kernels_slang::linear::qmm::Qmm as Rung;
        match rung {
            Qmm::Tiled { crossover_tg: 0 } => Rung::Tiled {
                crossover_tg: self.crossover(),
            },
            Qmm::Tiled { crossover_tg } => Rung::Tiled { crossover_tg },
            Qmm::Qmv => Rung::Qmv {
                vecs: rows.clamp(1, 8).next_power_of_two(),
            },
        }
    }
}

impl backend_gpu::backend::Tactics for Tuning {
    fn profile(&self) -> &profile::Profile {
        Tuning::profile(self)
    }

    /// The device's `kernel.qmm` ladder at this shape, as kernels-slang's
    /// rungs.
    fn qmm_ladder(
        &self,
        rows: u32,
        columns: u32,
        contraction: u32,
        bank: backend_gpu::kernels_slang::Bank,
    ) -> Vec<backend_gpu::kernels_slang::linear::qmm::Qmm> {
        let at = self.qmm_at(rows, columns, contraction, bank.bits, bank.group);
        self.qmm(&at)
            .into_iter()
            .map(|rung| self.qmm_rung(rung, rows))
            .collect()
    }

    fn qmm_rungs(
        &self,
        capacity: u32,
        columns: u32,
        contraction: u32,
        bank: backend_gpu::kernels_slang::Bank,
    ) -> Vec<backend_gpu::kernels_slang::linear::qmm::Qmm> {
        let at = |rows| self.qmm_at(rows, columns, contraction, bank.bits, bank.group);
        let mut rungs = Vec::new();
        for rung in self.qmm_between(&at(1), &at(capacity.max(1))) {
            for rows in [1, 2, 4, 8].map(|rows| capacity.min(rows)) {
                let rung = self.qmm_rung(rung, rows);
                if !rungs.contains(&rung) {
                    rungs.push(rung);
                }
            }
        }
        rungs
    }

    fn kquant(&self) -> backend_gpu::kernels_slang::linear::kquant::Tactic {
        KQUANT
    }

    /// The vector kernel folds by shuffles where the adapter's subgroups
    /// hold a 32-lane strip.
    fn gemm(
        &self,
        tier: backend_gpu::kernels_slang::Tier,
        _rows: u32,
    ) -> backend_gpu::kernels_slang::linear::gemm::Tactic {
        backend_gpu::kernels_slang::linear::gemm::Tactic {
            tier,
            vector: 0,
            wide: true,
        }
    }

    /// One tactic at every row count.
    fn gemm_tactics(
        &self,
        tier: backend_gpu::kernels_slang::Tier,
        _capacity: u32,
    ) -> Vec<backend_gpu::kernels_slang::linear::gemm::Tactic> {
        vec![backend_gpu::kernels_slang::linear::gemm::Tactic {
            tier,
            vector: 0,
            wide: true,
        }]
    }

    fn batch(
        &self,
        pairs: u32,
        experts: u32,
    ) -> backend_gpu::kernels_slang::linear::moe::select::Batch {
        backend_gpu::kernels_slang::linear::moe::select::Batch {
            tile: self.moe_tile_rows(pairs, experts),
            padded: self.moe_sorted_rows(pairs, experts),
            tier: backend_gpu::kernels_slang::Tier::Baseline,
            sort_lanes: 256,
        }
    }

    fn routed_tier(
        &self,
        tier: backend_gpu::kernels_slang::Tier,
    ) -> backend_gpu::kernels_slang::Tier {
        tier
    }

    fn lora_tier(&self) -> backend_gpu::kernels_slang::Tier {
        backend_gpu::kernels_slang::Tier::Baseline
    }

    /// The adapter's tier (its subgroup prefill tile where every subgroup
    /// is 32 lanes), a decode workgroup of 256 invocations where its memory
    /// fits (128 measured 26-61% slower through wgpu on an RTX 4090) and
    /// prefill tiles of 16
    /// rows of 16 lanes, the 256 invocations WebGPU's default workgroup
    /// holds.
    fn sdpa(
        &self,
        tier: backend_gpu::kernels_slang::Tier,
        head_dim: u32,
    ) -> backend_gpu::kernels_slang::attn::sdpa::Tactic {
        backend_gpu::kernels_slang::attn::sdpa::Tactic {
            tier,
            narrow: false,
            decode_threads: self.sdpa_decode_threads(head_dim),
            tile_rows: 16,
            tile_lanes: 16,
            split_groups: self.sdpa_split_groups(),
            split_min_keys: self.sdpa_split_min_keys(),
            prefill_work: if cfg!(target_arch = "wasm32") {
                TAB_PREFILL_WORK
            } else {
                0
            },
        }
    }

    /// As the load held it: the split walk's storage buffers are within
    /// what the adapter binds a stage.
    fn binds_split(&self, head_dim: u32, lse: bool) -> bool {
        self.splits.contains(&(head_dim, lse))
    }

    /// The recurrences fold their norms through workgroup memory, as WGSL
    /// does everywhere; a chunked or committed recurrence holds its state in
    /// registers from 64 rows, the threshold this engine has always run at.
    fn recurrent(&self) -> backend_gpu::kernels_slang::ssm::gdn_recurrent::Tactic {
        backend_gpu::kernels_slang::ssm::gdn_recurrent::Tactic {
            tier: backend_gpu::kernels_slang::Tier::Baseline,
            register_min_rows: 64,
        }
    }

    fn sdpa_split_groups(&self) -> u32 {
        Tuning::sdpa_split_groups(self)
    }

    fn workgroup_bytes(&self) -> u32 {
        self.workgroup_bytes
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use backend_gpu::backend::Tactics as _;

    use super::*;

    fn tuning() -> Tuning {
        let adapter = crate::chip::Device {
            name: "an adapter".to_string(),
            vendor: "intel",
            subgroup_min: None,
            cores: None,
            f16: true,
        };
        let (profile, _) = crate::chip::resolve(&adapter, None);
        Tuning::new(profile)
    }

    /// A decode walks with 256 invocations wherever the adapter's workgroup
    /// memory holds them: at WebGPU's 16 KiB every width but 512, whose
    /// widest form takes 17,504 bytes.
    #[test]
    fn a_decode_takes_the_invocations_the_workgroup_memory_holds() {
        let threads = |bytes: u32, head_dim: u32| {
            (tuning().with_workgroup_bytes(bytes))
                .sdpa(backend_gpu::kernels_slang::Tier::Baseline, head_dim)
                .decode_threads
        };
        for head_dim in [32, 64, 80, 128, 256] {
            assert_eq!(threads(WORKGROUP_BYTES_FLOOR, head_dim), 256, "{head_dim}");
        }
        assert_eq!(threads(WORKGROUP_BYTES_FLOOR, 512), 128);
        assert_eq!(threads(17_503, 512), 128);
        assert_eq!(threads(17_504, 512), 256);
    }

    /// The wide column tile pays at a share of the workgroups the device
    /// holds, unless the profile states where.
    #[test]
    fn the_wide_column_tile_pays_by_what_the_device_holds() {
        let crossover = |held: Option<u32>, rung| {
            let held = Tuning {
                resident: held,
                ..tuning()
            };
            held.qmm_rung(rung, 512)
        };
        use backend_gpu::kernels_slang::linear::qmm::Qmm::Tiled;
        let device = Qmm::Tiled { crossover_tg: 0 };
        for (held, crossover_tg) in [(Some(265), 159), (Some(25), 15), (Some(1), 1), (None, 160)] {
            assert_eq!(crossover(held, device), Tiled { crossover_tg }, "{held:?}");
        }
        let stated = Qmm::Tiled { crossover_tg: 96 };
        assert_eq!(crossover(Some(25), stated), Tiled { crossover_tg: 96 });
    }

    /// The vector rung reads the rows a batch brings, and a naming walk is told
    /// of every one a batch up to its capacity reads.
    #[test]
    fn the_vector_rung_reads_the_rows_a_batch_brings() {
        use backend_gpu::backend::Tactics as _;
        use backend_gpu::kernels_slang::linear::qmm::Qmm::Qmv;
        let t = tuning();
        let vecs = |rows| t.qmm_rung(Qmm::Qmv, rows);
        for (rows, want) in [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8), (23, 8)] {
            assert_eq!(vecs(rows), Qmv { vecs: want }, "{rows} rows");
        }
        let plane = backend_gpu::kernels_slang::Tensor::new(0, 1, 1, poem_ir::Dtype::U32);
        let bank = backend_gpu::kernels_slang::Bank {
            codes: plane,
            scales: plane,
            biases: None,
            group: 64,
            bits: 4,
        };
        for capacity in 1..=70 {
            let named = t.qmm_rungs(capacity, 1_024, 1_024, bank);
            for rows in 1..=capacity {
                for rung in t.qmm_ladder(rows, 1_024, 1_024, bank) {
                    assert!(named.contains(&rung), "{rows} of {capacity} rows: {rung:?}");
                }
            }
        }
    }

    /// The tile takes a launch that fills three eighths of what the device
    /// holds, and the vector kernel a smaller one, however many rows it has.
    #[test]
    fn a_product_s_tile_runs_where_it_fills_the_device() {
        let t = tuning().with_resident(480);
        for (rows, n, tiled) in [
            (23, 16_384, false),
            (24, 16_384, true),
            (59, 6_144, false),
            (60, 6_144, true),
            (128, 3_072, true),
            (359, 1_024, false),
            (360, 1_024, true),
        ] {
            let first = t.qmm(&t.qmm_at(rows, n, 1_024, 4, 64))[0];
            assert_eq!(first != Qmm::Qmv, tiled, "{rows} rows of {n} columns");
        }
    }

    /// The rungs between one row and a capacity hold the rungs of every
    /// row count up to it.
    #[test]
    fn the_rungs_between_one_row_and_a_capacity_hold_every_row_counts_rungs() {
        let t = tuning();
        for (n, k) in [(4096, 4096), (1024, 4100), (64, 64)] {
            let at = |rows| t.qmm_at(rows, n, k, 4, 64);
            for capacity in [1, 23, 24, 64, 300] {
                let between = t.qmm_between(&at(1), &at(capacity));
                for rows in 1..=capacity {
                    for rung in t.qmm(&at(rows)) {
                        assert!(
                            between.contains(&rung),
                            "{rows} rows of {n} columns over {k} reach {rung:?}, which the \
                             rungs up to {capacity} rows leave out"
                        );
                    }
                }
            }
        }
    }

    /// An adapter binding a stage too few storage buffers for every pool
    /// kernel's own beside four segments (fewer than
    /// `backend_gpu::kernels_slang::POOL_OWN_MAX` + 4) takes the one-segment forms: the
    /// pool is one binding.
    #[test]
    fn the_pool_is_one_segment_below_every_kernels_four() {
        let four =
            backend_gpu::kernels_slang::POOL_OWN_MAX + backend_gpu::kernels_slang::SEGMENTS as u32;
        for (limit, one) in [
            (8, true),
            (10, true),
            (four - 1, true),
            (four, false),
            (48, false),
        ] {
            assert_eq!(
                crate::device::pipelines::one_segment(limit),
                one,
                "at {limit}"
            );
        }
    }

    /// An adapter binding a stage 8 storage buffers (WebGPU's default) takes
    /// the decode's one-segment form: 6 buffers of its own and one segment
    /// bind, the split walk's 8 and one do not. At 6 not even that binds: the
    /// load is refused by the kernel, its counts and the limit.
    #[test]
    fn an_adapter_of_8_storage_buffers_takes_the_one_segment_decode() {
        let mut tuning = tuning();
        tuning
            .hold_decodes(
                backend_gpu::kernels_slang::Tier::Baseline,
                &[(64, false)],
                &[],
                8,
            )
            .unwrap();
        assert!(!tuning.binds_split(64, false));
        let refused = tuning
            .hold_decodes(
                backend_gpu::kernels_slang::Tier::Baseline,
                &[(64, false)],
                &[],
                6,
            )
            .unwrap_err();
        assert_eq!(
            refused.to_string(),
            "`attn_sdpa_decode_bf16_d_64` binds 7 storage buffers in its shader stage (6 of \
             its own and 1 pool segments) and this adapter binds a stage 6 \
             (`maxStorageBuffersPerShaderStage`)"
        );
    }

    /// At 16 (every pool kernel's own and four segments) the load is taken
    /// with four segments and every decode splits; below it the forms bind
    /// one segment, so the split walk (8 own, its LSE form 9) splits down to
    /// 10 (Chrome's), at 9 (Firefox's) but for the LSE, and at 8 the decode
    /// is walked whole.
    #[test]
    fn an_adapter_splits_by_the_forms_it_takes() {
        let decodes = [(64, false), (64, true)];
        let mut tuning = tuning();
        tuning
            .hold_decodes(
                backend_gpu::kernels_slang::Tier::Baseline,
                &decodes,
                &[],
                16,
            )
            .unwrap();
        assert!(tuning.binds_split(64, false) && tuning.binds_split(64, true));
        // A decode the load did not hold is not split.
        assert!(!tuning.binds_split(128, false));
        for limit in [14, 12, 10] {
            tuning
                .hold_decodes(
                    backend_gpu::kernels_slang::Tier::Baseline,
                    &decodes,
                    &[],
                    limit,
                )
                .unwrap();
            assert!(
                tuning.binds_split(64, false) && tuning.binds_split(64, true),
                "at {limit}"
            );
        }
        tuning
            .hold_decodes(backend_gpu::kernels_slang::Tier::Baseline, &decodes, &[], 9)
            .unwrap();
        assert!(tuning.binds_split(64, false) && !tuning.binds_split(64, true));
        tuning
            .hold_decodes(backend_gpu::kernels_slang::Tier::Baseline, &decodes, &[], 8)
            .unwrap();
        assert!(!tuning.binds_split(64, false) && !tuning.binds_split(64, true));
    }

    /// A windowed decode's ring form binds one table more than the plain
    /// form: with one segment its split binds from 10, so the decode splits
    /// there; at 8 both whole walks bind and neither split does.
    #[test]
    fn a_windowed_decode_splits_where_its_ring_form_binds() {
        let decodes = [(64, false)];
        let mut tuning = tuning();
        for limit in [10, 12, 15] {
            tuning
                .hold_decodes(
                    backend_gpu::kernels_slang::Tier::Baseline,
                    &decodes,
                    &decodes,
                    limit,
                )
                .unwrap();
            assert!(tuning.binds_split(64, false), "at {limit}");
        }
        tuning
            .hold_decodes(
                backend_gpu::kernels_slang::Tier::Baseline,
                &decodes,
                &decodes,
                9,
            )
            .unwrap();
        assert!(!tuning.binds_split(64, false));
        tuning
            .hold_decodes(
                backend_gpu::kernels_slang::Tier::Baseline,
                &decodes,
                &decodes,
                8,
            )
            .unwrap();
        assert!(!tuning.binds_split(64, false));
    }
}
