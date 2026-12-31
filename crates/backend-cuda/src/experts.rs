#![allow(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};

use poem_ir::{Def, Linear, Operation, Trace, ValueId};

use crate::device::Pinned;
use crate::error::{Fault, Result};

pub mod staging;

pub type Attachments = BTreeMap<usize, Vec<usize>>;

#[derive(Debug)]
pub struct Spill(pub crate::checkpoint_serving::Serving);

impl Spill {
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        self.0.path()
    }

    #[must_use]
    pub fn plane(&self, id: u32) -> Option<&[u8]> {
        self.0.plane(id)
    }

    fn remedy(&self) -> &'static str {
        "The artifact is the model's own `.zt`, which IS the serving file: \
         its objects are this trace's plane names, so a hole in it is a name this build \
         declares and that file does not hold. The stamp was checked at open, so this \
         is not a foreign recipe — it is a trace that has gained a plane since the \
         artifact was written. Run `ztensor import --force` on the source it names."
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    Pinned,
    Mapped,
}

#[must_use]
pub fn pageable_access() -> bool {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        let mut ordinal = 0i32;
        // SAFETY: `ordinal` is a live out-parameter.
        if unsafe { rt::cudaGetDevice(&raw mut ordinal) } != rt::cudaError::cudaSuccess {
            return false;
        }
        let mut value = 0i32;
        // SAFETY: `value` is a live out-parameter and `ordinal` came from the runtime one line above.
        let status = unsafe {
            rt::cudaDeviceGetAttribute(
                &raw mut value,
                rt::cudaDeviceAttr::cudaDevAttrPageableMemoryAccess,
                ordinal,
            )
        };
        status == rt::cudaError::cudaSuccess && value != 0
    }
    #[cfg(not(feature = "device"))]
    {
        false
    }
}

#[derive(Debug, Clone, Default)]
pub struct Plan {
    groups: Vec<GroupPlan>,
    pinned_of: BTreeSet<usize>,
    mapped_of: BTreeSet<usize>,
    device_bytes: u64,
    host_bytes: u64,
    spill_bytes: u64,
    /// The routed banks the weight cache streams an expert at a time
    /// ([`Plan::host_experts`]).
    cached: Vec<usize>,
    /// The planes left in the serving file's mapping and never read by the
    /// device in place ([`Plan::file_weights`]).
    filed: BTreeSet<usize>,
    /// The routed banks the weight cache takes, which `device_bytes` never
    /// counted: their experts lie in the pool, not on the weight tier.
    pooled: BTreeSet<usize>,
    /// How many hashed tables, the widest first, lie off the device
    /// ([`Plan::leave_tables`]).
    tables_off: usize,
    /// The fires are fitted as if the weight cache held nothing for the
    /// load's life ([`Plan::stream_cached`]).
    streams: bool,
}

/// A hashed n-gram table and its companions: their params, and the bytes they
/// take of the tier that holds them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashedTable {
    pub param: usize,
    pub planes: Vec<usize>,
    pub bytes: u64,
}

impl HashedTable {
    /// The widest target an import may state that lays the plain table `param`
    /// in no more than `most` bytes, else the narrowest, and its bytes; `None`
    /// where the release stores it in codes.
    #[must_use]
    pub fn smaller(param: &poem_ir::Param, most: u64) -> Option<(&'static str, u64)> {
        // (a release's own codes are kept as they are by an import to a target)
        let plain = poem::compute_dtype(param.dtype) == Some(param.dtype);
        let (true, [rows, width]) = (plain, &param.shape[..]) else {
            return None;
        };
        // (codes, and a bf16 scale and bias a group of them)
        let forms: Vec<(&'static str, u64)> = [("u8g64", 8, 64), ("u4g32", 4, 32)]
            .into_iter()
            .filter(|(_, _, group)| width.is_multiple_of(*group))
            .map(|(target, bits, group)| (target, rows * (width * bits / 8 + width / group * 4)))
            .collect();
        (forms.iter().find(|(_, bytes)| *bytes <= most))
            .or(forms.last())
            .copied()
    }
}

/// The hashed tables of `bytes` (the widest first) that leave the device: the
/// fewest whose going lets the `weights` they are among lie in `room`, or all.
#[must_use]
pub fn tables_past(bytes: &[u64], weights: u64, room: u64) -> usize {
    let mut left = weights;
    for (off, table) in bytes.iter().enumerate() {
        if left <= room {
            return off;
        }
        left = left.saturating_sub(*table);
    }
    bytes.len()
}

#[derive(Debug, Clone)]
pub struct BankPlan {
    pub param: usize,
    pub experts: u32,
    pub stride: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupPlane {
    pub param: usize,
    pub bytes: u64,
    pub reserved: u64,
}

#[derive(Debug, Clone)]
pub struct GroupPlan {
    pub param: usize,
    pub name: String,
    pub planes: Vec<GroupPlane>,
    pub bytes: u64,
    pub held: Held,
}

/// The weights a load's plan sizes: every plane's bytes, and the routed
/// banks among them (dense banks, and packed ones as a group of planes).
#[derive(Debug, Clone)]
pub struct Ranking {
    full: u64,
    banks: Vec<BankPlan>,
    packed: Vec<GroupPlan>,
    /// The routed banks the weight cache takes ([`Ranking::caching`]) and
    /// each one's bytes: on no tier this plan cuts.
    cached: Vec<(usize, u64)>,
}

impl Ranking {
    pub fn of(trace: &Trace, planes: &Attachments) -> Result<Ranking> {
        let bytes = crate::weights::plane_bytes(trace)?;
        let full = bytes
            .iter()
            .map(|b| b.next_multiple_of(crate::weights::ALIGN))
            .sum();
        let (banks, packed) = routed(trace, planes, &bytes)?;
        Ok(Ranking {
            full,
            banks,
            packed,
            cached: Vec::new(),
        })
    }

    /// The ranking of a load whose weight cache streams the routed banks
    /// `cached` an expert at a time: the plan seats no expert itself. A
    /// cached bank is on no tier the plan cuts (its experts lie in the
    /// pool's slots, or in the copy a miss is read from), and a dense
    /// routed bank the cache does not take stays whole on the device,
    /// beside the planes that cannot move.
    #[must_use]
    pub fn caching(mut self, cached: &[usize]) -> Ranking {
        for bank in &self.banks {
            if cached.contains(&bank.param) {
                let whole =
                    (u64::from(bank.experts) * bank.stride).next_multiple_of(crate::weights::ALIGN);
                self.cached.push((bank.param, whole));
            }
        }
        // A packed bank the cache takes, each plane of it.
        for group in &self.packed {
            if cached.contains(&group.param) {
                self.cached.extend(
                    group
                        .planes
                        .iter()
                        .map(|plane| (plane.param, plane.reserved)),
                );
            }
        }
        self
    }
}

/// The order an import lays a deployment's planes in its serving file
/// (`ztensor import`): the dense planes a fire reads, in the order the
/// model's schedule reads them first, then each packed routed bank's planes
/// as a group, then the dense routed banks. Registered planes (adapter
/// banks, written at load) are not in the file's order.
pub fn serving_order(trace: &Trace, planes: &Attachments) -> Result<Vec<usize>> {
    let bytes = crate::weights::plane_bytes(trace)?;
    let (banks, packed) = routed(trace, planes, &bytes)?;
    let routed: BTreeSet<usize> = banks
        .iter()
        .map(|bank| bank.param)
        .chain(
            packed
                .iter()
                .flat_map(|group| group.planes.iter().map(|plane| plane.param)),
        )
        .collect();
    let rank: BTreeMap<usize, usize> = poem_compiler::prefetch::Schedule::of(trace)
        .order()
        .into_iter()
        .enumerate()
        .map(|(at, param)| (param, at))
        .collect();
    let mut dense: Vec<usize> = (0..trace.params.len())
        .filter(|at| !routed.contains(at))
        .collect();
    dense.sort_by_key(|at| (rank.get(at).copied().unwrap_or(usize::MAX), *at));
    Ok(dense
        .into_iter()
        .chain(
            packed
                .iter()
                .flat_map(|group| group.planes.iter().map(|plane| plane.param)),
        )
        .chain(banks.iter().map(|bank| bank.param))
        .collect())
}

impl Plan {
    pub fn of(trace: &Trace, planes: &Attachments) -> Result<Plan> {
        Ok(Plan::cut(&Ranking::of(trace, planes)?))
    }

    /// The plan of a load: every dense plane on the device, where dense
    /// weights always live. The routed banks the weight cache takes
    /// ([`Ranking::caching`]) are the pool's, not the weight tier's; the
    /// planes a weight cache streams are moved off the device after
    /// ([`Plan::host_rows`], [`Plan::host_experts`], [`Plan::file_weights`]),
    /// as are the hashed tables the card has no room for
    /// ([`Plan::host_hashed`]).
    #[must_use]
    pub fn cut(ranking: &Ranking) -> Plan {
        let pooled: BTreeSet<usize> = ranking.cached.iter().map(|(param, _)| *param).collect();
        let cached_bytes: u64 = ranking.cached.iter().map(|(_, bytes)| *bytes).sum();
        Plan {
            device_bytes: ranking.full.saturating_sub(cached_bytes),
            pooled,
            ..Plan::default()
        }
    }

    /// The hashed n-gram tables of `trace` (declared `ParamPlacement::Host`:
    /// read a few rows a token) this plan seats on the device, each with its
    /// companions, the widest first.
    pub fn hashed_tables(&self, trace: &Trace) -> Result<Vec<HashedTable>> {
        let bytes = crate::weights::plane_bytes(trace)?;
        let lead = poem_ir::residency::leads(trace);
        let mut tables: Vec<HashedTable> = (0..trace.params.len())
            .filter(|&at| {
                trace.params[at].placement == poem_ir::ParamPlacement::Host
                    && !self.streamed_whole(at)
            })
            .map(|at| {
                let planes: Vec<usize> = (at..lead.len()).filter(|&p| lead[p] == at).collect();
                HashedTable {
                    param: at,
                    bytes: planes
                        .iter()
                        .map(|&p| bytes[p].next_multiple_of(crate::weights::ALIGN))
                        .sum(),
                    planes,
                }
            })
            .collect();
        tables.sort_by_key(|table| std::cmp::Reverse(table.bytes));
        Ok(tables)
    }

    /// Leaves the `count` widest of [`Plan::hashed_tables`] off the device
    /// when the load lays its weights out ([`Plan::host_hashed`]).
    pub const fn leave_tables(&mut self, count: usize) {
        self.tables_off = count;
    }

    /// Fits the fires in the room the weight cache's planes would be held
    /// in: they are held in what is left, or stream.
    pub const fn stream_cached(&mut self) {
        self.streams = true;
    }

    /// Whether the fires are fitted so ([`Plan::stream_cached`]).
    #[must_use]
    pub const fn streams_cached(&self) -> bool {
        self.streams
    }

    /// How many hashed tables this plan leaves off the device.
    #[must_use]
    pub const fn tables_left(&self) -> usize {
        self.tables_off
    }

    /// Moves the hashed tables this plan leaves off the device
    /// ([`Plan::leave_tables`]) to the pinned host tier, each read where it
    /// lies through its mapped device address; returns them.
    pub fn host_hashed(&mut self, trace: &Trace) -> Result<Vec<HashedTable>> {
        let mut tables = self.hashed_tables(trace)?;
        tables.truncate(self.tables_off);
        for table in &tables {
            self.host_rows(trace, &table.planes)?;
        }
        Ok(tables)
    }

    /// Moves the planes `params` (the tables the weight cache streams by
    /// their rows) to the pinned host tier, each served through its mapped
    /// device address: the copy a row not in the cache is read from, and
    /// the source a row promoted into it is filled from. Returns the device
    /// bytes it freed.
    pub fn host_rows(&mut self, trace: &Trace, params: &[usize]) -> Result<u64> {
        let bytes = crate::weights::plane_bytes(trace)?;
        // A plane the load lays in another form (scales laid in atoms) is
        // laid in place in its copy, sized for what it becomes.
        let laid = crate::weights::laid_bytes(trace)?;
        let mut freed = 0u64;
        for &at in params {
            let param = &trace.params[at];
            if self.streamed_whole(at) {
                continue;
            }
            let reserved = bytes[at]
                .max(laid[at])
                .next_multiple_of(crate::weights::ALIGN);
            self.groups.push(GroupPlan {
                param: at,
                name: param.name.clone(),
                planes: vec![GroupPlane {
                    param: at,
                    bytes: bytes[at],
                    reserved,
                }],
                bytes: reserved,
                held: Held::Pinned,
            });
            self.pinned_of.insert(at);
            // A bank the weight cache takes was never counted on the device.
            if !self.pooled.contains(&at) {
                self.device_bytes = self.device_bytes.saturating_sub(reserved);
            }
            self.host_bytes += reserved;
            freed += reserved;
        }
        Ok(freed)
    }

    /// [`Plan::host_rows`] for the routed banks `params` the weight cache
    /// streams an expert at a time, which the plan then names
    /// ([`Plan::cached_experts`]).
    pub fn host_experts(&mut self, trace: &Trace, params: &[usize]) -> Result<u64> {
        let freed = self.host_rows(trace, params)?;
        self.cached = params
            .iter()
            .copied()
            .filter(|param| self.pinned(*param))
            .collect();
        Ok(freed)
    }

    /// The routed banks the weight cache streams an expert at a time.
    #[must_use]
    pub fn cached_experts(&self) -> &[usize] {
        &self.cached
    }

    /// Leaves the planes `params` (weights the weight cache takes) in the
    /// serving file's mapping, neither on the device nor pinned. `experts`
    /// are the routed banks among them ([`Plan::cached_experts`]).
    ///
    /// Not `in_place`, the runtime is to hold them whole in the pool for the
    /// load's life, each copied into its slots before the first fire; where
    /// the pool turns out not to hold them, a fire reads a pinned copy, or
    /// the mapping itself (`Shell::preseat_weights`). `in_place`, a
    /// deployment that streams reads a miss out of the mapping, which needs
    /// a device that faults mapped pages in ([`pageable_access`]).
    ///
    /// Returns the device bytes it freed.
    pub fn file_weights(
        &mut self,
        trace: &Trace,
        params: &[usize],
        experts: bool,
        in_place: bool,
    ) -> Result<u64> {
        let bytes = crate::weights::plane_bytes(trace)?;
        let mut freed = 0u64;
        for &at in params {
            let param = &trace.params[at];
            if self.streamed_whole(at) {
                continue;
            }
            let reserved = bytes[at].next_multiple_of(crate::weights::ALIGN);
            self.groups.push(GroupPlan {
                param: at,
                name: param.name.clone(),
                planes: vec![GroupPlane {
                    param: at,
                    bytes: bytes[at],
                    reserved,
                }],
                bytes: reserved,
                held: Held::Mapped,
            });
            self.mapped_of.insert(at);
            if !in_place {
                self.filed.insert(at);
            }
            // A bank the weight cache takes was never counted on the device.
            if !self.pooled.contains(&at) {
                self.device_bytes = self.device_bytes.saturating_sub(reserved);
            }
            self.spill_bytes += reserved;
            freed += reserved;
            if experts {
                self.cached.push(at);
            }
        }
        Ok(freed)
    }

    /// Whether `param` is left in the serving file ([`Plan::file_weights`]).
    #[must_use]
    pub fn filed(&self, param: usize) -> bool {
        self.filed.contains(&param)
    }

    /// Whether any plane is left in the serving file.
    #[must_use]
    pub fn files(&self) -> bool {
        !self.filed.is_empty()
    }

    #[must_use]
    pub fn streams(&self) -> bool {
        !self.groups.is_empty()
    }

    #[must_use]
    pub fn groups(&self) -> &[GroupPlan] {
        &self.groups
    }

    #[must_use]
    pub fn pinned(&self, param: usize) -> bool {
        self.pinned_of.contains(&param)
    }

    #[must_use]
    pub fn mapped(&self, param: usize) -> bool {
        self.mapped_of.contains(&param)
    }

    #[must_use]
    pub fn streamed_whole(&self, param: usize) -> bool {
        self.pinned(param) || self.mapped(param)
    }

    #[must_use]
    pub fn spill_demand(&self) -> u64 {
        self.spill_bytes
    }

    #[must_use]
    pub fn device_demand(&self) -> u64 {
        self.device_bytes
    }

    /// The bytes of `trace`'s planes this plan leaves on the device's
    /// weight tier: every plane but those it moves to the host or the
    /// serving file and the routed banks the weight cache's pool takes.
    /// Read from the planes, so a plan built up from the default one
    /// counts what it moved as a cut plan does.
    pub fn resident_bytes(&self, trace: &Trace) -> Result<u64> {
        Ok(crate::weights::plane_bytes(trace)?
            .iter()
            .enumerate()
            .filter(|(at, _)| !self.streamed_whole(*at) && !self.pooled.contains(at))
            .map(|(_, bytes)| bytes.next_multiple_of(crate::weights::ALIGN))
            .sum())
    }

    #[must_use]
    pub fn host_demand(&self) -> u64 {
        self.host_bytes
    }

    #[must_use]
    pub fn host_layout(&self) -> Vec<(u64, u64, u64, u64)> {
        self.host_walk().0
    }

    #[must_use]
    pub fn host_image(&self) -> u64 {
        self.host_walk().1
    }

    fn host_walk(&self) -> (Vec<(u64, u64, u64, u64)>, u64) {
        let mut out = Vec::with_capacity(self.groups.len());
        let mut at = 0u64;
        for group in &self.groups {
            if group.held != Held::Pinned {
                continue;
            }
            for plane in &group.planes {
                out.push((plane.param as u64, at, plane.bytes, plane.reserved));
                at += plane.reserved;
            }
        }
        (out, at)
    }

    #[must_use]
    pub fn mapped_layout(&self) -> Vec<(u64, u64, u64, u64)> {
        self.mapped_walk().0
    }

    fn mapped_walk(&self) -> (Vec<(u64, u64, u64, u64)>, u64) {
        let mut out = Vec::new();
        let mut at = 0u64;
        for group in &self.groups {
            if group.held != Held::Mapped {
                continue;
            }
            for plane in &group.planes {
                out.push((plane.param as u64, at, plane.bytes, plane.reserved));
                at += plane.reserved;
            }
        }
        (out, at)
    }
}

fn routed(
    trace: &Trace,
    planes: &Attachments,
    bytes: &[u64],
) -> Result<(Vec<BankPlan>, Vec<GroupPlan>)> {
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut banks: Vec<BankPlan> = Vec::new();
    let mut groups: Vec<GroupPlan> = Vec::new();
    let selects = trace.nodes.iter().filter_map(|node| match &node.op {
        Operation::Linear(op) => Some(op),
        _ => None,
    });
    for op in selects {
        let (bank, dense) = match op {
            Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => (*bank, true),
            Linear::IndexedMatmul {
                bank,
                bias: Some(_),
                quantized: false,
                quant: None,
                ..
            }
            | Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: true,
                quant: None,
                ..
            }
            | Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: true,
                quant: Some(_),
                ..
            } => (*bank, false),
            _ => continue,
        };
        if matches!(
            trace.values.get(bank.0 as usize).map(|decl| &decl.def),
            Some(Def::Bank(_))
        ) {
            continue;
        }
        let at = weight_of(trace, bank)?;
        if !seen.insert(at) {
            continue;
        }
        let param = &trace.params[at];
        let experts = u32::try_from(param.shape.first().copied().unwrap_or(0)).unwrap_or(0);
        if experts == 0 || param.shape.len() < 2 {
            return Err(Fault::Param {
                name: param.name.clone(),
                why: "is read as a routed expert bank and does not declare \
                      `[experts, ...]`; a slot stride cannot be divided out of it",
            });
        }
        // Each bank is planned by its own expert count (its `BankPlan`
        // states it, and its stride is divided out of it): a drafter's banks
        // may route over another expert count than the trunk's (a drafter
        // stage of 128 experts beside a trunk of 384).
        if dense {
            let plane = bytes[at];
            if plane == 0 || !plane.is_multiple_of(u64::from(experts)) {
                return Err(Fault::Param {
                    name: param.name.clone(),
                    why: "is a routed expert bank whose bytes do not divide by its expert \
                          count — the experts of one bank are not equal, and the slot \
                          arithmetic the tier does would be wrong rather than refused",
                });
            }
            banks.push(BankPlan {
                param: at,
                experts,
                stride: plane / u64::from(experts),
            });
            continue;
        }
        let Some(companions) = planes.get(&at) else {
            return Err(Fault::Param {
                name: param.name.clone(),
                why: "is read at a QUANTIZED routed matmul's `bank` port and the load \
                      plan pairs no scales plane with it. A split-plane bank is codes \
                      AND factors, both indexed by the same expert id, and this shell \
                      seats them as one group or not at all — a contract states the \
                      pair with `TensorContract::scaling`",
            });
        };
        let mut all: Vec<usize> = std::iter::once(at)
            .chain(companions.iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        let planes: Vec<GroupPlane> = all
            .iter()
            .map(|at| GroupPlane {
                param: *at,
                bytes: bytes[*at],
                reserved: bytes[*at].next_multiple_of(crate::weights::ALIGN),
            })
            .collect();
        let total = planes.iter().map(|plane| plane.reserved).sum();
        if total == 0 {
            return Err(Fault::Param {
                name: param.name.clone(),
                why: "is a split-plane quantized expert bank whose planes reserve no \
                      bytes at all; a group with nothing in it is a bank the store \
                      would seat at address zero",
            });
        }
        groups.push(GroupPlan {
            param: at,
            name: param.name.clone(),
            planes,
            bytes: total,
            held: Held::Pinned,
        });
    }
    banks.sort_by_key(|bank| bank.param);
    groups.sort_by_key(|group| group.param);
    Ok((banks, groups))
}

fn weight_of(trace: &Trace, id: ValueId) -> Result<usize> {
    match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
        Some(Def::Weight(w)) => Ok(*w as usize),
        _ => Err(Fault::Param {
            name: format!("value {}", id.0),
            why: "is read at a routed matmul's `bank` port and is not a weight; a bank \
                  is a `Def::Weight` row and nothing else resolves there",
        }),
    }
}

#[derive(Debug)]
struct Whole {
    param: usize,
    host_at: u64,
    serving_at: u64,
}

#[derive(Debug)]
struct Mapped {
    param: usize,
    at: u64,
}

/// How the pinned host image starts: zeroed, to be landed cold, or
/// uninitialized, to be read back from the serving file's own image.
#[derive(Debug)]
pub enum Fill {
    Cold,
    Restored,
}

/// The weights a load keeps off the device, each read where it lies: the
/// planes the plan pins (the weight cache's host copies, the planes a
/// package declares host) in one page-locked image the device maps, and
/// the planes left in the serving file's mapping.
#[derive(Debug)]
pub struct Tier {
    plan: Plan,
    host: Pinned,
    wholes: Vec<Whole>,
    /// The spill the mapped planes point into, held mapped for the tier's
    /// life.
    source: Option<Spill>,
    mapped: Vec<Mapped>,
}

impl Tier {
    /// `held`: the load is told its weights are held, so every bank lands
    /// in pool slots before any fire and no fire reads this copy in place;
    /// it is pageable, the device copying out of it alone (page-locking a
    /// copy of tens of gigabytes took longer than reading it: 14.7 s of a
    /// held Qwen3-30B-A3B-FP8's boot on an L40S).
    pub fn open(plan: Plan, source: Option<Spill>, fill: Fill, held: bool) -> Result<Tier> {
        let layout = plan.host_layout();
        let want = usize::try_from(plan.host_image()).unwrap_or(usize::MAX);
        let host = match fill {
            _ if held => Pinned::pageable(want)?,
            Fill::Cold => Pinned::mapped(want)?,
            Fill::Restored => Pinned::mapped_uninit(want)?,
        };
        let wholes = layout
            .iter()
            .map(|&(param, host_at, _, _)| Whole {
                param: usize::try_from(param).unwrap_or(usize::MAX),
                host_at,
                serving_at: host.device().saturating_add(host_at),
            })
            .collect();
        // A plane left in the file for the weight cache is copied out of
        // it, never touched by the device where it lies.
        let in_place = plan
            .groups()
            .iter()
            .any(|group| group.held == Held::Mapped && !plan.filed(group.param));
        if in_place && !pageable_access() {
            return Err(Fault::Residency(format!(
                "this load plans {} bytes onto the mapped tier and this device does \
                 not report `pageableMemoryAccess` (CUDA 12.2+ HMM), so a GPU touch of a \
                 mapped page cannot fault it in. Registering the mapping instead would \
                 page-lock every byte of it, which is the pinned tier under another name. \
                 Run on a device that reports the attribute.",
                plan.spill_demand(),
            )));
        }
        let mut mapped = Vec::new();
        for group in plan.groups() {
            if group.held != Held::Mapped {
                continue;
            }
            let Some(artifact) = source.as_ref() else {
                return Err(Fault::Residency(format!(
                    "`{}` is planned onto the mapped tier and this load opened no \
                     artifact to map it out of: a shell that planned a plane off the \
                     device it never sourced",
                    group.name,
                )));
            };
            for seat in &group.planes {
                let id = u32::try_from(seat.param).unwrap_or(u32::MAX);
                let Some(bytes) = artifact.plane(id) else {
                    return Err(Fault::Residency(format!(
                        "`{}` is planned onto the mapped tier and the artifact at {} \
                         carries no plane {id}. {}",
                        group.name,
                        artifact.path().display(),
                        artifact.remedy(),
                    )));
                };
                if bytes.len() as u64 != seat.bytes {
                    return Err(Fault::Residency(format!(
                        "`{}`'s plane {id} is {} bytes in the artifact and {} in this \
                         plan; the two were written from different traces",
                        group.name,
                        bytes.len(),
                        seat.bytes,
                    )));
                }
                mapped.push(Mapped {
                    param: seat.param,
                    at: bytes.as_ptr() as u64,
                });
            }
        }
        let tier = Tier {
            plan,
            host,
            wholes,
            source,
            mapped,
        };
        // Where the planes the pool is to hold are served from is settled
        // once it is fitted, and said then (`Shell::preseat_weights`).
        if !tier.mapped.is_empty() && !tier.plan.files() {
            tier.say_mapped("");
        }
        Ok(tier)
    }

    /// Logs what lies in the serving file, `filed` saying where the planes
    /// left there for the pool are served from.
    pub fn say_mapped(&self, filed: &str) {
        let planes = self.plan.mapped_layout();
        let bytes: u64 = planes.iter().map(|plane| plane.2).sum();
        let groups = (self.plan.groups().iter())
            .filter(|group| group.held == Held::Mapped)
            .count();
        let pool = (self.mapped.iter())
            .filter(|plane| self.plan.filed(plane.param))
            .count();
        let source = self.source.as_ref().map_or_else(
            || "<no artifact>".to_string(),
            |artifact| artifact.path().display().to_string(),
        );
        let here = self.mapped.len() - pool;
        let mut lies = Vec::new();
        if pool > 0 {
            lies.push(format!("{pool} plane(s) {filed}"));
        }
        if here > 0 {
            lies.push(format!(
                "{here} plane(s) read in place, a GPU touch faulting the page in over HMM"
            ));
        }
        tracing::info!(
            "the MAPPED tier holds {groups} group(s), {} plane(s), {bytes} byte(s) left in \
             {source}: {}",
            self.mapped.len(),
            lies.join("; "),
        );
    }

    /// What checks the planes left in the file as they are copied out.
    #[must_use]
    pub fn first_reads(&self) -> Option<checkpoint::file::serve::FirstReads> {
        let source = self.source.as_ref()?;
        Some(source.0.first_reads())
    }

    /// Where `param` lies in the pinned image, from its start.
    #[must_use]
    pub fn host_offset(&self, param: usize) -> Option<u64> {
        self.wholes
            .iter()
            .find(|whole| whole.param == param)
            .map(|whole| whole.host_at)
    }

    #[must_use]
    pub fn pinned_at(&self, param: usize) -> Option<u64> {
        self.wholes
            .iter()
            .find(|whole| whole.param == param)
            .map(|whole| whole.serving_at)
    }

    #[must_use]
    pub fn mapped_at(&self, param: usize) -> Option<u64> {
        self.mapped
            .iter()
            .find(|plane| plane.param == param)
            .map(|plane| plane.at)
    }

    /// Whether `param` is left in the serving file ([`Plan::filed`]): its
    /// copy is the file's read-only mapping.
    #[must_use]
    pub fn filed(&self, param: usize) -> bool {
        self.plan.filed(param)
    }

    #[must_use]
    pub fn offloaded_at(&self, param: usize) -> Option<u64> {
        self.pinned_at(param).or_else(|| self.mapped_at(param))
    }

    #[must_use]
    pub fn host(&self) -> &Pinned {
        &self.host
    }

    /// Frees the pinned host image where it holds only `held`: the copies
    /// of weights the runtime holds whole in the pool for the load's life,
    /// which no fire reads. Returns the bytes freed; 0 where the image also
    /// holds a plane read in place.
    pub fn release_host(&mut self, held: &[usize]) -> u64 {
        if held.is_empty()
            || self.host.bytes() == 0
            || !self.wholes.iter().all(|whole| held.contains(&whole.param))
        {
            return 0;
        }
        let bytes = self.host.bytes() as u64;
        self.host = Pinned::empty();
        bytes
    }

    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
}

#[cfg(test)]
mod tests {
    use poem::Platform;

    use super::*;

    fn gpt_oss() -> Trace {
        poem_compiler::testing::deployment("gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4")
            .trace(Platform::Cuda)
    }

    fn scales_of(trace: &Trace) -> Attachments {
        let at: BTreeMap<&str, usize> = trace
            .params
            .iter()
            .enumerate()
            .map(|(at, param)| (param.name.as_str(), at))
            .collect();
        trace
            .params
            .iter()
            .enumerate()
            .filter(|(_, param)| param.dtype == poem_ir::Dtype::Mxfp4)
            .map(|(codes, param)| {
                let scales = poem::scales_name(&param.name);
                let scales = *at
                    .get(scales.as_str())
                    .unwrap_or_else(|| panic!("`{}` declares no scales plane", param.name));
                (codes, vec![scales])
            })
            .collect()
    }

    #[test]
    fn experts_every_case() {
        a_packed_bank_the_plan_pairs_no_scales_with_is_refused_by_name();
        the_widest_hashed_tables_leave_the_device_with_their_scales();
        the_serving_order_names_every_plane_once_routed_banks_last();
    }

    fn the_serving_order_names_every_plane_once_routed_banks_last() {
        let trace = gpt_oss();
        let order = serving_order(&trace, &scales_of(&trace)).expect("orders");
        let mut seen = order.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), order.len(), "no plane twice");
        let wanted: Vec<usize> = (0..trace.params.len()).collect();
        assert_eq!(seen, wanted, "every plane the file holds");
        let routed = routed(
            &trace,
            &scales_of(&trace),
            &crate::weights::plane_bytes(&trace).unwrap(),
        )
        .expect("routes")
        .1;
        let first_routed = order
            .iter()
            .position(|at| {
                routed
                    .iter()
                    .any(|group| group.planes.iter().any(|p| p.param == *at))
            })
            .expect("a routed plane");
        assert!(
            order[first_routed..].iter().all(|at| routed
                .iter()
                .any(|group| group.planes.iter().any(|p| p.param == *at))),
            "the routed banks' planes come after every dense one"
        );
    }

    fn the_widest_hashed_tables_leave_the_device_with_their_scales() {
        // Qwen 4's one table, coded: its scales and biases go with it.
        let trace = poem_compiler::catalog::trace_of(
            "qwen4(experts=16,layers=4,size=35b_a3b)",
            poem::Dtype::U4g64,
            poem::Dtype::Bf16,
            Platform::Cuda,
        );
        let mut plan = Plan::default();
        let tables = plan.hashed_tables(&trace).expect("sized");
        let [table] = &tables[..] else {
            panic!("one table, not {tables:?}");
        };
        let mut named: Vec<&str> = (table.planes.iter())
            .map(|&p| trace.params[p].name.as_str())
            .collect();
        named.sort_unstable();
        assert_eq!(named, ["ple.table", "ple.table.biases", "ple.table.scales"]);
        plan.leave_tables(1);
        assert_eq!(plan.host_hashed(&trace).expect("moves"), tables);
        assert_eq!(plan.host_demand(), table.bytes);
        assert!(plan.hashed_tables(&trace).expect("sized").is_empty());

        // Hunyuan 4.1's four: the fewest that let the rest fit, widest first.
        let trace = poem_compiler::catalog::trace_of(
            "hunyuan4(size=v4p1_flash)",
            poem::Dtype::Bf16,
            poem::Dtype::Bf16,
            Platform::Cuda,
        );
        let mut plan = Plan::of(&trace, &Attachments::new()).expect("plans");
        let full = plan.device_demand();
        assert!(plan.host_hashed(&trace).expect("none asked").is_empty());
        assert_eq!(plan.device_demand(), full, "where they fit, they stay");
        let tables = plan.hashed_tables(&trace).expect("sized");
        plan.leave_tables(1);
        assert_eq!(plan.host_hashed(&trace).expect("moves"), tables[..1]);
        assert_eq!(plan.device_demand(), full - tables[0].bytes);
        let bytes: Vec<u64> = tables.iter().map(|table| table.bytes).collect();
        assert_eq!(bytes.len(), 4);
        assert!(bytes.is_sorted_by(|a, b| a >= b));
        let rest = 40u64 << 30;
        let weights = rest + bytes.iter().sum::<u64>();
        let past = |room| super::tables_past(&bytes, weights, room);
        assert_eq!(past(weights), 0);
        assert_eq!(past(weights - 1), 1);
        assert_eq!(past(weights - bytes[0] - 1), 2);
        assert_eq!(past(rest), 4);
        assert_eq!(past(0), 4, "what is left is the fit's to refuse");

        // The form named in a refusal is one its rows divide into.
        let param = &trace.params[tables[0].param];
        let coded = Some(("u4g32", param.shape[0] * 60));
        assert_eq!(super::HashedTable::smaller(param, bytes[0]), coded);
        assert_eq!(super::HashedTable::smaller(param, 0), coded);
    }

    fn a_packed_bank_the_plan_pairs_no_scales_with_is_refused_by_name() {
        let trace = gpt_oss();
        let why = Plan::of(&trace, &Attachments::new())
            .expect_err("a packed bank with no pairing is not a bank this shell seats");
        let said = why.to_string();
        assert!(
            said.contains("pairs no scales plane"),
            "the refusal names what is missing: {said}"
        );
        assert!(
            said.contains("one group or not at all"),
            "and says what the group is for: {said}"
        );
    }
}
