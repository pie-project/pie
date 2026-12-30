#![allow(unsafe_code)]
#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
pub(crate) use hip::order_fp8_spans;

use std::collections::BTreeMap;
use std::path::Path;

use crate::kernels_cuda::Tensor;
use checkpoint::contract::ModelContract;
use checkpoint::error::Error as LoadError;
use checkpoint::executor::{Execution, sink::TensorSink};
use checkpoint::file::read::parse_metadata;
use checkpoint::file::zt;
use checkpoint::overwrite::{Held, Overwrite};
use checkpoint::plan::{LoadPlan, StorageTarget, compile, compile_streaming};
use checkpoint::types::{ScaleForm, TensorId};
use poem_ir::{Dtype, Trace};

use crate::device::Buffer;
use crate::error::{Fault, Result};
use crate::experts::Attachments;
use crate::run::{WeightRow, WeightTable};

pub(crate) const ALIGN: u64 = 256;

#[derive(Debug, Clone, Copy)]
pub struct AdapterPlane<'a> {
    pub bank: &'a str,
    pub bytes: &'a [u8],
}

/// Maximum concurrent active adapter ids addressed by each bank's device
/// pointer table (`u64[ADAPTER_IDS]`, one pointer per adapter id into dynamic
/// `SlotRole::Adapter` slab slots or owned adapter buffers).
pub const ADAPTER_IDS: u32 = 256;

#[derive(Debug)]
pub struct Weights {
    store: Buffer,
    table: WeightTable,
    banks: BTreeMap<String, Bank>,
    adapter_banks: BTreeMap<String, AdapterBank>,
    adapter_zero: Option<Buffer>,
    experts: Option<crate::experts::Tier>,
    from_cache: bool,
    decoded: Vec<Buffer>,
    /// How this load landed its weights, where it measured it: for the
    /// device's profile, so a later load measures nothing.
    landing: Option<profile::rates::Landing>,
    places: Vec<Place>,
}

#[derive(Debug)]
struct AdapterBank {
    /// Device buffer holding `ADAPTER_IDS` `u64` pointers (one per active
    /// adapter id), initialized to `adapter_zero.ptr()`.
    table_buf: Buffer,
    /// Owned per-adapter plane buffers allocated via `register_adapter` (when
    /// not backed by `SlotRole::Adapter` pool chunks).
    owned_slots: BTreeMap<u32, Buffer>,
    slot: u64,
    rows: u64,
    cols: u64,
    elem: u64,
}

pub(crate) fn decodes_at_load(param: &poem_ir::Param) -> bool {
    param.dtype == Dtype::U8g64 && param.shape.len() == 2
}

#[must_use]
pub fn decoded_dense_bytes(trace: &Trace) -> u64 {
    trace
        .params
        .iter()
        .filter(|param| decodes_at_load(param))
        .map(|param| {
            let (rows, width) = rectangle(&param.shape);
            rows.saturating_mul(width).saturating_mul(2)
        })
        .sum()
}

#[derive(Debug, Clone, Copy)]
struct Bank {
    offset: u64,
    adapters: u32,
    slot: u64,
    rows: u64,
    cols: u64,
    elem: u64,
}

pub use poem_exec::adapter::BankSeat;

type BuiltAdapterBanks = (BTreeMap<String, AdapterBank>, Option<Buffer>, Vec<Tensor>);

fn build_adapter_banks(trace: &Trace, stream: *mut core::ffi::c_void) -> Result<BuiltAdapterBanks> {
    if trace.banks.is_empty() {
        return Ok((BTreeMap::new(), None, Vec::new()));
    }
    let mut max_slot = 0u64;
    let mut meta: Vec<(String, u64, u64, u64, u64, Dtype)> = Vec::with_capacity(trace.banks.len());
    for bank in &trace.banks {
        let elem = poem_compiler::arena::elem_bytes(bank.dtype).unwrap_or(0);
        let (rows, cols) = match bank.shape.as_slice() {
            [dim] => (1, *dim),
            [r, c] => (*r, *c),
            [lead @ .., c] => (lead.iter().copied().product::<u64>(), *c),
            [] => (0, 0),
        };
        let slot = rows.saturating_mul(cols).saturating_mul(elem);
        max_slot = max_slot.max(slot);
        meta.push((bank.name.clone(), slot, rows, cols, elem, bank.dtype));
    }
    let zero_buf = Buffer::zeroed_on(stream, usize::try_from(max_slot.max(256)).unwrap_or(256))?;
    let zero_ptr = zero_buf.ptr();
    let mut init_ptrs = Vec::with_capacity(ADAPTER_IDS as usize * 8);
    for _ in 0..ADAPTER_IDS {
        init_ptrs.extend_from_slice(&zero_ptr.to_le_bytes());
    }
    let mut map = BTreeMap::new();
    let mut tables = Vec::with_capacity(trace.banks.len());
    for (name, slot, rows, cols, elem, dtype) in meta {
        // Zeroed landed, not on `stream`: the host writes it next, and nothing
        // orders that write behind what `stream` holds.
        let mut table_buf = Buffer::zeroed(init_ptrs.len())?;
        table_buf.write(0, &init_ptrs)?;
        let handle = Tensor::new(
            table_buf.ptr(),
            u32::try_from(rows).unwrap_or(u32::MAX),
            u32::try_from(cols).unwrap_or(u32::MAX),
            dtype,
        );
        tables.push(handle);
        map.insert(
            name,
            AdapterBank {
                table_buf,
                owned_slots: BTreeMap::new(),
                slot,
                rows,
                cols,
                elem,
            },
        );
    }
    Ok((map, Some(zero_buf), tables))
}

fn banks(_trace: &Trace, _places: &[Place]) -> BTreeMap<String, Bank> {
    BTreeMap::new()
}

pub fn device_demand(trace: &Trace) -> Result<u64> {
    let places = places(trace, &crate::experts::Plan::default())?;
    Ok(places
        .last()
        .map_or(0, |place| place.offset + place.reserved))
}

pub fn plane_bytes(trace: &Trace) -> Result<Vec<u64>> {
    trace
        .params
        .iter()
        .map(|param| {
            let (rows, width) = rectangle(&param.shape);
            Ok(match param.dtype {
                Dtype::Mxfp4 => rows.saturating_mul(width),
                Dtype::U4g64 | Dtype::U4g32 | Dtype::I4g32 | Dtype::U4g64tiled | Dtype::Nvfp4 => {
                    rows.saturating_mul(width).div_ceil(2)
                }
                Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => {
                    rows.saturating_mul(width).div_ceil(4)
                }
                Dtype::U8g64 | Dtype::I8g32 | Dtype::E4m3tensor => rows.saturating_mul(width),
                Dtype::U2g16k | Dtype::I3g16k => rows.saturating_mul(width),
                // A ternary bank states its logical width: its 28-byte blocks
                // are `row_bytes` of it a row.
                Dtype::Ptq1_0 => {
                    let row = u32::try_from(width)
                        .ok()
                        .and_then(|k| Dtype::Ptq1_0.row_bytes(k))
                        .ok_or_else(|| Fault::Param {
                            name: param.name.clone(),
                            why: "is a PTQ1_0 bank whose rows are no whole number of \
                                  128-wide ternary blocks",
                        })?;
                    rows.saturating_mul(row)
                }
                other => {
                    let element =
                        poem_compiler::arena::elem_bytes(other).ok_or_else(|| Fault::Param {
                            name: param.name.clone(),
                            why: "is declared in a packed storage element that has no \
                                  element size",
                        })?;
                    rows.saturating_mul(width).saturating_mul(element)
                }
            })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Prospect {
    pub ranking: crate::experts::Ranking,
}

pub fn prospect(
    trace: &Trace,
    contract: &ModelContract,
    path: &Path,
    target: StorageTarget,
) -> Result<Prospect> {
    let metadata = if path.is_dir() {
        parse_metadata(path)?
    } else {
        zt::parse(path)?
    };
    let landing = compile(&metadata, contract, target)?;
    let index: BTreeMap<&str, usize> = trace
        .params
        .iter()
        .enumerate()
        .map(|(at, param)| (param.name.as_str(), at))
        .collect();
    let planes = attachments(&landing, trace, &index)?;
    let ranking = crate::experts::Ranking::of(trace, &planes)?;
    Ok(Prospect { ranking })
}

fn attachments(
    landing: &LoadPlan,
    trace: &Trace,
    index: &BTreeMap<&str, usize>,
) -> Result<Attachments> {
    let mut planes = Attachments::new();
    for (name, pairing) in pairings(landing, trace, index)? {
        let Some(&at) = index.get(name) else {
            continue;
        };
        let mut companions = vec![pairing.scales];
        companions.extend(pairing.biases);
        planes.insert(at, companions);
    }
    Ok(planes)
}

fn restore_from_checkpoint(
    serving: &crate::checkpoint_serving::Serving,
    trace: &Trace,
    plan: &crate::experts::Plan,
    places: &[Place],
    store: &mut Buffer,
    tier: Option<&mut crate::experts::Tier>,
) -> std::result::Result<(), Rotten> {
    let layout = tier
        .as_ref()
        .map(|tier| tier.plan().host_layout())
        .unwrap_or_default();
    let refill = match layout.is_empty() {
        true => None,
        false => Some(serving.refill(&layout).map_err(Rotten::Bytes)?),
    };
    let pinned_params: Vec<u32> = layout
        .iter()
        .map(|(param, _, _, _)| u32::try_from(*param).unwrap_or(u32::MAX))
        .collect();

    let base = store
        .at(0)
        .map_err(|why| Rotten::Machine(format!("{why}")))?;
    let mut transfers = Vec::with_capacity(places.len());
    let mut device_params = Vec::with_capacity(places.len());
    for (param, place) in places.iter().enumerate() {
        if place.reserved == 0 || trace.params.get(param).is_none() {
            continue;
        }
        let id = u32::try_from(param).unwrap_or(u32::MAX);
        let len = place.bytes;
        let Some(src) = serving
            .plane(id)
            .filter(|src| src.len() as u64 == len && len <= place.reserved)
        else {
            let plane = serving
                .name(id)
                .map_or_else(|| format!("param {param}"), |name| format!("`{name}`"));
            return Err(Rotten::Bytes(format!(
                "carries no {len}-byte image for {plane}, which this trace puts in the \
                 device store"
            )));
        };
        // Resolve the serving `.zt` plane through `TensorRecipe` (Axiom 2.2):
        // when the on-disk layout matches `(Whole, Natural|U4g64Tiled)`,
        // `TensorRecipe::plan` + `materialize` yields a single zero-copy mmap
        // slice (`extra_bytes == 0`).
        let desc = checkpoint::recipe::SourceTensorDesc {
            name: trace.params[param].name.clone(),
            shape: [1, len],
            elem_bits: 8,
            stored_layout: checkpoint::recipe::Layout::Natural,
            file_offset: 0,
            byte_len: len,
            source_digest: 0,
        };
        let recipe_plan = checkpoint::recipe::TensorRecipe::plan(
            &desc,
            checkpoint::recipe::Split::Whole,
            checkpoint::recipe::Layout::Natural,
        )
        .map_err(|why| Rotten::Bytes(why.to_string()))?;
        let materialized = checkpoint::recipe::TensorRecipe::materialize(&recipe_plan, src, None)
            .map_err(|why| Rotten::Bytes(why.to_string()))?;
        debug_assert!(materialized.is_zero_copy() && materialized.extra_bytes() == 0);
        let slice_ptr = match materialized {
            checkpoint::recipe::Materialized::ZeroCopy { ref slices, .. } => slices[0].as_ptr(),
            checkpoint::recipe::Materialized::Transformed { .. } => src.as_ptr(),
        };
        store
            .at(place.offset.saturating_add(len))
            .map_err(|why| Rotten::Machine(format!("an image does not fit the store: {why}")))?;
        transfers.push(crate::staged_h2d::Transfer {
            dst: base + place.offset,
            src: slice_ptr,
            len,
        });
        device_params.push(id);
    }

    struct Into(*mut u8);
    // SAFETY: the allocation is the tier's, handed to nobody else, and the
    // thread it moves into is its sole writer for as long as the scope is open.
    unsafe impl Send for Into {}

    let mapped: Vec<u32> = plan
        .mapped_layout()
        .iter()
        .map(|(param, _, _, _)| u32::try_from(*param).unwrap_or(u32::MAX))
        // One copied out later is checked then (`FirstReads`).
        .filter(|param| !plan.filed(*param as usize))
        .collect();
    let mut hashed = device_params;
    hashed.extend(mapped);
    let (pumped, pinned) = (transfers.len(), pinned_params.len());
    let into = Into(
        tier.as_ref()
            .map_or(std::ptr::null_mut(), |tier| tier.host().host()),
    );
    let (read, moved, verified) = std::thread::scope(|scope| {
        let reading = scope.spawn(move || match &refill {
            None => serving.verify_planes(&pinned_params),
            Some(refill) => {
                let into = into;
                // SAFETY: `refill` exists only when a tier does, so `into` is
                // the tier's own allocation, which `host_layout` tiles
                // exactly, and no other reader names it yet.
                unsafe { crate::checkpoint_serving::read_into(refill, into.0) }
            }
        });
        let (moved, verified) = match (transfers.is_empty(), hashed.is_empty()) {
            (true, true) => (Ok(()), Ok(Ok(()))),
            (true, false) => (Ok(()), Ok(serving.verify_planes(&hashed))),
            (false, _) => {
                let mut lanes = match crate::staged_h2d::Lanes::standard() {
                    Ok(lanes) => lanes,
                    Err(why) => return (reading.join(), Err(why), Ok(Ok(()))),
                };
                std::thread::scope(|inner| {
                    let hashing = inner.spawn(|| serving.verify_planes(&hashed));
                    let moved = lanes.pump(&transfers);
                    (moved, hashing.join())
                })
            }
        };
        (reading.join(), moved, verified)
    });

    match read {
        Ok(Ok(())) => {}
        Ok(Err(why)) => return Err(Rotten::Bytes(why)),
        Err(_) => return Err(Rotten::Machine("a host reader panicked".to_string())),
    }
    moved.map_err(|why| Rotten::Machine(format!("staged upload failed: {why}")))?;
    match verified {
        Ok(Err(why)) => return Err(Rotten::Bytes(why)),
        Err(_) => return Err(Rotten::Machine("a digest worker panicked".to_string())),
        Ok(Ok(())) => {}
    }
    tracing::info!(
        "this boot read its whole image out of {:?} — {} device image(s) \
         pumped and {} T1 plane(s) {}, so the executor never ran",
        serving.path(),
        pumped,
        pinned,
        "copied and verified",
    );
    Ok(())
}

enum Rotten {
    Bytes(String),
    Machine(String),
}

/// Lets go of the resident pages of `plane`, a span of a read-only file
/// mapping whose bytes were copied elsewhere: a later read faults them back
/// in from the page cache.
pub(crate) fn release_pages(plane: &[u8]) {
    const PAGE: usize = 4096;
    let at = plane.as_ptr() as usize;
    let first = at.next_multiple_of(PAGE);
    let end = (at + plane.len()) / PAGE * PAGE;
    if end > first {
        crate::device::alloc::drop_file_pages(first, end - first);
    }
}

pub(crate) fn available_memory() -> u64 {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    // cgroup v2 names the limit `memory.max`; a v1 hierarchy (many docker
    // hosts still) names it `memory.limit_in_bytes`, its usage
    // `memory.usage_in_bytes`, and keeps its own counters under `memory/`.
    let (max, current, stat) = match read("/sys/fs/cgroup/memory.max") {
        Some(max) => (
            Some(max),
            read("/sys/fs/cgroup/memory.current"),
            read("/sys/fs/cgroup/memory.stat"),
        ),
        None => (
            read("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            read("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            read("/sys/fs/cgroup/memory/memory.stat"),
        ),
    };
    headroom(
        read("/proc/meminfo").as_deref(),
        max.as_deref(),
        current.as_deref(),
        stat.as_deref(),
    )
}

/// `memory.current` counts the page cache the group's reads left behind, which
/// reclaim hands back on demand, so it is netted out as `MemAvailable` does.
fn headroom(
    meminfo: Option<&str>,
    max: Option<&str>,
    current: Option<&str>,
    stat: Option<&str>,
) -> u64 {
    let field = |text: Option<&str>, key: &str| -> Option<u64> {
        text?.lines().find_map(|line| {
            let rest = line.strip_prefix(key)?;
            rest.trim().trim_end_matches("kB").trim().parse().ok()
        })
    };
    let number = |text: Option<&str>| -> Option<u64> { text?.trim().parse().ok() };
    let host = field(meminfo, "MemAvailable:").map(|kb| kb * 1024);
    let cgroup = number(max).zip(number(current)).map(|(max, current)| {
        let cached =
            field(stat, "inactive_file ").unwrap_or(0) + field(stat, "active_file ").unwrap_or(0);
        max.saturating_sub(current.saturating_sub(cached))
    });
    match (host, cgroup) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => u64::MAX,
    }
}

#[derive(Debug, Clone, Copy)]
struct Pairing {
    scales: usize,
    biases: Option<usize>,
}

fn pairings<'a>(
    landing: &'a LoadPlan,
    trace: &'a Trace,
    index: &BTreeMap<&str, usize>,
) -> Result<BTreeMap<&'a str, Pairing>> {
    #[cfg(feature = "rocm")]
    hip::refuse_k_quants(trace)?;
    #[cfg(not(feature = "rocm"))]
    let _ = trace;
    let named: BTreeMap<u32, &str> = landing
        .tensors
        .iter()
        .map(|decl| (decl.id.0, decl.name.as_str()))
        .collect();
    let mut out = BTreeMap::new();
    for attachment in &landing.attachments {
        let Some(name) = named.get(&attachment.tensor.0) else {
            continue;
        };
        if !index.contains_key(name) {
            continue;
        }
        let row = |id: TensorId, what: &'static str| -> Result<usize> {
            named
                .get(&id.0)
                .and_then(|plane| index.get(plane))
                .copied()
                .ok_or_else(|| Fault::Param {
                    name: (*name).to_string(),
                    why: what,
                })
        };
        let biases = match attachment.scale_form {
            ScaleForm::RawE8M0 => None,
            ScaleForm::Bf16AffineFactors => Some(row(
                attachment.zero_point_tensor.ok_or_else(|| Fault::Param {
                    name: (*name).to_string(),
                    why: "is an affine bank whose attachment names no zero-point \
                          tensor; `code * scale` alone is the wrong centre",
                })?,
                "is an affine bank whose zero points this plan does not publish as a \
                 param of their own",
            )?),
            // A block-FP8 bank's f32 factors, one a 128x128 block (CUDA
            // requantizes them to ue8m0 atoms at load, `lay_tile_banks`).
            ScaleForm::F32Factors => None,
            // Offset-binary codes under f16 gains: the offset is the code
            // width's midpoint, no plane of its own.
            ScaleForm::F16Gains => None,
            #[cfg(feature = "rocm")]
            ScaleForm::E4m3TensorScaled | ScaleForm::F32Tensor => {
                return Err(Fault::Param {
                    name: (*name).to_string(),
                    why: "is an NVFP4 plane (e4m3 scales under f32 tensor scales) or a \
                          per-tensor e4m3 table, which rocm has no products for; serve a \
                          bf16, u4g64 or mxfp4 deployment of this model",
                });
            }
            #[cfg(not(feature = "rocm"))]
            ScaleForm::F32Tensor => None,
            #[cfg(not(feature = "rocm"))]
            ScaleForm::E4m3TensorScaled => Some(row(
                attachment.zero_point_tensor.ok_or_else(|| Fault::Param {
                    name: (*name).to_string(),
                    why: "is an NVFP4 bank whose attachment names no tensor scales; its \
                          e4m3 scales are half of each weight",
                })?,
                "is an NVFP4 bank whose tensor scales this plan does not publish as a \
                 param of their own",
            )?),
        };
        out.insert(
            *name,
            Pairing {
                scales: row(
                    attachment.scale_tensor,
                    "is a quantized weight whose scales this plan does not publish as a \
                     param of their own",
                )?,
                biases,
            },
        );
    }
    // A block-FP8 bank stored as released: raw e4m3 codes beside raw f32
    // block factors or (MXFP8) raw e8m0 exponents a 1x32 block
    // (`<name>.scales`), paired by name, read at load (`lay_tile_banks`).
    let decls: BTreeMap<&str, &checkpoint::types::TensorDecl> = landing
        .tensors
        .iter()
        .map(|decl| (decl.name.as_str(), decl))
        .collect();
    for decl in &landing.tensors {
        let raw = |dtype| checkpoint::types::Encoding::Raw(dtype);
        if decl.encoding != raw(checkpoint::types::DType::E4m3)
            || decl.shape.len() < 3
            || out.contains_key(decl.name.as_str())
            || !index.contains_key(decl.name.as_str())
        {
            continue;
        }
        let factors = poem::scales_name(&decl.name);
        let (Some(beside), Some(&scales)) =
            (decls.get(factors.as_str()), index.get(factors.as_str()))
        else {
            continue;
        };
        if beside.encoding == raw(checkpoint::types::DType::F32)
            || beside.encoding == raw(checkpoint::types::DType::E8m0)
        {
            out.insert(
                decl.name.as_str(),
                Pairing {
                    scales,
                    biases: None,
                },
            );
        }
    }
    Ok(out)
}

impl Weights {
    #[allow(clippy::too_many_arguments)]
    pub fn resident(
        trace: &Trace,
        contract: &ModelContract,
        path: &Path,
        plan: crate::experts::Plan,
        stream: *mut core::ffi::c_void,
        target: StorageTarget,
        decode_dense: bool,
        held: bool,
        known: Option<profile::rates::Landing>,
    ) -> Result<Weights> {
        let (metadata, snapshot) = if path.is_dir() {
            (parse_metadata(path)?, path)
        } else {
            (zt::parse(path)?, path.parent().unwrap_or(Path::new(".")))
        };

        let landing = compile(&metadata, contract, target.clone())?;

        let index: BTreeMap<&str, usize> = trace
            .params
            .iter()
            .enumerate()
            .map(|(at, param)| (param.name.as_str(), at))
            .collect();

        let places = places(trace, &plan)?;
        let total = places.last().map_or(0, |p| p.offset + p.reserved);
        let mut store = Buffer::zeroed(usize::try_from(total).unwrap_or(usize::MAX))?;
        let serving = crate::checkpoint_serving::Serving::open(path, trace, contract);
        let restorable = restorable(
            target.tp_size,
            trace,
            serving.as_ref(),
            &plan.host_layout(),
            &places,
        );
        let source = match plan.spill_demand() > 0 {
            true => serving.clone().map(crate::experts::Spill),
            false => None,
        };
        let mut experts = match plan.streams() {
            true => {
                let fill = match restorable {
                    true => crate::experts::Fill::Restored,
                    false => crate::experts::Fill::Cold,
                };
                Some(crate::experts::Tier::open(
                    plan.clone(),
                    source,
                    fill,
                    held,
                )?)
            }
            false => None,
        };

        let from_cache = if restorable {
            match serving.as_ref() {
                None => false,
                Some(serving) => {
                    match restore_from_checkpoint(
                        serving,
                        trace,
                        &plan,
                        &places,
                        &mut store,
                        experts.as_mut(),
                    ) {
                        Ok(()) => true,
                        Err(rotten) => {
                            let why = match rotten {
                                Rotten::Bytes(why) => format!(
                                    "the checkpoint's own images do not read back ({why}). {}",
                                    checkpoint::file::serve::REIMPORT,
                                ),
                                Rotten::Machine(why) => format!(
                                    "this machine could not read the checkpoint's images ({why})"
                                ),
                            };
                            return Err(Fault::Residency(why));
                        }
                    }
                }
            }
        } else {
            false
        };

        let mut measured_landing = None;
        let landed = if from_cache {
            vec![true; places.len()]
        } else {
            // The tensors the device store takes cross by a pinned ring, each
            // copy overlapped with the next read; where none opens, each is
            // copied as it lands.
            let largest = places
                .iter()
                .enumerate()
                .filter(|&(at, _)| !plan.mapped(at) && !plan.pinned(at))
                .map(|(_, place)| usize::try_from(place.bytes).unwrap_or(usize::MAX))
                .max()
                .unwrap_or(0);
            let opening = std::time::Instant::now();
            let ring = match largest {
                0 => None,
                _ => match crate::landing_ring::Ring::open(
                    largest,
                    known.map(|known| crate::landing_ring::Rates {
                        latency: known.copy_latency_ns / 1e9,
                        copy: known.copy_gbps * 1e9,
                        saturated: known.copy_full_bytes as usize,
                        fill: known.fill_gbps * 1e9,
                    }),
                ) {
                    Ok(ring) => {
                        tracing::info!(
                            "the weights cross by a pinned ring of 2 x {} KiB: the \
                             link moves {:.1} GB/s from {} KiB copies past a {:.1} us latency; \
                             a slot fills at {:.1} GB/s ({} in {} ms)",
                            ring.slot_bytes() >> 10,
                            ring.rates.copy / 1e9,
                            ring.rates.saturated >> 10,
                            ring.rates.latency * 1e6,
                            ring.rates.fill / 1e9,
                            if known.is_some() {
                                "from the device's profile"
                            } else {
                                "measured"
                            },
                            opening.elapsed().as_millis(),
                        );
                        Some(ring)
                    }
                    Err(why) => {
                        tracing::info!(
                            "no pinned ring for the weights ({why}); each is copied \
                             as it lands"
                        );
                        None
                    }
                },
            };
            let mut sink = Landing {
                store: &mut store,
                ring,
                experts: experts.as_ref(),
                plan: &plan,
                places: &places,
                index: &index,
                landed: (0..places.len()).map(|at| plan.mapped(at)).collect(),
            };

            // Every tensor is published as it lands, so none is held past
            // its last use: the walk holds what the plan's transforms keep
            // live (each buffer until its last use), never a host image of
            // the whole model.
            // A plane left in the file is not read here: one the pool holds
            // is checked as it is copied out (`FirstReads`), one the device
            // reads in place now.
            let mut landed_contract = contract.clone();
            landed_contract.tensors.retain(|tensor| {
                !(index.get(tensor.name.as_str())).is_some_and(|&at| plan.mapped(at))
            });
            let streaming = compile_streaming(&metadata, &landed_contract, target)?;
            if let Some(serving) = serving.as_ref() {
                let in_place: Vec<u32> = (0..places.len())
                    .filter(|&at| plan.mapped(at) && !plan.filed(at))
                    .filter_map(|at| u32::try_from(at).ok())
                    .collect();
                serving.verify_planes(&in_place).map_err(Fault::Residency)?;
            }
            let landing_started = std::time::Instant::now();
            let mut reads = known.map_or_else(checkpoint::executor::ReadRates::default, |known| {
                checkpoint::executor::ReadRates {
                    spawn_s: known.read_spawn_ns / 1e9,
                    thread_bytes_per_s: known.read_thread_gbps * 1e9,
                    whole_bytes_per_s: known.read_whole_gbps * 1e9,
                }
            });
            let mut blob_stats = checkpoint::executor::BlobStats::default();
            let mut landing = Execution::new(&streaming, snapshot)
                .streaming()
                .read_rates(&mut reads)
                .blob_stats(&mut blob_stats)
                .sink(&mut sink);
            // A repack's result is kept under the cache root, so a second
            // boot reads it rather than repacking again.
            if let Some(root) = crate::disk::root() {
                landing = landing.blob_store(checkpoint::blobs::BlobStore::under(&root)?);
            }
            landing.run()?;
            if let Some(ring) = &sink.ring {
                ring.drain()?;
            }
            tracing::info!(
                zero_copy_slices = blob_stats.zero_copy_slices,
                blob_cache_hits = blob_stats.cache_hits,
                blob_cache_misses = blob_stats.cache_misses,
                cached_bytes_read = blob_stats.cached_bytes_read,
                cached_bytes_written = blob_stats.cached_bytes_written,
                "the weights landed in {} ms",
                landing_started.elapsed().as_millis()
            );
            // The landing's blobs freed, their pages go back now and the
            // allocator holds none from here on.
            engine::memory::return_freed_heap();
            // What this machine's landing measured, where it measured it
            // (every rate stated, none from the profile).
            let all = [
                reads.spawn_s,
                reads.thread_bytes_per_s,
                reads.whole_bytes_per_s,
            ];
            measured_landing = match (&sink.ring, known) {
                (Some(ring), None) if all.iter().all(|v| *v > 0.0) => {
                    Some(profile::rates::Landing {
                        copy_latency_ns: ring.rates.latency * 1e9,
                        copy_gbps: ring.rates.copy / 1e9,
                        copy_full_bytes: ring.rates.saturated as f64,
                        fill_gbps: ring.rates.fill / 1e9,
                        read_spawn_ns: reads.spawn_s * 1e9,
                        read_thread_gbps: reads.thread_bytes_per_s / 1e9,
                        read_whole_gbps: reads.whole_bytes_per_s / 1e9,
                    })
                }
                _ => None,
            };
            sink.landed
        };

        // A boot that read its image out of the serving file copied each
        // plane out of the file's mapping, which stays mapped for the planes
        // read from it later: the pages of the ones copied are let go.
        if from_cache && let Some(serving) = serving.as_ref() {
            crate::device::ctx::sync(stream)?;
            for at in 0..trace.params.len() {
                if plan.mapped(at) {
                    continue;
                }
                if let Some(plane) = u32::try_from(at).ok().and_then(|id| serving.plane(id)) {
                    release_pages(plane);
                }
            }
        }

        let pairings = pairings(&landing, trace, &index)?;

        let mut table = Vec::with_capacity(places.len());
        let mut decoded: Vec<Buffer> = Vec::new();
        for (at, place) in places.iter().enumerate() {
            if !landed[at] {
                return Err(Fault::Param {
                    name: trace.params[at].name.clone(),
                    why: "is a plan param the load contract never published",
                });
            }
            let row = match pairings.get(trace.params[at].name.as_str()) {
                Some(pairing) if decode_dense && decodes_at_load(&trace.params[at]) => {
                    let codes = packed(experts.as_ref(), &store, &places, at)?;
                    let scales = packed(experts.as_ref(), &store, &places, pairing.scales)?;
                    let biases = match pairing.biases {
                        Some(biases) => Some(packed(experts.as_ref(), &store, &places, biases)?),
                        None => None,
                    };
                    let (n, k) = (place.rows, place.width);
                    let bytes = (n as usize).saturating_mul(k as usize).saturating_mul(2);
                    let plane = Buffer::zeroed(bytes)?;
                    // SAFETY: `stream` is the load's stream, live for the load.
                    let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
                    let (offset, factor) =
                        crate::kernels_cuda::linear::affine::form_of("linear.matmul", codes)?;
                    let tile = crate::kernels_cuda::linear::dequant::decode_into(
                        &ctx,
                        "linear.matmul",
                        codes,
                        scales,
                        offset,
                        biases,
                        factor,
                        plane.ptr(),
                        n,
                        k,
                    )?;
                    decoded.push(plane);
                    WeightRow::Dense(tile)
                }
                Some(pairing) => WeightRow::Planes {
                    repacked: place.dtype == Dtype::U4g64tiled,
                    atoms: false,
                    lanes: false,
                    codes: packed(experts.as_ref(), &store, &places, at)?,
                    scales: packed(experts.as_ref(), &store, &places, pairing.scales)?,
                    biases: match pairing.biases {
                        Some(biases) => Some(packed(experts.as_ref(), &store, &places, biases)?),
                        None => None,
                    },
                },
                None => {
                    let handle = Tensor::new(
                        address(experts.as_ref(), &store, place.offset, at)?,
                        place.rows,
                        place.width,
                        place.dtype,
                    );
                    WeightRow::Dense(handle)
                }
            };
            table.push(Some(row));
        }
        #[cfg(feature = "cuda")]
        lay_atoms(trace, &mut table, stream)?;
        #[cfg(feature = "cuda")]
        share_input_scales(trace, &table, stream)?;
        #[cfg(feature = "cuda")]
        lay_block_atoms(trace, &mut table, &mut decoded, stream)?;
        #[cfg(feature = "rocm")]
        {
            let tier = experts.as_ref();
            hip::canonical_fp8(trace, &index, &places, &store, tier, stream)?;
            hip::group_row_factors(trace, &index, &mut table, stream)?;
            hip::order_mxfp4_banks(trace, &places, &store, tier, &pairings, &mut table, stream)?;
            hip::order_fp8b_planes(
                trace,
                &places,
                &store,
                tier,
                &mut table,
                &mut decoded,
                stream,
            )?;
        }
        #[cfg(feature = "cuda")]
        lay_tile_banks(trace, experts.as_ref(), &mut table, &mut decoded, stream)?;
        let (adapter_banks, adapter_zero, adapter_tables) = build_adapter_banks(trace, stream)?;
        Ok(Weights {
            store,
            table: WeightTable(
                table,
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                adapter_tables,
            ),
            banks: banks(trace, &places),
            adapter_banks,
            adapter_zero,
            experts,
            from_cache,
            decoded,
            landing: measured_landing,
            places,
        })
    }

    /// `kernel.gemm.fp8_o_down`: each grouped bf16 projection whose routes send
    /// group g to plane g (DeepSeek-V4's `wo_a`), read by it alone, requantized in
    /// place to fp8b128 (e4m3 codes, block exponents in tcgen05 atoms), exactly the
    /// checkpoint's values. Returns the planes it requantized.
    #[cfg(feature = "cuda")]
    pub fn requantize_grouped(
        &mut self,
        trace: &Trace,
        stream: *mut core::ffi::c_void,
    ) -> Result<u32> {
        use poem_ir::{Def, Linear, Operands, Operation};
        let weight = |id: poem_ir::ValueId| match trace.values.get(id.0 as usize).map(|v| &v.def) {
            Some(Def::Weight(at)) => Some(*at as usize),
            _ => None,
        };
        let readers = |id: poem_ir::ValueId| {
            let mut ins = Vec::new();
            trace
                .nodes
                .iter()
                .filter(|node| {
                    ins.clear();
                    node.op.inputs(&mut ins);
                    ins.contains(&id)
                })
                .count()
        };
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        let mut done = 0;
        for node in &trace.nodes {
            let Operation::Linear(Linear::MatmulGrouped {
                w, routes, groups, ..
            }) = &node.op
            else {
                continue;
            };
            let trivial = matches!(
                trace.values.get(routes.0 as usize).map(|v| &v.def),
                Some(Def::Op(at)) if matches!(
                    &trace.nodes[*at as usize].op,
                    Operation::Linear(Linear::GroupRoutes { groups: g, .. }) if g == groups
                )
            );
            let Some(at) = weight(*w) else { continue };
            let Some(Some(WeightRow::Dense(plane))) = self.table.0.get(at).copied() else {
                continue;
            };
            if self.table.1.contains_key(&at) {
                continue;
            }
            let (rows, k) = (plane.rows as usize, plane.width as usize);
            let n = rows / (*groups).max(1) as usize;
            if !trivial
                || plane.dtype != Dtype::Bf16
                || readers(*w) != 1
                || !rows.is_multiple_of(128)
                || !k.is_multiple_of(512)
                || !n.is_multiple_of(32)
            {
                continue;
            }
            let atom_bytes = crate::kernels_cuda::linear::gemm_sm100::atom_bytes(rows, k, 128);
            let staged = Buffer::zeroed(rows * k + atom_bytes)?;
            crate::kernels_cuda::linear::moe::quantize_fp8b128(
                &ctx,
                plane,
                staged.ptr(),
                staged.ptr() + (rows * k) as u64,
            )?;
            // The codes and atoms into the bf16's own slot, half of it.
            // SAFETY: both spans are live device memory of these lengths (the
            // slot `rows * k * 2` bytes), on the load's stream.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemcpyAsync",
                    cudarc::runtime::sys::cudaMemcpyAsync(
                        plane.ptr as usize as *mut core::ffi::c_void,
                        staged.ptr() as usize as *const core::ffi::c_void,
                        rows * k + atom_bytes,
                        cudarc::runtime::sys::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                        stream.cast(),
                    ),
                )?;
                crate::device::ctx::sync(stream)?;
            }
            drop(staged);
            self.table.1.insert(
                at,
                (
                    Tensor::new(plane.ptr, plane.rows, plane.width, Dtype::Fp8b128),
                    Tensor::new(
                        plane.ptr + (rows * k) as u64,
                        plane.rows,
                        plane.width / 128,
                        Dtype::U8,
                    ),
                ),
            );
            done += 1;
        }
        Ok(done)
    }

    /// `kernel.gemm.fp8_shadow`: each block-FP8 dense projection read at
    /// bf16 activations keeps a bf16 copy, widened once here, that a
    /// batch's rows read on cuBLAS. With `mixed` only the planes whose
    /// 128-row blocks carry other exponents (MiMo's 192-row heads), which
    /// no 128x128-block GEMM reads. Returns the planes it widened.
    #[cfg(feature = "cuda")]
    pub fn shadow_fp8_dense(
        &mut self,
        trace: &Trace,
        stream: *mut core::ffi::c_void,
        mixed: bool,
    ) -> Result<u32> {
        use poem_ir::{Def, Linear, Operation};
        let weight = |id: poem_ir::ValueId| match trace.values.get(id.0 as usize).map(|v| &v.def) {
            Some(Def::Weight(at)) => Some(*at as usize),
            _ => None,
        };
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        let mut done = 0;
        let mut budget = crate::device::free_bytes().unwrap_or(0) / 8;
        for node in &trace.nodes {
            let Operation::Linear(Linear::Matmul {
                w,
                scales: Some(scales),
                quant: Some(_),
                logits: false,
                ..
            }) = &node.op
            else {
                continue;
            };
            let (Some(at), Some(s_at)) = (weight(*w), weight(*scales)) else {
                continue;
            };
            if self.table.2.contains_key(&at) {
                continue;
            }
            let (Some(Some(WeightRow::Dense(codes))), Some(Some(WeightRow::Dense(atoms)))) = (
                self.table.0.get(at).copied(),
                self.table.0.get(s_at).copied(),
            ) else {
                continue;
            };
            if atoms.dtype != Dtype::U8 || atoms.width == 0 {
                continue;
            }
            let (n, k) = (codes.rows, codes.width);
            let gran = k.div_ceil(atoms.width);
            if mixed
                && (gran != 128
                    || crate::kernels_cuda::linear::gemm::cublas_lt_fp8::rows_share_blocks(
                        "linear.fp8_shadow",
                        atoms.ptr,
                        n,
                        k,
                    )?)
            {
                continue;
            }
            let bytes = u64::from(n) * u64::from(k) * 2;
            if bytes > budget {
                continue;
            }
            budget -= bytes;
            let buffer = Buffer::zeroed_on(stream, n as usize * k as usize * 2)?;
            // A plane the widen does not read (K not whole blocks) keeps no
            // copy: its rows stay on the W8A16 kernels.
            if crate::kernels_cuda::linear::w8a16::widen(
                &ctx,
                "linear.fp8_shadow",
                codes.ptr,
                atoms.ptr,
                gran,
                n,
                k,
                buffer.ptr(),
            )
            .is_err()
            {
                continue;
            }
            self.table
                .2
                .insert(at, Tensor::new(buffer.ptr(), n, k, Dtype::Bf16));
            self.decoded.push(buffer);
            done += 1;
        }
        crate::device::ctx::sync(stream)?;
        Ok(done)
    }

    /// `kernel.gemm.fp8_mx`: each block-FP8 dense projection's 128x128-block
    /// exponents spread over its 1x32 blocks once here, in tcgen05's atoms,
    /// that a batch's rows read on cuBLASLt's MXFP8 GEMM. Returns the planes.
    #[cfg(feature = "cuda")]
    pub fn spread_fp8_dense(
        &mut self,
        trace: &Trace,
        stream: *mut core::ffi::c_void,
    ) -> Result<u32> {
        use cudarc::runtime::sys::{cudaMemcpyAsync, cudaMemcpyKind};
        use poem_ir::{Def, Linear, Operation};
        let weight = |id: poem_ir::ValueId| match trace.values.get(id.0 as usize).map(|v| &v.def) {
            Some(Def::Weight(at)) => Some(*at as usize),
            _ => None,
        };
        let atom = |r: usize, c: usize, cols: usize| {
            (r / 128 * cols.div_ceil(4) + c / 4) * 512 + (r % 32) * 16 + (r / 32) % 4 * 4 + c % 4
        };
        let sync = || crate::device::ctx::sync(stream);
        let mut done = 0;
        for node in &trace.nodes {
            let Operation::Linear(Linear::Matmul {
                w,
                scales: Some(scales),
                quant: Some(_),
                logits: false,
                ..
            }) = &node.op
            else {
                continue;
            };
            let (Some(at), Some(s_at)) = (weight(*w), weight(*scales)) else {
                continue;
            };
            let (Some(Some(WeightRow::Dense(codes))), Some(Some(WeightRow::Dense(atoms)))) = (
                self.table.0.get(at).copied(),
                self.table.0.get(s_at).copied(),
            ) else {
                continue;
            };
            let (n, k) = (codes.rows as usize, codes.width as usize);
            if self.table.4.contains_key(&at)
                || atoms.dtype != Dtype::U8
                || atoms.width as usize * 128 != k
                || crate::device::alloc::is_host_pointer(atoms.ptr)
            {
                continue;
            }
            let mut from =
                vec![0u8; crate::kernels_cuda::linear::gemm_sm100::atom_bytes(n, k, 128)];
            let mut to = vec![0u8; crate::kernels_cuda::linear::gemm_sm100::atom_bytes(n, k, 32)];
            // SAFETY: `from` and the plane's atoms are both `from.len()` bytes.
            crate::device::ctx::check("cudaMemcpyAsync", unsafe {
                cudaMemcpyAsync(
                    from.as_mut_ptr().cast(),
                    atoms.ptr as usize as *const core::ffi::c_void,
                    from.len(),
                    cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    stream.cast(),
                )
            })?;
            sync()?;
            for r in 0..n {
                for c in 0..k / 32 {
                    to[atom(r, c, k / 32)] = from[atom(r, c / 4, k / 128)];
                }
            }
            let buffer = Buffer::zeroed_on(stream, to.len())?;
            // SAFETY: the buffer and `to` are both `to.len()` bytes.
            crate::device::ctx::check("cudaMemcpyAsync", unsafe {
                cudaMemcpyAsync(
                    buffer.ptr() as usize as *mut core::ffi::c_void,
                    to.as_ptr().cast(),
                    to.len(),
                    cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream.cast(),
                )
            })?;
            sync()?;
            self.table.4.insert(
                at,
                Tensor::new(buffer.ptr(), codes.rows, (k / 32) as u32, Dtype::U8),
            );
            self.decoded.push(buffer);
            done += 1;
        }
        Ok(done)
    }

    /// A bank's codes and scales on the device: `None` where both lie there
    /// already, else one buffer holding them staged from the host copy the
    /// weight cache or a tier keeps (codes, then scales).
    #[cfg(feature = "cuda")]
    fn staged_planes(
        &self,
        at: usize,
        codes: u64,
        code_bytes: usize,
        scales: u64,
        scale_bytes: usize,
        stream: *mut core::ffi::c_void,
    ) -> Result<Option<Buffer>> {
        let off = self
            .experts
            .as_ref()
            .is_some_and(|tier| tier.offloaded_at(at).is_some())
            || crate::device::alloc::is_host_pointer(codes)
            || crate::device::alloc::is_host_pointer(scales);
        if !off {
            return Ok(None);
        }
        let held = Buffer::zeroed_on(stream, code_bytes + scale_bytes)?;
        crate::device::copy_any(stream, held.ptr(), codes, code_bytes)?;
        crate::device::copy_any(stream, held.ptr() + code_bytes as u64, scales, scale_bytes)?;
        Ok(Some(held))
    }

    /// `kernel.moe.mxfp4_fp8_from`: each MXFP4 bank a W4A8 select
    /// reads keeps an fp8b128 copy, widened once here, that wide selects
    /// read on the FP8 MMA. Returns the banks it widened.
    #[cfg(feature = "cuda")]
    pub fn shadow_mxfp4_banks(
        &mut self,
        trace: &Trace,
        stream: *mut core::ffi::c_void,
    ) -> Result<u32> {
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        // Only banks whose selects quantize their rows to e4m3, in 1x128 blocks
        // (the copy's) or 1x32 (MXFP8, which the copy's selects read at 1x128).
        use poem_ir::{ActQuant, Def, Linear, Operation};
        let w128 = |op: &Linear| match op {
            Linear::IndexedMatmul {
                bank,
                quant: Some(ActQuant::E4m3 { gran: 32 | 128 }),
                ..
            } => Some(*bank),
            _ => None,
        };
        let mut at128 = std::collections::BTreeSet::new();
        for node in &trace.nodes {
            let ws: Vec<_> = match &node.op {
                Operation::Linear(op) => w128(op).into_iter().collect(),
                _ => continue,
            };
            for w in ws {
                if let Some(Def::Weight(at)) = trace.values.get(w.0 as usize).map(|v| &v.def) {
                    at128.insert(*at as usize);
                }
            }
        }
        let mut done = 0;
        for (at, gran) in act_quant_banks(trace) {
            if gran != 32 || trace.params[at].dtype != Dtype::Mxfp4 || !at128.contains(&at) {
                continue;
            }
            let Some(Some(WeightRow::Planes {
                codes,
                scales,
                atoms: false,
                lanes: false,
                ..
            })) = self.table.0.get(at).copied()
            else {
                continue;
            };
            // An MXFP4 plane is `[.., rows, blocks, 16]` bytes.
            let shape = &trace.params[at].shape;
            if shape.len() < 3 {
                continue;
            }
            let rows: u64 = shape[..shape.len() - 2].iter().product();
            let k = shape[shape.len() - 2] * 32;
            if rows == 0 || !rows.is_multiple_of(128) || !k.is_multiple_of(128) {
                continue;
            }
            let (r, kk) = (rows as usize, k as usize);
            // A bank the weight cache takes (or a tier holds) keeps the copy
            // all the same, widened from its host copy staged on the device:
            // its wide fires read the copy whether its experts are held or
            // streamed.
            let staged =
                self.staged_planes(at, codes.ptr, r * kk / 2, scales.ptr, r * kk / 32, stream)?;
            let (codes_at, scales_at) = staged.as_ref().map_or((codes.ptr, scales.ptr), |held| {
                (held.ptr(), held.ptr() + (r * kk / 2) as u64)
            });
            let to32 = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
            let atom_bytes = crate::kernels_cuda::linear::gemm_sm100::atom_bytes(r, kk, 128);
            let buffer = Buffer::zeroed_on(stream, r * kk + atom_bytes)?;
            let wide = Buffer::zeroed_on(stream, r * kk * 2)?;
            crate::kernels_cuda::linear::moe::mxfp4_to_fp8b128(
                &ctx,
                codes_at,
                scales_at,
                to32(rows),
                to32(k),
                wide.ptr(),
                buffer.ptr(),
                buffer.ptr() + (r * kk) as u64,
            )?;
            crate::device::ctx::sync(stream)?;
            drop(wide);
            drop(staged);
            self.table.3.insert(
                at,
                (
                    Tensor::new(buffer.ptr(), to32(rows), to32(k), Dtype::E4m3),
                    Tensor::new(
                        buffer.ptr() + (r * kk) as u64,
                        to32(rows),
                        to32(k / 128),
                        Dtype::U8,
                    ),
                ),
            );
            self.decoded.push(buffer);
            done += 1;
        }
        Ok(done)
    }

    /// `kernel.moe.mxfp4_bf16_from`: each resident MXFP4 bank a bf16-activation
    /// select reads keeps a bf16 copy, widened once here (each value exactly),
    /// that wide selects read on Hopper's wgmma GEMM. Returns the banks it widened.
    #[cfg(feature = "cuda")]
    pub fn copy_mxfp4_banks_bf16(
        &mut self,
        trace: &Trace,
        stream: *mut core::ffi::c_void,
        down_too: bool,
        keep_percent: u32,
    ) -> Result<u32> {
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        use poem_ir::{Def, Linear, Operation};
        // A bf16-activation select's bank, or one whose release quantizes its rows: Hopper has no
        // tcgen05 GEMM, and reads those against bf16 rows too (`select_a16`).
        let a16 = |op: &Linear| match op {
            Linear::IndexedMatmul { bank, .. } => Some(*bank),
            _ => None,
        };
        // A select whose product a GLU reads is a gate-up leg; the rest are
        // down legs, copied only where the profile says (`kernel.moe.mxfp4_bf16_down`).
        let glu_in: std::collections::BTreeSet<_> = (0..trace.nodes.len())
            .filter_map(|at| {
                poem_ir::decode_glu_prefix(&trace.nodes[at..], &trace.values)
                    .and_then(|(_, m)| m.packed)
            })
            .collect();
        let gate_up = |op: &Linear| match op {
            Linear::IndexedMatmul { y, .. } => down_too || glu_in.contains(y),
            _ => false,
        };
        let mut read = std::collections::BTreeSet::new();
        for node in &trace.nodes {
            let ws: Vec<_> = match &node.op {
                Operation::Linear(op) if gate_up(op) => a16(op).into_iter().collect(),
                _ => continue,
            };
            for w in ws {
                if let Some(Def::Weight(at)) = trace.values.get(w.0 as usize).map(|v| &v.def) {
                    read.insert(*at as usize);
                }
            }
        }
        // A bank's planes, rows and K where it takes a copy.
        let candidate = |at: usize| {
            if trace.params[at].dtype != Dtype::Mxfp4 || self.table.3.contains_key(&at) {
                return None;
            }
            let Some(Some(WeightRow::Planes {
                codes,
                scales,
                atoms: false,
                lanes: false,
                ..
            })) = self.table.0.get(at).copied()
            else {
                return None;
            };
            // An MXFP4 plane is `[experts, rows, blocks, 16]` bytes.
            let shape = &trace.params[at].shape;
            if shape.len() < 3 {
                return None;
            }
            let rows: u64 = shape[..shape.len() - 2].iter().product();
            let k = shape[shape.len() - 2] * 32;
            if rows == 0 || !k.is_multiple_of(64) {
                return None;
            }
            Some((at, codes, scales, rows, k))
        };
        let picked: Vec<_> = read.into_iter().filter_map(candidate).collect();
        // Every copy or none: they fit the free memory and leave
        // `kernel.moe.mxfp4_bf16_keep` percent of it to the cache rows, or the
        // banks stay MXFP4.
        let total: u64 = picked.iter().map(|&(_, _, _, rows, k)| rows * k * 2).sum();
        let free = crate::device::alloc::free_bytes();
        if free.is_some_and(|free| total > free)
            || (keep_percent > 0
                && free.is_none_or(|free| {
                    free - free.min(total) < free / 100 * u64::from(keep_percent)
                }))
        {
            return Ok(0);
        }
        let mut done = 0;
        for (at, codes, scales, rows, k) in picked {
            let to32 = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
            // A bank off the device widens from its host copy staged there.
            let (r, kk) = (rows as usize, k as usize);
            let staged =
                self.staged_planes(at, codes.ptr, r * kk / 2, scales.ptr, r * kk / 32, stream)?;
            let (codes_at, scales_at) = staged.as_ref().map_or((codes.ptr, scales.ptr), |held| {
                (held.ptr(), held.ptr() + (r * kk / 2) as u64)
            });
            let buffer = Buffer::zeroed_on(stream, (rows * k * 2) as usize)?;
            crate::kernels_cuda::linear::moe::mxfp4_to_bf16(
                &ctx,
                codes_at,
                scales_at,
                to32(rows),
                to32(k),
                buffer.ptr(),
            )?;
            crate::device::ctx::sync(stream)?;
            drop(staged);
            self.table.3.insert(
                at,
                (
                    Tensor::new(buffer.ptr(), codes.rows, to32(k), Dtype::Bf16),
                    Tensor::new(0, 0, 0, Dtype::U8),
                ),
            );
            self.decoded.push(buffer);
            done += 1;
        }
        Ok(done)
    }

    #[must_use]
    pub fn experts(&self) -> Option<&crate::experts::Tier> {
        self.experts.as_ref()
    }

    pub fn experts_mut(&mut self) -> Option<&mut crate::experts::Tier> {
        self.experts.as_mut()
    }

    #[must_use]
    pub fn all_resident(&self) -> bool {
        self.experts.is_none()
    }

    #[must_use]
    pub fn landing(&self) -> Option<profile::rates::Landing> {
        self.landing
    }

    #[must_use]
    pub fn from_cache(&self) -> bool {
        self.from_cache
    }

    pub fn digest(&self) -> Result<u64> {
        const CHUNK: usize = 8 << 20;
        let total = self.store.bytes() as u64;
        let mut chunk = vec![0u8; CHUNK.min(self.store.bytes().max(1))];
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut at = 0u64;
        while at < total {
            let want = usize::try_from(total - at)
                .unwrap_or(usize::MAX)
                .min(chunk.len());
            let slice = &mut chunk[..want];
            self.store.read(at, slice)?;
            for byte in slice.iter() {
                hash = (hash ^ u64::from(*byte)).wrapping_mul(0x1000_0000_01b3);
            }
            at += want as u64;
        }
        Ok(hash)
    }

    /// Writes adapter `id`'s planes into its slots, once `stream` (the
    /// stream the shell fires on) has drained: no fire airborne still reads
    /// a slot this rewrites.
    pub fn register_adapter(
        &mut self,
        stream: *mut core::ffi::c_void,
        id: u32,
        planes: &[AdapterPlane<'_>],
    ) -> Result<()> {
        if !self.adapter_banks.is_empty() {
            for plane in planes {
                let bank = self
                    .adapter_banks
                    .get(plane.bank)
                    .ok_or_else(|| Fault::Adapter {
                        bank: plane.bank.to_string(),
                        why: "is not an adapter bank this plan declares".to_string(),
                    })?;
                if id >= ADAPTER_IDS {
                    return Err(Fault::Adapter {
                        bank: plane.bank.to_string(),
                        why: format!(
                            "adapter pointer table seats {ADAPTER_IDS} active ids and this \
                             registration is id {id}"
                        ),
                    });
                }
                if plane.bytes.len() as u64 != bank.slot {
                    return Err(Fault::Adapter {
                        bank: plane.bank.to_string(),
                        why: format!(
                            "seats {} bytes per adapter and this plane carries {}",
                            bank.slot,
                            plane.bytes.len()
                        ),
                    });
                }
            }
            crate::device::ctx::sync(stream)?;
            for plane in planes {
                let bank = self.adapter_banks.get_mut(plane.bank).expect("checked");
                let slot_bytes = usize::try_from(bank.slot).unwrap_or(0).max(1);
                let buf = match bank.owned_slots.entry(id) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(v) => {
                        // Landed before the write below, as a bank's table is.
                        v.insert(Buffer::zeroed(slot_bytes)?)
                    }
                };
                buf.write(0, plane.bytes)?;
                let ptr = buf.ptr();
                bank.table_buf
                    .write(u64::from(id) * 8, &ptr.to_le_bytes())?;
            }
            return Ok(());
        }
        for plane in planes {
            let bank = self.banks.get(plane.bank).ok_or_else(|| Fault::Adapter {
                bank: plane.bank.to_string(),
                why: "is not a bank this plan declares; a bank is a weight the model \
                      text marked `registered`, and this plan marked none by that name"
                    .to_string(),
            })?;
            if id >= bank.adapters {
                return Err(Fault::Adapter {
                    bank: plane.bank.to_string(),
                    why: format!(
                        "seats {} adapters and this registration is id {id}; capacity is \
                         a shape the model text declared, so the fix is the model text \
                         and not a retry",
                        bank.adapters
                    ),
                });
            }
            if plane.bytes.len() as u64 != bank.slot {
                return Err(Fault::Adapter {
                    bank: plane.bank.to_string(),
                    why: format!(
                        "seats {} bytes per adapter and this plane carries {}; a plane \
                         is one whole slot, zero-padded by the caller past its own rank",
                        bank.slot,
                        plane.bytes.len()
                    ),
                });
            }
        }
        crate::device::ctx::sync(stream)?;
        for plane in planes {
            let bank = self.banks[plane.bank];
            let at = bank.offset + u64::from(id) * bank.slot;
            self.store
                .zero_span(at, usize::try_from(bank.slot).unwrap_or(0))?;
            self.store.write(at, plane.bytes)?;
        }
        Ok(())
    }

    /// Points adapter `id` in `bank_name`'s device pointer table at `device_ptr`
    /// (a `SlotRole::Adapter` pool slot address), or back at the zero plane when
    /// `None`.
    pub fn point_adapter(
        &mut self,
        bank_name: &str,
        id: u32,
        device_ptr: Option<u64>,
    ) -> Result<()> {
        if id >= ADAPTER_IDS {
            return Err(Fault::Adapter {
                bank: bank_name.to_string(),
                why: format!("adapter id {id} past table ceiling {ADAPTER_IDS}"),
            });
        }
        let zero_ptr = self.adapter_zero.as_ref().map_or(0, Buffer::ptr);
        let bank = self
            .adapter_banks
            .get_mut(bank_name)
            .ok_or_else(|| Fault::Adapter {
                bank: bank_name.to_string(),
                why: "is not an adapter bank this plan declares".to_string(),
            })?;
        let ptr = device_ptr.unwrap_or(zero_ptr);
        bank.table_buf
            .write(u64::from(id) * 8, &ptr.to_le_bytes())?;
        Ok(())
    }

    pub fn unreloadable(&self, trace: &Trace) -> Option<&'static str> {
        let table = &self.table;
        if self.experts.is_some() {
            return Some(
                "streams planes from a host copy (routed experts or embedding rows the \
                 weight cache takes)",
            );
        }
        if !self.decoded.is_empty()
            || !table.1.is_empty()
            || !table.2.is_empty()
            || !table.3.is_empty()
            || !table.4.is_empty()
        {
            return Some(
                "derives planes from the checkpoint's at load (decoded or requantized copies)",
            );
        }
        let laid = table.0.iter().any(|row| {
            !matches!(
                row,
                None | Some(WeightRow::Dense(_))
                    | Some(WeightRow::Planes {
                        atoms: false,
                        lanes: false,
                        ..
                    })
            )
        });
        if laid {
            return Some("lays quantized scales in its products' own order at load");
        }
        if cfg!(feature = "rocm")
            && trace
                .params
                .iter()
                .any(|param| true && !matches!(param.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32))
        {
            return Some("serves quantized planes, which the HIP build reorders at load");
        }
        None
    }

    pub fn reload(
        &mut self,
        trace: &Trace,
        contract: &ModelContract,
        path: &Path,
        target: StorageTarget,
        stream: *mut core::ffi::c_void,
        torn: &mut bool,
    ) -> Result<(u32, u64)> {
        if let Some(why) = self.unreloadable(trace) {
            return Err(Fault::Load(LoadError::Unsupported(format!(
                "this load {why}, which a reload does not redo: restart the server on the \
                 new checkpoint instead"
            ))));
        }
        let held: Vec<Option<Held<'_>>> = trace
            .params
            .iter()
            .zip(&self.places)
            .map(|(param, place)| {
                (place.reserved > 0).then_some(Held {
                    name: &param.name,
                    shape: &param.shape,
                    bytes: place.bytes,
                })
            })
            .collect();
        // Walked as the load walks its checkpoint: each plane written over
        // its held one as it lands, no host image of the whole.
        let overwrite = Overwrite::streaming(path, contract, target, &held)?;
        let (store, places) = (&mut self.store, &self.places);
        *torn = true;
        let written = overwrite.run(None, |at, plane| {
            store
                .write(places[at].offset, plane)
                .map_err(|fault| LoadError::Internal(fault.to_string()))
        })?;
        #[cfg(feature = "cuda")]
        share_input_scales(trace, &self.table.0, stream)?;
        #[cfg(not(feature = "cuda"))]
        let _ = stream;
        *torn = false;
        Ok(written)
    }

    #[must_use]
    pub fn banks(&self) -> Vec<(&str, u32, u64)> {
        if !self.adapter_banks.is_empty() {
            return self
                .adapter_banks
                .iter()
                .map(|(name, bank)| (name.as_str(), ADAPTER_IDS, bank.slot))
                .collect();
        }
        self.banks
            .iter()
            .map(|(name, bank)| (name.as_str(), bank.adapters, bank.slot))
            .collect()
    }

    #[must_use]
    pub fn seats(&self) -> Vec<BankSeat> {
        if !self.adapter_banks.is_empty() {
            return self
                .adapter_banks
                .iter()
                .map(|(name, bank)| BankSeat {
                    name: name.clone(),
                    adapters: ADAPTER_IDS,
                    slot: bank.slot,
                    rows: bank.rows,
                    cols: bank.cols,
                    elem: bank.elem,
                })
                .collect();
        }
        self.banks
            .iter()
            .map(|(name, bank)| BankSeat {
                name: name.clone(),
                adapters: bank.adapters,
                slot: bank.slot,
                rows: bank.rows,
                cols: bank.cols,
                elem: bank.elem,
            })
            .collect()
    }

    #[must_use]
    pub fn adapter_seats(&self) -> u32 {
        if !self.adapter_banks.is_empty() {
            return ADAPTER_IDS;
        }
        self.banks
            .values()
            .map(|bank| bank.adapters)
            .min()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn table(&self) -> &WeightTable {
        &self.table
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.store.bytes() as u64 + self.decoded.iter().map(|b| b.bytes() as u64).sum::<u64>()
    }
}

fn address(
    tier: Option<&crate::experts::Tier>,
    store: &Buffer,
    offset: u64,
    param: usize,
) -> Result<u64> {
    match tier.and_then(|tier| tier.offloaded_at(param)) {
        Some(elsewhere) => Ok(elsewhere),
        None => store.at(offset),
    }
}

fn packed(
    tier: Option<&crate::experts::Tier>,
    store: &Buffer,
    places: &[Place],
    param: usize,
) -> Result<Tensor> {
    let place = places[param];
    let width = match place.dtype {
        Dtype::Mxfp4 => place.width,
        Dtype::U4g64 | Dtype::U4g32 | Dtype::I4g32 | Dtype::U4g64tiled | Dtype::Nvfp4 => {
            place.width.div_ceil(2)
        }
        Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => place.width.div_ceil(4),
        Dtype::U8g64 | Dtype::I8g32 | Dtype::E4m3tensor => place.width,
        other => poem_compiler::arena::elem_bytes(other)
            .and_then(|element| u32::try_from(element).ok())
            .map(|element| place.width.saturating_mul(element))
            .ok_or_else(|| Fault::Param {
                name: format!("param {param}"),
                why: "is a packed plane in a storage element that has no element size",
            })?,
    };
    // NVFP4, per-tensor e4m3 and offset-binary codes keep their dtype, which
    // is how a reader tells their scales from an affine bank's factor pair.
    let marked = match place.dtype {
        Dtype::Nvfp4 | Dtype::E4m3tensor | Dtype::I4g32 | Dtype::I8g32 => place.dtype,
        _ => Dtype::U8,
    };
    Ok(Tensor::new(
        address(tier, store, place.offset, param)?,
        place.rows,
        width,
        marked,
    ))
}

/// Whether the load restores its device store from `serving`'s own planes.
/// A serving artifact lays out every expert: a rank holding some of a
/// bank's slots reads its own from the checkpoint. It restores the store
/// only where it holds each param placed there as served; a canonical
/// artifact's joined or re-encoded weights land.
fn restorable(
    tp_size: u32,
    trace: &Trace,
    serving: Option<&crate::checkpoint_serving::Serving>,
    host_layout: &[(u64, u64, u64, u64)],
    places: &[Place],
) -> bool {
    let placed: Vec<usize> = places
        .iter()
        .enumerate()
        .filter(|(param, place)| place.reserved > 0 && trace.params.get(*param).is_some())
        .map(|(param, _)| param)
        .collect();
    let bytes: Vec<u64> = places.iter().map(|place| place.bytes).collect();
    tp_size == 1
        && trace.params.iter().all(|param| param.experts.is_none())
        && serving.is_some_and(|serving| {
            serving.covers(host_layout).is_ok() && serving.holds(&placed, &bytes)
        })
}

#[derive(Debug, Clone, Copy)]
struct Place {
    offset: u64,
    bytes: u64,
    reserved: u64,
    rows: u32,
    width: u32,
    dtype: Dtype,
}

fn places(trace: &Trace, plan: &crate::experts::Plan) -> Result<Vec<Place>> {
    let bytes = plane_bytes(trace)?;
    let mut out = Vec::with_capacity(trace.params.len());
    let mut at = 0u64;
    for (index, param) in trace.params.iter().enumerate() {
        let (rows, width) = rectangle(&param.shape);
        let plane = bytes[index];
        let held = if plan.streamed_whole(index) { 0 } else { plane };
        out.push(Place {
            offset: at,
            bytes: plane,
            reserved: held.next_multiple_of(ALIGN),
            rows: u32::try_from(rows).unwrap_or(u32::MAX),
            width: u32::try_from(width).unwrap_or(u32::MAX),
            dtype: param.dtype,
        });
        at += held.next_multiple_of(ALIGN);
    }
    Ok(out)
}

fn rectangle(shape: &[u64]) -> (u64, u64) {
    match shape.split_first() {
        Some((rows, rest)) => (*rows, rest.iter().product()),
        None => (1, 1),
    }
}

struct Landing<'a> {
    store: &'a mut Buffer,
    ring: Option<crate::landing_ring::Ring>,
    experts: Option<&'a crate::experts::Tier>,
    plan: &'a crate::experts::Plan,
    places: &'a [Place],
    index: &'a BTreeMap<&'a str, usize>,
    landed: Vec<bool>,
}

impl TensorSink for Landing<'_> {
    fn publish(&mut self, name: &str, bytes: &[u8]) -> std::result::Result<(), LoadError> {
        let at = *self.index.get(name).ok_or_else(|| {
            LoadError::Contract(format!(
                "the load contract publishes `{name}`, which this plan does not \
                 name — the two were not written from each other"
            ))
        })?;
        let place = self.places[at];
        if bytes.len() as u64 != place.bytes {
            return Err(LoadError::Contract(format!(
                "`{name}` lands {} bytes and the plan declares {} — a plane read \
                 at the wrong width is a model that computes",
                bytes.len(),
                place.bytes
            )));
        }
        let streamed = self.plan.pinned(at);
        match self.experts.filter(|_| streamed) {
            Some(tier) => {
                let host_at = tier.host_offset(at).ok_or_else(|| {
                    LoadError::Internal(format!(
                        "`{name}` is a streamed routed bank the tier did not seat"
                    ))
                })?;
                if !tier
                    .host()
                    .write(usize::try_from(host_at).unwrap_or(usize::MAX), bytes)
                {
                    return Err(LoadError::Internal(format!(
                        "`{name}` does not fit the pinned tier at offset {host_at}"
                    )));
                }
            }
            None => {
                let fits = place
                    .offset
                    .checked_add(bytes.len() as u64)
                    .is_some_and(|end| end <= self.store.bytes() as u64);
                match self.ring.as_mut().filter(|_| fits) {
                    Some(ring) => ring.send(self.store.ptr() + place.offset, bytes),
                    None => self.store.write(place.offset, bytes),
                }
                .map_err(|fault| LoadError::Internal(fault.to_string()))?;
            }
        }
        self.landed[at] = true;
        Ok(())
    }
}

/// The banks a low-precision product reads, and the K a scale of each covers:
/// their scales are read only by that product, which takes them in atoms. An
/// FP8 bank whose select quantizes no activation (W8A16) is one: its select
/// reads its exponents in atoms too.
#[cfg(feature = "cuda")]
fn act_quant_banks(trace: &Trace) -> BTreeMap<usize, u32> {
    use poem_ir::{Def, Linear, Operation};
    // The weight, and whether its product quantizes its activations.
    let lowp = |op: &Linear| match op {
        Linear::Matmul {
            w,
            quant: Some(_),
            logits: false,
            ..
        }
        | Linear::IndexedMatmul {
            bank: w,
            bias: None,
            quantized: true,
            quant: Some(_),
            ..
        } => Some((*w, true)),
        Linear::IndexedMatmul {
            bank: w,
            bias: None,
            quantized: true,
            quant: None,
            ..
        } => Some((*w, false)),
        _ => None,
    };
    let mut banks = BTreeMap::new();
    for node in &trace.nodes {
        let ws: Vec<_> = match &node.op {
            Operation::Linear(op) => lowp(op).into_iter().collect(),
            _ => continue,
        };
        for (w, acted) in ws {
            let Some(Def::Weight(at)) = trace.values.get(w.0 as usize).map(|v| &v.def) else {
                continue;
            };
            let at = *at as usize;
            let gran = match trace.params[at].dtype {
                Dtype::E4m3 if !acted => fp8_bank_gran(trace, at),
                _ if !acted => continue,
                Dtype::Nvfp4 => 16,
                Dtype::Mxfp4 => 32,
                Dtype::E4m3 | Dtype::E4m3tile128 => fp8_bank_gran(trace, at),
                Dtype::E4m3g128 => 128,
                _ => continue,
            };
            banks.insert(at, gran);
        }
    }
    banks
}

/// The K one scale of the block-FP8 bank `at` covers: 32 where its scales
/// are e8m0 exponents (an MXFP8 bank, one a 1x32 block of each row), else
/// 128 (a release's f32 factors, one a 128x128 block).
#[cfg(feature = "cuda")]
fn fp8_bank_gran(trace: &Trace, at: usize) -> u32 {
    let scales = poem::scales_name(&trace.params[at].name);
    let mx = trace
        .params
        .iter()
        .any(|p| p.name == scales && p.dtype == Dtype::E8m0);
    if mx { 32 } else { 128 }
}

/// Each NVFP4 activation-quantizing bank's input scales set to their largest,
/// in place, once: its activations quantize under one global, as vLLM's
/// ModelOpt NVFP4 MoE takes the experts' largest input scale (each
/// expert's product scale reading the same). A token's routes then quantize
/// alike.
#[cfg(feature = "cuda")]
fn share_input_scales(
    trace: &Trace,
    table: &[Option<WeightRow>],
    stream: *mut core::ffi::c_void,
) -> Result<()> {
    use poem_ir::{ActQuant, Def, Linear, Operation};
    let scales_of = |op: &Linear| match op {
        Linear::IndexedMatmul {
            quant: Some(ActQuant::Nvfp4),
            input_scales: Some(s),
            bias: None,
            quantized: true,
            ..
        } => Some(*s),
        _ => None,
    };
    let mut planes = std::collections::BTreeSet::new();
    for node in &trace.nodes {
        let ss: Vec<_> = match &node.op {
            Operation::Linear(op) => scales_of(op).into_iter().collect(),
            _ => continue,
        };
        for v in ss {
            if let Some(Def::Weight(at)) = trace.values.get(v.0 as usize).map(|v| &v.def) {
                planes.insert(*at as usize);
            }
        }
    }
    for at in planes {
        let Some(Some(WeightRow::Dense(t))) = table.get(at) else {
            continue;
        };
        let n = (u64::from(t.rows) * u64::from(t.width)) as usize;
        if t.dtype != Dtype::F32 || n < 2 {
            continue;
        }
        let mut host = vec![0f32; n];
        crate::device::ctx::sync(stream)?;
        crate::device::copy_any(stream, host.as_mut_ptr() as u64, t.ptr, n * 4)?;
        crate::device::ctx::sync(stream)?;
        let max = host.iter().copied().fold(0f32, f32::max);
        host.fill(max);
        crate::device::copy_any(stream, t.ptr, host.as_ptr() as u64, n * 4)?;
        crate::device::ctx::sync(stream)?;
    }
    Ok(())
}

/// Each low-precision bank's scales laid into the tcgen05 GEMM's atoms in place,
/// once, where the bank is resident and tiles whole atoms. Any other keeps its
/// row-major scales, and its product refuses it.
#[cfg(feature = "cuda")]
fn lay_atoms(
    trace: &Trace,
    table: &mut [Option<WeightRow>],
    stream: *mut core::ffi::c_void,
) -> Result<()> {
    let banks = act_quant_banks(trace);
    // Where there are no tcgen05 GEMMs its products read bf16 activations
    // (W4A16, W8A16), and its 4-bit banks keep their row-major scales for
    // the selects that read them so.
    if !crate::kernels_cuda::linear::gemm_sm100::supported() {
        return Ok(());
    }
    let mut temp: Option<Buffer> = None;
    for (at, gran) in banks {
        let Some(Some(WeightRow::Planes { scales, atoms, .. })) = table.get_mut(at) else {
            continue;
        };
        // An MXFP4 plane is `[.., rows, blocks, 16]` bytes, an NVFP4 one its
        // logical `[.., rows, k]`.
        if matches!(
            trace.params[at].dtype,
            Dtype::E4m3 | Dtype::E4m3tile128 | Dtype::E4m3g128
        ) {
            continue;
        }
        let shape = &trace.params[at].shape;
        let (rows, cols): (u64, u64) = match trace.params[at].dtype {
            Dtype::Mxfp4 if shape.len() >= 2 => (
                shape[..shape.len() - 2].iter().product(),
                shape[shape.len() - 2],
            ),
            _ => {
                let (&k, lead) = shape.split_last().unwrap_or((&0, &[]));
                (lead.iter().product(), k / u64::from(gran))
            }
        };
        if rows == 0 || cols == 0 {
            continue;
        }
        if crate::device::alloc::is_host_pointer(scales.ptr)
            || !rows.is_multiple_of(128)
            || !cols.is_multiple_of(4)
        {
            continue;
        }
        let bytes = usize::try_from(rows * cols).unwrap_or(usize::MAX);
        if temp.as_ref().is_none_or(|t| t.bytes() < bytes) {
            if temp.is_some() {
                crate::device::ctx::sync(stream)?;
            }
            temp = Some(Buffer::zeroed(bytes)?);
        }
        let held = temp.as_ref().map_or(0, Buffer::ptr);
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        crate::kernels_cuda::linear::act_quant::scales_to_atoms(
            &ctx,
            "linear.act_quant",
            scales.ptr,
            held,
            u32::try_from(rows).unwrap_or(u32::MAX),
            u32::try_from(cols).unwrap_or(u32::MAX),
            1,
        )?;
        crate::device::copy_any(stream, scales.ptr, held, bytes)?;
        *atoms = true;
    }
    if temp.is_some() {
        crate::device::ctx::sync(stream)?;
    }
    Ok(())
}

/// A plane whose scales the load lays in atoms (`lay_tile_banks`): a
/// released block-FP8 plane's f32 factors (one a 128x128 block, or a 128
/// along each row) requantized to ue8m0 exponents with its codes, or an
/// MXFP8 plane's e8m0 exponents (one a 1x32 block of each row) as they are,
/// spread a weight row an atom row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Laid {
    /// The codes' param.
    pub codes: usize,
    /// The scales' param, whose laid bytes are its atoms.
    pub scales: usize,
    /// The weight rows a factor covers (128 or 1); 0, exponents laid as
    /// they are (MXFP8).
    pub per: u64,
    /// The K a scale covers (128 or 32).
    pub gran: u64,
    /// Rows a lead index holds (an expert's, for a routed bank), and K.
    pub rows: u64,
    pub k: u64,
    /// Lead indices (a routed bank's experts; 1 for a projection).
    pub leads: u64,
}

impl Laid {
    /// The scales a row's K has.
    #[must_use]
    pub fn blocks_k(&self) -> u64 {
        self.k.div_ceil(self.gran)
    }

    /// The atoms of `rows` weight rows (`gemm_sm100::atom_bytes`: a 128-row
    /// block's four scale columns 512 bytes).
    #[must_use]
    pub fn atom_bytes(&self, rows: u64) -> u64 {
        rows.div_ceil(128) * self.blocks_k().div_ceil(4) * 512
    }

    /// The bytes the exponents `leads` leads' factors are rounded to take
    /// before they are spread into atoms; none for one stored in exponents.
    #[cfg(feature = "cuda")]
    fn exponent_bytes(&self, leads: u64) -> u64 {
        match self.per {
            0 => 0,
            per => leads * self.rows.div_ceil(per) * self.blocks_k(),
        }
    }
}

/// Every plane of `trace` whose scales the load lays in atoms.
#[cfg(feature = "cuda")]
pub(crate) fn laid_planes(trace: &Trace) -> Vec<Laid> {
    let mut out = Vec::new();
    for (at, gran) in act_quant_banks(trace) {
        let param = &trace.params[at];
        if !matches!(
            param.dtype,
            Dtype::E4m3 | Dtype::E4m3tile128 | Dtype::E4m3g128
        ) {
            continue;
        }
        let (rows, k, leads) = match *param.shape.as_slice() {
            [n, k] => (n, k, 1),
            [e, n, k] => (n, k, e),
            _ => continue,
        };
        // The selects step K a 64 at a time.
        if rows == 0 || k == 0 || !k.is_multiple_of(64) {
            continue;
        }
        let name = poem::scales_name(&param.name);
        let Some(scales) = trace.params.iter().position(|p| p.name == name) else {
            continue;
        };
        // An f32 factor covers a block of rows, or a row of its own.
        let per = match trace.params[scales].shape[..] {
            _ if gran == 32 => 0,
            [.., held, _] if held == rows => 1,
            _ => 128,
        };
        out.push(Laid {
            codes: at,
            scales,
            per,
            gran: u64::from(gran),
            rows,
            k,
            leads,
        });
    }
    out
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn laid_planes(_: &Trace) -> Vec<Laid> {
    Vec::new()
}

/// [`plane_bytes`], each laid plane's scales at their atoms' bytes: what a
/// host copy and a slot of it hold.
pub(crate) fn laid_bytes(trace: &Trace) -> Result<Vec<u64>> {
    let mut bytes = plane_bytes(trace)?;
    for laid in laid_planes(trace) {
        bytes[laid.scales] = laid.leads * laid.atom_bytes(laid.rows);
    }
    Ok(bytes)
}

/// `trace` with each laid plane's scales restated as their atoms' bytes
/// (`u8`, `[leads, bytes a lead]`): the trace a cache's recipe lays slots by.
pub(crate) fn laid_view(trace: &Trace) -> std::borrow::Cow<'_, Trace> {
    let laid = laid_planes(trace);
    if laid.is_empty() {
        return std::borrow::Cow::Borrowed(trace);
    }
    let mut view = trace.clone();
    for laid in laid {
        let param = &mut view.params[laid.scales];
        param.dtype = Dtype::U8;
        // A lead's atoms as its 128-row blocks, each a block's atoms: the
        // rows a TMA map of them indexes (`poem_compiler::chunk::tma_rows`).
        param.shape = if laid.leads > 1 || trace.params[laid.scales].shape.len() > 2 {
            let blocks = laid.rows.div_ceil(128).max(1);
            vec![laid.leads, blocks, laid.atom_bytes(laid.rows) / blocks]
        } else {
            vec![laid.atom_bytes(laid.rows)]
        };
    }
    std::borrow::Cow::Owned(view)
}

/// Lays `leads` leads of `laid` in place on the device: `codes` requantized
/// under `factors` (a block-FP8 plane) and the exponents spread into
/// `atoms`, or (MXFP8) `factors`' exponents spread as they are. A lead's
/// blocks count from its own first row, the last holding what is left of
/// them, and its atoms are whole blocks of its own. `exps` is scratch of
/// [`Laid::exponent_bytes`], free once the launches this makes are done.
#[cfg(feature = "cuda")]
fn lay_rows(
    ctx: &crate::kernels_cuda::Ctx,
    laid: &Laid,
    codes: u64,
    factors: u64,
    atoms: u64,
    leads: u64,
    exps: u64,
) -> Result<()> {
    let to32 = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    // Leads of whole blocks lie one after another as one plane of them.
    let (runs, rows) = if laid.rows.is_multiple_of(128) {
        (1, leads * laid.rows)
    } else {
        (leads, laid.rows)
    };
    let blocks_k = laid.blocks_k();
    let atom_bytes = laid.atom_bytes(rows);
    if laid.per == 0 {
        for run in 0..runs {
            crate::kernels_cuda::linear::act_quant::scales_to_atoms(
                ctx,
                "linear.act_quant",
                factors + run * rows * blocks_k,
                atoms + run * atom_bytes,
                to32(rows),
                to32(blocks_k),
                1,
            )?;
        }
        return Ok(());
    }
    let scales = rows.div_ceil(laid.per) * blocks_k;
    for run in 0..runs {
        let exps = exps + run * scales;
        crate::kernels_cuda::linear::act_quant::fp8_tile_requant(
            ctx,
            "linear.act_quant",
            codes + run * rows * laid.k,
            // (f32 factors)
            factors + run * scales * 4,
            exps,
            to32(rows),
            to32(laid.k),
            to32(laid.per),
        )?;
        crate::kernels_cuda::linear::act_quant::scales_to_atoms(
            ctx,
            "linear.act_quant",
            exps,
            atoms + run * atom_bytes,
            to32(rows),
            to32(blocks_k),
            to32(laid.per),
        )?;
    }
    Ok(())
}

/// Each expert of `experts` laid where it lies on the device
/// ([`lay_rows`]): its bank, its codes, its factors as the file holds them,
/// and where its atoms go.
#[cfg(feature = "cuda")]
pub(crate) fn lay_experts(
    stream: *mut core::ffi::c_void,
    experts: &[(Laid, u64, u64, u64)],
) -> Result<()> {
    let most = experts
        .iter()
        .map(|(laid, ..)| laid.exponent_bytes(1))
        .max();
    let Some(most) = most else {
        return Ok(());
    };
    // One scratch serves them all: the stream runs them in turn.
    let exps = Buffer::zeroed(usize::try_from(most.max(1)).unwrap_or(usize::MAX))?;
    // SAFETY: `stream` is the caller's live stream.
    let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
    for (laid, codes, factors, atoms) in experts {
        lay_rows(&ctx, laid, *codes, *factors, *atoms, 1, exps.ptr())?;
    }
    // The scratch is freed past here.
    crate::device::ctx::sync(stream)?;
    Ok(())
}

/// The bank `laid` laid in a host copy, a few leads at a time staged on the
/// device: its codes in place at `codes`, its atoms at `atoms`, its
/// `factor_bytes` of factors read first from `factors`, which may lie where
/// the atoms go.
#[cfg(feature = "cuda")]
pub(crate) fn lay_copy(
    stream: *mut core::ffi::c_void,
    laid: &Laid,
    codes: u64,
    factors: u64,
    factor_bytes: u64,
    atoms: u64,
) -> Result<()> {
    // The codes a staged pass lays at most.
    const STAGED: u64 = 256 << 20;
    let size = |bytes: u64| usize::try_from(bytes).unwrap_or(usize::MAX);
    // SAFETY: `stream` is the caller's live stream.
    let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
    let staged_factors = Buffer::zeroed(size(factor_bytes))?;
    crate::device::copy_any(stream, staged_factors.ptr(), factors, size(factor_bytes))?;
    let lead_codes = laid.rows * laid.k;
    let lead_factors = factor_bytes / laid.leads;
    let lead_atoms = laid.atom_bytes(laid.rows);
    let step = (STAGED / lead_codes.max(1)).clamp(1, laid.leads);
    let staged_codes = Buffer::zeroed(size(step * lead_codes))?;
    let staged_atoms = Buffer::zeroed(size(step * lead_atoms))?;
    let exps = Buffer::zeroed(size(laid.exponent_bytes(step).max(1)))?;
    let mut first = 0;
    while first < laid.leads {
        let count = step.min(laid.leads - first);
        let codes_at = codes + first * lead_codes;
        let code_bytes = size(count * lead_codes);
        crate::device::copy_any(stream, staged_codes.ptr(), codes_at, code_bytes)?;
        lay_rows(
            &ctx,
            laid,
            staged_codes.ptr(),
            staged_factors.ptr() + first * lead_factors,
            staged_atoms.ptr(),
            count,
            exps.ptr(),
        )?;
        crate::device::copy_any(stream, codes_at, staged_codes.ptr(), code_bytes)?;
        crate::device::copy_any(
            stream,
            atoms + first * lead_atoms,
            staged_atoms.ptr(),
            size(count * lead_atoms),
        )?;
        crate::device::ctx::sync(stream)?;
        first += count;
    }
    Ok(())
}

/// Each laid plane's scales in atoms (as vLLM's DeepGEMM path on Blackwell
/// requantizes a released 128x128-block FP8 bank), bound in the scales'
/// place as raw `u8` scales. A plane on the device lays into a buffer of
/// its own; one a host copy holds (a bank the weight cache takes) lays in
/// place, a few leads at a time staged on the device, its atoms where its
/// scales lay (the copy is sized for them, [`laid_bytes`]). One left in the
/// serving file is laid in its slots once they are filled
/// (`store::Pools::weight_residency`), and only bound here.
#[cfg(feature = "cuda")]
fn lay_tile_banks(
    trace: &Trace,
    tier: Option<&crate::experts::Tier>,
    table: &mut [Option<WeightRow>],
    held: &mut Vec<Buffer>,
    stream: *mut core::ffi::c_void,
) -> Result<()> {
    // SAFETY: `stream` is the load's stream, live for the load.
    let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
    let to32 = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    for laid in laid_planes(trace) {
        let Some(Some(WeightRow::Planes {
            codes,
            scales,
            atoms,
            ..
        })) = table.get_mut(laid.codes)
        else {
            continue;
        };
        if *atoms {
            continue;
        }
        let rows = laid.leads * laid.rows;
        let width = to32(laid.blocks_k());
        let host = crate::device::alloc::is_host_pointer(codes.ptr)
            || crate::device::alloc::is_host_pointer(scales.ptr);
        if tier.is_some_and(|tier| tier.filed(laid.codes)) {
            *scales = Tensor::new(scales.ptr, to32(rows), width, Dtype::U8);
        } else if !host {
            let atom_bytes = laid.leads * laid.atom_bytes(laid.rows);
            let buffer = Buffer::zeroed(usize::try_from(atom_bytes).unwrap_or(usize::MAX))?;
            let exponents = laid.exponent_bytes(laid.leads).max(1);
            let exps = Buffer::zeroed(usize::try_from(exponents).unwrap_or(usize::MAX))?;
            lay_rows(
                &ctx,
                &laid,
                codes.ptr,
                scales.ptr,
                buffer.ptr(),
                laid.leads,
                exps.ptr(),
            )?;
            crate::device::ctx::sync(stream)?;
            *scales = Tensor::new(buffer.ptr(), to32(rows), width, Dtype::U8);
            held.push(buffer);
        } else {
            // (its atoms overwrite the factors)
            let factor_bytes = plane_bytes(trace)?[laid.scales];
            lay_copy(
                stream,
                &laid,
                codes.ptr,
                scales.ptr,
                factor_bytes,
                scales.ptr,
            )?;
            *scales = Tensor::new(scales.ptr, to32(rows), width, Dtype::U8);
        }
        *codes = Tensor::new(codes.ptr, codes.rows, codes.width, Dtype::E4m3);
        *atoms = true;
    }
    Ok(())
}

/// The block an `[n, k]` projection's scale plane `shape` scales, its K
/// and the rows a scale covers: one a 128x128 block, a 32x32 block, (f32
/// factors, `e4m3g128`) a 128 along each row, or (e8m0, `mxfp8`) a 32
/// along each row.
#[cfg(feature = "cuda")]
fn fp8_block_of(n: u64, k: u64, shape: &[u64], factors: bool) -> Option<(u64, u64)> {
    [128, 32]
        .into_iter()
        .find(|&b| shape == [n.div_ceil(b), k.div_ceil(b)])
        .map(|b| (b, b))
        .or((factors && shape == [n, k.div_ceil(128)]).then_some((128, 1)))
        .or((!factors && shape == [n, k.div_ceil(32)]).then_some((32, 1)))
}

/// Each block-FP8 projection's block exponents spread into tcgen05 atoms, a row a
/// weight row, in their own buffer bound in the plane's place as raw `u8` scales.
#[cfg(feature = "cuda")]
fn lay_block_atoms(
    trace: &Trace,
    table: &mut [Option<WeightRow>],
    held: &mut Vec<Buffer>,
    stream: *mut core::ffi::c_void,
) -> Result<()> {
    use poem_ir::{Def, Linear, Operation};
    let weight = |id: poem_ir::ValueId| match trace.values.get(id.0 as usize).map(|v| &v.def) {
        Some(Def::Weight(at)) => Some(*at as usize),
        _ => None,
    };
    for node in &trace.nodes {
        let Operation::Linear(Linear::Matmul {
            w,
            scales: Some(scales),
            quant: Some(_),
            logits: false,
            ..
        }) = &node.op
        else {
            continue;
        };
        let (Some(codes), Some(at)) = (weight(*w), weight(*scales)) else {
            continue;
        };
        let Some(Some(WeightRow::Dense(plane))) = table.get(at).copied() else {
            continue;
        };
        if plane.dtype == Dtype::U8 {
            continue;
        }
        let [n, k] = trace.params[codes].shape[..] else {
            continue;
        };
        // The block the exponents scale: 128x128 (V4's fp8b128), 32x32
        // (V4.1's fp8b32) or 1x32 (mxfp8), read off the exponent plane's own
        // shape.
        let factors = trace.params[at].dtype == Dtype::F32;
        let Some((block, per)) = fp8_block_of(n, k, &trace.params[at].shape, factors) else {
            continue;
        };
        let (rows, cols) = (n, k.div_ceil(block));
        let bytes = crate::kernels_cuda::linear::gemm_sm100::atom_bytes(
            rows as usize,
            k as usize,
            block as usize,
        );
        let atoms = Buffer::zeroed(bytes)?;
        // SAFETY: `stream` is the load's stream, live for the load.
        let ctx = unsafe { crate::kernels_cuda::Ctx::on(stream.cast()) };
        // A block-FP8 release's f32 factors (not DeepSeek's e8m0
        // exponents): requantized to their ue8m0 ceilings first, the codes
        // re-rounded under them, as vLLM's DeepGEMM path does on Blackwell.
        let mut exps: Option<Buffer> = None;
        if factors {
            let Some(Some(WeightRow::Dense(c))) = table.get(codes).copied() else {
                continue;
            };
            if block != 128 {
                continue;
            }
            let held_exps =
                Buffer::zeroed(usize::try_from(rows.div_ceil(per) * cols).unwrap_or(usize::MAX))?;
            crate::kernels_cuda::linear::act_quant::fp8_tile_requant(
                &ctx,
                "linear.act_quant",
                c.ptr,
                plane.ptr,
                held_exps.ptr(),
                u32::try_from(rows).unwrap_or(u32::MAX),
                u32::try_from(k).unwrap_or(u32::MAX),
                u32::try_from(per).unwrap_or(u32::MAX),
            )?;
            exps = Some(held_exps);
        }
        crate::kernels_cuda::linear::act_quant::scales_to_atoms(
            &ctx,
            "linear.act_quant",
            exps.as_ref().map_or(plane.ptr, Buffer::ptr),
            atoms.ptr(),
            u32::try_from(rows).unwrap_or(u32::MAX),
            u32::try_from(cols).unwrap_or(u32::MAX),
            u32::try_from(per).unwrap_or(u32::MAX),
        )?;
        table[at] = Some(WeightRow::Dense(Tensor::new(
            atoms.ptr(),
            u32::try_from(rows).unwrap_or(u32::MAX),
            u32::try_from(cols).unwrap_or(u32::MAX),
            Dtype::U8,
        )));
        held.push(atoms);
        if exps.is_some() {
            // The exponents' buffer frees here: their launches done first.
            crate::device::ctx::sync(stream)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use poem::Platform;

    use super::*;

    /// A canonical artifact stores `q`, `k` and `v` apart; a trace that
    /// places them joined finds no plane for `qkv`, so its store lands
    /// rather than being restored from the artifact.
    #[test]
    fn a_store_is_restored_only_from_an_artifact_holding_each_placed_plane() {
        use checkpoint::file::emit::{self, Object};
        use checkpoint::layout::Records;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.zt");
        let planes: Vec<(&str, Vec<u8>)> = ["embed", "q", "k", "v"]
            .into_iter()
            .map(|name| (name, vec![1u8; 4096]))
            .collect();
        let objects: Vec<Object> = planes
            .iter()
            .map(|(name, data)| {
                Object::leaf(name, vec![data.len() as u64], ztensor::Leaf::U8, data)
            })
            .collect();
        emit::write(
            &path,
            &Records::canonical(),
            &Default::default(),
            4096,
            &objects,
            |o, p, _| panic!("{o}/{p} is not streamed"),
        )
        .unwrap();
        let trace_of = |names: &[&str]| {
            let mut trace = poem_compiler::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16")
                .expect("the catalog ships the deployment")
                .trace(Platform::Cuda);
            let mut param = trace.params[0].clone();
            param.experts = None;
            trace.params = names
                .iter()
                .map(|name| poem_ir::Param {
                    name: (*name).to_string(),
                    ..param.clone()
                })
                .collect();
            trace
        };
        let place = |at: u64| Place {
            offset: at * 4096,
            bytes: 4096,
            reserved: 4096,
            rows: 1,
            width: 4096,
            dtype: Dtype::U8,
        };
        let check = |names: &[&str]| {
            let trace = trace_of(names);
            let serving =
                crate::checkpoint_serving::Serving::open(&path, &trace, &ModelContract::default())
                    .expect("a serving artifact opens");
            let places: Vec<Place> = (0..names.len() as u64).map(place).collect();
            restorable(1, &trace, Some(&serving), &[], &places)
        };
        assert!(check(&["embed", "q"]), "each placed plane is held");
        assert!(!check(&["embed", "qkv"]), "the joined plane is not held");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_block_fp8_plane_is_read_by_the_block_its_exponents_count() {
        assert_eq!(fp8_block_of(512, 6144, &[4, 48], false), Some((128, 128)));
        assert_eq!(fp8_block_of(512, 6144, &[16, 192], false), Some((32, 32)));
        assert_eq!(fp8_block_of(512, 6144, &[512, 48], true), Some((128, 1)));
        // An MXFP8 plane: one e8m0 exponent a 32 of each row.
        assert_eq!(fp8_block_of(512, 6144, &[512, 192], false), Some((32, 1)));
        assert_eq!(fp8_block_of(512, 6144, &[512, 192], true), None);
    }

    #[test]
    fn the_store_is_laid_out_aligned_disjoint_and_in_plan_order() {
        let trace = poem_compiler::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16")
            .expect("the catalog ships the deployment")
            .trace(Platform::Cuda);
        let places = places(&trace, &crate::experts::Plan::default())
            .expect("every param of a bf16 deployment has an element size");

        assert_eq!(places.len(), trace.params.len());
        let mut end = 0u64;
        for (place, param) in places.iter().zip(&trace.params) {
            assert!(
                place.offset >= end,
                "`{}` overlaps its predecessor",
                param.name
            );
            assert_eq!(place.offset % ALIGN, 0, "`{}` is misaligned", param.name);
            assert!(place.bytes > 0, "`{}` reserves nothing", param.name);
            end = place.offset + place.reserved;
        }

        assert_eq!(places[0].offset, 0);
        assert_eq!(places[0].rows, 248_320);
        assert_eq!(places[0].width, 1024);
        assert_eq!(places[0].bytes, 248_320 * 1024 * 2);
    }

    #[test]
    fn the_headroom_nets_the_cgroups_page_cache_out_of_its_usage() {
        let meminfo = "MemAvailable:   743437580 kB\n";
        let stat = "anon 758157312\ninactive_file 23216467968\nactive_file 66810552320\n";
        let pod = headroom(
            Some(meminfo),
            Some("93999996928\n"),
            Some("93473275904\n"),
            Some(stat),
        );
        assert_eq!(
            pod,
            93_999_996_928 - (93_473_275_904 - 23_216_467_968 - 66_810_552_320)
        );
        assert_eq!(
            headroom(
                None,
                Some("100\n"),
                Some("100\n"),
                Some("inactive_file 500\n")
            ),
            100
        );
    }

    #[test]
    fn a_v1_cgroup_limit_caps_the_headroom_below_the_hosts() {
        // A docker container on a v1 hierarchy: 1.3 TB free on the host,
        // 377 GB the container may hold, 1.4 GB of it used. `memory.stat`
        // there also carries `total_*` lines, which are not the group's own.
        let meminfo = "MemAvailable:   1383000000 kB\n";
        let stat = "cache 0\ninactive_file 0\nactive_file 0\ntotal_inactive_file 99\n";
        assert_eq!(
            headroom(
                Some(meminfo),
                Some("376999997440\n"),
                Some("1476259840\n"),
                Some(stat)
            ),
            376_999_997_440 - 1_476_259_840
        );
        // v1 says "unlimited" with a number near 2^63: the host decides.
        assert_eq!(
            headroom(
                Some(meminfo),
                Some("9223372036854771712\n"),
                Some("1476259840\n"),
                Some(stat)
            ),
            1_383_000_000 * 1024
        );
    }

    /// A trace whose sites carry adapter banks.
    #[cfg(feature = "cuda")]
    fn banked() -> Trace {
        let trace = poem_compiler::catalog::deployment("qwen3(layers=2,size=0p6b)-bf16-kv-bf16")
            .expect("the catalog's")
            .with_places([("attn.o", 16)], Platform::Cuda)
            .expect("a place a layer")
            .trace(Platform::Cuda);
        assert_eq!(trace.banks.len(), 4);
        trace
    }

    /// Queues some tenths of a second of sets on `stream`, as another
    /// model's load or fires would hold the device.
    #[cfg(feature = "cuda")]
    fn occupy(large: &mut Buffer, stream: *mut core::ffi::c_void) {
        for _ in 0..200 {
            large.clear(stream).expect("a set queues");
        }
    }

    /// The addresses `bank`'s table holds, read once all of `stream` landed.
    #[cfg(feature = "cuda")]
    fn addresses(bank: &AdapterBank, stream: *mut core::ffi::c_void) -> Vec<u64> {
        let mut bytes = vec![0u8; ADAPTER_IDS as usize * 8];
        bank.table_buf
            .read_on(stream, 0, &mut bytes)
            .expect("the table reads");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect()
    }

    /// Two models loading at once failed with CUDA error 700: a table's
    /// zeroing, queued behind the stream's other work, landed on the
    /// addresses the host had written since, and the LoRA kernels read
    /// through null.
    #[cfg(feature = "cuda")]
    #[test]
    fn an_adapter_table_laid_on_a_busy_stream_holds_its_addresses() {
        if !crate::device::present() {
            eprintln!("no device: skipping");
            return;
        }
        let device = crate::device::Context::bind(0, None).expect("a device context");
        let trace = banked();
        let mut large = Buffer::zeroed(1 << 30).expect("a buffer");
        occupy(&mut large, device.stream());
        let (banks, zero, _) = build_adapter_banks(&trace, device.stream()).expect("the banks");
        let zero = zero.expect("a zero plane").ptr();
        for (name, bank) in &banks {
            assert!(
                addresses(bank, device.stream())
                    .iter()
                    .all(|&at| at == zero),
                "`{name}`'s table names the zero plane for every id"
            );
        }
    }

    /// An adapter registered while another model holds the device: its
    /// planes' zeroing must not land on the weights written after it, which
    /// would serve the base model's answers and say nothing.
    #[cfg(feature = "cuda")]
    #[test]
    fn an_adapter_registered_beside_a_busy_model_keeps_its_weights() {
        if !crate::device::present() {
            eprintln!("no device: skipping");
            return;
        }
        let device = crate::device::Context::bind(0, None).expect("a device context");
        let other = crate::device::Context::bind(0, None).expect("another model's context");
        let trace = banked();
        let (adapter_banks, adapter_zero, tables) =
            build_adapter_banks(&trace, device.stream()).expect("the banks");
        let mut weights = Weights {
            store: Buffer::zeroed(0).expect("no store"),
            table: WeightTable(
                Vec::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                tables,
            ),
            banks: BTreeMap::new(),
            adapter_banks,
            adapter_zero,
            experts: None,
            from_cache: false,
            decoded: Vec::new(),
            landing: None,
            places: Vec::new(),
        };
        let written: Vec<(String, Vec<u8>)> = weights
            .adapter_banks
            .iter()
            .map(|(name, bank)| (name.clone(), vec![0x3c; bank.slot as usize]))
            .collect();
        let planes: Vec<AdapterPlane<'_>> = written
            .iter()
            .map(|(bank, bytes)| AdapterPlane { bank, bytes })
            .collect();
        let mut large = Buffer::zeroed(1 << 30).expect("a buffer");
        // A race against the other context's work: many ids, each laid anew.
        let mut lost = Vec::new();
        for id in 0..64 {
            occupy(&mut large, other.stream());
            weights
                .register_adapter(device.stream(), id, &planes)
                .expect("registered");
            for (name, bytes) in &written {
                let at = addresses(&weights.adapter_banks[name], device.stream())[id as usize];
                let mut held = vec![0u8; bytes.len()];
                crate::device::alloc::copy_d2h_on(device.stream(), at, &mut held)
                    .expect("the plane reads");
                if held != *bytes {
                    lost.push((id, name));
                }
            }
        }
        assert!(
            lost.is_empty(),
            "{} of {} planes do not hold the weights registered: {:?}",
            lost.len(),
            64 * written.len(),
            lost.first()
        );
    }
}
