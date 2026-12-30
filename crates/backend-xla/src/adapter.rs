use std::collections::BTreeMap;

use engine::program::InstanceId;
use eta_compiler::codegen::launch::LaunchPackage;
pub use poem_exec::adapter::{LORA, Role, Sink, Site};
use poem_exec::adapter::{bf16_bits, layer_of, role_of, site_of};

use crate::error::{Fault, Result};
use crate::weights::BankSeat;

pub fn sink_of(package: &LaunchPackage) -> Result<Option<Sink>> {
    Ok(poem_exec::adapter::sink_of(package)?)
}

/// The banks a sink's plane of `role` at `site` fills, one a layer in layer
/// order: each holds one plane of an adapter.
pub fn banks_of(role: Role, site: Option<Site>, seats: &[BankSeat]) -> Result<Vec<&BankSeat>> {
    let refuse = |why: String| Fault::Adapter {
        bank: role.bank().to_string(),
        why,
    };
    let of_role: Vec<&BankSeat> = seats
        .iter()
        .filter(|seat| role_of(&seat.name) == role.bank())
        .collect();

    let sited = of_role.iter().any(|seat| site_of(&seat.name).is_some());
    let want = match sited {
        true => site,
        false => None,
    };
    let mut banks: Vec<&BankSeat> = of_role
        .iter()
        .copied()
        .filter(|seat| site_of(&seat.name) == want)
        .collect();
    banks.sort_by_key(|seat| layer_of(&seat.name));
    let seat = *banks.first().ok_or_else(|| {
        let declared = {
            let mut seen: Vec<String> = Vec::new();
            for seat in &of_role {
                let spelled = match site_of(&seat.name) {
                    Some(site) => format!("`{}`", site.spelled()),
                    None => "the text's own unstated one".to_string(),
                };
                if !seen.contains(&spelled) {
                    seen.push(spelled);
                }
            }
            seen.join(", ")
        };
        match of_role.is_empty() {
            true => refuse(format!(
                "is a plane of the `lora` sink and this load keeps no place of that \
                 role; its banks are {:?}",
                seats.iter().map(|seat| &seat.name).collect::<Vec<_>>()
            )),
            false => refuse(format!(
                "is a plane of the `lora` sink asked for {}, and this load's banks of \
                 that role correct {} — so the correction the guest asked for is not \
                 one this model text carries. A site nobody declared is refused rather \
                 than served from whichever site the text does correct, because an \
                 adapter that answered the wrong projection would answer it silently",
                Site::stated(want),
                declared
            )),
        }
    })?;
    if let Some(odd) = banks
        .iter()
        .find(|bank| bank.slot != seat.slot || bank.rows != seat.rows)
    {
        return Err(refuse(format!(
            "is filled across {} banks and they are not one shape: `{}` seats {} bytes \
             and `{}` seats {}; a `[layers, ...]` source is L contiguous slices of ONE \
             rectangle",
            banks.len(),
            seat.name,
            seat.slot,
            odd.name,
            odd.slot
        )));
    }
    if seat.elem != 2 {
        return Err(refuse(format!(
            "seats {}-byte elements in `{}` and this resolver rounds an f32 cell to a \
             2-byte bf16; a bank of another width needs its own conversion rather than \
             this one silently writing the wrong stride",
            seat.elem, seat.name
        )));
    }
    Ok(banks)
}

/// Every bank a sink's planes fill, in the order its planes land: the
/// sink's planes in order, each's banks in layer order. An instance's
/// `Adapter` slots are in this order (`ProgramFacts::adapter`).
pub fn plane_banks(sink: &Sink, seats: &[BankSeat]) -> Result<Vec<BankSeat>> {
    let site = sink.site()?;
    let mut out = Vec::new();
    for (role, _) in &sink.planes {
        out.extend(banks_of(*role, site, seats)?.into_iter().cloned());
    }
    Ok(out)
}

pub fn planes_of(
    role: Role,
    stated: u32,
    site: Option<Site>,
    wire: &[u8],
    seats: &[BankSeat],
) -> Result<Vec<(String, Vec<u8>)>> {
    let refuse = |why: String| Fault::Adapter {
        bank: role.bank().to_string(),
        why,
    };
    let banks = banks_of(role, site, seats)?;
    let seat = banks[0];

    let bank_rank = seat.rows.min(seat.cols);
    let hidden = seat.rows.max(seat.cols);
    let layers = banks.len() as u64;
    // A scale is one row of its width.
    let rank = if role == Role::Scale { 1 } else { stated };
    let shape = [layers, bank_rank, hidden];
    poem_exec::adapter::fits(role.bank(), rank, wire.len() as u64, &seat.name, shape)
        .map_err(refuse)?;
    let slot = usize::try_from(seat.slot).unwrap_or(usize::MAX);
    let hidden = usize::try_from(hidden).unwrap_or(usize::MAX);
    let rank = usize::try_from(rank).unwrap_or(usize::MAX);
    let bank_rank = usize::try_from(bank_rank).unwrap_or(usize::MAX);
    let stride = rank * hidden;
    let mut out = Vec::with_capacity(banks.len());
    for (layer, bank) in banks.iter().enumerate() {
        let source = &wire[layer * stride * 4..(layer + 1) * stride * 4];

        let mut plane = vec![0u8; slot];
        match role {
            Role::A | Role::Scale => {
                for at in 0..stride {
                    let value = f32_at(source, at);
                    if seat.elem == 4 {
                        plane[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
                    } else {
                        plane[at * 2..at * 2 + 2].copy_from_slice(&bf16_bits(value).to_le_bytes());
                    }
                }
            }
            Role::B => {
                for row in 0..hidden {
                    for at in 0..rank {
                        let value = f32_at(source, row * rank + at);
                        if seat.elem == 4 {
                            let to = (row * bank_rank + at) * 4;
                            plane[to..to + 4].copy_from_slice(&value.to_le_bytes());
                        } else {
                            let to = (row * bank_rank + at) * 2;
                            plane[to..to + 2].copy_from_slice(&bf16_bits(value).to_le_bytes());
                        }
                    }
                }
            }
        }
        out.push((bank.name.clone(), plane));
    }
    Ok(out)
}

fn f32_at(wire: &[u8], at: usize) -> f32 {
    let bytes = [
        wire[at * 4],
        wire[at * 4 + 1],
        wire[at * 4 + 2],
        wire[at * 4 + 3],
    ];
    f32::from_le_bytes(bytes)
}

/// The adapters landed in the pool's `Adapter` slots, each named by its
/// first slot ref (what its lanes route by) and held by the instances that
/// bound it: the runtime keys an adapter by its content,
/// so instances that carry the same adapter bind
/// the same slots and it lands once.
#[derive(Debug, Default)]
pub struct Landings {
    held: BTreeMap<u32, Landing>,
}

#[derive(Debug)]
struct Landing {
    /// Its slots, one a plane in [`plane_banks`] order.
    slots: Vec<u32>,
    /// The bank each slot's plane fills.
    banks: Vec<String>,
    holders: std::collections::BTreeSet<InstanceId>,
}

impl Landings {
    /// Whether `slots` already hold a landed adapter; `instance` joins it.
    pub fn join(&mut self, instance: InstanceId, slots: &[u32]) -> Option<u32> {
        let first = *slots.first()?;
        let landing = self.held.get_mut(&first)?;
        landing.holders.insert(instance);
        Some(first)
    }

    /// Records `slots` as landed for `instance`; its id, the first slot.
    pub fn land(&mut self, instance: InstanceId, slots: &[u32], banks: Vec<String>) -> u32 {
        let first = slots[0];
        self.held.insert(
            first,
            Landing {
                slots: slots.to_vec(),
                banks,
                holders: std::iter::once(instance).collect(),
            },
        );
        first
    }

    /// `instance` lets go of adapter `id`; the last holder's release frees
    /// the landing (the runtime frees its slots).
    pub fn release(&mut self, instance: InstanceId, id: u32) {
        if let Some(landing) = self.held.get_mut(&id) {
            landing.holders.remove(&instance);
            if landing.holders.is_empty() {
                self.held.remove(&id);
            }
        }
    }

    /// The slot adapter `id` holds bank `bank`'s plane in.
    #[must_use]
    pub fn slot_of(&self, id: u32, bank: &str) -> Option<u32> {
        let landing = self.held.get(&id)?;
        let at = landing.banks.iter().position(|b| b == bank)?;
        landing.slots.get(at).copied()
    }

    #[must_use]
    pub fn live(&self) -> usize {
        self.held.len()
    }
}
