use std::collections::BTreeMap;

use engine::program::InstanceId;
use eta_compiler::codegen::launch::LaunchPackage;
pub use poem_exec::adapter::{
    AdapterError, LORA, Role, Site, bf16_bits, layer_of, role_of, site_of,
};

use crate::error::{Fault, Result};
use crate::weights::BankSeat;

fn map_err(err: AdapterError) -> Fault {
    Fault::Adapter {
        bank: err.bank,
        why: err.why,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sink {
    pub stage: usize,
    pub planes: Vec<(Role, u32)>,
    pub sites: u32,
    /// The rank its planes are stated at; 0 of a scale's.
    pub rank: u32,
}

impl Sink {
    pub fn site(&self) -> Result<Option<Site>> {
        let inner = poem_exec::adapter::Sink {
            stage: self.stage,
            planes: self.planes.clone(),
            sites: self.sites,
            rank: self.rank,
        };
        inner.site().map_err(map_err)
    }
}

pub fn sink_of(package: &LaunchPackage) -> Result<Option<Sink>> {
    poem_exec::adapter::sink_of(package)
        .map(|opt| {
            opt.map(|s| Sink {
                stage: s.stage,
                planes: s.planes,
                sites: s.sites,
                rank: s.rank,
            })
        })
        .map_err(map_err)
}

pub fn planes_of(
    role: Role,
    stated: u32,
    site: Option<Site>,
    wire: &[u8],
    seats: &[BankSeat],
) -> Result<Vec<(String, Vec<u8>)>> {
    poem_exec::adapter::planes_of(role, stated, site, wire, seats).map_err(map_err)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub slot: u32,
    pub landed: bool,
    pub key: Key,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    Instance(InstanceId),
    /// One the load serves, by its id: held for the load's life.
    Served(u32),
}

#[derive(Debug, Default)]
pub struct Slots {
    seats: u32,
    held: BTreeMap<Key, (u32, u32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct Grant {
    pub slot: u32,
    pub fresh: bool,
}

impl Slots {
    #[must_use]
    pub fn new(seats: u32) -> Slots {
        Slots {
            seats,
            held: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn seats(&self) -> u32 {
        self.seats
    }

    #[must_use]
    pub fn live(&self) -> usize {
        self.held.len()
    }

    pub fn acquire(&mut self, key: Key) -> Result<Grant> {
        if let Some((slot, count)) = self.held.get_mut(&key) {
            *count += 1;
            return Ok(Grant {
                slot: *slot,
                fresh: false,
            });
        }
        let taken: Vec<u32> = self.held.values().map(|(slot, _)| *slot).collect();
        let slot = (0..self.seats)
            .find(|slot| !taken.contains(slot))
            .ok_or(Fault::AdapterSlots { seats: self.seats })?;
        self.held.insert(key, (slot, 1));
        Ok(Grant { slot, fresh: true })
    }

    pub fn abandon(&mut self, key: &Key) {
        self.release_key(key);
    }

    pub fn release(&mut self, key: &Key) {
        self.release_key(key);
    }

    fn release_key(&mut self, key: &Key) {
        let drop = match self.held.get_mut(key) {
            Some((_, count)) => {
                *count = count.saturating_sub(1);
                *count == 0
            }
            None => false,
        };
        if drop {
            self.held.remove(key);
        }
    }
}
