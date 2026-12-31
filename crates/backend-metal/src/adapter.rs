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

/// The banks a plane of `role` for `site` fills, one a layer in layer
/// order: refused where the load declares none of them.
pub fn banks_for(role: Role, site: Option<Site>, seats: &[BankSeat]) -> Result<Vec<&BankSeat>> {
    poem_exec::adapter::banks_for(role, site, seats).map_err(map_err)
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
