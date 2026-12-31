//! The seats a load lays for the adapters it serves, and for those programs
//! bring, are weights to its search: they cost a load their bytes, and nothing
//! where it has none. No device is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use backend_gpu::weights::BROUGHT_ADAPTERS;
use engine::{AdapterRegistration, Adapters};
use poem::trace_hybrid;
use poem_ir::{BankDecl, BankKind, Dtype, Split};

use super::declared_context::{Layer, Stored, layer_stored};
use crate::backend;

const MIB: u64 = 1 << 20;
/// The bytes of a bank's seats, however many.
const BANK: u64 = 16 * MIB;

/// What the attention layer serves on `capacity` bytes, with a bank of planes
/// of two axes and one of planes of one, of [`BANK`] at `banked` seats, or none.
fn seats(stored: &Stored, capacity: u64, banked: Option<u32>) -> Result<Seats, String> {
    let mut trace = trace_hybrid("banked", &Layer, backend::PLATFORM);
    trace.banks.extend(banked.into_iter().flat_map(|seats| {
        let elements = BANK / u64::from(seats) / 2;
        let bank = |name: &str, shape: Vec<u64>| BankDecl {
            name: name.to_string(),
            kind: BankKind::Adapter,
            shape,
            dtype: Dtype::Bf16,
            shard: Split::Inferred,
        };
        [
            bank("layer.lora", vec![256, elements / 256]),
            bank("layer.scale", vec![elements]),
        ]
    }));
    let device = (Facts::roomy().of_capacity(capacity), 0);
    stored.seats(trace, None, device, 1024, None)
}

#[test]
fn a_bank_costs_a_load_its_seats_and_no_more() {
    let plain = layer_stored();
    for (served, brought) in [(1, false), (0, true), (64, true)] {
        let served = (0..served).map(|id| AdapterRegistration {
            id,
            planes: Vec::new(),
        });
        let adapters = Adapters {
            served: served.collect(),
            brought,
        };
        let at = format!("{} served, brought {brought}", adapters.served.len());
        let laid = adapters.served.len() as u32 + u32::from(brought) * BROUGHT_ADAPTERS;
        let stored = layer_stored().adapting(adapters);
        let (mut stood, mut short) = (0, 0);
        for mib in (8..96).step_by(4) {
            let Ok(without) = seats(&plain, mib * MIB, None) else {
                continue;
            };
            let with = seats(&stored, mib * MIB + 2 * BANK, Some(laid)).unwrap_or_else(|why| {
                panic!("{at}: {mib} MiB beside its banks, {without:?} alone: {why}")
            });
            assert_eq!(with, without, "{at}: {mib} MiB");
            stood += 1;
            // (as much room as the banks take: the load beside them is a
            // narrower, or is refused)
            match seats(&stored, mib * MIB, Some(laid)) {
                Ok(beside) => {
                    assert!(beside.top <= without.top && beside.lanes <= without.lanes);
                    let less = beside.top < without.top || beside.lanes < without.lanes;
                    short += u32::from(less);
                }
                Err(_) => short += 1,
            }
        }
        assert!(
            short > 0,
            "{at}: of {stood} devices some is short of room for the banks"
        );
    }
}
