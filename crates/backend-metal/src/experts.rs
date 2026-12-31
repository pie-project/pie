//! How a load holds its weights. Every dense plane lives in device memory
//! for the load's life; the weights a fire reads a few atoms of at a time
//! (routed experts, token-id-gathered table rows) are the weight cache's
//! (`store::streamed`), which the runtime holds or streams through pool
//! slots.

/// A load's residency choices: the weight cache's knobs a test or the
/// runtime states.
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// No cache shape takes the token-id tables: each is read whole, in
    /// place, out of its own window, as an unclaimed weight is. A held load
    /// whose pool seating them would take past one buffer, where its kv
    /// alone takes one, reads them so (`serve::tables_in_place`).
    tables_in_place: bool,
    /// No cache shape takes the routed banks: each is read whole, in
    /// place, out of its own window. A held load whose pool seats a bank
    /// whole reads it so: none of its slots is ever evicted
    /// (`serve`, after the rings are chosen).
    experts_in_place: bool,
    /// The chunk the pool's recipe aims near, where not the on-device
    /// Metal profile's (a diagnostic: records cut into pieces).
    chunk_bytes: Option<u64>,
    /// The runtime holds the weight cache's atoms for the load's life
    /// (`engine::load::Residency::weights_held`): the load seats them in
    /// pool slots itself and states where (`WeightShape::seated`).
    weights_held: bool,
    /// This rank of the load's tensor-parallel group, and the group's
    /// ranks: the share of each cut weight it lands. `(0, 1)`: whole.
    partition: Option<(u32, u32)>,
    /// The adapters the load serves for its life, this rank's share of each,
    /// by their ids (`0..`).
    adapters: std::sync::Arc<[engine::AdapterRegistration]>,
    /// Whether programs bring adapters of their own, whose planes lie in
    /// the pool's `Adapter` slots (`engine::Adapters::brought`).
    brought: bool,
}

impl Plan {
    /// This plan landing rank `rank` of `world`'s share of each cut weight.
    #[must_use]
    pub fn with_partition(mut self, rank: u32, world: u32) -> Plan {
        self.partition = (world > 1).then_some((rank, world));
        self
    }

    /// The tensor-parallel share this plan lands: `(rank, world)`.
    #[must_use]
    pub fn partition(&self) -> (u32, u32) {
        self.partition.unwrap_or((0, 1))
    }

    /// This plan serving `adapters`, by their ids (`0..`).
    #[must_use]
    pub fn with_adapters(mut self, adapters: &[engine::AdapterRegistration]) -> Plan {
        self.adapters = adapters.into();
        self
    }

    #[must_use]
    pub fn adapters(&self) -> &[engine::AdapterRegistration] {
        &self.adapters
    }

    /// This plan keeping places for adapters programs bring (see `brought`).
    #[must_use]
    pub fn with_brought_adapters(mut self, brought: bool) -> Plan {
        self.brought = brought;
        self
    }

    #[must_use]
    pub fn brings_adapters(&self) -> bool {
        self.brought
    }

    /// This plan reading the token-id tables in place (see
    /// `tables_in_place`).
    #[must_use]
    pub fn with_tables_in_place(mut self) -> Plan {
        self.tables_in_place = true;
        self
    }

    #[must_use]
    pub fn tables_in_place(&self) -> bool {
        self.tables_in_place
    }

    /// This plan reading the routed banks in place (see
    /// `experts_in_place`).
    #[must_use]
    pub fn with_experts_in_place(mut self) -> Plan {
        self.experts_in_place = true;
        self
    }

    #[must_use]
    pub fn experts_in_place(&self) -> bool {
        self.experts_in_place
    }

    /// This plan told the runtime holds the weights (see `weights_held`).
    #[must_use]
    pub fn with_weights_held(mut self, held: bool) -> Plan {
        self.weights_held = held;
        self
    }

    #[must_use]
    pub fn weights_held(&self) -> bool {
        self.weights_held
    }

    /// This plan's pool aiming its chunk near `bytes` (see `chunk_bytes`).
    #[must_use]
    pub fn with_chunk_bytes(mut self, bytes: u64) -> Plan {
        self.chunk_bytes = Some(bytes);
        self
    }

    #[must_use]
    pub fn chunk_bytes(&self) -> Option<u64> {
        self.chunk_bytes
    }
}
