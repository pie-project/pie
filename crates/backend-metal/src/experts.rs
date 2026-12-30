//! How a load holds its weights. Every dense plane lives in device memory
//! for the load's life; the weights a fire reads a few atoms of at a time
//! (routed experts, token-id-gathered table rows) are the weight cache's
//! (`store::streamed`), which the runtime holds or streams through pool
//! slots.

/// A load's residency choices: the weight cache's knobs a test or the
/// runtime states.
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// The weight cache states no weight shape: every table and bank is
    /// read whole, as before the cache (a diagnostic, for comparing).
    whole_weights: bool,
    /// The weights the cache would stream are kept apart as for it, and no
    /// cache shape takes them: each is read whole, in place, out of its own
    /// window (a diagnostic: the fallback a refused shape takes).
    unclaimed: bool,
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
    /// Tests only (`test-limits`): the bytes a window a weight is read in
    /// place through spans at most, below what the device binds in one
    /// buffer, so a miniature's weight is cut into several.
    #[cfg(feature = "test-limits")]
    window_ceiling: Option<u64>,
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

    /// This plan stating no weight shape to the runtime (see
    /// `whole_weights`).
    #[must_use]
    pub fn with_whole_weights(mut self) -> Plan {
        self.whole_weights = true;
        self
    }

    #[must_use]
    pub fn whole_weights(&self) -> bool {
        self.whole_weights
    }

    /// This plan keeping the cache's weights apart with no cache shape
    /// taking any of them (see `unclaimed`).
    #[must_use]
    pub fn with_unclaimed_weights(mut self) -> Plan {
        self.unclaimed = true;
        self
    }

    #[must_use]
    pub fn unclaimed_weights(&self) -> bool {
        self.unclaimed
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

    /// This plan reading a weight in place through windows of at most
    /// `bytes` (see `window_ceiling`).
    #[cfg(feature = "test-limits")]
    #[must_use]
    pub fn with_window_ceiling(mut self, bytes: u64) -> Plan {
        self.window_ceiling = Some(bytes);
        self
    }

    /// The bytes a window a weight is read in place through spans at most,
    /// where a test states fewer than the device binds.
    #[must_use]
    pub fn window_ceiling(&self) -> Option<u64> {
        #[cfg(feature = "test-limits")]
        return self.window_ceiling;
        #[cfg(not(feature = "test-limits"))]
        None
    }
}
