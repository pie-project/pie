use crate::error::{Fault, Result};

/// What the driver is left beside everything a load places: the user's
/// stated safety margin ([`engine::SAFETY_FLOOR_BYTES`]).
pub use engine::SAFETY_FLOOR_BYTES as DRIVER_FLOOR;

/// What a load may place on the device: the working set Metal recommends
/// for this process, less the GPU memory in use when the load began
/// (`outside`: this process's context, queues and libraries, and every
/// other process's where the registry says) and the
/// driver's floor, capped by `[engine.memory] budget_device` where the
/// operator states one. Measured, not a share of the device.
#[must_use]
pub fn capacity(working_set: u64, outside: u64, budget: Option<u64>) -> u64 {
    let measured = working_set
        .saturating_sub(outside)
        .saturating_sub(DRIVER_FLOOR);
    budget.map_or(measured, |budget| measured.min(budget))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Accounting {
    /// The working set Metal recommends for this process.
    pub working_set: u64,
    /// The GPU memory in use before the load placed anything: every
    /// process's where the registry says, else this process's.
    pub outside: u64,
    /// `[engine.memory] budget_device`, where stated.
    pub budget: Option<u64>,
    pub capacity: u64,
    pub weights: u64,
    /// The fire's bytes the load places beside the weights: the arena and,
    /// once they are reserved, the staged inputs, readout and kernel scratch.
    pub fire: u64,
    pub pool: u64,
    pub minimum: u64,
    /// The streamable weights' whole bytes (routed experts, token-id
    /// tables), which `weights` counts at their floor only: they leave the
    /// device through the weight cache.
    pub streamable: u64,
}

impl Accounting {
    /// `capacity` less the weights and the fire is what the kv pool has.
    #[must_use]
    pub fn of(
        working_set: u64,
        outside: u64,
        budget: Option<u64>,
        weights: u64,
        fire: u64,
        minimum: u64,
    ) -> Accounting {
        let capacity = capacity(working_set, outside, budget);
        Accounting {
            working_set,
            outside,
            budget,
            capacity,
            weights,
            fire,
            pool: capacity.saturating_sub(weights).saturating_sub(fire),
            minimum,
            streamable: 0,
        }
    }

    /// This accounting naming `bytes` of streamable weights the weights it
    /// charges count at their floor.
    #[must_use]
    pub fn with_streamable(mut self, bytes: u64) -> Accounting {
        self.streamable = bytes;
        self
    }

    /// The bytes the weights and the fire take past the capacity, which
    /// `pool` (0 there) does not say.
    #[must_use]
    pub fn past(&self) -> u64 {
        (self.weights.saturating_add(self.fire)).saturating_sub(self.capacity)
    }

    /// Refuses a load whose dense weights and fire leave the kv pool less
    /// than it needs. Dense weights always live in device memory, so the
    /// refusal names their bytes and the remedies.
    pub fn admit(&self) -> Result<()> {
        if self.pool >= self.minimum {
            return Ok(());
        }
        let streamable = if self.streamable > 0 {
            format!(
                ", the {} bytes of streamable experts and tables counted at the floor the \
                 weight cache keeps of them",
                self.streamable
            )
        } else {
            String::new()
        };
        let budget = self.budget.map_or_else(String::new, |budget| {
            format!(", and `[engine.memory] budget_device` caps it at {budget}")
        });
        Err(Fault::DoesNotFit {
            // (what the weights and the fire take past the capacity is lacked too)
            needed: self.minimum.saturating_add(self.past()),
            room: self.pool,
            why: format!(
                "the device does not hold this deployment: recommendedMaxWorkingSetSize is \
             {working_set} bytes and {outside} of it was in use on the GPU before \
             the load{budget}, leaving {capacity}; the weights that stay in device memory take \
             {weights} (every dense plane{streamable}) and one fire's activations, staged \
             inputs, readout and kernel scratch take {fire} (sized by the widest fire), leaving \
             {pool} bytes for the kv pool, which needs {minimum} for one sequence: its kv at the \
             declared context and its recurrent state. On Apple Silicon a GPU-touched Shared page is WIRED and the pager never \
             evicts it, so this is a hard bound: serve a quantized deployment of the model (its \
             dense weights in fewer bytes), lower `[engine] max_context`, or raise \
             `[engine.memory] budget_device` where it is stated.",
                working_set = self.working_set,
                outside = self.outside,
                capacity = self.capacity,
                weights = self.weights,
                fire = self.fire,
                pool = self.pool,
                minimum = self.minimum,
            ),
        })
    }
}

/// What a load of a trace needs of a device before a weight is read, by the
/// rule [`Accounting::admit`] applies: the weights that stay in device memory
/// ([`crate::api::load_demand`]), one sequence at the context, and the
/// driver's floor, against the working set less what the device holds for
/// this process already. No `[engine.memory] budget_device` is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    /// `recommendedMaxWorkingSetSize`.
    pub working_set: u64,
    /// The working set less what the device held for this process: what the
    /// weights, the pool and the floor have between them.
    pub ceiling: u64,
    /// The weights that stay in device memory, as a runtime's load holds them
    /// (`engine::load::Residency::weights_held`): the token-id tables and
    /// routed experts at the floor the weight cache keeps of them.
    pub weights: u64,
    /// One sequence at the context.
    pub pool: u64,
    /// The driver's safety floor.
    pub floor: u64,
}

impl Need {
    /// `trace`'s need at `context` tokens, loaded at the budgets the engine
    /// states ([`crate::api::FIRE_CEILING`]), on a device of `working_set`
    /// bytes that holds `outside` of them for this process; `caches` as the
    /// load asks it of the device.
    pub fn of(
        trace: &poem_ir::Trace,
        context: u32,
        working_set: u64,
        outside: u64,
        caches: bool,
    ) -> Result<Need> {
        let budgets = crate::api::ceiling_budgets();
        let (rows, weights, _) = crate::api::load_demand(trace, &budgets, caches, None, 0)?;
        let pool = crate::api::sequence_demand(&rows, budgets.page_size, context)?;
        Ok(Need::within(working_set, outside, weights, pool))
    }

    fn within(working_set: u64, outside: u64, weights: u64, pool: u64) -> Need {
        Need {
            working_set,
            ceiling: working_set.saturating_sub(outside),
            weights,
            pool,
            floor: DRIVER_FLOOR,
        }
    }

    /// The bytes the load takes in all.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.weights
            .saturating_add(self.pool)
            .saturating_add(self.floor)
    }
}

#[cfg(test)]
mod tests {
    use super::{Accounting, DRIVER_FLOOR, Need};
    use crate::error::Fault;

    const GIB: u64 = 1 << 30;

    #[test]
    fn accounting_every_case() {
        the_fire_counts_against_the_capacity();
        a_load_under_the_capacity_is_admitted_and_one_over_it_refuses();
        what_the_device_held_before_the_load_comes_off_the_capacity();
        a_budget_caps_the_capacity();
        a_need_past_its_ceiling_is_a_load_refused();
    }

    fn a_need_past_its_ceiling_is_a_load_refused() {
        for pool in [GIB, 4 * GIB, 9 * GIB - DRIVER_FLOOR, 9 * GIB, 20 * GIB] {
            let need = Need::within(21 * GIB, GIB, 11 * GIB, pool);
            let admitted = Accounting::of(21 * GIB, GIB, None, 11 * GIB, 0, pool).admit();
            assert_eq!(need.bytes() > need.ceiling, admitted.is_err(), "{pool}");
        }
    }

    fn the_fire_counts_against_the_capacity() {
        let ws = 21_800 * (GIB / 1000);
        let without = Accounting::of(ws, 0, None, 11 * GIB, 0, 4 * GIB);
        assert!(without.admit().is_ok());
        let with = Accounting::of(ws, 0, None, 11 * GIB, 7 * GIB, 4 * GIB);
        let why = with.admit().expect_err("11 + 7 + 4 GiB is over ~21.3");
        let said = format!("{why}");
        assert!(
            said.contains("widest fire"),
            "the refusal names the fire: {said}"
        );
        assert_eq!(with.pool, without.pool - 7 * GIB);
    }

    fn a_load_under_the_capacity_is_admitted_and_one_over_it_refuses() {
        let ws = 21_800 * (GIB / 1000);
        let ok = Accounting::of(ws, 0, None, 11 * GIB, 0, 4 * GIB);
        assert!(ok.admit().is_ok(), "11 + 4 GiB fits under ~21.3");
        let over = Accounting::of(ws, 0, None, 18 * GIB, 0, 4 * GIB);
        let why = over.admit().expect_err("18 + 4 GiB over the capacity");
        let past = Accounting::of(ws, 0, None, 30 * GIB, 0, 4 * GIB);
        assert!(
            matches!(past.admit(), Err(Fault::DoesNotFit { needed, room: 0, .. })
                if needed == 4 * GIB + past.past()),
            "weights past the capacity are lacked beside the pool's least"
        );
        let said = format!("{why}");
        for needle in [
            "recommendedMaxWorkingSetSize",
            "WIRED",
            "quantized deployment",
            "[engine] max_context",
            "budget_device",
        ] {
            assert!(said.contains(needle), "the refusal names {needle}: {said}");
        }
        for refused in [
            "device_memory_share",
            "max_forward_tokens",
            "device_kv_budget",
        ] {
            assert!(
                !said.contains(refused),
                "a refused key is not named: {said}"
            );
        }
    }

    fn what_the_device_held_before_the_load_comes_off_the_capacity() {
        let alone = Accounting::of(40 * GIB, 0, None, 16 * GIB, 0, GIB);
        let held = Accounting::of(40 * GIB, GIB, None, 16 * GIB, 0, GIB);
        assert_eq!(held.capacity, alone.capacity - GIB);
        assert_eq!(
            alone.capacity,
            40 * GIB - DRIVER_FLOOR,
            "the driver keeps its floor"
        );
        assert_eq!(held.pool, alone.pool - GIB);
    }

    fn a_budget_caps_the_capacity() {
        let whole = Accounting::of(40 * GIB, GIB, None, 16 * GIB, 0, GIB);
        assert_eq!(
            whole.capacity,
            39 * GIB - DRIVER_FLOOR,
            "no share of the device is taken, only the floor"
        );
        let capped = Accounting::of(40 * GIB, GIB, Some(20 * GIB), 16 * GIB, 0, GIB);
        assert_eq!(capped.capacity, 20 * GIB);
        assert_eq!(capped.pool, 4 * GIB);
        let roomy = Accounting::of(40 * GIB, GIB, Some(100 * GIB), 16 * GIB, 0, GIB);
        assert_eq!(
            roomy.capacity,
            39 * GIB - DRIVER_FLOOR,
            "a budget past the device caps nothing"
        );
        let over = Accounting::of(40 * GIB, 0, Some(17 * GIB), 16 * GIB, 0, 2 * GIB);
        let said = format!(
            "{}",
            over.admit().expect_err("16 + 2 GiB over a 17 GiB budget")
        );
        assert!(
            said.contains("caps it at"),
            "the refusal names the budget: {said}"
        );
    }
}
