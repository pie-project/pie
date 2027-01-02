//! Tracks workers and decides placement.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use cluster::{Service, WorkerId};
use units::Bytes;

#[cfg_attr(not(feature = "policy-host"), derive(Default))]
pub struct Controller {
    workers: Vec<Service>,
    #[cfg(feature = "policy-host")]
    policy: Option<policy_host::Host>,
}

#[spec(
    "Place services from explicit capabilities and capacity. Estimates cannot authorize access to cached state."
)]
pub fn place(controller: &Controller, service: &str, memory: Bytes) -> Option<WorkerId> {
    sketch!(
        "Treat discovery and configured memory as placement estimates. Confirm actual limits and reservations with the selected worker. Apply a valid policy preference among eligible placements."
    )
}

impl Controller {
    pub fn new(#[cfg(feature = "policy-host")] policy: Option<policy_host::Host>) -> Self {
        Self {
            workers: Vec::new(),
            #[cfg(feature = "policy-host")]
            policy,
        }
    }

    #[spec("Only the current generation may refresh or withdraw a worker's advertised services.")]
    pub fn update(&mut self, worker: WorkerId, offers: Vec<Service>) -> bool {
        sketch!(
            "Validate the entire update before replacing this worker's offers. Keep storage sites separate."
        )
    }
}
