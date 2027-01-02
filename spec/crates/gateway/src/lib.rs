//! Accepts client connections and routes sessions to workers.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use client::{Request, Response};
use cluster::{Service, WorkerId};

pub struct Gateway {
    routes: Vec<Service>,
    sessions: std::collections::HashMap<u64, WorkerId>,
}

impl Gateway {
    #[spec("The controller supplies the available routes. A new gateway has no bound sessions.")]
    pub fn new(routes: Vec<Service>) -> Self {
        Self {
            routes,
            sessions: std::collections::HashMap::new(),
        }
    }

    #[spec("Apply a routing update without silently migrating sessions to another generation.")]
    pub fn update(&mut self, routes: Vec<Service>) {
        sketch!("Replace the offers. Keep active sessions bound to the generation that owns them.")
    }

    #[spec(
        "Route a session to a worker offering the requested service. No inference phase or token count is assumed."
    )]
    pub async fn route(&mut self, request: Request) -> Result<Response, client::Error> {
        sketch!(
            "Preserve session affinity and worker generation. Forward the original payload and reject stale routes explicitly."
        )
    }
}
