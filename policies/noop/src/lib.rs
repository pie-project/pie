//! Writes nothing: it must behave as no policy at all (a free baseline
//! arm, PLEX 1.1 principle 2).

use policy::prelude::*;

#[derive(Default)]
struct Noop;

impl Policy for Noop {}

policy::export!(Noop);
