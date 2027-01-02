//! Opaque session references. Only the guest chooses how to interpret the data.
use crate::{Client, Error, Request, Response};
use spec_macros::{sketch, spec};

pub enum Kind {
    Frames,
    Pcm,
}
pub struct Resource {
    session: u64,
    generation: u64,
    handle: u64,
}
pub enum Slot<'a> {
    Lend(&'a Resource),
    Return(Kind),
}
impl Client {
    #[spec(
        "Upload encoded bytes for lazy frame decode. Reserve an output slot for PCM. Do not infer a format from a client pointer or filename."
    )]
    pub async fn upload_frames(&self, session: u64, source: &[u8]) -> Result<Resource, Error> {
        sketch!("Register bounded immutable bytes under the authenticated session.")
    }

    #[spec(
        "Return confirmed handles by slot name. Invalid names or duplicate loans fail admission. An uncertain loan cannot be reassigned or replayed."
    )]
    pub async fn send_with_media(
        &self,
        request: Request,
        slots: &[(&str, Slot<'_>)],
    ) -> Result<(Response, Vec<(String, Resource)>), Error> {
        sketch!(
            "Validate session ownership. Send references and empty return slots. Never serialize a native address."
        )
    }
}
