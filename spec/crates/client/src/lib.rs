//! Public client SDK and request messages.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub mod matcher;
pub mod media;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Service(pub String);
pub struct Request {
    pub session: u64,
    pub service: Service,
    pub payload: Vec<u8>,
}
pub struct Response {
    pub session: u64,
    pub payload: Vec<u8>,
}
pub enum Error {
    Closed,
    Denied,
    Unavailable,
    Invalid(String),
    Uncertain,
}
pub struct Client {
    pub endpoint: String,
}

impl Client {
    #[spec(
        "A session invokes an application service. A transport failure can leave its effects uncertain."
    )]
    pub async fn send(&self, request: Request) -> Result<Response, Error> {
        sketch!(
            "Frame the selected service and opaque payload. Correlate the reply without automatically repeating a request."
        )
    }
}
