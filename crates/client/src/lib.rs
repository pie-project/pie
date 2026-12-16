pub mod edge;
pub mod message;
pub mod props;

pub use edge::{GatewayFrame, WorkerFrame};
pub use message::{
    ClientMessage, Files, GrammarSource, HandleErrorCode, HandleKind, HandleName, HandleOp,
    Handles, MAX_WAITING_HANDLE_FRAMES, ProcessInfo, ServerMessage,
};
pub use props::Props;

/// The program every API request runs: the gateway relays each `/v1/*` and
/// `/v1beta/*` request it does not answer itself to this name, the method,
/// path, query, headers and body as they came, and the worker runs under it the
/// driver its configuration binds (`[model] driver`). The gateway knows no
/// route of any API: the driver answers the paths it serves and refuses the
/// rest. A tenant's own install of this name serves its tenant's requests in
/// the bound driver's place.
pub const DRIVER: &str = "driver";

/// The path a worker launches its bound driver with once at start, before
/// it reports ready, so the driver reads its `driver_args` and refuses what
/// it cannot serve then, not at the first request. The worker's alone: no
/// route serves it, and a client's launch naming it is refused.
pub const DRIVER_CHECK: &str = "/driver/check";

/// How a worker's answer begins where an API request has nothing to run
/// because no driver is bound: the gateway answers it as a 404.
pub const NO_DRIVER: &str = "no `[model] driver` is configured";

#[cfg(feature = "net")]
pub mod client;
#[cfg(feature = "net")]
pub mod crypto;
#[cfg(feature = "net")]
mod error;
#[cfg(feature = "net")]
mod utils;

#[cfg(feature = "net")]
pub use error::{Error, Result};
