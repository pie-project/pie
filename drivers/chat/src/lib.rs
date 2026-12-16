//! What the chat drivers share between [`inferlet::step`] and
//! [`inferlet_wire`]: plain state and functions a driver calls. Each driver
//! owns its `main` and its generation loop; nothing here calls back into one.

pub mod formats;
mod join;
pub mod prompt;
pub mod relay;
pub mod reply;

pub use join::join_all;
