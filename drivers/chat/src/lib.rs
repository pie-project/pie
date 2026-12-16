//! What the chat drivers share between [`inferlet::step`] and
//! [`inferlet_wire`]: each family's formats ([`formats`]) and prompt
//! ([`prompt`]), and the `main` and generation loop that serve a family's
//! model ([`serve`]), which a driver names and the rest of which it calls.

pub mod formats;
mod join;
pub mod prompt;
pub mod relay;
pub mod reply;
pub mod serve;

pub use join::join_all;
