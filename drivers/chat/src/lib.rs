//! What the chat drivers share between [`inferlet::step`] and
//! [`inferlet_wire`]: each family's formats ([`formats`]), prompt
//! ([`prompt`]) and the grammar its answer is held to ([`guide`]), and the
//! `main` and generation loop that serve a family's model ([`serve`]),
//! which a driver names and the rest of which it calls; and how each family
//! reads a picture ([`vision`]).

pub mod formats;
pub mod guide;
mod join;
pub mod prompt;
pub mod relay;
pub mod reply;
pub mod serve;
pub mod vision;

pub use join::join_all;
