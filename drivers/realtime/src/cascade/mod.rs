//! A conversation three models hold together: this one hears whose turn it
//! is, a chat model answers, and a voice says it, the two reached by their
//! OpenAI routes.

pub mod ear;
pub mod legs;
pub mod live;
pub mod playout;
pub mod set;
pub mod talk;
pub mod turns;
pub mod words;
