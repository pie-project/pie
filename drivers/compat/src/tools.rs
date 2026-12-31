//! Tool calls as the releases spell them, read back into a name and its
//! arguments' JSON, and written as their templates write them: Python's
//! call lists ([`pythonic`]) and elements that name a tool around elements
//! that name its arguments ([`xml`]). JSON calls read by [`inferlet::demux`].

pub mod pythonic;
pub mod schema;
pub mod xml;
