//! The wafer's eta VM: a guest's sampling pass, lowered from its launch package ([`lower`]) to a
//! few `[u32; 6]` instructions ([`isa`]) over a logits row and the seat's bank of channel values.
//! [`exec`] is the reference the head's control PEs answer to.

pub mod bound;
pub mod device;
pub mod draw;
pub mod exec;
pub mod image;
pub mod isa;
pub mod lower;
pub mod noise;
pub mod rows;

#[cfg(test)]
mod corpus;
#[cfg(test)]
pub(crate) mod suite;
#[cfg(test)]
mod tests;
