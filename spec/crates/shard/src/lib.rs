//! Runs each rank, manages local storage, and combines outcomes in ShardGroup.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::spec;

pub mod group;
mod rank;
pub mod storage;
use batch::{Attempt, Mapping, Pending};
use device::Submission;
pub use group::ShardGroup;
pub use rank::{PreparedRank, RankConfig, Shard};

#[spec("A preparation holds all peer reservations until submission or coordinated release.")]
pub struct Ready {
    attempt: Attempt,
    work: Vec<(PreparedRank, Mapping)>,
}

pub struct Running {
    pub attempt: Attempt,
    pub available: Vec<Pending>,
    work: Vec<(Submission, Mapping)>,
    /// Retain the original failure while tracking possible writes through completion.
    partial: Vec<(device::Error, Submission, Mapping)>,
    refused: Vec<(device::Error, Mapping)>,
}
