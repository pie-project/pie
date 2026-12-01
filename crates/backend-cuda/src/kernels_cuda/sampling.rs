#[cfg(test)]
mod markov_walk;
mod selector_walk;

#[cfg(test)]
pub use markov_walk::{MARKOV_RANK, markov_walk};
pub use selector_walk::selector_walk;
