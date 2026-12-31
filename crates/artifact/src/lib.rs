//! What serves a checkpoint, apart from the host that serves it: the model
//! entries shipped with pie and overlaid on them ([`catalog`]), the entry a
//! checkpoint is read by, and the tokenizers its program states
//! ([`tokenizers`]). The host, `ztensor` and the tools read them here.

pub mod adapters;
pub mod arch;
pub mod catalog;
pub mod tokenizers;
