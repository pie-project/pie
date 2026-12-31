//! A model that watches a stream of frames (`meta.watch`): it reads each as
//! it comes, is asked at any time, and decides itself whether to speak.

pub mod draw;
pub mod live;
pub mod net;
pub mod set;
pub mod stream;
pub mod told;
