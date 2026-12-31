//! Each family's importer reads a release of it whole: every weight the
//! program `models/<family>.poem` declares is read, and no tensor of the
//! release is left unread. A release here is its tensors' names and shapes,
//! zero-valued: what an importer maps is names and shapes, not values. One
//! family stands for each checkpoint layout the importers read.

mod common;

mod audio_in;
mod audio_out;
mod diffusion;
mod gguf;
mod gpt;
mod llama;
mod mixed;
mod moe;
mod qwen;
mod textenc;
mod vision_encoders;
mod vlm;
