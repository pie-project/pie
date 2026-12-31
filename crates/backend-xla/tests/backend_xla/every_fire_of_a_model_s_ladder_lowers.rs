//! Models cut to a few layers, each of an op or a cache row that once refused
//! its load or its first fire: a dry load lays the whole warm ladder, every
//! fire of it lowered and none run.

macro_rules! lowers {
    ($($(#[$why:meta])* $test:ident: $name:literal;)*) => {
        $($(#[$why])* #[test] fn $test() { crate::common::ladder($name); })*
    };
}

lowers! {
    /// A binary over a row's grouped values (its attention sinks) and over a
    /// weight's vector (its router's bias).
    a_grouped_and_a_vector_operand: "gpt_oss(layers=2)-bf16-kv-bf16";
    /// A short conv of each row's own taps; a windowed attention under a
    /// relative bias, whose reading states its cache's heads; and logits read
    /// again through a cover the readout program's slice cuts, which seats
    /// what the arena does not.
    own_taps_and_a_cut_cover: "inkling2(layers=8)-bf16-kv-bf16";
    /// A sigmoid route limited to its best groups of experts (the first three
    /// layers are dense).
    a_grouped_route: "deepseek3(layers=4)-bf16-kv-bf16";
    /// `linear.mix_heads`.
    a_head_mix: "ernie5(layers=2)-bf16-kv-bf16";
    /// `gather.split_qkv_padded`.
    a_padded_head_split: "infix(layers=2)-bf16-kv-bf16";
    /// A rotation at a checkpoint's stated frequencies, beside one that is not.
    a_stated_rotation: "gemma3(layers=6)-bf16-kv-bf16";
    /// Hyper-connection gates of pre and post logits alone.
    independent_gates: "hunyuan4(layers=2)-bf16-kv-bf16";
    /// A kv row of 768 bytes, neither one pool row nor whole ones: laid padded.
    a_kv_row_past_one_pool_row: "bert(layers=2)-bf16-kv-bf16";
    /// One of 640 bytes, beside rows of a voxel reading.
    a_kv_row_beside_a_voxel_reading: "smolvla(layers=2)-bf16-kv-bf16";
}
