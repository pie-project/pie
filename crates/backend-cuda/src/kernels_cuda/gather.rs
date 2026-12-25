mod embed;
mod ngram;
mod rows;

pub(crate) use embed::comm_rank;
pub use embed::{
    embed, embed_concat, embed_concat_e4m3, embed_concat_mlxu4, embed_concat_mxfp8, embed_kquant,
    embed_mlx_affine, embed_offset_binary, embed_ptq1_0, embed_tabled, embed_vocab_shard,
    embed_weighted, k_quant_block,
};
pub(crate) use ngram::fold_kernel as ngram_fold_kernel;
pub use ngram::{ngram_ids, ngram_ids_carried, ngram_ids_chunked, ngram_ids_fold};
#[cfg(feature = "cuda")]
pub(crate) use rows::gather_width_concat;
pub use rows::{
    concat_cols, gather_rows, merge_rows, pack_rows, pool_rows, scatter_live_rows, scatter_rows,
    slice, split_q_gate, split_qkv, split_qkv_padded, split_rows, transpose, unpack_rows,
};
