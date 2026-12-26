//! eta-compiler's integration tests, one binary: each module was a test file.

#[path = "common/msl_corpus.rs"]
mod msl_corpus;

mod a_gathers_rows_are_its_own;
mod a_lanes_own_rows_keep_their_count;
mod a_whole_read_is_one_view_of_its_region;
mod an_integer_scatter_add_runs_on_every_thread;
mod extern_direction;
mod gumbel_argmax_scans_the_logits_once;
mod launch_package;
mod the_epilogue_streams_through_registers;
mod the_score_rectangle_beside_many_channels;
mod the_split_contract_cases_split_their_row;
mod wgsl_compiles;
