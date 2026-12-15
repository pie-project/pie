//! backend-cpu's integration tests, one binary.

#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;

mod a_head_mix_answers_what_numpy_answers;
mod a_peft_adapted_group_answers_what_one_rank_answers;
mod a_tensor_parallel_group_answers_what_one_rank_answers;
mod a_tied_table_cut_by_its_rows_answers_what_one_rank_answers;
mod an_arctangent_answers_the_host_s;
mod an_embedding_pools_each_lane_as_its_spec_says;
mod an_expert_parallel_group_answers_what_one_rank_answers;
mod decomposed_norms_match_single_row_in_multi_row_prefill;
mod ernie5_s_fidelity_answers_its_reference;
mod esm_2_mini_embeds_as_transformers;
mod experts_cut_by_their_experts_answer_what_one_rank_answers;
mod flux_2_minis_denoise_answers_diffusers;
mod inkling_2_mini_answers_transformers;
