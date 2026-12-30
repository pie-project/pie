//! backend-cuda's integration tests, one binary: each module was a test file.

pub use common::POOL;

mod a_group_first_run_over_another_stream_s_rows_reads_its_packed_rows;
mod a_merge_arm_computed_over_every_row_keeps_to_its_own;
mod a_narrow_head_attends_at_its_own_width;
mod a_selection_s_dense_attention_keeps_to_its_own_lanes_past_another_stream_s;
mod a_selection_s_mean_pools_its_own_rows_past_another_stream_s;
mod a_sequence_goes_on_from_its_pages_and_record_through_a_pool;
#[cfg(feature = "cuda")]
mod a_wide_residual_blend_runs_on_one_kernel;
mod bound;
mod common;
#[cfg(feature = "device")]
mod common_dit;
#[cfg(feature = "device")]
mod common_encoder;
mod guest;

mod a_bank_says_which_site_it_corrects;
mod a_batched_workload_builds_zero_kernels_in_fire;
mod a_beam_s_half_page_takes_its_rows_scales;
mod a_beam_step_answers_what_the_interpreter_answers;
mod a_bilinear_resize_answers_what_torch_answers;
mod a_blocked_rope_turns_each_section_at_its_own_ladder;
mod a_bound_guest_holds_its_scratch_as_state;
#[cfg(feature = "cuda")]
mod a_bounded_replay_serves_under_generated_regions;
mod a_buffer_asked_after_ready_is_refused_by_name;
mod a_buffer_frees_after_another_context_closes;
#[cfg(feature = "cuda")]
mod a_capture_survives_a_load_on_another_thread;
mod a_cell_is_read_only_where_one_was_put;
mod a_cell_no_op_reads_is_taken_and_not_copied;
mod a_channel_attention_answers_the_host_reference;
#[cfg(feature = "cuda")]
mod a_class_s_scaled_cut_leaves_the_next_class_s_first_row_alone;
mod a_closed_contexts_kept_memory_serves_the_next;
#[cfg(feature = "cuda")]
mod a_column_cut_over_i32_moves_the_exact_values;
mod a_composition_given_back_is_stated_without_a_fire;
mod a_conv_decoder_fires_over_a_voxel_input;
#[cfg(feature = "cuda")]
mod a_cut_leaving_an_empty_half_answers_the_host;
mod a_declined_mega_moe_answers_what_its_legs_answer;
mod a_declined_unaliased_cover_writes_its_residual_output;
mod a_decode_envelope_packs_its_device_mask_into_each_lane;
#[cfg(feature = "cuda")]
mod a_delta_step_lands_only_the_lanes_that_fold;
#[cfg(feature = "cuda")]
mod a_dense_mxfp4_product_answers_its_values;
mod a_depthwise_conv_replicating_both_ends_of_time_answers_its_reference;
mod a_double_block_fires_two_streams_through_the_engine;
mod a_drafter_s_experts_of_their_own_count_are_planned_beside_the_trunk_s;
mod a_dropped_shell_takes_its_queues_with_it;
mod a_faulted_epilogue_faults_its_own_lanes;
mod a_fire_reads_two_voxel_inputs_of_two_elements;
mod a_float_lane_the_program_bounds_is_reserved_and_served_alone;
mod a_floor_launch_lands_the_rows_its_staged_window_names;
mod a_floor_reduction_joins_every_thread_s_part_of_its_run;
#[cfg(feature = "cuda")]
mod a_floored_window_is_read_by_its_fused_attention_under_generated_regions;
mod a_fragmented_window_gets_a_view_per_run;
mod a_fused_swiglu_sizes_the_decoded_tile_to_its_packed_plane;
#[cfg(feature = "device")]
mod a_gated_delta_answers_the_host_reference;
#[cfg(feature = "device")]
mod a_gated_delta_product_answers_the_host_reference;
#[cfg(feature = "device")]
#[cfg(feature = "cuda")]
mod a_gather_reads_no_index_past_the_live_rows;
mod a_grid_tap_answers_the_host_reference;
mod a_group_norm_of_more_groups_than_a_block_s_threads;
mod a_group_past_its_pairs_lanes_flies_in_flights;
mod a_grouped_window_is_one_window_and_a_segment_list;
mod a_guest_reads_no_row_past_its_seat;
#[cfg(feature = "cuda")]
mod a_head_mix_answers_what_the_host_answers;
mod a_host_function_runs_off_the_drivers_thread;
#[cfg(feature = "cuda")]
mod a_hybrid_at_a_long_context_stages_what_its_pool_seats;
#[cfg(feature = "cuda")]
mod a_joined_projection_answers_what_its_legs_answer;
mod a_kv_less_lane_starts_no_record_its_slot_names;
mod a_lane_embeds_tokens_beside_its_clip;
mod a_lane_past_another_classs_rows_reads_out_its_own;
mod a_lane_reads_no_slot_its_set_has_not_written;
mod a_lane_s_pages_read_alike_in_any_order;
mod a_lane_s_pool_is_its_own_whatever_order_its_groups_are_seated_in;
mod a_load_that_seats_no_weights_ahead_walks_its_streamed_experts;
mod a_masked_beam_beside_plain_decodes_answers_as_each_alone;
mod a_masked_prompt_cut_to_its_staging_answers_as_whole;
mod a_max_pool_keeps_each_blocks_largest;
mod a_missing_or_misshapen_input_feed_is_refused_by_name;
#[cfg(feature = "cuda")]
mod a_mistral5_miniature_decodes_as_it_prefills;
mod a_mixed_fires_last_rows_are_each_lanes_own;
#[cfg(feature = "cuda")]
mod a_module_that_spills_past_the_device_is_refused_by_name;
#[cfg(feature = "cuda")]
mod a_muse_glimmer_miniature_decodes_as_it_prefills;
mod a_no_kernels_floor_matches_cpu_oracle_gate_b;
mod a_padded_row_writes_nothing;
mod a_pass_beside_a_refused_lane_runs_its_prologue_once;
mod a_patch_over_f32_columns_moves_them_exactly;
#[cfg(feature = "cuda")]
mod a_peft_cover_and_many_adapters_match_cpu;
mod a_picture_reads_on_to_its_ceiling;
mod a_pixel_shuffle_past_two_to_the_31_elements_still_binds;
mod a_pool_entry_is_filed_in_the_pool_of_the_lane_that_closed_it;
mod a_pooled_lane_behind_another_class_reads_its_own_pool;
mod a_port_describing_a_neighbours_lane_is_refused;
mod a_prefill_past_the_gemvs_grid_is_served;
mod a_prologue_that_does_not_commit_folds_no_state;
#[cfg(feature = "cuda")]
mod a_qwen4_miniature_s_ngram_window_reads_the_rows_a_lane_holds;
mod a_ragged_attention_leaves_the_rows_of_no_group_alone;
mod a_reflect_padded_conv_answers_what_torch_answers;
mod a_regions_own_values_outlive_its_last_pass;
#[cfg(feature = "cuda")]
mod a_repacked_projection_serves_what_the_row_major_one_serves;
mod a_replicate_pad_and_a_frame_causal_segment_answer_what_torch_answers;
mod a_ring_page_id_reaches_its_address;
#[cfg(feature = "cuda")]
mod a_route_limited_to_its_best_groups_answers_the_host;
mod a_row_placed_below_its_floor_is_refused;
mod a_row_reads_from_its_floor_to_its_ceiling;
mod a_scalar_beside_a_channel_weight_answers_the_host;
mod a_second_load_on_a_serving_thread_lays_its_own;
mod a_segment_pool_answers_the_host_reference;
mod a_shifted_body_admits_the_split_that_moved;
#[cfg(feature = "cuda")]
mod a_short_conv_answers_the_host_reference;
mod a_slot_written_before_the_first_fire_lies_where_its_ref_says;
mod a_small_ring_table_copies_what_a_large_one_does;
#[cfg(feature = "cuda")]
mod a_softmax_route_over_f32_scores_answers_the_host;
mod a_star_piepack_loads_without_rebuilding_rust;
mod a_state_step_behind_another_class_keeps_to_its_own_lane;
#[cfg(feature = "cuda")]
mod a_state_two_readings_step_replays_its_rows_in_either;
mod a_stated_group_mask_reads_only_the_rows_it_admits;
#[cfg(feature = "cuda")]
mod a_step_behind_a_prompt_reads_the_blocks_its_own_lane_picked;
mod a_stored_k_quant_row_serves_as_stored;
mod a_synthesized_region_serves_the_logits_of_its_ops;
mod a_table_format_said_to_be_gathered_is_served_by_the_gather;
mod a_table_made_of_a_selections_group_bounds_is_not_sliced_by_its_lanes;
mod a_tapped_fire_reads_each_layer_out_as_the_pool_holds_it;
#[cfg(feature = "cuda")]
mod a_ternary_bank_answers_the_host_decoder;
mod a_tower_region_reads_the_patch_window;
mod a_two_sided_window_bounds_the_keys_ahead;
mod a_verify_draws_each_row_as_the_interpreter_does;
mod a_voxel_attends_the_box_around_it;
mod a_walk_lays_the_side_streams_a_fire_of_its_bucket_forks_onto;
mod a_weight_of_no_whole_vectors_is_read_across_each_row;
mod a_weight_wider_than_the_compute_dtype_is_refused_by_name;
mod a_weighted_gather_answers_the_host;
mod a_wide_class_attends_every_key_without_a_mask;
mod a_window_is_cut_in_one_place_as_an_array_is_sliced;
#[cfg(feature = "cuda")]
mod a_window_of_tokens_holds_their_routed_rows;
mod a_windowed_attention_pools_its_queries;
mod a_windowed_row_reads_what_the_full_row_reads;
mod an_adapted_lane_beside_a_plain_one_answers_as_alone;
#[cfg(feature = "cuda")]
mod an_affine_expert_select_answers_its_reference;
mod an_epilogue_past_a_regions_lanes_is_split_and_answers_the_same;
mod an_exported_kv_stays_mapped;
mod an_f16_layer_runs_as_torch_half_runs_it;
mod an_f32_rmsnorm_answers_what_the_host_answers;
#[cfg(feature = "cuda")]
mod an_mla_absorb_answers_its_formula;
#[cfg(feature = "cuda")]
mod an_mla_prompt_replays_the_body_armed_for_its_bucket;
mod an_mtp_head_s_fp8_experts_arm_over_their_readout_rows;
#[cfg(feature = "cuda")]
mod an_mxfp4_w4a8_tma_select_matches_its_reference;
mod an_mxfp8_bank_answers_what_its_widened_values_answer;
mod an_output_of_ids_reads_as_stored;
#[cfg(feature = "rocm")]
mod blocks_that_meet_run_on_a_few_units;
mod every_catalog_deployment_dispatches;
#[cfg(feature = "device")]
mod every_op_agrees_with_the_host_interpreter;
#[cfg(feature = "device")]
mod every_op_behind_another_classs_rows_answers_as_alone;
#[cfg(feature = "device")]
mod every_suite_step_agrees_with_the_host_interpreter;
#[cfg(feature = "device")]
#[path = "../../../backend-gpu/suite/folds.rs"]
mod folds;
#[cfg(feature = "device")]
#[path = "../../../backend-gpu/suite/forks.rs"]
mod forks;
mod masked_axis;
mod no_shell_reads_the_environment;
#[cfg(feature = "device")]
#[path = "../../../backend-gpu/suite/pageless.rs"]
mod pageless;
#[cfg(feature = "device")]
#[path = "../../../backend-gpu/suite/paired.rs"]
mod paired;
mod relative_position_attention_answers_the_host_reference;
mod routed_experts_stream;
#[cfg(feature = "rocm")]
mod score_rows_gather_and_scatter_on_rocm;
#[cfg(feature = "device")]
#[path = "../../../backend-gpu/suite/served.rs"]
mod served;
mod the_operators_fraction_sizes_the_pool;
mod the_score_rows_are_the_oracles;
mod tied_keys_fill_the_index_budget_by_index;
mod two_lanes_rows_read_as_each_alone;
mod two_voxel_classes_each_read_their_own_rows;
