//! backend-cuda's integration tests, one binary: each module was a test file.

pub use common::POOL;

mod bound;
mod common;
#[cfg(feature = "device")]
mod common_dit;
#[cfg(feature = "device")]
mod common_encoder;
#[cfg(feature = "device")]
mod common_two_axis;
mod guest;

mod a_bank_says_which_site_it_corrects;
mod a_batched_workload_builds_zero_kernels_in_fire;
mod a_beam_reads_up_to_its_slot_what_its_mask_admits;
mod a_beam_step_answers_what_the_interpreter_answers;
mod a_bidirectional_attention_adds_its_relative_bias_through_the_engine;
mod a_bound_guest_holds_its_scratch_as_state;
#[cfg(feature = "cuda")]
mod a_bounded_replay_serves_under_generated_regions;
mod a_buffer_asked_after_ready_is_refused_by_name;
mod a_buffer_frees_after_another_context_closes;
mod a_capability_typed_abi_enforces_capture_safety_and_sanitizer;
#[cfg(feature = "cuda")]
mod a_capture_survives_a_load_on_another_thread;
mod a_cell_no_op_reads_is_taken_and_not_copied;
mod a_cell_table_reads_each_rows_patch_and_group;
mod a_channel_attention_answers_the_host_reference;
mod a_channel_fed_voxel_input_lands_the_committed_cell;
mod a_closed_channel_is_kept_until_its_last_instance_closes;
mod a_closed_contexts_kept_memory_serves_the_next;
mod a_context_input_merged_into_the_stream_lands_its_rows;
mod a_conv_decoder_fires_over_a_voxel_input;
mod a_declined_mega_moe_answers_what_its_legs_answer;
mod a_declined_unaliased_cover_writes_its_residual_output;
mod a_decode_envelope_packs_its_device_mask_into_each_lane;
mod a_dit_plan_loads_at_a_sixty_four_k_row_ceiling;
mod a_double_block_fires_two_streams_through_the_engine;
mod a_drafter_s_experts_of_their_own_count_are_planned_beside_the_trunk_s;
#[cfg(feature = "cuda")]
mod a_drop_in_layer1_layer2_and_extern_run_on_gpu;
mod a_dropped_shell_takes_its_queues_with_it;
mod a_faulted_epilogue_faults_its_own_lanes;
#[cfg(feature = "cuda")]
mod a_fired_router_and_mega_moe_answer_what_their_legs_answer;
mod a_floor_launch_lands_the_rows_its_staged_window_names;
#[cfg(feature = "cuda")]
mod a_floored_window_is_read_by_its_fused_attention_under_generated_regions;
mod a_fragmented_window_gets_a_view_per_run;
mod a_fused_geglu_reads_its_affine_bank_as_planes;
#[cfg(feature = "cuda")]
mod a_fused_router_answers_what_its_product_and_pick_answer;
mod a_fused_swiglu_sizes_the_decoded_tile_to_its_packed_plane;
mod a_grouped_window_is_one_window_and_a_segment_list;
mod a_guest_reads_no_row_past_its_seat;
mod a_guest_slot_parks_on_the_host_and_comes_back;
#[cfg(feature = "cuda")]
mod a_head_mix_answers_what_the_host_answers;
mod a_host_function_runs_off_the_drivers_thread;
#[cfg(feature = "cuda")]
mod a_hybrid_at_a_long_context_stages_what_its_pool_seats;
#[cfg(feature = "cuda")]
mod a_joined_projection_answers_what_its_legs_answer;
#[cfg(feature = "cuda")]
mod a_k2_single_pass_poem_kernels_gate_a;
#[cfg(feature = "cuda")]
mod a_k3_macro_p2p_and_tier2_so_gate;
#[cfg(feature = "cuda")]
mod a_k4_consensus_and_overlay_fallback_gate;
mod a_lane_reads_no_slot_its_set_has_not_written;
mod a_lane_sampler_draws_what_the_interpreter_draws;
mod a_load_that_seats_no_weights_ahead_walks_its_streamed_experts;
mod a_masked_beam_beside_plain_decodes_answers_as_each_alone;
mod a_masked_prompt_cut_to_its_staging_answers_as_whole;
mod a_max_pool_keeps_each_blocks_largest;
mod a_missing_or_misshapen_input_feed_is_refused_by_name;
mod a_mixed_fires_last_rows_are_each_lanes_own;
#[cfg(feature = "cuda")]
mod a_module_that_spills_past_the_device_is_refused_by_name;
mod a_no_kernels_floor_matches_cpu_oracle_gate_b;
mod a_nucleus_cut_agrees_with_the_host_interpreter;
mod a_padded_row_writes_nothing;
#[cfg(feature = "cuda")]
mod a_peft_cover_and_many_adapters_match_cpu;
#[cfg(feature = "cuda")]
mod a_pie_kernels_pack_and_no_kernels_floor_match_on_gpu;
mod a_piepack_hot_swaps_at_step_boundary_after_sanitizer_gate;
#[cfg(feature = "cuda")]
mod a_poem_launcher_rmsnorm_and_paged_attn_gate_a;
mod a_port_describing_a_neighbours_lane_is_refused;
mod a_prefill_past_the_gemvs_grid_is_served;
mod a_prologue_put_input_is_the_cell_the_forward_reads;
mod a_prologue_put_port_is_the_cell_the_fire_resolves;
mod a_prologue_that_does_not_commit_folds_no_state;
mod a_regions_own_values_outlive_its_last_pass;
mod a_repacked_projection_serves_what_the_row_major_one_serves;
mod a_ring_page_id_reaches_its_address;
mod a_row_placed_below_its_floor_is_refused;
mod a_schedule_is_carved_where_it_is_launched;
mod a_second_fire_reads_the_input_cells_it_was_handed;
mod a_second_load_on_a_serving_thread_lays_its_own;
mod a_segment_pool_answers_the_host_reference;
mod a_served_models_lanes_answer_as_each_lane_alone;
mod a_shard_local_and_loopback_match_cuda;
mod a_shared_adapter_is_one_slot_and_one_load;
mod a_shifted_body_admits_the_split_that_moved;
mod a_small_ring_table_copies_what_a_large_one_does;
mod a_star_piepack_loads_without_rebuilding_rust;
mod a_stated_group_mask_reads_only_the_rows_it_admits;
mod a_stored_k_quant_row_serves_as_stored;
mod a_synthesized_region_serves_the_logits_of_its_ops;
mod a_tapped_fire_reads_each_layer_out_as_the_pool_holds_it;
mod a_tower_region_reads_the_patch_window;
mod a_two_axis_plan_arms_its_token_bodies;
mod a_two_class_plan_reads_each_lane_back_from_its_own_seam;
mod a_two_sided_window_bounds_the_keys_ahead;
mod a_verify_lands_what_the_point_rule_reads;
mod a_vm_pin_unpin_cuda;
mod a_weight_wider_than_the_compute_dtype_is_refused_by_name;
mod a_wide_class_attends_every_key_without_a_mask;
mod a_windowed_attention_pools_its_queries;
mod a_windowed_row_reads_what_the_full_row_reads;
mod an_adapted_lane_beside_a_plain_one_answers_as_alone;
mod an_adapter_is_not_a_lanes_scratch;
mod an_epilogue_agrees_with_the_host_interpreter;
mod an_epilogue_past_a_regions_lanes_is_split_and_answers_the_same;
mod an_exported_kv_stays_mapped;
#[cfg(feature = "cuda")]
mod an_mla_absorb_answers_its_formula;
mod an_mtp_head_s_fp8_experts_arm_over_their_readout_rows;
#[cfg(feature = "cuda")]
mod an_mxfp4_w4a8_tma_select_matches_its_reference;
mod an_output_of_ids_reads_as_stored;
#[cfg(feature = "rocm")]
mod blocks_that_meet_run_on_a_few_units;
mod every_catalog_deployment_dispatches;
mod every_diagnostic_is_a_word_the_boot_states;
#[cfg(feature = "device")]
mod every_op_agrees_with_the_host_interpreter;
#[cfg(feature = "device")]
mod every_suite_step_agrees_with_the_host_interpreter;
mod masked_axis;
mod no_shell_reads_the_environment;
mod relative_position_attention_answers_the_host_reference;
mod routed_experts_stream;
#[cfg(feature = "rocm")]
mod score_rows_gather_and_scatter_on_rocm;
mod the_operators_fraction_sizes_the_pool;
mod the_score_rows_are_the_oracles;
