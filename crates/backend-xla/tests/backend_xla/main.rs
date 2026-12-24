//! backend-xla's integration tests, one binary: each module was a test file.

mod a_batched_decode_answers_what_each_lane_answers_alone;
mod a_beam_step_matches_the_host_replay;
mod a_binary_lowers_a_grouped_and_a_vector_operand;
mod a_conv_with_its_own_taps_lowers;
mod a_group_first_run_over_another_stream_s_rows_reads_its_packed_rows;
mod a_grouped_route_lowers;
mod a_guest_reading_no_plane_is_refused_at_registration;
mod a_head_mix_lowers;
mod a_kv_row_of_no_whole_pool_rows_lays_padded;
mod a_load_windowed_in_every_kv_row_pages_by_a_list_of_no_bytes;
mod a_readout_lands_in_one_plane_shape;
mod a_readout_program_runs_its_slice_through_its_covers;
mod a_readout_program_seats_what_a_cut_cover_elides;
mod a_registered_channel_carries_one_cell_across_its_instances;
mod a_relative_bias_attention_states_its_cache_s_heads;
mod a_relative_position_attention_is_refused_at_load;
mod a_rotation_at_its_stated_frequencies_lowers;
mod a_sink_xla_does_not_run_is_refused_at_registration;
mod a_stale_trace_record_is_traced_again;
mod an_adapter_lies_in_its_slots;
mod an_output_less_run_fences_the_slot_it_read;
mod common;
mod common_dit;
mod common_llm;
#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;

mod a_device_open_keeps_the_process_signal_handlers;
mod a_double_block_fires_two_streams_through_the_engine;
mod a_padded_decode_leaves_another_lanes_state;
mod a_padded_head_split_lowers;
mod a_parked_working_set_decodes_on_as_it_would_have;
mod a_pooled_encoder_s_fire_lowers;
mod a_prompt_length_reuses_its_programs;
mod an_epilogue_agrees_with_the_host_interpreter;
mod kernels_act;
mod kernels_attn;
mod kernels_collective;
mod kernels_decode;
mod kernels_hc;
mod kernels_index;
mod kernels_layout;
mod kernels_linear;
mod kernels_mla;
mod kernels_moe;
mod kernels_norm;
mod kernels_norm_fused;
mod kernels_pack;
mod kernels_pool;
mod kernels_quant;
mod kernels_replay;
mod kernels_rope;
mod kernels_spatial;
mod kernels_ssm;

mod streamed_weights;
