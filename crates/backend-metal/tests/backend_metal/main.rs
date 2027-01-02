#![cfg(target_vendor = "apple")]
//! backend-metal's integration tests, one binary.

/// The device one test holds at a time ([`device_alone`]): each shell's
/// room is the device less every other live use, so tests sharing it in
/// one process see each other's pools and load into none, and two loads'
/// logits differ in their last bits while another runs beside them.
static DEVICE_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The device held by this test until the guard drops (on a panic too).
pub(crate) struct DeviceAlone;

impl Drop for DeviceAlone {
    fn drop(&mut self) {
        DEVICE_HELD.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Waits for the device, every other test of this binary off it; `None`,
/// said, on a machine without one, where a test has nothing to ask.
pub(crate) fn device_alone() -> Option<DeviceAlone> {
    use std::sync::atomic::Ordering;
    if !backend_metal::device::present() {
        eprintln!("skipped: no Metal device");
        return None;
    }
    while DEVICE_HELD
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    Some(DeviceAlone)
}

mod a_block_fp8_bank_ending_within_a_tile_answers_the_host;
mod a_block_fp8_bank_s_routed_rows_answer_their_dots;
mod a_blocked_rope_turns_each_section_at_its_own_ladder;
mod a_carried_convolution_answers_the_whole_clips;
mod a_catalog_load_times_no_dense_curve;
mod a_channel_attention_answers_its_host_reference;
mod a_clip_reads_its_group_s_words_wherever_its_lane_lies;
mod a_clip_s_rows_read_their_lane_s_adapter;
mod a_clip_too_small_to_mirror_is_refused;
mod a_convolution_answers_its_host_reference;
mod a_damaged_weight_read_where_it_lies_is_refused;
mod a_fire_behind_a_failed_copy_is_lost_with_it;
mod a_fire_of_several_lanes_meets_only_built_kernels;
mod a_grid_tap_answers_the_host_reference;
mod a_grouped_route_a_windowed_latent_read_and_a_head_mix_answer_the_host;
mod a_held_fill_reads_its_own_routes;
mod a_lane_s_pool_is_its_own_whatever_order_its_groups_are_seated_in;
mod a_norm_reads_the_f32_planes_a_model_holds;
mod a_padded_head_split_answers_the_host;
mod a_picture_reads_on_to_its_ceiling;
mod a_pool_entry_is_filed_in_the_pool_of_the_lane_that_closed_it;
mod a_prompt_scan_lands_its_snapshots;
mod a_q4_0_bank_s_routed_rows_answer_their_dots;
mod a_refused_lane_is_refused_alone;
mod a_relative_position_attention_answers_its_host_reference;
mod a_remainder_answers_the_host_s;
mod a_request_s_attention_reads_no_other_s_values;
mod a_resampled_plane_answers_its_host_reference;
mod a_row_reads_from_its_floor_to_its_ceiling;
mod a_row_reads_its_position_in_a_fire_of_no_clips;
mod a_rows_open_block_follows_its_picked_ones;
mod a_scattered_pool_serves_the_same_logits;
mod a_segment_pool_answers_the_host_reference;
mod a_selection_s_dense_attention_keeps_to_its_own_lanes_past_another_stream_s;
mod a_served_adapter_answers_its_own_lanes;
mod a_split_a_cover_holds_reads_the_whole_product;
mod a_stated_group_mask_hides_its_own_lane_s_rows;
mod a_streamed_table_lands_its_rows_side_by_side;
mod a_ternary_decode_in_dot_answers_the_host_decoder;
mod a_tiled_rope_turns_each_channel_at_its_own_angle;
mod a_transpose_answers_the_host_reference;
mod a_voxel_attends_the_box_around_it;
mod a_weight_in_block_codes_multiplies_as_stored;
mod an_adapter_corrects_its_rows_at_any_shape;
mod an_airborne_pass_samples_its_own_row;
mod an_arctangent_answers_the_host_s;
mod an_attention_over_spans_answers_its_host_reference;
mod an_f16_plane_runs_as_the_host_does;
mod an_f32_table_gathers_its_rows;
mod an_mxfp8_table_gathers_its_rows_as_the_host_decodes_them;
mod buffered_rows_go_through_the_page_table;
mod common;
mod each_stream_s_clips_lie_in_their_own_boxes;
mod every_op_behind_another_classs_rows_answers_as_alone;
mod every_unit_compiles;
mod kda_replays_its_buffered_rows;
mod mamba2_replays_its_buffered_rows;
mod mma_attention_matches_fp64;
#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;
mod the_chunked_gated_delta_scan_agrees;
mod the_dense_attention_answers_its_host_reference;
mod the_dense_routed_matmul_matches_its_dots;
mod the_dense_tensor_op_matmuls_match_their_dots;
mod the_folded_qmv_answers_the_reference;
mod the_gated_delta_product_answers_its_host_reference;
mod the_gated_delta_scans_agree;
mod the_partial_rope_turns_only_the_rotary_pairs;
mod the_selector_reads_out_the_reference_walk;
mod the_served_logits_answer_the_cpu_oracle;
mod the_short_conv_answers_a_running_reference;
mod the_softmax_router_picks_the_host_top_k;
mod the_split_product_lands_its_halves;
mod the_tower_reads_pixels_as_the_host_cut_them;
mod tied_keys_fill_the_index_budget_by_index;

/// The guest state places the runtime takes for instance `nth` of
/// `program` at `extents` (`engine::Engine::guest_state`), as a test lays
/// them past its tables and rings (8 chunks past the layout's first free
/// one): the pair's first, the same for every instance of the pair, then
/// each instance's own, apart. Each a run of `Instance` slots where the
/// state shares a chunk, else whole chunks. The room is committed, as the
/// runtime commits what a bind takes.
pub(crate) fn guest_places(
    shell: &mut backend_metal::Shell,
    program: engine::ProgramId,
    extents: &eta_exec::Extents,
    nth: u32,
) -> (engine::ScratchPlace, engine::ScratchPlace) {
    let state = shell
        .guest_state(program, extents)
        .expect("the program's guest state");
    let layout = shell.pool_layout();
    let instance = layout.instance.expect("an instance shape");
    let chunks_of = |bytes: u64| -> u32 {
        if bytes == 0 {
            0
        } else if state.run == 0 {
            1
        } else {
            let piece = u64::from(state.run) * layout.chunk_bytes;
            u32::try_from(bytes.div_ceil(piece)).expect("pieces") * state.run
        }
    };
    let place = |bytes: u64, chunk: u32| {
        if bytes == 0 {
            return engine::ScratchPlace::None;
        }
        if state.run == 0 {
            return engine::ScratchPlace::Run {
                first: chunk * instance.per_chunk,
                slots: u32::try_from(bytes.div_ceil(instance.slot_bytes)).expect("slots"),
            };
        }
        engine::ScratchPlace::Chunks {
            run: state.run,
            pieces: (0..chunks_of(bytes) / state.run)
                .map(|k| chunk + k * state.run)
                .collect(),
        }
    };
    let pair_at = layout.free_chunk() + 8;
    let own_at = pair_at + chunks_of(state.per_pair) + nth * chunks_of(state.instance_bytes());
    let places = (
        place(state.instance_bytes(), own_at),
        place(state.per_pair, pair_at),
    );
    let end = own_at + chunks_of(state.instance_bytes());
    shell
        .commit_segments(end.div_ceil(layout.segment_chunks.max(1)))
        .expect("the guest state's segments commit");
    places
}
#[path = "../../../backend-gpu/suite/folds.rs"]
mod folds;
#[path = "../../../backend-gpu/suite/forks.rs"]
mod forks;
#[path = "../../../backend-gpu/suite/pageless.rs"]
mod pageless;
#[path = "../../../backend-gpu/suite/paired.rs"]
mod paired;
