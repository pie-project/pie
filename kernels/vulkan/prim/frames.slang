// A clip's kept frames in its record (`conv/cache.slang`): bf16 voxels
// `width` wide, frame after frame of its plane, a voxel an atom of
// `PIE_STATE_PIECES`. Included after `PIE_STATE_PIECES`, with `slots` a
// record a clip, `params.state_origin` and `params.held` (the voxels a
// record holds) declared.

// Whether entry `at`'s record holds voxel `voxel`.
bool kept_holds(uint at, uint voxel) {
    return voxel < uint(params.held) && !pie_state_none(at);
}

// The pool word channel `c` of voxel `voxel` lies in; a piece starts a word.
uint kept_word(uint at, uint voxel, uint width, uint c) {
    return params.state_origin + pie_piece_unit(at, voxel) * params.slot_stride
        + (((voxel % params.piece_atoms) * width + c) >> 1);
}

// Channel `c` of voxel `voxel`: zero past what the record holds.
float kept_at(uint at, uint voxel, uint width, uint c) {
    if (!kept_holds(at, voxel)) {
        return 0.0;
    }
    uint word = pie_pool_get(kept_word(at, voxel, width, c));
    uint half_ = (voxel % params.piece_atoms) * width + c;
    return bf16_to_f32((half_ & 1u) != 0u ? (word >> 16) : (word & 0xffffu));
}
