//! Versioned physical memory layout ABI contract matching
//! `kernels/{vulkan,wgpu}/pie_layout.slang`.

/// Layout ABI version; must match `PIE_LAYOUT_ABI_VERSION` in
/// `kernels/{vulkan,wgpu}/pie_layout.slang`.
pub const PIE_LAYOUT_ABI_VERSION: u32 = 1;

/// Maximum simultaneously bound chunk-pool segments.
pub const PIE_GPU_MAX_POOL_SEGMENTS: u32 = 4;

/// Staged execution window passed via push constants / uniform block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieWindow {
    pub live_rows: u32,
    pub row_offset: u32,
    pub lanes: u32,
    pub lane_offset: u32,
}

/// Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`) using u32
/// word offsets into a single packed metadata storage buffer (preserving the
/// WebGPU 8-storage-buffer binding budget).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieSeqKvMeta {
    pub qo_indptr_off: u32,
    pub page_indices_off: u32,
    pub page_indptr_off: u32,
    pub last_page_lens_off: u32,
    pub num_seqs: u32,
    pub page_size: u32,
    pub window_len: u32,
    pub flags: u32,
}

/// Sliding-ring KV page descriptor for `backend-gpu` windowed attention.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieKvRingMeta {
    pub seg_words: u32,
    pub k_origin: u32,
    pub v_origin: u32,
    pub page_stride_words: u32,
    pub page_size: u32,
    pub ring_capacity: u32,
    pub window_len: u32,
    pub flags: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::path::Path;

    #[test]
    fn gpu_slang_layout_abi_sizes_and_offsets_match_header() {
        assert_eq!(size_of::<PieWindow>(), 16);
        assert_eq!(align_of::<PieWindow>(), 4);
        assert_eq!(offset_of!(PieWindow, live_rows), 0);
        assert_eq!(offset_of!(PieWindow, row_offset), 4);
        assert_eq!(offset_of!(PieWindow, lanes), 8);
        assert_eq!(offset_of!(PieWindow, lane_offset), 12);

        assert_eq!(size_of::<PieSeqKvMeta>(), 32);
        assert_eq!(align_of::<PieSeqKvMeta>(), 4);
        assert_eq!(offset_of!(PieSeqKvMeta, qo_indptr_off), 0);
        assert_eq!(offset_of!(PieSeqKvMeta, page_indices_off), 4);
        assert_eq!(offset_of!(PieSeqKvMeta, page_indptr_off), 8);
        assert_eq!(offset_of!(PieSeqKvMeta, last_page_lens_off), 12);
        assert_eq!(offset_of!(PieSeqKvMeta, num_seqs), 16);
        assert_eq!(offset_of!(PieSeqKvMeta, page_size), 20);
        assert_eq!(offset_of!(PieSeqKvMeta, window_len), 24);
        assert_eq!(offset_of!(PieSeqKvMeta, flags), 28);

        assert_eq!(size_of::<PieKvRingMeta>(), 32);
        assert_eq!(align_of::<PieKvRingMeta>(), 4);
        assert_eq!(offset_of!(PieKvRingMeta, seg_words), 0);
        assert_eq!(offset_of!(PieKvRingMeta, k_origin), 4);
        assert_eq!(offset_of!(PieKvRingMeta, v_origin), 8);
        assert_eq!(offset_of!(PieKvRingMeta, page_stride_words), 12);
        assert_eq!(offset_of!(PieKvRingMeta, page_size), 16);
        assert_eq!(offset_of!(PieKvRingMeta, ring_capacity), 20);
        assert_eq!(offset_of!(PieKvRingMeta, window_len), 24);
        assert_eq!(offset_of!(PieKvRingMeta, flags), 28);

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        for rel in [
            "kernels/vulkan/pie_layout.slang",
            "kernels/wgpu/pie_layout.slang",
        ] {
            let text =
                std::fs::read_to_string(root.join(rel)).unwrap_or_else(|_| panic!("missing {rel}"));
            assert!(text.contains(&format!(
                "static const uint PIE_LAYOUT_ABI_VERSION = {PIE_LAYOUT_ABI_VERSION}u;"
            )));
            for sym in [
                "struct PieWindow",
                "struct PieSeqKvMeta",
                "struct PieKvRingMeta",
            ] {
                assert!(text.contains(sym), "{rel} missing `{sym}`");
            }
        }
    }
}
