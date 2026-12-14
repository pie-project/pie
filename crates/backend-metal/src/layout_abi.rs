//! Versioned physical memory layout ABI contract matching
//! `kernels/metal/include/pie_layout.h`.

/// Layout ABI version; must match `#define PIE_LAYOUT_ABI_VERSION` in
/// `kernels/metal/include/pie_layout.h`.
pub const PIE_LAYOUT_ABI_VERSION: u32 = 1;

/// Reserved Metal `[[function_constant(n)]]` indices for KV pool layout.
pub const PIE_METAL_FC_K_PAGE: u32 = 0;
pub const PIE_METAL_FC_V_PAGE: u32 = 1;
pub const PIE_METAL_FC_POOL_SPLIT: u32 = 2;
pub const PIE_METAL_FC_PART_SHIFT: u32 = 3;
pub const PIE_METAL_FC_PART_TABLE: u32 = 4;
pub const PIE_METAL_FC_PART_BASE: u32 = 5;
pub const PIE_METAL_FC_SLOT_SPLIT: u32 = 6;
pub const PIE_METAL_FC_SLOT_SHIFT: u32 = 7;
pub const PIE_METAL_FC_CHUNK_BYTES: u32 = 8;
pub const PIE_METAL_FC_PART_1: u32 = 9;
pub const PIE_METAL_FC_PART_2: u32 = 10;
pub const PIE_METAL_FC_PART_3: u32 = 11;

/// Metal q8 KV page quantization group size.
pub const PIE_METAL_KV_Q8_GROUP: u32 = 32;

/// Metal KV page layout descriptor (`PieKvLayout` / `pie_kv_layout`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieKvLayout {
    pub k_page: u64,
    pub v_page: u64,
    pub k_offset: u64,
    pub v_offset: u64,
}

/// Staged execution window (`PieWindow`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieWindow {
    pub live_rows: u32,
    pub row_offset: u32,
    pub lanes: u32,
    pub lane_offset: u32,
}

/// Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieSeqKvMeta {
    pub qo_indptr: u64,
    pub kv_page_indices: u64,
    pub kv_page_indptr: u64,
    pub kv_last_page_lens: u64,
    pub kv_len: u64,
    pub mask_indptr: u64,
    pub mask_origin: u64,
    pub mask_bits: u64,
    pub num_seqs: u32,
    pub page_size: u32,
    pub max_pages_per_seq: u32,
    pub flags: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::path::Path;

    #[test]
    fn metal_layout_abi_sizes_and_offsets_match_header() {
        assert_eq!(size_of::<PieKvLayout>(), 32);
        assert_eq!(align_of::<PieKvLayout>(), 8);
        assert_eq!(offset_of!(PieKvLayout, k_page), 0);
        assert_eq!(offset_of!(PieKvLayout, v_page), 8);
        assert_eq!(offset_of!(PieKvLayout, k_offset), 16);
        assert_eq!(offset_of!(PieKvLayout, v_offset), 24);

        assert_eq!(size_of::<PieWindow>(), 16);
        assert_eq!(align_of::<PieWindow>(), 4);
        assert_eq!(offset_of!(PieWindow, live_rows), 0);
        assert_eq!(offset_of!(PieWindow, row_offset), 4);
        assert_eq!(offset_of!(PieWindow, lanes), 8);
        assert_eq!(offset_of!(PieWindow, lane_offset), 12);

        assert_eq!(size_of::<PieSeqKvMeta>(), 80);
        assert_eq!(align_of::<PieSeqKvMeta>(), 8);
        assert_eq!(offset_of!(PieSeqKvMeta, qo_indptr), 0);
        assert_eq!(offset_of!(PieSeqKvMeta, kv_page_indices), 8);
        assert_eq!(offset_of!(PieSeqKvMeta, kv_page_indptr), 16);
        assert_eq!(offset_of!(PieSeqKvMeta, kv_last_page_lens), 24);
        assert_eq!(offset_of!(PieSeqKvMeta, kv_len), 32);
        assert_eq!(offset_of!(PieSeqKvMeta, mask_indptr), 40);
        assert_eq!(offset_of!(PieSeqKvMeta, mask_origin), 48);
        assert_eq!(offset_of!(PieSeqKvMeta, mask_bits), 56);
        assert_eq!(offset_of!(PieSeqKvMeta, num_seqs), 64);
        assert_eq!(offset_of!(PieSeqKvMeta, page_size), 68);
        assert_eq!(offset_of!(PieSeqKvMeta, max_pages_per_seq), 72);
        assert_eq!(offset_of!(PieSeqKvMeta, flags), 76);

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let text = std::fs::read_to_string(root.join("kernels/metal/include/pie_layout.h"))
            .expect("missing kernels/metal/include/pie_layout.h");
        assert!(text.contains(&format!(
            "#define PIE_LAYOUT_ABI_VERSION {PIE_LAYOUT_ABI_VERSION}u"
        )));
        for sym in [
            "struct PieKvLayout",
            "struct PieWindow",
            "struct PieSeqKvMeta",
        ] {
            assert!(text.contains(sym), "metal pie_layout.h missing `{sym}`");
        }
    }
}
