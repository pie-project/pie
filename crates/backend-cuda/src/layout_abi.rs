//! Versioned physical memory layout ABI contract matching
//! `kernels/cuda/include/pie_layout.cuh` and `kernels/rocm/include/pie_layout.h`.
//!
//! Every `#[repr(C)]` struct here has its exact byte size and field offsets
//! asserted against the public C++/CUDA/HIP header contract by unit tests.

/// Layout ABI version; must match `#define PIE_LAYOUT_ABI_VERSION` in
/// `kernels/cuda/include/pie_layout.cuh` and `kernels/rocm/include/pie_layout.h`.
pub const PIE_LAYOUT_ABI_VERSION: u32 = 1;

/// Quantized `u4g64` tiled weight layout constants.
pub const PIE_U4G64_GROUP_SIZE: u32 = 64;
pub const PIE_U4G64_CODES_PER_U32: u32 = 8;
pub const PIE_U4G64_WORDS_PER_GROUP: u32 = 8;

/// Compressed MLA KV row physical layout constants (`prim/kv_rows.cuh`), named
/// as `pie_layout.cuh` names them.
pub const PIE_DS_MLA_DIM: u32 = 512;
pub const PIE_DS_MLA_NOPE: u32 = 448;
pub const PIE_DS_MLA_SCALE_TILE: u32 = 64;
pub const PIE_DS_MLA_DATA_BYTES: u32 = 576;
pub const PIE_DS_MLA_SCALE_BYTES: u32 = 8;
pub const PIE_DS_MLA_ROW_BYTES: u32 = 584;

/// Staged device execution window updated once per fire before graph replay.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieWindow {
    pub live_rows: u32,
    pub row_offset: u32,
    pub lanes: u32,
    pub lane_offset: u32,
}

/// Paged KV slot location (page index + token offset within page).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieKvSlot {
    pub page: i32,
    pub offset_in_page: i32,
}

/// Fixed/recurrent state-row addressing across segmented chunk pools.
/// Binary-identical to `pie::PieStateRows` / `pie::StateRows`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieStateRows {
    pub base: u64,
    pub segs: u64,
    pub ids: u64,
    pub chunk: i64,
    pub off: i64,
    pub seg_chunks: i32,
    pub pieces: i32,
    pub atoms: i32,
    pub pad_: i32,
}

/// Output landing descriptor for row/contraction skeletons (`pie::PieStore`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PieStore {
    pub page: u64,
    pub slot: u64,
    pub valid: u64,
    pub from: i32,
    pub to: i32,
    pub page_size: i32,
    pub e4m3: i32,
    pub scale: f32,
    pub head: i32,
    pub stride: i32,
    pub page_stride: i32,
}

/// Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`), uploaded once
/// per step and shared across `step_prepare` device tile planners and attention
/// kernels.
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
    fn cuda_and_rocm_layout_abi_sizes_and_offsets_match_headers() {
        assert_eq!(size_of::<PieWindow>(), 16);
        assert_eq!(align_of::<PieWindow>(), 4);
        assert_eq!(offset_of!(PieWindow, live_rows), 0);
        assert_eq!(offset_of!(PieWindow, row_offset), 4);
        assert_eq!(offset_of!(PieWindow, lanes), 8);
        assert_eq!(offset_of!(PieWindow, lane_offset), 12);

        assert_eq!(size_of::<PieKvSlot>(), 8);
        assert_eq!(align_of::<PieKvSlot>(), 4);
        assert_eq!(offset_of!(PieKvSlot, page), 0);
        assert_eq!(offset_of!(PieKvSlot, offset_in_page), 4);

        assert_eq!(size_of::<PieStateRows>(), 56);
        assert_eq!(align_of::<PieStateRows>(), 8);
        assert_eq!(offset_of!(PieStateRows, base), 0);
        assert_eq!(offset_of!(PieStateRows, segs), 8);
        assert_eq!(offset_of!(PieStateRows, ids), 16);
        assert_eq!(offset_of!(PieStateRows, chunk), 24);
        assert_eq!(offset_of!(PieStateRows, off), 32);
        assert_eq!(offset_of!(PieStateRows, seg_chunks), 40);
        assert_eq!(offset_of!(PieStateRows, pieces), 44);
        assert_eq!(offset_of!(PieStateRows, atoms), 48);
        assert_eq!(offset_of!(PieStateRows, pad_), 52);
        assert_eq!(
            size_of::<PieStateRows>(),
            size_of::<crate::kernels_cuda::StateRows>()
        );
        assert_eq!(
            align_of::<PieStateRows>(),
            align_of::<crate::kernels_cuda::StateRows>()
        );

        assert_eq!(size_of::<PieStore>(), 56);
        assert_eq!(align_of::<PieStore>(), 8);
        assert_eq!(offset_of!(PieStore, page), 0);
        assert_eq!(offset_of!(PieStore, slot), 8);
        assert_eq!(offset_of!(PieStore, valid), 16);
        assert_eq!(offset_of!(PieStore, from), 24);
        assert_eq!(offset_of!(PieStore, to), 28);
        assert_eq!(offset_of!(PieStore, page_size), 32);
        assert_eq!(offset_of!(PieStore, e4m3), 36);
        assert_eq!(offset_of!(PieStore, scale), 40);
        assert_eq!(offset_of!(PieStore, head), 44);
        assert_eq!(offset_of!(PieStore, stride), 48);
        assert_eq!(offset_of!(PieStore, page_stride), 52);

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
        for rel in [
            "kernels/cuda/include/pie_layout.cuh",
            "kernels/rocm/include/pie_layout.h",
        ] {
            let text = std::fs::read_to_string(root.join(rel))
                .unwrap_or_else(|e| panic!("missing {rel}: {e}"));
            assert!(
                text.contains(&format!(
                    "#define PIE_LAYOUT_ABI_VERSION {PIE_LAYOUT_ABI_VERSION}u"
                )),
                "{rel} ABI version mismatch"
            );
            for sym in [
                "struct PieWindow",
                "struct PieKvSlot",
                "struct PieStateRows",
                "struct PieStore",
                "struct PieSeqKvMeta",
            ] {
                assert!(text.contains(sym), "{rel} missing `{sym}`");
            }
        }
        let kernel_h =
            std::fs::read_to_string(root.join("crates/kernel-abi/include/pie_kernel_abi.h"))
                .expect("missing crates/kernel-abi/include/pie_kernel_abi.h");
        assert!(kernel_h.contains(&format!(
            "#define PIE_KERNEL_ABI_VERSION {}u",
            pie_kernel_abi::PIE_KERNEL_ABI_VERSION
        )));
    }
}
