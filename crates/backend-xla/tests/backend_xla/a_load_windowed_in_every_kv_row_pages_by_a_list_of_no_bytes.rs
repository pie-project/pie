//! Mistral 7B v0.1 holds windowed kv rows alone: laid as rings and a window
//! buffer with no kv list, its pool stated 0 kv pages and a working set's
//! first page was refused as past it. Beside the rings it lays a kv list of
//! no bytes, every lane's pages a chunk.

use backend_xla::store::kv::Paging;
use backend_xla::store::layout::TARGET_CHUNK;
use backend_xla::store::{layout_of, window_of};

#[test]
fn a_load_windowed_in_every_kv_row_pages_by_a_list_of_no_bytes() {
    const CONTEXT: u32 = 8192;
    let laid = |name: &str| {
        let trace = poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Xla);
        let paging = Paging::of(16, CONTEXT, 4, 1)
            .unwrap()
            .windowed(window_of(&trace).unwrap(), 256);
        layout_of(&trace, paging, None, TARGET_CHUNK).unwrap()
    };
    let rings = laid("llama(layers=2,size=mistral_7b_v0p1)-bf16-kv-bf16");
    let list = rings.kv().expect("a kv list");
    assert!(list.planes.is_empty() && list.rows.is_empty());
    assert_eq!(list.slot_bytes, 0);
    assert_eq!(rings.slots_per_chunk(list), 4 * CONTEXT / 16);
    assert!(rings.window().is_some() && rings.ring().is_some());
    // A load with a full-retention row lays its kv list as before.
    for name in [
        "qwen3(layers=2,size=0p6b)-bf16-kv-bf16",
        "gemma3(layers=6,size=1b)-bf16-kv-bf16",
    ] {
        let held = laid(name);
        assert!(held.kv().is_some_and(|kv| kv.slot_bytes > 0), "{name}");
        assert_eq!(held.list_pages, 0, "{name}");
    }
}
