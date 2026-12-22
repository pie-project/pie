mod attn;
mod collective;
mod conv;
pub(crate) mod copy;
mod cover;
#[cfg(not(feature = "rocm"))]
mod custom;
#[cfg(feature = "rocm")]
#[path = "dispatch/hip/custom.rs"]
mod custom;
#[cfg(test)]
pub(crate) use custom::refuses_symbol;
mod elemwise;
mod gather;
#[cfg(not(feature = "rocm"))]
mod linear;
#[cfg(feature = "rocm")]
#[path = "dispatch/hip/linear.rs"]
mod linear;
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) mod pack_call;
mod probe;
mod region;
mod sampling;
pub(crate) mod ssm;

/// How many of a stated slab a fire lays, as its kernel takes it: one for
/// each region that asks it (`Ctx::scratch`, keyed by the region), one for
/// each stream its regions run on (`Ctx::scratch_stream`, keyed by the
/// stream's handle), or one for each lane its regions run on
/// (`Ctx::scratch_shared`, keyed by the lane).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Laid {
    Region,
    Stream,
    Shared,
}

/// The named scratch slabs `op`'s dispatch asks of the kernels it runs
/// itself (not a pack's), each slab's bytes, at the rows (`rows`) and
/// widths (`width`) of its values (each held bf16 where `narrowed` says)
/// and a fire of at most `lanes` lanes, each landing at most `snapshots`
/// snapshot rows, on a device whose gated-delta walks `gdn` decides: what
/// a size-only walk lays of them (each [`Laid`] as its take keys it), so
/// what a voxel fit counts before any walk.
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) fn stated_scratch(
    op: &poem_ir::Operation,
    rows: &dyn Fn(poem_ir::ValueId) -> u32,
    width: &dyn Fn(poem_ir::ValueId) -> u32,
    narrowed: &dyn Fn(poem_ir::ValueId) -> bool,
    lanes: u32,
    snapshots: u32,
    gdn: crate::kernels_cuda::ssm_walk::GdnDevice,
) -> Vec<(&'static str, u64, Laid)> {
    let laid = |slabs: Vec<(&'static str, u64)>, laid| {
        slabs
            .into_iter()
            .map(|(name, bytes)| (name, bytes, laid))
            .collect()
    };
    match op {
        poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta {
            qkv,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            y,
            ..
        }) => laid(
            crate::kernels_cuda::ssm::gdn_stated_scratch(
                rows(*qkv),
                // A recorded fire pads its lanes' table to the window's
                // lane capacity, whatever its rows; the scan reads its
                // lanes from the table.
                crate::window::lane_capacity(lanes).max(1),
                // A fire landing snapshots lays a chunk slot for each row of
                // its table, `snapshots` at most across all its lanes: a step
                // lands no more than its body's table holds
                // (`scheduler::batch::snapshot_cap`), and a lane's pass is
                // cut to land no more. (A fire past it walks eagerly and
                // lays a slot for each of its table's rows, up to every
                // lane's (`store::rs` takes `lanes × SNAPSHOTS`): only a
                // caller bypassing the scheduler fires one, past this count.)
                snapshots,
                crate::kernels_cuda::ssm_walk::GdnShape {
                    k_heads: *k_heads,
                    v_heads: *v_heads,
                    k_dim: *k_dim,
                    v_dim: *v_dim,
                },
                // (the walk the device takes, and its output's landing: f32,
                // or bf16 where the load narrowed it, `narrow::gdn_out_bf16`)
                gdn,
                narrowed(*y),
            ),
            // (its planes are taken by the lane: `scratch_shared`)
            Laid::Shared,
        ),
        poem_ir::Operation::Conv(op) => laid(conv::stated_scratch(op, rows, width), Laid::Stream),
        // A product against an MXFP8 or a block-FP8 plane quantizing its
        // rows e4m3: cuBLASLt's block-scaled GEMM where it takes it, the
        // MX one for 32-wide blocks, the FP8 one for 128-wide, whose rows
        // the mma.sync W8A8 kernels quantize where cuBLASLt declines them
        // (a batch's few rows, an Ada's prefill).
        poem_ir::Operation::Linear(poem_ir::Linear::Matmul {
            act,
            quant: Some(poem_ir::ActQuant::E4m3 { gran }),
            scales: Some(_),
            y,
            ..
        }) => {
            let (m, n, k) = (rows(*act), width(*y), width(*act));
            let slabs: Vec<(&'static str, u64)> = match gran {
                128 => (crate::kernels_cuda::linear::gemm::fp8_slabs(m, n, k).into_iter())
                    .chain(crate::kernels_cuda::linear::moe::dense_w8a8_slabs(m, n, k))
                    .collect(),
                _ => crate::kernels_cuda::linear::gemm::mx_slabs(m, n, k).into(),
            };
            laid(slabs, Laid::Stream)
        }
        poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
            q,
            k,
            q_indptr,
            kv_indptr,
            head_dim,
            ..
        }) => {
            let heads = |value| width(value) / (*head_dim).max(1);
            let group_size = heads(*q) / heads(*k).max(1);
            // The groups its tables spell: the shorter table's entries less
            // one, as the dispatch reads them. A table of a lane each a
            // recorded fire pads to the window's lane capacity
            // (`kv::pad_indptr`), so a lane's table spells that many.
            let spelled = |indptr| match rows(indptr).saturating_sub(1) {
                groups if groups == lanes => crate::window::lane_capacity(lanes),
                groups => groups,
            };
            let groups = spelled(*q_indptr).min(spelled(*kv_indptr));
            laid(
                crate::kernels_cuda::attn::ragged::stated_scratch(
                    rows(*q),
                    groups,
                    group_size,
                    *head_dim,
                ),
                Laid::Region,
            )
        }
        // A routed product orders its routes by expert before any select
        // leg runs: one order a region, its work items at the narrowest
        // slice any leg takes.
        poem_ir::Operation::Linear(poem_ir::Linear::IndexedMatmul {
            x,
            bank,
            routes,
            quant,
            ..
        }) => {
            let mut slabs = route_order(rows(*routes), width(*routes), rows(*bank));
            // A select on a block-FP8 bank (or an MXFP4 bank's fp8b128 copy)
            // quantizes its rows e4m3 first, W8A8, and on Hopper's TMA kernel
            // zeroes a ticket its jobs take each fire.
            if matches!(quant, Some(poem_ir::ActQuant::E4m3 { .. })) {
                slabs.extend(crate::kernels_cuda::linear::moe::select_w8a8_slabs(
                    rows(*x),
                    width(*x),
                ));
            }
            slabs
        }
        poem_ir::Operation::Linear(poem_ir::Linear::MatmulGrouped {
            w, routes, groups, ..
        }) => {
            // The bank as the dispatch views it: a group a row where its
            // elements split evenly by the groups, else its own rows.
            let span = u64::from(rows(*w)) * u64::from(width(*w));
            let experts = if *groups != 0 && span.is_multiple_of(u64::from(*groups)) {
                *groups
            } else {
                rows(*w)
            };
            route_order(rows(*routes), width(*routes), experts)
        }
        _ => Vec::new(),
    }
}

/// The route order a routed product of `tokens` rows each routed `fan`
/// ways over a bank of `experts` lays, as its kernel tree states it.
fn route_order(tokens: u32, fan: u32, experts: u32) -> Vec<(&'static str, u64, Laid)> {
    crate::kernels_cuda::linear::moe::stated_route_order(tokens.saturating_mul(fan), experts)
}

/// Dispatches an uncovered `Gather::Rows` over a 1D `Def::Bank(Adapter)`
/// (IA3 / DoRA per-channel scale vector) on either CUDA or ROCm.
pub(crate) fn linear_bank_gather(
    ctx: &crate::kernels_cuda::jit::Ctx,
    bank_ptrs: crate::kernels_cuda::Tensor,
    routes: crate::kernels_cuda::Tensor,
    y: &mut crate::kernels_cuda::Tensor,
) -> Result<(), crate::kernels_cuda::Error> {
    crate::kernels_cuda::linear::lora::bank_gather(ctx, bank_ptrs, routes, y)
}

// The CUDA tree's slabs, each held to the launch that lays it.
#[cfg(all(test, not(feature = "rocm")))]
mod stated_tests {
    use poem_ir::{ActQuant, Linear, Operation, ValueId};

    /// What `op` states of a fire whose values all land f32, on a device
    /// taking the gated-delta scan two launches at half a head (an H100's).
    fn stating(
        op: &Operation,
        rows: &dyn Fn(ValueId) -> u32,
        width: &dyn Fn(ValueId) -> u32,
        lanes: u32,
        snapshots: u32,
    ) -> Vec<(&'static str, u64, super::Laid)> {
        super::stated_scratch(op, rows, width, &|_| false, lanes, snapshots, H100)
    }

    /// An H100's gated-delta walks: the two-launch scan at half a head, 32
    /// rows at most scanned in order.
    const H100: crate::kernels_cuda::ssm_walk::GdnDevice =
        crate::kernels_cuda::ssm_walk::GdnDevice {
            tc5: false,
            fused: true,
            smem_optin: Some(227 * 1024),
            scan_until: 32,
        };

    /// A product against an MXFP8 plane states cuBLASLt's slabs at its
    /// rows: the rows padded to whole 128s, quantized and scaled, and a
    /// 128-row landing tile, each taken a stream.
    #[test]
    fn an_mx_product_states_the_slabs_its_gemm_lays() {
        let (act, w, scales, y) = (ValueId(0), ValueId(1), ValueId(2), ValueId(3));
        let op = Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: Some(scales),
            quant: Some(ActQuant::E4m3 { gran: 32 }),
            logits: false,
            y,
        });
        let rows = |value: ValueId| if value == act { 2321 } else { 0 };
        let width = |value: ValueId| if value == act { 6144 } else { 16384 };
        let stated = stating(&op, &rows, &width, 1, 0);
        let mpad = 2432u64;
        assert_eq!(
            stated,
            [
                ("linear.lt_mx_x", mpad * 6144, super::Laid::Stream),
                (
                    "linear.lt_mx_xs",
                    mpad / 128 * 48 * 512,
                    super::Laid::Stream
                ),
                ("linear.lt_mx_d", 128 * 16384 * 2, super::Laid::Stream),
            ]
        );
        let bf16 = Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            y,
        });
        assert!(stating(&bf16, &rows, &width, 1, 0).is_empty());
    }

    /// A product against a block-FP8 plane states, beside cuBLASLt's slabs,
    /// the e4m3 rows and block exponents the mma.sync W8A8 kernels quantize
    /// where cuBLASLt declines the rows, each taken a stream: a voxel load
    /// running W8A8 products laid them and its fit priced neither.
    #[test]
    fn a_block_fp8_product_states_the_rows_its_w8a8_kernels_quantize() {
        let (act, w, scales, y) = (ValueId(0), ValueId(1), ValueId(2), ValueId(3));
        let op = Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: Some(scales),
            quant: Some(ActQuant::E4m3 { gran: 128 }),
            logits: false,
            y,
        });
        let rows = |value: ValueId| if value == act { 256 } else { 0 };
        let width = |value: ValueId| if value == act { 2048 } else { 6144 };
        let stated = stating(&op, &rows, &width, 1, 0);
        for slab in [
            ("linear.fp8_w8a8_x", 256 * 2048, super::Laid::Stream),
            ("linear.fp8_w8a8_xe", 256 * 16, super::Laid::Stream),
            // (its K split's partials, at the eight splits it clamps to)
            (
                "linear.fp8_w8a8_part",
                8 * 256 * 6144 * 4,
                super::Laid::Stream,
            ),
        ] {
            assert!(stated.contains(&slab), "{stated:?}");
        }
        // A select on a block-FP8 bank quantizes its rows the same way; one
        // on a bf16 bank lays nothing of it.
        let routed = |quant: Option<ActQuant>| {
            Operation::Linear(Linear::IndexedMatmul {
                x: act,
                bank: w,
                bias: None,
                routes: scales,
                input_scales: None,
                quantized: quant.is_some(),
                quant,
                y,
            })
        };
        let stated = stating(
            &routed(Some(ActQuant::E4m3 { gran: 128 })),
            &rows,
            &width,
            1,
            0,
        );
        assert!(
            stated.contains(&("linear.fp8_w8a8_x", 256 * 2048, super::Laid::Stream)),
            "{stated:?}"
        );
        let plain = stating(&routed(None), &rows, &width, 1, 0);
        assert!(
            plain
                .iter()
                .all(|(name, ..)| !name.starts_with("linear.fp8")),
            "{plain:?}"
        );
    }

    /// A ragged attention whose tables spell more groups than it has query
    /// rows (a tiling's table, its last bound repeated to its carve's end)
    /// states the schedule its dispatch lays for each of those groups, not
    /// one a row: wan2's tiled decode at a 940-row top laid 1116672 bytes
    /// of the 1028160 its fit counted.
    #[test]
    fn a_ragged_attention_states_the_schedule_of_every_group_its_tables_spell() {
        use crate::kernels_cuda::attn::ragged::{SCHEDULE, padded_work_items, schedule_bytes};
        let (q, k, v, q_indptr, kv_indptr, o) = (
            ValueId(0),
            ValueId(1),
            ValueId(2),
            ValueId(3),
            ValueId(4),
            ValueId(5),
        );
        let op = Operation::Attn(poem_ir::Attn::Ragged {
            q,
            k,
            v,
            q_indptr,
            kv_indptr,
            mask: poem_ir::RaggedMask::None,
            head_dim: 128,
            kv_heads: 12,
            sm_scale: 1.0,
            o,
        });
        let (rows_q, groups) = (940u32, 6000u32);
        let rows = |value: ValueId| match value {
            v if v == q_indptr => groups + 1,
            v if v == kv_indptr => groups + 9,
            _ => rows_q,
        };
        let width = |_: ValueId| 12 * 128;
        let stated = stating(&op, &rows, &width, 1, 0);
        let bytes = schedule_bytes(rows_q, groups, 1, 128);
        assert_eq!(stated, [(SCHEDULE, bytes, super::Laid::Region)]);
        // Each group the tables spell pads its last tile: the tables hold
        // the items the kernel schedules, past one group a row.
        let padded = padded_work_items(rows_q, groups, 1, 128);
        assert!(padded > padded_work_items(rows_q, rows_q, 1, 128));
        assert!(bytes > schedule_bytes(rows_q, rows_q, 1, 128));
        assert!(bytes >= 3 * padded * 4 + padded);
    }

    /// A gated-delta scan states the chunk slots its fused walk lays: a
    /// part chunk for each lane of the table a recorded fire pads to the
    /// lane capacity, and one for each snapshot row the fire lands, the
    /// fire's 16 at most across all its lanes (a step lands no more than its
    /// body's table holds); never more of them than the fire has rows. At
    /// 4 lanes of 2048 rows, the slots past the rows' chunks are 8 + 16.
    #[test]
    fn a_gated_delta_scan_states_a_chunk_slot_for_each_snapshot_it_lands() {
        use crate::kernels_cuda::ssm_slots::chunk_slots;
        let (qkv, z, gates, state, y) =
            (ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4));
        let op = Operation::Ssm(poem_ir::Ssm::GatedDelta {
            qkv,
            z,
            gates,
            state,
            k_heads: 16,
            v_heads: 32,
            k_dim: 128,
            v_dim: 128,
            householder: 1,
            y,
        });
        let rows = |_: ValueId| 2048;
        // (`qkv`'s row: the keys and queries, then the values)
        let width = |value: ValueId| if value == qkv { 8192 } else { 1 };
        let slots = |stated: Vec<(&'static str, u64, super::Laid)>| {
            stated
                .into_iter()
                .find(|(name, _, _)| *name == "attn.ssm_gdn_chunk_p")
                .map(|(_, bytes, _)| bytes / (32 * 64 * 64 * 2))
        };
        let (lanes, snapshots) = (4, crate::store::rs::SNAPSHOTS);
        let stated = stating(&op, &rows, &width, lanes, snapshots);
        assert_eq!(slots(stated), Some(u64::from(2048 / 64 + 8 + snapshots)));
        assert_eq!(chunk_slots(2048, 8, 4 * snapshots), 2048 / 64 + 8 + 64);
        // a fire of few rows takes no slot for snapshots past them
        assert_eq!(chunk_slots(8, 1024, 16), 1 + 1024 + 8);
        let quiet = stating(&op, &rows, &width, lanes, 0);
        assert_eq!(slots(quiet), Some(2048 / 64 + 8));
    }

    /// A routed product states the route order it lays before any select
    /// leg: its routes' order, its experts' offsets and the work items of
    /// the narrowest slice any leg takes, which spells the most of them. A
    /// grouped product's bank is a group a row where its elements split
    /// evenly by the groups.
    #[test]
    fn a_routed_product_states_its_route_order() {
        use crate::kernels_cuda::linear::moe::{NARROWEST_SLICE, ORDER, route_order_bytes};
        let (x, bank, routes, y) = (ValueId(0), ValueId(1), ValueId(2), ValueId(3));
        let indexed = Operation::Linear(Linear::IndexedMatmul {
            x,
            bank,
            bias: None,
            routes,
            input_scales: None,
            quantized: false,
            quant: None,
            y,
        });
        let rows = |value: ValueId| match value {
            v if v == routes => 300,
            v if v == bank => 64,
            _ => 2400,
        };
        let width = |value: ValueId| if value == routes { 8 } else { 1024 };
        let bytes = route_order_bytes(2400, 64, NARROWEST_SLICE);
        assert_eq!(
            stating(&indexed, &rows, &width, 1, 0),
            [(ORDER, bytes, super::Laid::Region)]
        );
        for slice in [16, 32, 64, 128, 256] {
            assert!(route_order_bytes(2400, 64, slice) < bytes);
        }
        let grouped = |groups| {
            Operation::Linear(Linear::MatmulGrouped {
                x,
                w: bank,
                routes,
                groups,
                y,
            })
        };
        let bytes = |experts| route_order_bytes(2400, experts, NARROWEST_SLICE);
        assert_eq!(
            stating(&grouped(4), &rows, &width, 1, 0),
            [(ORDER, bytes(4), super::Laid::Region)]
        );
        assert_eq!(
            stating(&grouped(3), &rows, &width, 1, 0),
            [(ORDER, bytes(64), super::Laid::Region)]
        );
    }

    /// A ragged attention over a lane's tables states the schedule of every
    /// lane a recorded fire pads them to. wan2 1.3B's boot at a 940-row top
    /// of 512 lanes walked its self-attentions at the tables' padded 1025
    /// entries, 13328 bytes each (16 heads of 64), and refused against a
    /// ledger that priced the 513 entries a fire of 512 lanes spells, 12240.
    #[test]
    fn a_ragged_attention_states_the_schedule_of_the_lanes_its_tables_are_padded_to() {
        use crate::kernels_cuda::attn::ragged::{SCHEDULE, schedule_bytes};
        let (q, k, v, indptr, o) = (ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4));
        let op = Operation::Attn(poem_ir::Attn::Ragged {
            q,
            k,
            v,
            q_indptr: indptr,
            kv_indptr: indptr,
            mask: poem_ir::RaggedMask::None,
            head_dim: 64,
            kv_heads: 16,
            sm_scale: 1.0,
            o,
        });
        let (top, lanes) = (940u32, 512u32);
        let rows = |value: ValueId| if value == indptr { lanes + 1 } else { top };
        let width = |_: ValueId| 16 * 64;
        let stated = stating(&op, &rows, &width, lanes, 0);
        assert_eq!(stated, [(SCHEDULE, 13328, super::Laid::Region)]);
        assert_eq!(schedule_bytes(top, 2 * lanes, 1, 64), 13328);
        assert_eq!(schedule_bytes(top, lanes, 1, 64), 12240);
    }
}
