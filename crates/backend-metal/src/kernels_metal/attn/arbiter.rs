use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::{KvPool, RaggedTensor, Tensor};
use crate::kernels_metal::tuning::Tuning;

use super::{DecodePlan, Paged, PrefillPlan, SDPA_TILE, kv_heads_agree, lse_plane, tiled, vector};

const MMA_HEAD_DIM: u32 = 64;

const MMA_THREADS: u32 = 128;

const MMA_ENTRY: &str = "sdpa_paged_mma_bfloat16_d_64";

const MMA_LSE_ENTRY: &str = "sdpa_paged_mma_lse_bfloat16_d_64";

/// The wide heads' simdgroup-matrix kernels, a 128-wide slice of the head a
/// simdgroup and four row groups: as many threads as the head is wide.
const MMA_WIDE: [(u32, &str, &str); 3] = [
    (
        128,
        "sdpa_paged_mma_wide_bfloat16_d_128",
        "sdpa_paged_mma_wide_lse_bfloat16_d_128",
    ),
    (
        256,
        "sdpa_paged_mma_wide_bfloat16_d_256",
        "sdpa_paged_mma_wide_lse_bfloat16_d_256",
    ),
    (
        512,
        "sdpa_paged_mma_wide_bfloat16_d_512",
        "sdpa_paged_mma_wide_lse_bfloat16_d_512",
    ),
];

const MMA_FILE: &str = "attn/sdpa_paged_mma.metal";

/// The kv page sizes the MPP prompt kernel serves over a bf16 pool: a
/// 32-key tile is one page of 32, or two of 16 read by their own addresses.
pub const MPP_PAGE_SIZES: [i32; 2] = [16, 32];

/// The kernel family a prompt (tiled rows, causal, no lse) of a
/// `head_dim`-wide head attends through over a pool of `page_size`-token
/// pages: what [`arbitrate`] picks past the q8 and the vector cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillForm {
    /// The MPP tensor-op kernel (`sdpa.prefill = "mpp"`).
    Mpp,
    /// The simdgroup-matrix kernel ([`should_mma`]).
    Mma,
    /// The scalar tiled kernel.
    Tiled,
}

/// [`PrefillForm`] for a head width and a pool's page size under `tuning`,
/// by the arbiter's own tests, so a load can say once which form its
/// prompts take, and why a profile's `sdpa.prefill = "mpp"` is not it:
/// the MPP kernel serves 64-, 128- and 256-wide heads over 16- and
/// 32-token pages ([`MPP_PAGE_SIZES`]), and where `sdpa.register` is on its
/// register-fed kernel 512-wide ones too; a pool of other pages falls
/// through to the next form.
#[must_use]
pub fn prefill_form(head_dim: u32, page_size: i32, tuning: &Tuning) -> PrefillForm {
    if tuning.sdpa_mpp()
        && (super::q8::mpp_serves(head_dim, page_size)
            || super::q8::register_only(head_dim, page_size, tuning.sdpa_mpp_rows().register))
    {
        PrefillForm::Mpp
    } else if should_mma(head_dim, tuning) {
        PrefillForm::Mma
    } else {
        PrefillForm::Tiled
    }
}

#[must_use]
pub fn should_tile(rows: u32, requests: u32, tuning: &Tuning) -> bool {
    rows / requests.max(1) >= tuning.sdpa_tile_rows_per_request()
}

#[must_use]
pub fn should_mma(head_dim: u32, tuning: &Tuning) -> bool {
    // The plain and the lse kernels are stamped at 64, 128, 256 and 512.
    tuning.sdpa_mma() && (head_dim == MMA_HEAD_DIM || MMA_WIDE.iter().any(|w| w.0 == head_dim))
}

/// The row counts where one request's attention may change its kernel under
/// `tuning`: a load's walk visits each beside the matmul bands.
pub fn row_starts(tuning: &Tuning) -> Vec<u32> {
    let (mpp, split) = (tuning.sdpa_mpp_rows(), super::split::ROWS);
    let tile = tuning.sdpa_tile_rows_per_request();
    let mpp = [mpp.from, mpp.direct_from, mpp.paired_below];
    [&[tile, split.start, split.end][..], &mpp].concat()
}

fn as_decode(plan: &PrefillPlan, mask: Tensor) -> DecodePlan {
    DecodePlan {
        positions: plan.positions,
        request_of_token: plan.request_of_token,
        mask,
        mask_enabled: plan.mask_enabled,
        mask_stride: plan.mask_stride,
    }
}

#[allow(clippy::too_many_arguments)]
fn mma(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    plan: &PrefillPlan,
    mask: Tensor,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Option<Tensor>,
) -> Result<(), Error> {
    let shape = Paged::of(op, q, pool, window, true, head_dim)?;
    let (threads, plain, with_lse) = match MMA_WIDE.iter().find(|w| w.0 == head_dim) {
        Some(&(width, plain, with_lse)) => (width, plain, with_lse),
        None => (MMA_THREADS, MMA_ENTRY, MMA_LSE_ENTRY),
    };
    let lanes = shape.q_heads.checked_mul(threads).ok_or_else(|| {
        refuse(
            op,
            format!(
                "the grid will not launch: {} query heads, one {threads}-thread group each",
                shape.q_heads
            ),
        )
    })?;
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(op, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(op, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
        stated(op, shape.rows)?.arg(),
    ];
    let entry = match lse {
        None => plain,
        Some(lse) => {
            lse_plane(op, lse, &shape);
            args.push(lse.arg_mut());
            with_lse
        }
    };
    args.extend(pool.page_args());
    ctx.fire(
        Fire::at(MMA_FILE, entry).apply(Grid::of(
            [lanes, shape.rows.div_ceil(SDPA_TILE).max(1), 1],
            [threads, 1, 1],
        )),
        &args,
    )
}

#[allow(clippy::too_many_arguments)]
fn arbitrate(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    plan: &PrefillPlan,
    mask: Tensor,
    window: Option<u32>,
    causal: bool,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Option<Tensor>,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    if super::q8::enabled(pool, head_dim) {
        return super::q8::attention(
            ctx,
            op,
            q,
            pool,
            &as_decode(plan, mask),
            window,
            causal,
            head_dim,
            sm_scale,
            o,
            lse,
            tuning.sdpa_mpp() && should_tile(q.rows, requests, tuning),
            tuning.sdpa_mpp_rows(),
        );
    }
    if !should_tile(q.rows, requests, tuning) {
        return vector(
            ctx,
            op,
            q,
            pool,
            &as_decode(plan, mask),
            window,
            causal,
            head_dim,
            sm_scale,
            o,
            lse,
            tuning,
        );
    }
    if tuning.sdpa_mpp()
        && super::q8::mpp_fits(
            q,
            pool,
            head_dim,
            causal,
            lse.is_some(),
            tuning.sdpa_mpp_rows(),
        )
    {
        return super::q8::attention(
            ctx,
            op,
            q,
            pool,
            &as_decode(plan, mask),
            window,
            causal,
            head_dim,
            sm_scale,
            o,
            lse,
            true,
            tuning.sdpa_mpp_rows(),
        );
    }
    if causal && should_mma(head_dim, tuning) {
        return mma(
            ctx, op, q, pool, plan, mask, window, head_dim, sm_scale, o, lse,
        );
    }
    tiled(
        ctx, op, q, pool, plan, mask, window, causal, head_dim, sm_scale, o, lse, tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prefill(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: Tensor,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    arbitrate(
        ctx, OP, q.data, pool, plan, plan.mask, window, true, head_dim, sm_scale, o, None,
        requests, tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_lse(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Tensor,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    arbitrate(
        ctx,
        OP,
        q.data,
        pool,
        plan,
        plan.mask,
        window,
        true,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        requests,
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn masked(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    mask: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    causal: bool,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    if mask.dtype != dtype::Dtype::U8 {
        return Err(refuse(
            OP,
            format!(
                "the mask this op states is {:?}, and the shader reads packed u8 mask planes",
                mask.dtype
            ),
        ));
    }
    arbitrate(
        ctx, OP, q.data, pool, plan, mask, window, causal, head_dim, sm_scale, o, None, requests,
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn masked_lse(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    mask: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    causal: bool,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Tensor,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    if mask.dtype != dtype::Dtype::U8 {
        return Err(refuse(
            OP,
            format!(
                "the mask this op states is {:?}, and the shader reads packed u8 mask planes",
                mask.dtype
            ),
        ));
    }
    arbitrate(
        ctx,
        OP,
        q.data,
        pool,
        plan,
        mask,
        window,
        causal,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        requests,
        tuning,
    )
}

/// Decode rows (a speculative verify or a drafter's block) through the split where
/// `kernel.sdpa.split_bf16` says, as Splash attends its verify and draft rows: one
/// threadgroup a KV head and history slice, each page read once for every grouped query
/// head of the tile's eight rows. Anything the split does not seat takes the vector decode.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_scratch(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    q: Tensor,
    plan: &DecodePlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    requests: u32,
    partials: &dyn Fn(u32, u32) -> Option<Tensor>,
) -> Result<(), Error> {
    if tuning.sdpa_split_bf16()
        && q.rows >= 8
        && super::split::try_tables(
            ctx,
            q,
            pool,
            &super::split::Tables {
                positions: plan.positions,
                request_of_token: plan.request_of_token,
                mask: plan.mask,
                mask_enabled: plan.mask_enabled,
                mask_stride: plan.mask_stride,
            },
            window,
            true,
            head_dim,
            sm_scale,
            o,
            requests,
            partials,
            tuning.sdpa_split(),
            true,
        )?
    {
        return Ok(());
    }
    super::decode(ctx, tuning, q, plan, pool, window, head_dim, sm_scale, o)
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_with_scratch(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: Tensor,
    requests: u32,
    tuning: &Tuning,
    partials: &dyn Fn(u32, u32) -> Option<Tensor>,
) -> Result<(), Error> {
    if (tuning.sdpa_mpp() || tuning.sdpa_split_bf16())
        && super::split::try_paged(
            ctx,
            q.data,
            pool,
            plan,
            plan.mask,
            window,
            true,
            head_dim,
            sm_scale,
            o,
            requests,
            partials,
            tuning.sdpa_split(),
            tuning.sdpa_split_bf16(),
        )?
    {
        return Ok(());
    }

    prefill(
        ctx, q, plan, pool, window, head_dim, kv_heads, sm_scale, o, requests, tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn masked_with_scratch(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    mask: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    causal: bool,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    requests: u32,
    tuning: &Tuning,
    partials: &dyn Fn(u32, u32) -> Option<Tensor>,
) -> Result<(), Error> {
    if (tuning.sdpa_mpp() || tuning.sdpa_split_bf16())
        && super::split::try_paged(
            ctx,
            q.data,
            pool,
            plan,
            mask,
            window,
            causal,
            head_dim,
            sm_scale,
            o,
            requests,
            partials,
            tuning.sdpa_split(),
            tuning.sdpa_split_bf16(),
        )?
    {
        return Ok(());
    }

    masked(
        ctx, q, plan, mask, pool, window, causal, head_dim, sm_scale, o, requests, tuning,
    )
}

/// The wide heads' relative-bias prompt kernels (`sdpa_paged_mma_wide`
/// with Inkling's bias and log scale): `(head width, with lse, without)`.
const MMA_WIDE_REL: [(u32, &str, &str); 2] = [
    (
        128,
        "sdpa_paged_mma_wide_rel_bfloat16_d_128",
        "sdpa_paged_mma_wide_rel_nolse_bfloat16_d_128",
    ),
    (
        256,
        "sdpa_paged_mma_wide_rel_bfloat16_d_256",
        "sdpa_paged_mma_wide_rel_nolse_bfloat16_d_256",
    ),
];

/// [`super::relative_lse`] over a prompt's rows or a decode's: a prompt of
/// enough rows a request (`should_tile`) over a bf16 pool reads each key
/// block once for 32 rows through the simdgroup-matrix kernel; fewer rows,
/// or a head width it is not stamped at, take the vector decode.
#[allow(clippy::too_many_arguments)]
pub fn relative_prefill_lse(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    bias: Tensor,
    rel: poem_ir::Relative,
    o: Tensor,
    lse: Option<Tensor>,
    requests: u32,
    tuning: &Tuning,
) -> Result<(), Error> {
    const OP: &str = "attn.paged";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    let q = q.data;
    let tiles = should_tile(q.rows, requests, tuning)
        && tuning.sdpa_mma()
        && q.dtype == dtype::Dtype::Bf16
        && pool.keys.dtype == dtype::Dtype::Bf16
        && !super::q8::enabled(pool, head_dim);
    let Some(&(threads, with_lse, bare)) = MMA_WIDE_REL
        .iter()
        .find(|w| w.0 == head_dim)
        .filter(|_| tiles)
    else {
        return super::relative_lse(
            ctx,
            q,
            pool,
            &as_decode(plan, plan.mask),
            window,
            head_dim,
            sm_scale,
            bias,
            rel,
            o,
            lse,
        );
    };
    debug_assert!(
        o.rows == q.rows && o.width == q.width && o.dtype == q.dtype,
        "the attention lands one output row per query row"
    );
    let shape = Paged::of(OP, q, pool, window, true, head_dim)?;
    debug_assert!(
        bias.dtype == dtype::Dtype::F32
            && bias.rows == q.rows
            && u64::from(bias.width) == u64::from(shape.q_heads) * u64::from(rel.extent),
        "`{OP}`'s relative bias is `extent` f32 a head a row"
    );
    let lanes = shape.q_heads.checked_mul(threads).ok_or_else(|| {
        refuse(
            OP,
            format!(
                "the grid will not launch: {} query heads, one {threads}-thread group each",
                shape.q_heads
            ),
        )
    })?;
    let (entry, lse_arg) = match lse {
        Some(lse) => {
            lse_plane(OP, lse, &shape);
            (with_lse, lse.arg_mut())
        }
        None => (bare, ctx.absent()?),
    };
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(OP, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(OP, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        plan.mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
        stated(OP, shape.rows)?.arg(),
        lse_arg,
    ];
    args.extend(pool.page_args());
    args.extend([
        bias.arg(),
        stated(OP, rel.extent)?.arg(),
        (rel.log_floor as f32).arg(),
        rel.log_alpha.arg(),
    ]);
    ctx.fire(
        Fire::at(MMA_FILE, entry).apply(Grid::of(
            [lanes, shape.rows.div_ceil(SDPA_TILE).max(1), 1],
            [threads, 1, 1],
        )),
        &args,
    )
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_fragment_map_gives_each_row_four_lanes_and_one_writer() {
        let map = |lid: u32| -> (u32, u32) {
            let qid = lid / 4;
            ((qid & 4) + ((lid / 2) % 4), (qid & 2) * 2 + (lid % 2) * 2)
        };
        let mut rows: [Vec<(u32, u32)>; 8] = Default::default();
        for lid in 0..32u32 {
            let (fm, col) = map(lid);
            assert!(fm < 8, "lane {lid} claims fragment row {fm}");
            rows[fm as usize].push((lid, col));
        }
        for (fm, lanes) in rows.iter().enumerate() {
            assert_eq!(lanes.len(), 4, "row {fm} is not four lanes wide");

            for &(lid, _) in lanes {
                assert!(lanes.iter().any(|&(o, _)| o == lid ^ 1), "row {fm}: xor 1");
                assert!(lanes.iter().any(|&(o, _)| o == lid ^ 8), "row {fm}: xor 8");
            }

            let writers = lanes.iter().filter(|&&(_, col)| col == 0).count();
            assert_eq!(writers, 1, "row {fm} publishes its lse {writers} times");
            let mut cols: Vec<u32> = lanes.iter().flat_map(|&(_, c)| [c, c + 1]).collect();
            cols.sort_unstable();
            assert_eq!(cols, (0..8).collect::<Vec<_>>(), "row {fm} is not covered");
        }
    }

    /// Every row count up to a lone rung's top attends through a kernel the
    /// load's walk fires, under each checked-in profile.
    #[test]
    fn every_row_count_attends_through_a_kernel_the_walk_builds() {
        use super::*;
        use dtype::Dtype::{Bf16, F32, I32, U8, U32};
        let t = |rows, width, dtype| Tensor::new(1, rows, width, dtype);
        let chips = ["", "Apple M1 Max", "Apple M4 Pro", "Apple M5 Pro"];
        for case in 0..384 {
            let (family, chip) = (7 + case as u32 % 4, chips[case / 4 % 4]);
            let (dim, q8) = ([64, 128, 256, 512][case / 16 % 4], case / 64 % 2 == 1);
            let page_size = [16, 32, 128][case / 128];
            let facts = crate::chip::facts(family, Some(16), 8, false);
            let profile = crate::chip::resolve(chip, &facts, None).0;
            let tuning = Tuning::new(profile, false, Some(16)).with_family(family);
            let kv = t(4096, 4 * dim, Bf16);
            let (page_indices, page_indptr) = (t(64, 1, U32), t(2, 1, U32));
            let (seq_stride, head_stride) = (u64::from(4 * dim), u64::from(dim));
            let pool = KvPool {
                keys: kv,
                values: kv,
                page_indices,
                page_indptr,
                page_size,
                seq_stride,
                head_stride,
                q8,
                page_stride: [0; 2],
            }
            .paged_densely();
            let kernel = |rows| {
                let (data, i32s) = (t(rows, 8 * dim, Bf16), t(rows, 1, I32));
                let plan = PrefillPlan {
                    positions: i32s,
                    last_page_len: i32s,
                    request_of_token: i32s,
                    mask: t(rows, 64, U8),
                    mask_enabled: t(rows, 1, U32),
                    mask_stride: 64,
                };
                let q = RaggedTensor {
                    data,
                    indptr: t(2, 1, I32),
                };
                let probe = crate::kernels_metal::probe::Probe::default();
                let room = |rows, width| Some(t(rows, width, F32));
                prefill_with_scratch(
                    &probe, q, &plan, &pool, None, dim, 4, 1.0, data, 1, &tuning, &room,
                )
                .expect("it attends");
                probe.fires()[0].0.entrypoint
            };
            let mut starts = crate::kernels_metal::linear::gemm::row_bands(&tuning);
            starts.extend(row_starts(&tuning));
            let tops = crate::rates::lattice_rows();
            let kernels: Vec<_> = (1..=tops[tops.len() - 1]).map(kernel).collect();
            for top in tops {
                let fired = (1..=top).filter(|n| *n == top || starts.contains(n));
                let built: Vec<_> = fired.map(|n| kernels[n as usize - 1]).collect();
                let unbuilt = (1..=top).find(|n| !built.contains(&kernels[*n as usize - 1]));
                assert_eq!(
                    unbuilt, None,
                    "{top} rows, {chip} family {family}, {dim}-wide heads, {page_size}-token pages, q8 {q8}"
                );
            }
        }
    }
}
