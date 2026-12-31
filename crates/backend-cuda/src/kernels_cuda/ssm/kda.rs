//! Host-only: fallback launcher and RS-carried/fold helpers for `kernels/cuda/ssm/kda.cu`
//! (owned on CUDA by `kernels/cuda/ssm/ssm.poem`).

use super::*;
use crate::kernels_cuda::jit::kernel;
use crate::kernels_cuda::ssm::kda_chunk::kda_chunked_mma;

const KDA: &str = "ssm/kda.cu";

const fn kda_shmem(d: u32) -> u32 {
    3u32.saturating_mul(d).saturating_mul(FLOAT)
}

#[derive(Clone, Copy)]
pub(crate) struct Kda {
    pub(super) n: u32,
    pub(super) heads: u32,
    pub(super) head_dim: u32,
    pub(super) width: u32,
}

#[derive(Clone, Copy)]
struct KdaStaged {
    q_norm: u64,
    k_norm: u64,
    v: u64,
    gate: u64,
    beta: u64,
}

impl Kda {
    fn of(
        op: &'static str,
        mixed: Tensor,
        f: Tensor,
        b: Tensor,
        y: &Tensor,
        heads: u32,
        head_dim: u32,
    ) -> Result<Self, Error> {
        nonzero(op, "the KDA heads this statement states", heads)?;
        nonzero(op, "the KDA head width this statement states", head_dim)?;
        let width = heads.checked_mul(head_dim).ok_or_else(|| {
            refuse(
                op,
                format!("the KDA plane will not size: {heads} heads x {head_dim} wide"),
            )
        })?;
        debug_assert_eq!(
            u64::from(mixed.width),
            3 * u64::from(width),
            "the post-convolution `[q | k | v]` row is three head planes"
        );
        debug_assert!(
            f.rows == mixed.rows && f.width == width,
            "the forget projection's row is one head plane"
        );
        debug_assert!(
            b.rows == mixed.rows && b.width == heads,
            "the beta projection's row is one entry per head"
        );
        debug_assert!(
            y.rows == mixed.rows && y.width == width,
            "the recurrence lands one head plane per row"
        );
        nonzero(op, "rows", mixed.rows)?;
        Ok(Self {
            n: mixed.rows,
            heads,
            head_dim,
            width,
        })
    }

    /// A prefill's scan walks each head's `D x D` state in place, a row after
    /// another (a step's one row lands or not), so a fire in which
    /// some row may not fold its boundary (no fold asked, or a predicate
    /// naming the lanes that do) gets a working copy per row and head; a
    /// fire that folds everywhere walks the slots themselves.
    fn work(
        self,
        ctx: &Ctx,
        op: &'static str,
        state: &RecurrentPool,
        rows: u32,
    ) -> Result<u64, Error> {
        if state.write_state && state.write_state_mask.is_absent() {
            return Ok(0);
        }
        let cells = u64::from(self.head_dim) * u64::from(self.head_dim);
        plane(
            ctx,
            op,
            "attn.ssm_kda_work",
            u64::from(rows) * u64::from(self.heads) * cells,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stage(
        self,
        ctx: &Ctx,
        op: &'static str,
        mixed: Tensor,
        f: Tensor,
        b: Tensor,
        dt_bias: Tensor,
        a_log: Tensor,
        norm_eps: f32,
        gate_floor: f32,
    ) -> Result<KdaStaged, Error> {
        const PLANES: u32 = 3;
        let elem = conv1d::element(op, mixed.dtype)?;

        let wide = u64::from(self.n) * u64::from(self.width);
        let decay = u64::from(self.n) * u64::from(self.heads);

        let qkv = plane(ctx, op, "attn.ssm_kda_qkv", 3 * wide)?;
        let gb = plane(ctx, op, "attn.ssm_kda_gates", wide + decay)?;
        let staged = KdaStaged {
            q_norm: qkv,
            k_norm: qkv + wide * u64::from(FLOAT),
            v: qkv + 2 * wide * u64::from(FLOAT),
            gate: gb,
            beta: gb + wide * u64::from(FLOAT),
        };

        ctx.fire(
            op,
            // A warp a head where the row is whole heads (a decode's row over
            // the card), else a block a plane.
            if self.head_dim > 0 && self.width.is_multiple_of(self.head_dim) {
                Fire::at(kernel(
                    KDA,
                    &format!("::pie::ssm::kda_qkv_prep_heads<{elem}, 128>"),
                ))
                .apply(
                    Launch::grid(
                        [
                            self.n,
                            PLANES,
                            (self.width / self.head_dim).div_ceil(PREP_BLOCK / WARP),
                        ],
                        [PREP_BLOCK, 1, 1],
                    )
                    .programmatic(ctx.tuning().pdl()),
                )
            } else {
                Fire::at(kernel(
                    KDA,
                    &format!("::pie::ssm::kda_qkv_prep<{elem}, 128>"),
                ))
                .apply(Launch::grid([self.n, PLANES, 1], [PREP_BLOCK, 1, 1]))
            },
            &[
                mixed.arg(),
                ArgValue::Ptr(staged.q_norm),
                ArgValue::Ptr(staged.k_norm),
                ArgValue::Ptr(staged.v),
                stated(op, self.width)?.arg(),
                stated(op, self.head_dim)?.arg(),
                norm_eps.arg(),
                ctx.stage(),
            ],
        )?;
        // A row a block, four channels a thread.
        let gates = if self.head_dim.is_multiple_of(4) {
            Fire::at(kernel(
                KDA,
                &format!("::pie::ssm::kda_gate_beta_rows<{elem}>"),
            ))
            .apply(
                Launch::grid([self.n, self.width.div_ceil(1024), 1], [256, 1, 1])
                    .programmatic(ctx.tuning().pdl()),
            )
        } else {
            Fire::at(kernel(KDA, &format!("::pie::ssm::kda_gate_beta<{elem}>"))).apply(
                Launch::grid(
                    [self.n, self.heads, 1],
                    [self.head_dim.clamp(WARP, PREP_BLOCK), 1, 1],
                ),
            )
        };
        ctx.fire(
            op,
            gates,
            &[
                f.arg(),
                b.arg(),
                a_log.arg(),
                dt_bias.arg(),
                ArgValue::Ptr(staged.gate),
                ArgValue::Ptr(staged.beta),
                stated(op, self.n)?.arg(),
                stated(op, self.heads)?.arg(),
                stated(op, self.head_dim)?.arg(),
                gate_floor.arg(), // the decay's lower bound; zero leaves it unbounded
                ctx.stage(),
            ],
        )?;
        Ok(staged)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda(
    ctx: &Ctx,
    mixed: Tensor,
    f: Tensor,
    b: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    state: &RecurrentPool,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.kda";

    const STEP_BLOCK: u32 = 256;

    let elem = conv1d::element(OP, mixed.dtype)?;
    debug_assert_eq!(dt_bias.dtype, Dtype::F32, "`{OP}` reads an f32 decay bias");
    debug_assert_eq!(a_log.dtype, Dtype::F32, "`{OP}` reads an f32 decay bank");
    debug_assert_eq!(y.dtype, Dtype::F32, "`{OP}` lands an f32 accumulator");
    let shape = Kda::of(OP, mixed, f, b, y, heads, head_dim)?;
    f32_state(OP, state)?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, heads)?;
    seated(OP, state, "kda_step", true, false, false)?;
    if ctx.tuning().ssm_kda_step_fused() && matches!(shape.head_dim, 32 | 64 | 128) {
        // Enough blocks to fill the device twice: each (row, head) split
        // over up to eight slices of its value rows.
        let sms = ctx.multiprocessors().unwrap_or(148);
        let blocks = shape.n.saturating_mul(shape.heads).max(1);
        let splits = (2 * sms)
            .div_ceil(blocks)
            .clamp(1, 8)
            .min(shape.head_dim.max(1));
        return ctx.fire(
            OP,
            Fire::at(kernel(
                KDA,
                &format!(
                    "::pie::ssm::kda_step_fused<{elem}, {}>",
                    shape.head_dim / WARP
                ),
            ))
            .apply(
                Launch::grid([shape.n, shape.heads, splits], [STEP_BLOCK, 1, 1])
                    .smem(kda_shmem(shape.head_dim) + shape.head_dim * FLOAT),
            ),
            &[
                mixed.arg(),
                f.arg(),
                b.arg(),
                a_log.arg(),
                dt_bias.arg(),
                gate_floor.arg(),
                norm_eps.arg(),
                rows.arg(),
                y.arg(),
                stated(OP, shape.heads)?.arg(),
                stated(OP, shape.head_dim)?.arg(),
                state.write_state.arg(),
                state.write_state_mask.arg(),
                ctx.stage(),
            ],
        );
    }
    let staged = shape.stage(ctx, OP, mixed, f, b, dt_bias, a_log, norm_eps, gate_floor)?;
    ctx.fire(
        OP,
        Fire::at(kernel(KDA, "::pie::ssm::kda_step")).apply(
            Launch::grid(
                [
                    shape.heads * kda_step_splits(ctx, shape.n, shape.heads),
                    shape.n,
                    1,
                ],
                [STEP_BLOCK / 2, 1, 1],
            )
            .smem(kda_shmem(shape.head_dim))
            .programmatic(ctx.tuning().pdl()),
        ),
        &[
            ArgValue::Ptr(staged.q_norm),
            ArgValue::Ptr(staged.k_norm),
            ArgValue::Ptr(staged.v),
            ArgValue::Ptr(staged.gate),
            ArgValue::Ptr(staged.beta),
            rows.arg(),
            y.arg(),
            stated(OP, shape.heads)?.arg(),
            stated(OP, shape.head_dim)?.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            ctx.stage(),
        ],
    )
}

/// [`kda`] over each lane's carried rows then its own ([`Carry`]), the
/// carried rows read as a linear attention from the committed state: their
/// forget and beta rows, keys and corrected values (planes 0 to 3) as
/// decay-weighted dots against the own row's q and k; each head's state
/// rows, a warp's four in registers, folded through the lane's commit
/// length. The own row's forget, beta and corrected value land in the
/// lane's buffer. Heads 32, 64 or 128 wide only.
#[allow(clippy::too_many_arguments)]
pub fn kda_carried(
    ctx: &Ctx,
    mixed: Tensor,
    f: Tensor,
    b: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    state: &RecurrentPool,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
    y: &mut Tensor,
    carry: &Carry,
) -> Result<(), Error> {
    const OP: &str = "ssm.kda";
    /// Eight warps of four state rows each.
    const STEP_BLOCK: u32 = 256;
    const BLOCK_ROWS: u32 = 32;
    let elem = conv1d::element(OP, mixed.dtype)?;
    debug_assert_eq!(dt_bias.dtype, Dtype::F32, "`{OP}` reads an f32 decay bias");
    debug_assert_eq!(a_log.dtype, Dtype::F32, "`{OP}` reads an f32 decay bank");
    debug_assert_eq!(y.dtype, Dtype::F32, "`{OP}` lands an f32 accumulator");
    let shape = Kda::of(OP, mixed, f, b, y, heads, head_dim)?;
    f32_state(OP, state)?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, heads)?;
    seated(OP, state, "kda_step_carried", true, false, false)?;
    if !matches!(shape.head_dim, 32 | 64 | 128) {
        return Err(refuse(
            OP,
            format!(
                "a lane's carried rows step {}-wide heads in registers, and the step holds 32, \
                 64 or 128",
                shape.head_dim
            ),
        ));
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            KDA,
            &format!(
                "::pie::ssm::kda_step_carried<{elem}, {}>",
                shape.head_dim / WARP
            ),
        ))
        .apply(
            Launch::grid(
                [shape.n, shape.heads, shape.head_dim.div_ceil(BLOCK_ROWS)],
                [STEP_BLOCK, 1, 1],
            )
            .smem(kda_shmem(shape.head_dim) + shape.head_dim * FLOAT),
        ),
        &[
            mixed.arg(),
            f.arg(),
            b.arg(),
            a_log.arg(),
            dt_bias.arg(),
            gate_floor.arg(),
            norm_eps.arg(),
            rows.arg(),
            y.arg(),
            stated(OP, shape.heads)?.arg(),
            stated(OP, shape.head_dim)?.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            carry.arg(),
            ctx.stage(),
        ],
    )
}

/// The rows a chunked KDA fire's lanes land in their buffer past their
/// commit, made ready for a later decode ([`kda_carried`]): each row's keys
/// and corrected value (planes 2 and 3; its forget and beta rows, planes 0
/// and 1, the fire lands), stepped in order from the state the fire left.
/// `mixed`, `f` and `b` are the fire's own rows by `qo_indptr`, or with
/// `ext` its extended rows (row `RsLane::ext + j`).
#[allow(clippy::too_many_arguments)]
pub fn kda_tail(
    ctx: &Ctx,
    mixed: Tensor,
    f: Tensor,
    b: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    state: &RecurrentPool,
    qo_indptr: Tensor,
    ext: bool,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
    carry: &Carry,
) -> Result<(), Error> {
    const OP: &str = "ssm.kda_chunked";
    const STEP_BLOCK: u32 = 256;
    const BLOCK_ROWS: u32 = 32;
    if !carry.buffers() {
        return Ok(());
    }
    let elem = conv1d::element(OP, mixed.dtype)?;
    let lanes = qo_indptr.rows.saturating_sub(1);
    if lanes == 0 {
        return Ok(());
    }
    if !matches!(head_dim, 32 | 64 | 128) {
        return Err(refuse(
            OP,
            format!(
                "a buffered row's corrected value steps {head_dim}-wide heads in registers, and \
                 the step holds 32, 64 or 128"
            ),
        ));
    }
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, heads)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            KDA,
            &format!(
                "::pie::ssm::kda_tail_corrected<{elem}, {}>",
                head_dim / WARP
            ),
        ))
        .apply(
            Launch::grid(
                [lanes, heads, head_dim.div_ceil(BLOCK_ROWS)],
                [STEP_BLOCK, 1, 1],
            )
            .smem(kda_shmem(head_dim)),
        ),
        &[
            mixed.arg(),
            f.arg(),
            b.arg(),
            a_log.arg(),
            dt_bias.arg(),
            gate_floor.arg(),
            norm_eps.arg(),
            rows.arg(),
            qo_indptr.arg(),
            ext.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, head_dim)?.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            stated(OP, lanes)?.arg(),
            carry.arg(),
            ctx.stage(),
        ],
    )
}

/// The blocks a decode step's head splits its value rows over: four at least
/// (a quarter of the state a block, as vLLM's decode reads it), as many as
/// keep two blocks a multiprocessor where the rows and heads alone do not, at
/// most eight.
fn kda_step_splits(ctx: &Ctx, n: u32, heads: u32) -> u32 {
    let sms = ctx.multiprocessors().unwrap_or(132);
    (2 * sms / (n * heads).max(1)).clamp(4, 8)
}

/// The raw decay and beta rows the tensor-core prep forms its gates from.
pub(crate) struct KdaGates {
    pub(super) f: Tensor,
    pub(super) b: Tensor,
    pub(super) dt_bias: Tensor,
    pub(super) a_log: Tensor,
    pub(super) floor: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn kda_chunked(
    ctx: &Ctx,
    mixed: RaggedTensor,
    f: Tensor,
    b: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    state: &RecurrentPool,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.kda_chunked";

    const PREFILL_MAX_WARPS: u32 = 32;

    debug_assert_eq!(dt_bias.dtype, Dtype::F32, "`{OP}` reads an f32 decay bias");
    debug_assert_eq!(a_log.dtype, Dtype::F32, "`{OP}` reads an f32 decay bank");
    debug_assert_eq!(y.dtype, Dtype::F32, "`{OP}` lands an f32 accumulator");
    let shape = Kda::of(OP, mixed.data, f, b, y, heads, head_dim)?;
    let lanes = requests(OP, mixed)?;
    f32_state(OP, state)?;
    seated(OP, state, "kda_chunked", true, true, true)?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, heads)?;
    if shape.head_dim == 128 && mixed.data.dtype == Dtype::Bf16 {
        // The tensor-core prep reads the raw rows and forms the norms and
        // gates itself.
        let gates = KdaGates {
            f,
            b,
            dt_bias,
            a_log,
            floor: gate_floor,
        };
        return kda_chunked_mma(ctx, OP, shape, gates, mixed, norm_eps, state, lanes, y);
    }
    let staged = shape.stage(
        ctx, OP, mixed.data, f, b, dt_bias, a_log, norm_eps, gate_floor,
    )?;
    let work = shape.work(ctx, OP, state, lanes)?;
    ctx.fire(
        OP,
        Fire::at(kernel(KDA, "::pie::ssm::kda_chunked")).apply(
            Launch::grid(
                [lanes, shape.heads, 1],
                [shape.head_dim.min(PREFILL_MAX_WARPS) * WARP, 1, 1],
            )
            .smem(kda_shmem(shape.head_dim)),
        ),
        &[
            ArgValue::Ptr(staged.q_norm),
            ArgValue::Ptr(staged.k_norm),
            ArgValue::Ptr(staged.v),
            ArgValue::Ptr(staged.gate),
            ArgValue::Ptr(staged.beta),
            rows.arg(),
            mixed.indptr.arg(),
            y.arg(),
            stated(OP, shape.heads)?.arg(),
            stated(OP, shape.head_dim)?.arg(),
            state.write_state.arg(),
            state.commit_len.arg(),
            state.write_state_mask.arg(),
            state.begin_at.arg(),
            ArgValue::Ptr(work),
            ctx.stage(),
        ],
    )
}

/// Folds each beam group's fold rows (`carry`'s
/// planes forget, beta, keys, `u`) into its KDA state, as a decode step
/// folds a committed row, the rows stored once.
/// The groups that fold lead `folds` (`groups` entries at most, the first of
/// no rows ending them); a block folds each in turn, so a fire none of whose
/// groups folds costs one read a block. The planes are held in `held`.
#[allow(clippy::too_many_arguments)]
pub fn kda_fold(
    ctx: &Ctx,
    state: &RecurrentPool,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
    dt_bias: Tensor,
    a_log: Tensor,
    held: Dtype,
    carry: &Carry,
    folds: Tensor,
    groups: u32,
) -> Result<(), Error> {
    const OP: &str = "ssm.kda group fold";
    const BLOCK: u32 = 256;
    const BLOCK_ROWS: u32 = 32;
    if groups == 0 {
        return Ok(());
    }
    debug_assert_eq!(dt_bias.dtype, Dtype::F32, "`{OP}` reads an f32 decay bias");
    debug_assert_eq!(a_log.dtype, Dtype::F32, "`{OP}` reads an f32 decay bank");
    f32_state(OP, state)?;
    if !matches!(head_dim, 32 | 64 | 128) {
        return Err(refuse(
            OP,
            format!("a fold holds 32-, 64- or 128-wide heads in registers, not {head_dim}"),
        ));
    }
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, heads)?;
    ctx.fire(
        OP,
        Fire::at(fold_kernel(head_dim, conv1d::element(OP, held)?)).apply(Launch::grid(
            [heads, 1, head_dim.div_ceil(BLOCK_ROWS)],
            [BLOCK, 1, 1],
        )),
        &[
            rows.arg(),
            a_log.arg(),
            dt_bias.arg(),
            gate_floor.arg(),
            norm_eps.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, head_dim)?.arg(),
            carry.arg(),
            folds.arg(),
            stated(OP, groups)?.arg(),
        ],
    )
}

/// KDA's group fold kernel for heads `head_dim` wide ([`kda_fold`]).
pub(super) fn fold_kernel(head_dim: u32, elem: &str) -> &'static crate::kernels_cuda::jit::Kernel {
    kernel(
        KDA,
        &format!("::pie::ssm::kda_fold<{elem}, {}>", head_dim / WARP),
    )
}
