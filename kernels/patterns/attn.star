# Shared algebraic fusion patterns for Attention, RoPE, MLA, Pool, and Indexers.

W = 64

# ---------------------------------------------------------------------------
# 1. fused.qkv_fused_qknorm_rope_vnorm_write (default & "padded" form)
#    Unifies `d = p.u32("d")` and `eps = p.f32("eps")` across Q/K/V norms and
#    RoPE + declarative `TensorReq` — zero `.when(...)` closure!
# ---------------------------------------------------------------------------
def _pat_qkv(norms, rope):
    def trace(p):
        packed = p.rows("packed", 3 * W)
        positions = p.indices("positions")
        d = p.u32("d")
        p.require("packed", req(dtype = dtype.bf16))
        if rope == 4:
            q, k, v = ops.gather.split_qkv_padded(
                packed, p.u32("q_heads"), p.u32("kv_heads"), p.u32("qk"), p.u32("vw"), d
            )
        else:
            q, k, v = ops.gather.split_qkv(packed, p.u32("q_width"), p.u32("kv_width"))
            p.name("k_split", k)
            p.require("k_split", req(cols_mod_attr = "d"))
        if rope >= 3:
            v = ops.elemwise.mul_scalar(p.f32("v_scale"), v)
            rotary_dim = p.u32("rotary")
            theta = p.f32("theta")
            span = p.u32("span")
            q, k = ops.elemwise.rope(
                q, positions, d, theta, rotary.partial(rotary_dim, span = span), k = k
            )
            ops.attn.kv_append(k, v, p.cache("cache"), p.rows("write_page", 1), p.rows("write_offset", 1))
            p.export("q", q)
            return
        eps = p.f32("eps")
        if norms == "weighted_v":
            q = ops.elemwise.rmsnorm_per_head(q, p.weight("q_norm", [1]), d, eps)
            k = ops.elemwise.rmsnorm_per_head(k, p.weight("k_norm", [1]), d, eps)
            v = ops.elemwise.rmsnorm_no_scale(v, d, eps)
        elif norms == "weighted":
            q = ops.elemwise.rmsnorm_per_head(q, p.weight("q_norm", [1]), d, eps)
            k = ops.elemwise.rmsnorm_per_head(k, p.weight("k_norm", [1]), d, eps)
        else:
            q = ops.elemwise.rmsnorm_no_scale(q, d, eps)
            k = ops.elemwise.rmsnorm_no_scale(k, d, eps)
        if rope == 1:
            q, k = ops.elemwise.rope(q, positions, d, p.f32("theta"), rotary.full(interleaved = False), k = k)
        elif rope == 2:
            rotary_dim = p.u32("rotary")
            span = p.u32("span")
            p.require_half("span", "d")
            q, k = ops.elemwise.rope(
                q, positions, d, p.f32("theta"), rotary.partial(rotary_dim, span = span), k = k
            )
        ops.attn.kv_append(k, v, p.cache("cache"), p.rows("write_page", 1), p.rows("write_offset", 1))
        p.export("q", q)
    return trace

_QKV_ALTS = [
    _pat_qkv("weighted_v", 2),
    _pat_qkv("weighted_v", 1),
    _pat_qkv("bare", 1),
    _pat_qkv("bare", 0),
    _pat_qkv("bare", 3),
    _pat_qkv("bare", 4),
    _pat_qkv("weighted", 2),
    _pat_qkv("weighted", 1),
]

pattern_def(
    symbol = "fused.qkv_fused_qknorm_rope_vnorm_write",
    patterns = _QKV_ALTS,
    ins = ["packed", "positions", "q_norm", "k_norm", "cache", "write_page", "write_offset"],
    outs = ["q"],
    priority = 640,
)

pattern_def(
    symbol = "fused.qkv_fused_qknorm_rope_vnorm_write",
    form = "padded",
    patterns = _QKV_ALTS[4:6],
    ins = ["packed", "positions", "cache", "write_page", "write_offset"],
    outs = ["q"],
    priority = 630,
)

# ---------------------------------------------------------------------------
# 2. fused.q_gate_norm_rope_append ("written" & "unwritten" forms)
# ---------------------------------------------------------------------------
def _pat_q_gate(written):
    def trace(p):
        p.free("value")
        d = p.u32("d")
        qg = p.rows("qg", 2 * W)
        if not written:
            p.require("qg", req(dtype = dtype.bf16))
        q, gate = ops.gather.split_q_gate(qg, d)
        if written:
            p.export("q", q)
        else:
            p.name("q", q)
        p.export("gate", gate)
        qn = ops.elemwise.rmsnorm_per_head_plus_one(q, p.weight("q_norm", [1]), d, 1e-5)
        p.name("qn", qn)
        kn = ops.elemwise.rmsnorm_per_head_plus_one(p.rows("k", W), p.weight("k_norm", [1]), d, 1e-5)
        p.name("kn", kn)
        q_out, k_out = ops.elemwise.rope(
            qn,
            p.indices("positions"),
            d,
            p.f32("theta"),
            rotary.partial(p.u32("rotary"), span = p.u32("span")),
            k = kn,
        )
        p.export("q_out", q_out)
        p.name("k_out", k_out)
        ops.attn.kv_append(
            k_out, p.rows("v", W), p.cache("cache"), p.rows("write_page", 1), p.rows("write_offset", 1)
        )
    return trace

pattern_def(
    symbol = "fused.q_gate_norm_rope_append",
    form = "written",
    patterns = [_pat_q_gate(True)],
    ins = ["qg", "k", "v", "q_norm", "k_norm", "positions", "cache", "write_page", "write_offset"],
    outs = ["q", "gate", "q_out"],
    priority = 330,
)

pattern_def(
    symbol = "fused.q_gate_norm_rope_append",
    form = "unwritten",
    patterns = [_pat_q_gate(False)],
    ins = ["qg", "k", "v", "q_norm", "k_norm", "positions", "cache", "write_page", "write_offset"],
    outs = ["gate", "q_out"],
    priority = 260,
)

# ---------------------------------------------------------------------------
# 3. fused.norm_rope ("first" & "last" forms)
# ---------------------------------------------------------------------------
def _pat_norm_rope_first(p):
    p.free("value")
    positions = p.indices("positions")
    d = p.u32("head_dim")
    y = ops.elemwise.rmsnorm_per_head(p.rows("x", W), p.weight("weight", [W]), d, 1e-5)
    p.name("y", y)
    q_out = ops.elemwise.rope(
        y, positions, d, p.f32("theta"), rotary.partial(p.u32("rotary_dim"), span = p.u32("span"))
    )
    p.export("q_out", q_out)

pattern_def(
    symbol = "fused.norm_rope",
    form = "first",
    patterns = [_pat_norm_rope_first],
    ins = ["x", "positions", "weight"],
    outs = ["q_out"],
    priority = 360,
)

def _pat_norm_rope_last_bare(p):
    p.free("value")
    p.free("interleaved")
    p.free("inverse")
    p.free("yarn")
    d = p.u32("head_dim")
    y = ops.elemwise.rmsnorm_no_scale(p.rows("x", W), d, 1e-5)
    p.name("y", y)
    q_out = ops.elemwise.rope(
        y, p.indices("positions"), d, p.f32("theta"), rotary.last(p.u32("rotary_dim"))
    )
    p.export("q_out", q_out)

def _pat_norm_rope_last_scaled(p):
    p.free("value")
    p.free("interleaved")
    p.free("inverse")
    p.free("yarn")
    d = p.u32("head_dim")
    x = p.rows("x", W)
    p.require("x", req(cols_eq_attr = "head_dim"))
    y = ops.elemwise.rmsnorm(x, p.weight("weight", [W]), 1e-5)
    p.name("y", y)
    q_out = ops.elemwise.rope(
        y, p.indices("positions"), d, p.f32("theta"), rotary.last(p.u32("rotary_dim"))
    )
    p.export("q_out", q_out)

pattern_def(
    symbol = "fused.norm_rope",
    form = "last",
    patterns = [_pat_norm_rope_last_bare, _pat_norm_rope_last_scaled],
    ins = ["x", "positions", "weight"],
    outs = ["q_out"],
    priority = 270,
)

# ---------------------------------------------------------------------------
# 4. fused.norm_rope_pair
# ---------------------------------------------------------------------------
def _pat_norm_rope_pair(p):
    p.free("interleaved")
    p.free("inverse")
    p.free("yarn")
    p.free("value")
    positions = p.indices("positions")
    rotary_dim = p.u32("rotary_dim")
    d = p.u32("head_dim")
    theta = p.f32("theta")
    qn = ops.elemwise.rmsnorm_no_scale(p.rows("q", W), d, 1e-5)
    p.name("q_y", qn)
    q = ops.elemwise.rope(qn, positions, d, theta, rotary.last(rotary_dim))
    p.export("q_out", q)
    kv = p.rows("kv", W)
    p.require("kv", req(cols_eq_attr = "head_dim"))
    kn = ops.elemwise.rmsnorm(kv, p.weight("weight", [W]), 1e-5)
    k = ops.elemwise.rope(kn, positions, d, theta, rotary.last(rotary_dim))
    p.name("kv_y", k)
    ops.attn.kv_append(k, None, p.cache("cache"), p.rows("write_page", 1), p.rows("write_offset", 1))

pattern_def(
    symbol = "fused.norm_rope_pair",
    patterns = [_pat_norm_rope_pair],
    ins = ["q", "kv", "weight", "positions", "cache", "write_page", "write_offset"],
    outs = ["q_out"],
    priority = 310,
)

# ---------------------------------------------------------------------------
# 5. fused.norm_rope_last_append ("" & "rows" forms)
# ---------------------------------------------------------------------------
def _pat_norm_rope_last_append(u8_cache):
    def trace(p):
        p.free("interleaved")
        p.free("inverse")
        p.free("yarn")
        p.free("value")
        positions = p.indices("positions")
        x = p.rows("x", W)
        p.require("x", req(cols_eq_attr = "head_dim"))
        y = ops.elemwise.rmsnorm(x, p.weight("weight", [W]), 1e-5)
        k = ops.elemwise.rope(
            y, positions, p.u32("head_dim"), p.f32("theta"), rotary.last(p.u32("rotary_dim"))
        )
        p.name("y", k)
        cache = p.cache("cache")
        if u8_cache:
            p.require("cache", req(cache_dtype = dtype.u8))
        ops.attn.kv_append(k, None, cache, p.rows("write_page", 1), p.rows("write_offset", 1))
    return trace

pattern_def(
    symbol = "fused.norm_rope_last_append",
    patterns = [_pat_norm_rope_last_append(False)],
    ins = ["x", "weight", "positions", "cache", "write_page", "write_offset"],
    outs = [],
    priority = 290,
)

pattern_def(
    symbol = "fused.norm_rope_last_append",
    form = "rows",
    patterns = [_pat_norm_rope_last_append(True)],
    ins = ["x", "weight", "positions", "cache", "write_page", "write_offset"],
    outs = [],
    priority = 280,
)

# ---------------------------------------------------------------------------
# 6. fused.index_topk_rope
# ---------------------------------------------------------------------------
def _pat_index_topk_rope(weighted):
    def trace(p):
        p.free("interleaved")
        p.free("inverse")
        p.free("yarn")
        p.free("score")
        positions = p.indices("positions")
        d = p.u32("head_dim")
        q = ops.elemwise.rope(
            p.rows("q", W), positions, d, p.f32("theta"), rotary.last(p.u32("rotary_dim"))
        )
        p.name("q_rot", q)
        w = p.rows("weights", W) if weighted else None
        sel = ops.attn.index_topk(
            q, w, p.cache("keys"), p.u32("heads"), d, p.u32("top_k"), p.u32("ratio"), "pooled"
        )
        p.export("selection", sel)
    return trace

pattern_def(
    symbol = "fused.index_topk_rope",
    patterns = [_pat_index_topk_rope(True), _pat_index_topk_rope(False)],
    ins = ["q", "weights", "positions", "keys"],
    outs = ["selection"],
    priority = 300,
)

# ---------------------------------------------------------------------------
# 7. fused.index_layernorm_rope
# ---------------------------------------------------------------------------
def _pat_index_layernorm_rope(p):
    p.free("value")
    p.free("width")
    k = p.rows("k", W)
    positions = p.indices("positions")
    y = ops.attn.index_layernorm_rope(
        k, positions, p.weight("weight", [W]), 1e-5, p.weight("bias", [W]), 32, 10000.0
    )
    p.export("k_out", y)

pattern_def(
    symbol = "fused.index_layernorm_rope",
    patterns = [_pat_index_layernorm_rope],
    ins = ["k", "positions", "weight", "bias"],
    outs = ["k_out"],
    priority = 140,
)

# ---------------------------------------------------------------------------
# 8. fused.index_rope
# ---------------------------------------------------------------------------
def _pat_index_rope(p):
    p.free("value")
    p.free("width")
    q = p.rows("q", 4 * W)
    positions = p.indices("positions")
    y = ops.attn.index_rope(q, positions, 4, W, 32, 10000.0)
    p.export("q_out", y)

pattern_def(
    symbol = "fused.index_rope",
    patterns = [_pat_index_rope],
    ins = ["q", "positions"],
    outs = ["q_out"],
    priority = 100,
)

# ---------------------------------------------------------------------------
# 9. fused.pool_attention
# ---------------------------------------------------------------------------
def _pat_pool_attention(selected, rotated, floored):
    def trace(p):
        q = p.rows("q", W)
        plan = p.attn_plan("plan")
        cache = p.cache("cache")
        d = p.u32("d")
        sm_scale = p.f32("sm_scale")
        p.free("window")
        p.free("value")
        floor = p.indices("floor") if floored else None
        o, lse = ops.attn.paged(
            q, plan, cache, None, d, p.u32("kv_heads"), sm_scale,
            lse = True, causal = True, floor = floor,
        )
        p.name("o", o)
        p.name("lse", lse)
        positions = p.indices("positions")
        requests = p.indices("requests")
        entries = p.cache("entries")
        ratio = p.u32("ratio")
        heads = p.u32("heads")
        if selected:
            po, plse = ops.attn.pool_lse(
                q, positions, requests, entries, ratio, heads, d, sm_scale,
                p.rows("selection", W), p.u32("top_k"),
            )
        else:
            po, plse = ops.attn.pool_lse(
                q, positions, requests, entries, ratio, heads, d, sm_scale, None, None
            )
        p.name("po", po)
        p.name("plse", plse)
        mo, mlse = ops.attn.merge_lse(o, lse, po, plse, heads, d)
        p.name("mo", mo)
        p.name("mlse", mlse)
        out = ops.attn.sink(mo, mlse, p.weight("sink", [W]), d)
        if rotated:
            p.free("interleaved")
            p.free("inverse")
            p.free("yarn")
            p.name("o_out", out)
            turned = ops.elemwise.rope(
                out, positions, d, p.f32("theta"), rotary.last(p.u32("rotary_dim"))
            )
            p.export("o_rot", turned)
        else:
            p.export("o_out", out)
    return trace

pattern_def(
    symbol = "fused.pool_attention",
    patterns = [
        _pat_pool_attention(True, True, False),
        _pat_pool_attention(False, True, False),
        _pat_pool_attention(True, False, False),
        _pat_pool_attention(False, False, False),
        _pat_pool_attention(True, True, True),
        _pat_pool_attention(False, True, True),
        _pat_pool_attention(True, False, True),
        _pat_pool_attention(False, False, True),
    ],
    ins = ["q", "plan", "cache", "positions", "requests", "entries", "selection", "sink", "floor"],
    outs = ["o_rot", "o_out"],
    priority = 250,
)

# ---------------------------------------------------------------------------
# 10. fused.pool_compress
# ---------------------------------------------------------------------------
def _pat_pool_compress(biased, stated):
    def trace(p):
        p.free("interleaved")
        p.free("inverse")
        p.free("yarn")
        p.free("value")
        bpos = p.indices("bpos")
        breq = p.indices("breq")
        pages = p.cache("pages")
        if stated:
            ops.attn.pool_state_write(
                p.rows("s_kv", W),
                p.rows("s_score", W),
                pages,
                p.rows("s_page", 1),
                p.rows("s_off", 1),
                p.u32("head_dim"),
                p.u32("ratio"),
            )
        ape = p.weight("ape", [W, W]) if biased else None
        gathered = ops.attn.pool_gather(
            bpos, breq, pages, ape, p.u32("head_dim"), p.u32("ratio"), dtype.bf16
        )
        p.name("gathered", gathered)
        latent = ops.elemwise.rmsnorm(gathered, p.weight("weight", [1]), 1e-5)
        p.name("latent", latent)
        rotated = ops.elemwise.rope(
            latent, p.indices("brope"), p.u32("head_dim"), p.f32("theta"), rotary.last(p.u32("rotary_dim"))
        )
        p.name("rotated", rotated)
        ops.attn.pool_kv_append(
            rotated, bpos, breq, p.cache("pool"), p.rows("write_page", 1), p.rows("write_offset", 1)
        )
    return trace

pattern_def(
    symbol = "fused.pool_compress",
    patterns = [
        _pat_pool_compress(True, True),
        _pat_pool_compress(False, True),
        _pat_pool_compress(True, False),
        _pat_pool_compress(False, False),
    ],
    ins = ["bpos", "breq", "pages", "ape", "weight", "brope", "pool", "write_page", "write_offset"],
    outs = [],
    priority = 320,
)

# ---------------------------------------------------------------------------
# 11. fused.lse_sink
# ---------------------------------------------------------------------------
def _pat_lse_sink(masked):
    def trace(p):
        q = p.rows("q", W)
        cache = p.cache("cache")
        d = p.u32("d")
        p.free("window")
        mask = p.tensor("mask", ["tokens"], dtype.u8) if masked else None
        plan = p.attn_plan("plan")
        o, lse = ops.attn.paged(
            q, plan, cache, None, d, p.u32("kv_heads"), p.f32("sm_scale"),
            lse = True, mask = mask, causal = True,
        )
        p.name("o", o)
        p.name("lse", lse)
        out = ops.attn.sink(o, lse, p.weight("sink", [W]), d)
        p.export("o_out", out)
    return trace

pattern_def(
    symbol = "fused.lse_sink",
    patterns = [_pat_lse_sink(False), _pat_lse_sink(True)],
    ins = ["q", "plan", "cache", "mask", "sink"],
    outs = ["o_out"],
    priority = 10,
)

# ---------------------------------------------------------------------------
# 12. fused.merge_lse
# ---------------------------------------------------------------------------
def _pat_merge_lse(p):
    p.free("value")
    o1 = p.rows("o1", 4 * W)
    lse1 = p.tensor("lse1", ["tokens", 4], dtype.f32)
    o2 = p.rows("o2", 4 * W)
    lse2 = p.tensor("lse2", ["tokens", 4], dtype.f32)
    o, lse = ops.attn.merge_lse(o1, lse1, o2, lse2, 4, W)
    p.export("o", o)
    p.export("lse", lse)

pattern_def(
    symbol = "fused.merge_lse",
    patterns = [_pat_merge_lse],
    ins = ["o1", "lse1", "o2", "lse2"],
    outs = ["o", "lse"],
    priority = 150,
)

# ---------------------------------------------------------------------------
# 13. fused.mla_prefill_expanded
# ---------------------------------------------------------------------------
def _pat_mla_prefill_expanded(split):
    def trace(p):
        heads = p.u32("heads")
        rank = p.u32("rank")
        nope = p.u32("nope")
        v = p.u32("v")
        if split:
            q_nope, q_pe = ops.attn.mla_split_q_b(p.rows("q_b", W), heads, nope, p.u32("rope"))
            p.name("q_nope", q_nope)
            p.name("q_pe", q_pe)
        else:
            q_nope = p.rows("nope_rows", W)
            q_pe = p.rows("rope_rows", W)
        kv_b = p.weight("kv_b", [W, W])
        q = ops.attn.mla_absorb_q(q_nope, kv_b, heads, rank, nope, v)
        p.name("q", q)
        plan = p.mla_plan("plan")
        pages = p.cache("pages")
        p.free("window")
        scored = ops.attn.mla_prefill(
            q, plan, q_pe, pages, heads, rank, p.f32("sm_scale"), None, False, None
        )
        p.name("scored", scored)
        o = ops.attn.mla_absorb_out(scored, kv_b, heads, rank, nope, v)
        p.export("o", o)
    return trace

pattern_def(
    symbol = "fused.mla_prefill_expanded",
    patterns = [_pat_mla_prefill_expanded(True), _pat_mla_prefill_expanded(False)],
    ins = ["q_b", "nope_rows", "rope_rows", "kv_b", "plan", "pages"],
    outs = ["o"],
    priority = 220,
)

# ---------------------------------------------------------------------------
# 14. fused.mla_latents
# ---------------------------------------------------------------------------
def _pat_mla_latents(p):
    p.free("width")
    p.free("value")
    kv_c_raw, k_pe = ops.gather.split_rows(p.rows("kv_a", 2 * W), W)
    p.name("kv_c_raw", kv_c_raw)
    kv_c = ops.elemwise.rmsnorm(kv_c_raw, p.weight("weight", [W]), 1e-5)
    p.export("kv_c", kv_c)
    p.export("k_pe", k_pe)

pattern_def(
    symbol = "fused.mla_latents",
    patterns = [_pat_mla_latents],
    ins = ["kv_a", "weight"],
    outs = ["kv_c", "k_pe"],
    priority = 510,
)

# ---------------------------------------------------------------------------
# 15. fused.mla_latents_rope
# ---------------------------------------------------------------------------
def _pat_mla_latents_rope(p):
    p.free("width")
    p.free("value")
    p.free("span")
    kv_c_raw, k_pe_raw = ops.gather.split_rows(p.rows("kv_a", 2 * W), W)
    p.name("kv_c_raw", kv_c_raw)
    p.name("k_pe_raw", k_pe_raw)
    kv_c = ops.elemwise.rmsnorm(kv_c_raw, p.weight("weight", [W]), 1e-5)
    d = p.u32("rope_dim")
    k_pe = ops.elemwise.rope(
        k_pe_raw, p.indices("positions"), d, p.f32("theta"), rotary.partial(d, span = W // 2)
    )
    p.export("kv_c", kv_c)
    p.export("k_pe", k_pe)

pattern_def(
    symbol = "fused.mla_latents_rope",
    patterns = [_pat_mla_latents_rope],
    ins = ["kv_a", "weight", "positions"],
    outs = ["kv_c", "k_pe"],
    priority = 520,
)
