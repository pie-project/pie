//! The MoE halves' cut (gpt-oss's: MXFP4 experts, bf16 elsewhere; a model with 16-bit experts, such
//! as Qwen3 MoE, the same files: absent biases, sinks and scales stay zero, `qb` holds the q / k
//! norms' weights where the heads are normed); unit u holds layers K u .. K u + K - 1:
//! - `wa<u>` (f16, [PY][AX][K (Hc NQA + QO Hc)]): attention, per layer the qkv tile then o's;
//! - `wx<u>` (E5M2 pairs, [PY][MX][K NEX XE]; 16-bit experts: f16, an expert's gate|up [Hc][2 Ic]
//!   then its down [Ic][Hc]): the experts;
//! - `wr<u>` (f32, [PY][MX][K Hc]): the router rows (output c mod NEX on MoE column c);
//! - `gam<u>`, `bo<u>`, `bd<u>` (f32, the CX's), `qb<u>`, `snk<u>` (the attention CY's), `rb<u>`,
//!   `gb<u>`, `ps<u>` (the MoE CY's: 2^Pg, 2^Pd);
//! - `rot` (YaRN's tables, the attention factor in level 0), `hw` (f16 of 2^15 lm_head,
//!   [PY][HVC][dim][vocab row]), `hg`, `hemb` ([PY][HVC][vocab row][dim], bf16).
//!
//! Column mapping: attention column c = kv head c / SWA, j = c % SWA: rotated pairs
//! i = j NROT + p, p < NROT, dims (i, i + HD / 2) side by side (q: per head of the kv group, its
//! pairs; k; v the same dims); MoE column c: the intermediate dims c Ic .. c Ic + Ic; weight row
//! r: hidden dims r Hc .. r Hc + Hc.

use crate::kernels_cerebras::compile::plan::Plan;
use crate::kernels_cerebras::compile::tiles::spec::{
    Bank, Elem, ExpertScales, Experts, File, Fill, Gather, Grid, Head, Map, Part, Rope, Spec, range,
};

type R<T> = Result<T, String>;

/// A head's pair `i` of dims as the attention columns hold them: `(i, i + rd / 2)` where it
/// rotates (`i < rd / 2`, the rotary dims' halves), else two of the dims past `rd`, which the
/// tables turn by 0 (a partial RoPE's unrotated dims).
fn rope_pair(i: usize, rd: usize, hd: usize) -> [i64; 2] {
    if i < rd / 2 {
        [i as i64, (i + rd / 2) as i64]
    } else {
        let q = i - rd / 2;
        [(rd + q) as i64, (rd + q + (hd - rd) / 2) as i64]
    }
}

pub fn tiles(plan: &Plan, shapes: &dyn Fn(&str) -> Option<Vec<u64>>) -> R<Spec> {
    let (s, p) = (&plan.shape, &plan.partition);
    let moe = s.moe.ok_or("split: no experts")?;
    let ax = p.attn_cols.ok_or("split plan: no attention columns")? as usize;
    let (py, mx) = (p.rows as usize, p.cols as usize - ax);
    let hc = p.row_dims[0].dims as usize;
    let (h, v, nl) = (s.hidden as usize, s.vocab as usize, s.layers.len());
    let (nu, nex) = (p.units as usize, moe.experts as usize);
    // the bank: the routed experts, then the shared expert's (a dense layer's MLP in the first)
    let (nb, dense_first) = (moe.bank() as usize, moe.dense_first as usize);
    let k = nl / nu;
    let (nh, nkv, hd) = (
        s.attn.q_heads as usize,
        s.attn.kv_heads as usize,
        s.attn.head_dim as usize,
    );
    let inter = moe.expert_intermediate as usize;
    let swa = p.segments.scores as usize;
    let (qh, dc) = (nh / nkv, hd / swa);
    let nrot = dc / 2;
    let ic = inter / mx;
    if h != py * hc
        || ax != nkv * swa
        || inter != mx * ic
        || k * nu != nl
        || !mx.is_multiple_of(nex)
    {
        return Err(format!(
            "split: {h} hidden on {py} rows of {hc}, {ax} attention columns, {inter} over {mx}"
        ));
    }
    let (nqa, qo) = (qh * dc + 2 * dc, qh * dc);
    let lwa = hc * nqa + qo * hc;
    // pair i: dims (i, i + rd / 2) where it rotates (partial RoPE: i < rd / 2), else two of the
    // unrotated dims, turned by 0 (the identity)
    let rd = (s.rope.rotary_dims as usize).min(hd);
    if rd < hd && s.rope.scale() != 1.0 {
        return Err("split: a partial RoPE with a cos / sin scale".into());
    }
    let cdims = |j: usize| -> Vec<i64> {
        (0..nrot)
            .flat_map(|q| rope_pair(j * nrot + q, rd, hd))
            .collect()
    };
    let qrows = |c: usize| -> Vec<i64> {
        let (kv, j) = (c / swa, c % swa);
        (0..qh)
            .flat_map(|x| {
                cdims(j)
                    .into_iter()
                    .map(move |d| ((kv * qh + x) * hd) as i64 + d)
            })
            .collect()
    };
    let qkv = |c: usize| -> Vec<i64> {
        let (kv, j) = (c / swa, c % swa);
        let krows: Vec<i64> = cdims(j).iter().map(|d| (kv * hd) as i64 + d).collect();
        let mut o = qrows(c);
        o.extend(krows.iter().map(|d| (nh * hd) as i64 + d));
        o.extend(krows.iter().map(|d| ((nh + nkv) * hd) as i64 + d));
        o
    };
    let ln = |l: usize, n: &str| format!("layers.{l}.{n}");
    let need = |n: String| -> R<String> {
        shapes(&n)
            .map(|_| n.clone())
            .ok_or_else(|| format!("split: no param {n}"))
    };
    // a layer's param by its names (gpt-oss's import's, then the plain layout's)
    let one = |l: usize, names: &[&str]| -> R<String> {
        names
            .iter()
            .map(|n| ln(l, n))
            .find(|n| shapes(n).is_some())
            .ok_or_else(|| format!("split: no param layers.{l}.{}", names.join(" | ")))
    };
    // q / k / v rows: one stacked param, or the three stacked here
    let qkv_src = |l: usize| -> R<Vec<String>> {
        match one(l, &["attn.qkv", "qkv", "attn.q_proj_k_proj_v_proj"]) {
            Ok(n) => Ok(vec![n]),
            Err(_) => ["q", "k", "v"].iter().map(|n| need(ln(l, n))).collect(),
        }
    };
    let (a, quant) = (&s.attn, moe.quantized);
    let rows: Vec<(usize, usize)> = (0..py).map(|r| (r * hc, hc)).collect();
    let id = |at: usize, src: String, idx: Vec<i64>| {
        Fill::Gather(Gather {
            at,
            src,
            idx,
            map: Map::Id,
        })
    };
    let mut spec = Spec::default();
    for u in 0..nu {
        let layers: Vec<usize> = (k * u..k * u + k).collect();
        let (mut wa, mut wr, mut wx16) = (Vec::new(), Vec::new(), Vec::new());
        let mut gam = File::new(format!("gam{u}"), vec![py, 2 * k * hc], Elem::F32);
        let mut bo = File::new(format!("bo{u}"), vec![py, k * hc], Elem::F32);
        let mut bd = File::new(format!("bd{u}"), vec![py, k * nb * hc], Elem::F32);
        // the q / k / v biases a layer; the head norms' weights there too, or after the biases
        // where both (`[Qh Dc | Dc]` a layer)
        let both = a.bias && a.qk_norm;
        let qbw = k * nqa + if both { k * (qh * dc + dc) } else { 0 };
        let qn_at = |l: usize| {
            if both {
                k * nqa + l * (qh * dc + dc)
            } else {
                l * nqa
            }
        };
        let mut qb = File::new(format!("qb{u}"), vec![ax, qbw], Elem::F32);
        let mut snk = File::new(format!("snk{u}"), vec![ax, k * qh], Elem::F32);
        // the router's biases a layer, then 1 where the layer is dense, then the layers' pick
        // biases (a sigmoid router's, every expert's on each column)
        let pick_bias = moe.sigmoid.is_some_and(|g| g.pick_bias);
        let rbw = 2 * k + if pick_bias { k * nex } else { 0 };
        let mut rb = File::new(format!("rb{u}"), vec![mx, rbw], Elem::F32);
        let mut gb = File::new(format!("gb{u}"), vec![mx, k * nb * 2 * ic], Elem::F32);
        let mut banks = Vec::new();
        for (l, &ly) in layers.iter().enumerate() {
            wa.push(Part::In {
                src: qkv_src(ly)?,
                outs: (0..ax).map(qkv).collect(),
            });
            wa.push(Part::Out {
                src: vec![one(ly, &["attn.o_proj", "o"])?],
                ins: (0..ax).map(qrows).collect(),
            });
            let dense = ly < dense_first;
            wr.push(if dense {
                // (no router: zero rows)
                Part::In {
                    src: vec![one(ly, &["mlp.gate_up", "gate_up"])?],
                    outs: vec![vec![-1]; mx],
                }
            } else {
                Part::In {
                    src: vec![one(ly, &["mlp.router", "router"])?],
                    outs: (0..mx).map(|c| vec![(c % nex) as i64]).collect(),
                }
            });
            if dense {
                rb.fills.push(Fill::Const {
                    at: (0..mx).map(|c| c * rbw + k + l).collect(),
                    value: 1.0,
                });
            } else if pick_bias {
                let pb = need(ln(ly, "mlp.bias"))?;
                for c in 0..mx {
                    rb.fills
                        .push(id(c * rbw + 2 * k + l * nex, pb.clone(), range(0, nex)));
                }
            }
            for r in 0..py {
                gam.fills.push(id(
                    r * 2 * k * hc + 2 * l * hc,
                    ln(ly, "attn_norm"),
                    range(r * hc, hc),
                ));
                gam.fills.push(id(
                    r * 2 * k * hc + (2 * l + 1) * hc,
                    ln(ly, "mlp_norm"),
                    range(r * hc, hc),
                ));
                if a.o_bias {
                    bo.fills.push(id(
                        r * k * hc + l * hc,
                        ln(ly, "attn.o_bias"),
                        range(r * hc, hc),
                    ));
                }
                for e in (0..nex).filter(|_| moe.expert_bias) {
                    bd.fills.push(id(
                        r * k * nb * hc + (l * nb + e) * hc,
                        ln(ly, "mlp.down_bias"),
                        range(e * h + r * hc, hc),
                    ));
                }
            }
            for c in 0..ax {
                if a.bias {
                    qb.fills
                        .push(id(c * qbw + l * nqa, ln(ly, "attn.qkv_bias"), qkv(c)));
                }
                if a.qk_norm {
                    // the norms' weights: q's, a head of the kv group each, then k's [Qh Dc | Dc]
                    let (qn, kn) = (
                        one(ly, &["attn.q_norm", "q_norm"])?,
                        one(ly, &["attn.k_norm", "k_norm"])?,
                    );
                    for x in 0..qh {
                        qb.fills
                            .push(id(c * qbw + qn_at(l) + x * dc, qn.clone(), cdims(c % swa)));
                    }
                    qb.fills
                        .push(id(c * qbw + qn_at(l) + qh * dc, kn, cdims(c % swa)));
                }
                if a.sinks {
                    let kv = c / swa;
                    snk.fills.push(id(
                        c * k * qh + l * qh,
                        ln(ly, "attn.sinks"),
                        range(kv * qh, qh),
                    ));
                }
            }
            for c in 0..mx {
                if moe.router_bias && !dense {
                    rb.fills.push(id(
                        c * rbw + l,
                        ln(ly, "mlp.router_bias"),
                        vec![(c % nex) as i64],
                    ));
                }
                for e in (0..nex).filter(|_| moe.expert_bias) {
                    let at = c * k * nb * 2 * ic + (l * nb + e) * 2 * ic;
                    let mut idx = range(e * 2 * inter + c * ic, ic);
                    idx.extend(range(e * 2 * inter + inter + c * ic, ic));
                    gb.fills.push(id(at, ln(ly, "mlp.gate_up_bias"), idx));
                }
            }
            if quant {
                banks.push(Bank {
                    gate_up: need(ln(ly, "mlp.gate_up"))?,
                    gate_up_scales: need(ln(ly, "mlp.gate_up.scales"))?,
                    down: need(ln(ly, "mlp.down"))?,
                    down_scales: need(ln(ly, "mlp.down.scales"))?,
                });
            } else {
                // 16-bit experts ([experts][rows][cols] banks): each expert's gate|up rows of the
                // column's dims (gate's, then up's), then its down columns of them
                // ([experts][gate rows | up rows][hidden], [experts][hidden][inter])
                let (gate_up, down) = (
                    one(ly, &["mlp.gate_up", "gate_up"])?,
                    one(ly, &["mlp.down", "down"])?,
                );
                // a dense or shared MLP of `width` ([gate rows | up rows][hidden], [hidden][width]):
                // its dims j inter .. j inter + inter as an expert (zero past the width)
                let part = |j: usize, width: usize, c: usize| -> Vec<i64> {
                    (j * inter + c * ic..j * inter + c * ic + ic)
                        .map(|d| if d < width { d as i64 } else { -1 })
                        .collect()
                };
                let mlp = |gate_up: &str, down: &str, j: usize, width: usize| {
                    [
                        Part::In {
                            src: vec![gate_up.to_string()],
                            outs: (0..mx)
                                .map(|c| {
                                    let g = part(j, width, c);
                                    let up =
                                        g.iter().map(|&d| if d < 0 { d } else { d + width as i64 });
                                    g.iter().copied().chain(up).collect()
                                })
                                .collect(),
                        },
                        Part::Out {
                            src: vec![down.to_string()],
                            ins: (0..mx).map(|c| part(j, width, c)).collect(),
                        },
                    ]
                };
                if dense {
                    let width = shapes(&down)
                        .and_then(|d| d.last().copied())
                        .ok_or_else(|| format!("split: no param {down}"))?
                        as usize;
                    for e in 0..nb {
                        wx16.extend(mlp(&gate_up, &down, e, width));
                    }
                    continue;
                }
                for e in 0..nex {
                    wx16.push(Part::In {
                        src: vec![gate_up.clone()],
                        outs: (0..mx)
                            .map(|c| {
                                let mut o = range(e * 2 * inter + c * ic, ic);
                                o.extend(range(e * 2 * inter + inter + c * ic, ic));
                                o
                            })
                            .collect(),
                    });
                    wx16.push(Part::Out {
                        src: vec![down.clone()],
                        ins: (0..mx).map(|c| range(e * h * inter + c * ic, ic)).collect(),
                    });
                }
                if nb > nex {
                    let (sgu, sd) = (
                        need(ln(ly, "mlp.shared.gate_up"))?,
                        need(ln(ly, "mlp.shared.down"))?,
                    );
                    let width = (nb - nex) * inter;
                    for j in 0..nb - nex {
                        wx16.extend(mlp(&sgu, &sd, j, width));
                    }
                }
            }
        }
        let (xg, xd) = if quant {
            ((hc / 2) * 2 * ic, (ic / 2) * hc)
        } else {
            (hc * 2 * ic, ic * hc)
        };
        spec.push(
            File::new(format!("wa{u}"), vec![py, ax, k * lwa], Elem::F16).with(Fill::Grid(Grid {
                hidden: h,
                rows: rows.clone(),
                parts: wa,
            })),
        );
        let wx = vec![py, mx, k * nb * (xg + xd)];
        spec.push(if quant {
            File::new(format!("wx{u}"), wx, Elem::U16).with(Fill::Experts(Experts {
                banks: banks.clone(),
                experts: nex,
                hidden: h,
                inter,
                rows: py,
                cols: mx,
            }))
        } else {
            File::new(format!("wx{u}"), wx, Elem::F16).with(Fill::Grid(Grid {
                hidden: h,
                rows: rows.clone(),
                parts: wx16,
            }))
        });
        spec.push(
            File::new(format!("wr{u}"), vec![py, mx, k * hc], Elem::F32).with(Fill::Grid(Grid {
                hidden: h,
                rows: rows.clone(),
                parts: wr,
            })),
        );
        for f in [gam, bo, bd, qb, snk, rb, gb] {
            spec.push(f);
        }
        let ps = File::new(format!("ps{u}"), vec![mx, k * nb * 2], Elem::F32);
        spec.push(if quant {
            ps.with(Fill::ExpertScales(ExpertScales {
                banks,
                experts: nex,
                cols: mx,
            }))
        } else {
            ps
        });
    }

    // RoPE tables: level lv, digit d: angle d 8^(levels - 1 - lv) f; YaRN's attention factor in
    // level 0
    let inv = s.rope.inv_freq(s.attn.head_dim);
    let (levels, radix) = (
        plan.contract.rope_levels as usize,
        1usize << plan.contract.rope_bits,
    );
    spec.push(
        File::new("rot", vec![ax, levels * radix * 2 * nrot], Elem::F32).with(Fill::Rope(Rope {
            freqs: (0..ax)
                .map(|c| {
                    vec![
                        (0..nrot)
                            .map(|q| inv.get((c % swa) * nrot + q).copied().unwrap_or(0.0))
                            .collect(),
                    ]
                })
                .collect(),
            levels,
            radix,
            scale0: s.rope.scale(),
        })),
    );

    // the head: rows past the vocabulary copy its last row
    let (hvc, vr) = (p.head.cols as usize, p.head.vocab_rows as usize);
    let dims: Vec<Vec<i64>> = (0..py).map(|r| range(r * hc, hc)).collect();
    let head = if s.head.tied { "embed" } else { "head" };
    let tiles = |src: &str, row_major: bool, scale: f32| Head {
        src: src.into(),
        vocab: v,
        groups: hvc,
        per: vr,
        dims: dims.clone(),
        dims_major: true,
        row_major,
        copy_last: true,
        scale,
    };
    spec.push(
        File::new("hw", vec![py, hvc, hc * vr], Elem::F16)
            .with(Fill::Head(tiles(head, false, 32768.0))),
    );
    spec.push(File::new("hg", vec![py, hc], Elem::F32).with(Fill::Copy {
        at: 0,
        src: "final_norm".into(),
        map: Map::Id,
    }));
    spec.push(
        File::new("hemb", vec![py, hvc, vr * hc], Elem::Bf16)
            .with(Fill::Head(tiles("embed", true, 1.0))),
    );
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::kernels_cerebras::compile::tiles::{self, Param, Params};
    use crate::kernels_cerebras::compile::{cold, floorplan, target};

    /// Each param's values: small integers over 1024, exact in f16, distinct by name and place.
    struct Synth(HashMap<String, (Vec<u64>, Vec<u8>)>);

    impl Params for Synth {
        fn get(&self, name: &str) -> Option<Param<'_>> {
            self.0.get(name).map(|(shape, bytes)| Param {
                shape,
                dtype: poem_ir::Dtype::F32,
                bytes,
            })
        }
    }

    fn value(name: &str, at: usize) -> f32 {
        let h = name.bytes().fold(7usize, |h, b| {
            h.wrapping_mul(31).wrapping_add(usize::from(b))
        });
        ((h.wrapping_add(at * 7) % 1999) as f32 - 999.0) / 1024.0
    }

    /// An f16 file's words, its header skipped.
    fn words(path: &std::path::Path) -> Vec<u16> {
        let b = std::fs::read(path).unwrap();
        let start = b.iter().position(|&c| c == b'\n').unwrap() + 1;
        b[start..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes([w[0], w[1]]))
            .collect()
    }

    fn floats(path: &std::path::Path) -> Vec<f32> {
        let b = std::fs::read(path).unwrap();
        let start = b.iter().position(|&c| c == b'\n').unwrap() + 1;
        b[start..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }

    /// Unlimited-OCR's dense layer 0 and its shared expert (twice the experts' width) cut into
    /// the bank as ops/moe.csl reads it: a layer's experts `[NB][gate | up [Hc][2 Ic], down
    /// [Ic][Hc]]`, the routed first, the shared expert's after them; the dense layer's MLP in
    /// the first experts, zero past its width; the dense layer's router rows zero and its flag
    /// in rb's second half.
    #[test]
    fn a_shared_expert_and_a_dense_layer_cut_into_the_bank() {
        let t = poem_compiler::catalog::repository()
            .parse("unlimited-ocr-mini-bf16-kv-bf16")
            .unwrap()
            .trace(poem_ir::Platform::Cerebras);
        let shape = target::shape(&t).unwrap();
        let moe = shape.moe.unwrap();
        assert_eq!((moe.shared, moe.dense_first), (2, 1));
        let plan = cold::candidates(&shape, 4096)
            .iter()
            .find_map(|p| floorplan::plan(&shape, p).ok())
            .unwrap();
        let synth = Synth(
            t.params
                .iter()
                .map(|p| {
                    let n: usize = p.shape.iter().product::<u64>() as usize;
                    let bytes = (0..n)
                        .flat_map(|i| value(&p.name, i).to_le_bytes())
                        .collect();
                    (p.name.clone(), (p.shape.clone(), bytes))
                })
                .collect(),
        );
        let dir = std::env::temp_dir().join(format!("split-bank-{}", std::process::id()));
        tiles::stage(&plan, &synth, &dir).unwrap();
        let pa = &plan.partition;
        let (py, mx) = (pa.rows as usize, (pa.cols - pa.attn_cols.unwrap()) as usize);
        let (h, k) = (shape.hidden as usize, pa.layers_per_unit as usize);
        let (nex, nb, ie) = (
            moe.experts as usize,
            moe.bank() as usize,
            moe.expert_intermediate as usize,
        );
        let (hc, ic) = (h / py, ie / mx);
        let xe = hc * 2 * ic + ic * hc;
        let get = |name: &str, at: usize| -> f32 {
            let full = t.params.iter().find(|p| p.name == name).unwrap();
            assert!(at < full.shape.iter().product::<u64>() as usize);
            value(name, at)
        };
        let half = |v: f32| tiles::f16(v);
        let (sw, dw) = (moe.shared as usize * ie, 2048usize);
        for u in 0..pa.units as usize {
            let wx = words(&dir.join(format!("wx{u}.npy")));
            let wr = floats(&dir.join(format!("wr{u}.npy")));
            let rb = floats(&dir.join(format!("rb{u}.npy")));
            assert_eq!(wx.len(), py * mx * k * nb * xe);
            for l in 0..k {
                let ly = u * k + l;
                let dense = ly < moe.dense_first as usize;
                for c in 0..mx {
                    assert_eq!(rb[c * 2 * k + k + l], if dense { 1.0 } else { 0.0 });
                }
                for r in 0..py {
                    for c in 0..mx {
                        let pe = (r * mx + c) * k * nb * xe;
                        if dense {
                            for i in 0..hc {
                                assert_eq!(wr[(r * mx + c) * k * hc + l * hc + i], 0.0);
                            }
                        }
                        for e in 0..nb {
                            let o = pe + (l * nb + e) * xe;
                            for i in 0..hc {
                                let d = r * hc + i;
                                for kk in 0..2 * ic {
                                    let (up, j) = (kk >= ic, c * ic + kk % ic);
                                    let want = if dense {
                                        let col = e * ie + j;
                                        let row = if up { dw + col } else { col };
                                        if col < dw {
                                            get(&format!("layers.{ly}.mlp.gate_up"), row * h + d)
                                        } else {
                                            0.0
                                        }
                                    } else if e < nex {
                                        let row = e * 2 * ie + usize::from(up) * ie + j;
                                        get(&format!("layers.{ly}.mlp.gate_up"), row * h + d)
                                    } else {
                                        let col = (e - nex) * ie + j;
                                        let row = usize::from(up) * sw + col;
                                        get(&format!("layers.{ly}.mlp.shared.gate_up"), row * h + d)
                                    };
                                    assert_eq!(
                                        wx[o + i * 2 * ic + kk],
                                        half(want),
                                        "unit {u} layer {l} expert {e} PE ({r}, {c}) gate|up ({i}, {kk})"
                                    );
                                }
                            }
                            for jj in 0..ic {
                                let j = c * ic + jj;
                                for i in 0..hc {
                                    let d = r * hc + i;
                                    let want = if dense {
                                        let col = e * ie + j;
                                        if col < dw {
                                            get(&format!("layers.{ly}.mlp.down"), d * dw + col)
                                        } else {
                                            0.0
                                        }
                                    } else if e < nex {
                                        get(&format!("layers.{ly}.mlp.down"), (e * h + d) * ie + j)
                                    } else {
                                        let col = (e - nex) * ie + j;
                                        get(&format!("layers.{ly}.mlp.shared.down"), d * sw + col)
                                    };
                                    assert_eq!(
                                        wx[o + hc * 2 * ic + jj * hc + i],
                                        half(want),
                                        "unit {u} layer {l} expert {e} PE ({r}, {c}) down ({jj}, {i})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The pairs cover a head's dims once; a rotated pair is the rotary dims' halves.
    #[test]
    fn rope_pairs_cover_the_head_once() {
        for (rd, hd) in [(128usize, 128usize), (64, 128), (0, 64), (32, 96)] {
            let mut seen = vec![0u32; hd];
            for i in 0..hd / 2 {
                let [a, b] = super::rope_pair(i, rd, hd);
                seen[a as usize] += 1;
                seen[b as usize] += 1;
                if i < rd / 2 {
                    assert_eq!((a, b), (i as i64, (i + rd / 2) as i64));
                } else {
                    assert!(a as usize >= rd && b as usize >= rd);
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "rd {rd} hd {hd}");
        }
    }

    /// GLM-4.7's q / k / v biases and q / k head norms both: qb holds, a column, every layer's
    /// biases (`[NQA]` a layer), then every layer's norm weights (`[Qh Dc | Dc]`), as
    /// ops/cy_swa.csl reads them (`qb[l NQA]`, `qb[K NQA + l (QD + Dc)]`).
    #[test]
    fn q_k_biases_and_head_norms_share_qb() {
        use crate::kernels_cerebras::compile::tiles::spec::{Fill, Gather};
        let t = poem_compiler::catalog::repository()
            .parse("glm47-mini-bf16-kv-bf16")
            .unwrap()
            .trace(poem_ir::Platform::Cerebras);
        let shape = target::shape(&t).unwrap();
        assert!(shape.attn.bias && shape.attn.qk_norm);
        let plan = cold::candidates(&shape, 4096)
            .iter()
            .find_map(|p| floorplan::plan(&shape, p).ok())
            .unwrap();
        let shapes = |n: &str| {
            let has = |m: &str| t.params.iter().any(|q| q.name == m);
            let full = tiles::named(n, &has)?;
            t.params
                .iter()
                .find(|p| p.name == full)
                .map(|p| p.shape.clone())
        };
        let spec = super::tiles(&plan, &shapes).unwrap();
        let pa = &plan.partition;
        let a = &shape.attn;
        let (ax, k) = (pa.attn_cols.unwrap() as usize, pa.layers_per_unit as usize);
        let dc = (a.head_dim / pa.segments.scores) as usize;
        let qh = (a.q_heads / a.kv_heads) as usize;
        let (nqa, qn) = (qh * dc + 2 * dc, qh * dc + dc);
        let w = k * nqa + k * qn;
        let at = |f: &Fill| match f {
            Fill::Gather(Gather { at, src, .. }) => Some((*at, src.clone())),
            _ => None,
        };
        for u in 0..pa.units as usize {
            let qb = spec
                .files
                .iter()
                .find(|f| f.name == format!("qb{u}"))
                .unwrap();
            assert_eq!(qb.shape, vec![ax, w]);
            let fills: Vec<(usize, String)> = qb.fills.iter().filter_map(at).collect();
            for l in 0..k {
                let ly = u * k + l;
                for c in 0..ax {
                    let has = |o: usize, end: &str| {
                        fills.iter().any(|(a2, s2)| {
                            *a2 == o && s2.starts_with(&format!("layers.{ly}.")) && s2.contains(end)
                        })
                    };
                    assert!(
                        has(c * w + l * nqa, "bias"),
                        "layer {ly} column {c}: biases"
                    );
                    for x in 0..qh {
                        assert!(
                            has(c * w + k * nqa + l * qn + x * dc, "q_norm"),
                            "layer {ly} column {c}: q norm {x}"
                        );
                    }
                    assert!(
                        has(c * w + k * nqa + l * qn + qh * dc, "k_norm"),
                        "layer {ly} column {c}: k norm"
                    );
                }
            }
        }
    }

    /// GLM-4.5-Air's sigmoid router: rb holds, a column, the router biases, the dense layers'
    /// flags, then each routed layer's pick biases (`mlp.bias`, every expert's) as
    /// ops/cy_moe.csl reads them (`rb[2 K + l NEX + e]`).
    #[test]
    fn a_sigmoid_routers_pick_biases_ride_in_rb() {
        use crate::kernels_cerebras::compile::tiles::spec::{Fill, Gather};
        let t = poem_compiler::catalog::repository()
            .parse("glm45-air-mini-bf16-kv-bf16")
            .unwrap()
            .trace(poem_ir::Platform::Cerebras);
        let shape = target::shape(&t).unwrap();
        let moe = shape.moe.unwrap();
        let g = moe.sigmoid.unwrap();
        assert!(g.pick_bias && g.renormalize);
        assert_eq!((moe.shared, moe.dense_first), (1, 1));
        let plan = cold::candidates(&shape, 4096)
            .iter()
            .find_map(|p| floorplan::plan(&shape, p).ok())
            .unwrap();
        let shapes = |n: &str| {
            t.params
                .iter()
                .find(|p| {
                    tiles::named(n, &|m| t.params.iter().any(|q| q.name == m)).as_deref()
                        == Some(p.name.as_str())
                })
                .map(|p| p.shape.clone())
        };
        let spec = super::tiles(&plan, &shapes).unwrap();
        let pa = &plan.partition;
        let (mx, k, nex) = (
            (pa.cols - pa.attn_cols.unwrap()) as usize,
            pa.layers_per_unit as usize,
            moe.experts as usize,
        );
        // its partial RoPE (64 of 128 dims): the unrotated pairs turn by 0
        let rd = shape.rope.rotary_dims as usize;
        assert!(rd < shape.attn.head_dim as usize);
        let inv = shape.rope.inv_freq(shape.attn.head_dim);
        let rot = spec.files.iter().find(|f| f.name == "rot").unwrap();
        let nrot = (shape.attn.head_dim / pa.segments.scores / 2) as usize;
        let swa = pa.segments.scores as usize;
        match &rot.fills[0] {
            Fill::Rope(r) => {
                for (c, f) in r.freqs.iter().enumerate() {
                    for (q, &v) in f[0].iter().enumerate() {
                        let i = (c % swa) * nrot + q;
                        assert_eq!(v, if i < rd / 2 { inv[i] } else { 0.0 });
                    }
                }
            }
            _ => panic!("rot is not a RoPE table"),
        }
        let w = 2 * k + k * nex;
        for u in 0..pa.units as usize {
            let rb = spec
                .files
                .iter()
                .find(|f| f.name == format!("rb{u}"))
                .unwrap();
            assert_eq!(rb.shape, vec![mx, w]);
            for l in 0..k {
                let ly = u * k + l;
                for c in 0..mx {
                    let dense = rb.fills.iter().any(|f| {
                        matches!(f, Fill::Const { at, value } if *value == 1.0 && at.contains(&(c * w + k + l)))
                    });
                    assert_eq!(dense, ly == 0, "layer {ly} column {c}'s dense flag");
                    let pick = rb.fills.iter().any(|f| {
                        matches!(f, Fill::Gather(Gather { at, src, idx, .. })
                            if *at == c * w + 2 * k + l * nex
                                && *src == format!("layers.{ly}.mlp.bias")
                                && *idx == (0..nex as i64).collect::<Vec<_>>())
                    });
                    assert_eq!(pick, ly > 0, "layer {ly} column {c}'s pick biases");
                }
            }
        }
    }
}
