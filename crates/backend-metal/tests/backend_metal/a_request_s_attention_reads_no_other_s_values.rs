#![cfg(target_vendor = "apple")]
//! Requests that share a tile of the paged attention: one's answer is, bit for
//! bit, the same whatever the others' keys or values hold, by every kernel a
//! prompt or a verify may take, over bf16 and 8-bit pools, whole and windowed.

use std::collections::BTreeSet;

use crate::common::{bytes, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::{Sink, record_fired};
use backend_metal::kernels_metal::{DecodePlan, KvPool, PrefillPlan, RaggedTensor, Tensor, attn};
use poem_ir::Dtype;

const HEADS: usize = 4;
const KV_HEADS: usize = 2;

/// A kernel of the paged attention: the decisions that pick it, whether a
/// verify's rows take it, over an 8-bit pool or not, and its file.
struct Form(&'static str, bool, bool, &'static str);

const TILED: &str = "sdpa.tile_rows_per_request = 1\nsdpa.mpp_rows.from = 8\n";
const FORMS: [Form; 7] = [
    Form(
        "sdpa.prefill = \"mpp\"\nsdpa.register = true\n",
        false,
        false,
        "attn/sdpa_nax.metal",
    ),
    Form(
        "sdpa.prefill = \"mpp\"\nsdpa.mpp_rows.direct_from = 64\n",
        false,
        false,
        "attn/q8_mpp.metal",
    ),
    Form(
        "sdpa.prefill = \"mpp\"\nsdpa.mpp_rows.direct_from = 64\n",
        false,
        true,
        "attn/q8_mpp.metal",
    ),
    Form("", false, false, "attn/sdpa_paged_mma.metal"),
    Form("sdpa.mma = false\n", false, false, "attn/sdpa_paged.metal"),
    Form(
        "sdpa.split_bf16 = true\n",
        true,
        false,
        "attn/q8_split.metal",
    ),
    Form(
        "sdpa.split_bf16 = true\n",
        true,
        true,
        "attn/q8_split.metal",
    ),
];

struct Fire<'a> {
    device: &'a Context,
    pipelines: &'a Pipelines,
    form: &'a Form,
    head: usize,
    page: usize,
    window: Option<u32>,
    /// Each request's rows.
    rows: &'a [usize],
}

impl Fire<'_> {
    /// A plane of kv rows, the pages of the requests past `own` and ahead of
    /// it holding no finite number where `odd`.
    fn plane(&self, seed: u64, odd: bool, own: usize) -> Vec<u8> {
        let cell = 2 * self.head;
        let mut plane = Vec::new();
        for (at, rows) in self.rows.iter().enumerate() {
            let cells = rows.div_ceil(self.page) * self.page * KV_HEADS;
            let values = vals(cells * self.head, seed + at as u64);
            for (row, values) in values.chunks(self.head).enumerate() {
                let odd = (odd && at != own)
                    .then_some([f32::INFINITY, f32::NAN, f32::NEG_INFINITY][row / KV_HEADS % 3]);
                if self.form.2 {
                    // (its codes, then its scale)
                    let codes = values.iter().map(|v| (v * 60.0) as i8 as u8);
                    plane.extend(codes);
                    plane.extend(odd.unwrap_or(0.01).to_le_bytes());
                    plane.resize(plane.len().next_multiple_of(cell), 0);
                } else {
                    let values: Vec<f32> = values.iter().map(|&v| odd.unwrap_or(v)).collect();
                    plane.extend(bytes(&values));
                }
            }
        }
        plane
    }

    /// Each request's answer, and the kernels fired.
    fn answers(
        &self,
        odd_keys: bool,
        odd_values: bool,
        own: usize,
    ) -> (Vec<Vec<u8>>, BTreeSet<&'static str>) {
        let handles = Handles::new();
        let tuning =
            backend_metal::chip::tuning(&format!("[kernel]\n{TILED}{}", self.form.0), false);
        let (rows, wide) = (self.rows.iter().sum::<usize>(), HEADS * self.head);
        let upload = |v: &[u8]| {
            let mut b = Buffer::zeroed(self.device, v.len() as u64).unwrap();
            b.write(0, v).unwrap();
            b
        };
        let tensor = |b: &Buffer, r: usize, c: usize, t: Dtype| {
            Tensor::new(
                handles.bind(b, 0, b.bytes()).unwrap(),
                r as u32,
                c as u32,
                t,
            )
        };
        let running = |of: &dyn Fn(usize) -> usize| {
            let ends = self.rows.iter().scan(0, |end, &rows| {
                *end += of(rows);
                Some(*end as u32)
            });
            std::iter::once(0).chain(ends).collect::<Vec<u32>>()
        };
        let (starts, first) = (
            running(&|rows| rows.div_ceil(self.page)),
            running(&|rows| rows),
        );
        let pages = starts[self.rows.len()] as usize;
        let of_rows = |of: &dyn Fn(usize, usize) -> usize| -> Vec<u32> {
            (self.rows.iter().enumerate())
                .flat_map(|(at, &rows)| (0..rows).map(move |row| (at, row)))
                .map(|(at, row)| of(at, row) as u32)
                .collect()
        };
        let keys = upload(&self.plane(7, odd_keys, own));
        let values = upload(&self.plane(19, odd_values, own));
        let q = upload(&bytes(&vals(rows * wide, 41)));
        let out = upload(&vec![0; rows * wide * 2]);
        let order = upload(&u32s(&(0..pages as u32).collect::<Vec<_>>()));
        let (starts, firsts) = (upload(&u32s(&starts)), upload(&u32s(&first)));
        let positions = upload(&u32s(&of_rows(&|_, row| row)));
        let owners = upload(&u32s(&of_rows(&|at, _| at)));
        let unmasked = upload(&vec![0; rows * 4]);
        let scratch = upload(&vec![0; 16 << 20]);
        let pool = KvPool {
            keys: tensor(&keys, pages * self.page, KV_HEADS * self.head, Dtype::Bf16),
            values: tensor(
                &values,
                pages * self.page,
                KV_HEADS * self.head,
                Dtype::Bf16,
            ),
            page_indices: tensor(&order, pages, 1, Dtype::U32),
            page_indptr: tensor(&starts, self.rows.len() + 1, 1, Dtype::U32),
            page_size: self.page as i32,
            seq_stride: (KV_HEADS * self.head) as u64,
            head_stride: self.head as u64,
            q8: self.form.2,
            page_stride: [0; 2],
        }
        .paged_densely();
        let plan = PrefillPlan {
            positions: tensor(&positions, rows, 1, Dtype::I32),
            last_page_len: tensor(&positions, rows, 1, Dtype::I32),
            request_of_token: tensor(&owners, rows, 1, Dtype::I32),
            mask: tensor(&unmasked, 1, 1, Dtype::U8),
            mask_enabled: tensor(&unmasked, rows, 1, Dtype::U32),
            mask_stride: 0,
        };
        let (data, answer) = (
            tensor(&q, rows, wide, Dtype::Bf16),
            tensor(&out, rows, wide, Dtype::Bf16),
        );
        let indptr = tensor(&firsts, self.rows.len() + 1, 1, Dtype::I32);
        let partials = tensor(&scratch, 4 << 20, 1, Dtype::F32);
        let (head, requests) = (self.head as u32, self.rows.len() as u32);
        let scale = 1.0 / (self.head as f32).sqrt();
        let frame = self.device.frame().unwrap();
        let sink = Sink::new(self.device, &frame, self.pipelines, &handles);
        record_fired(true);
        if self.form.1 {
            let plan = DecodePlan {
                positions: plan.positions,
                request_of_token: plan.request_of_token,
                mask: plan.mask,
                mask_enabled: plan.mask_enabled,
                mask_stride: 0,
            };
            let seats = |rows: u32, words: u32| (rows * words <= 4 << 20).then_some(partials);
            attn::arbiter::decode_with_scratch(
                &sink,
                &tuning,
                data,
                &plan,
                &pool,
                self.window,
                head,
                scale,
                answer,
                requests,
                &seats,
            )
        } else {
            let q = RaggedTensor { data, indptr };
            attn::arbiter::prefill(
                &sink,
                q,
                &plan,
                &pool,
                self.window,
                head,
                KV_HEADS as u32,
                scale,
                answer,
                requests,
                &tuning,
            )
        }
        .unwrap();
        let fired = record_fired(false).into_iter().collect();
        frame.commit().unwrap();
        let mut got = vec![0; rows * wide * 2];
        out.read(0, &mut got).unwrap();
        let row = |at: usize| first[at] as usize * wide * 2;
        (
            (0..self.rows.len())
                .map(|at| got[row(at)..row(at + 1)].to_vec())
                .collect(),
            fired,
        )
    }
}

#[test]
fn a_request_s_attention_reads_no_other_s_values() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let pipelines = Pipelines::new();
    let mut follows = Vec::new();
    for form in &FORMS {
        if form.0.contains("mpp") && !backend_metal::kernels_metal::tuning::apple10(device.family())
        {
            continue;
        }
        let mut reached = false;
        for (head, page) in [64, 128, 256, 512]
            .into_iter()
            .flat_map(|head| [(head, 16), (head, 32)])
        {
            for window in [None, Some(9)] {
                for rows in [
                    &[21, 23][..],
                    &[23, 21],
                    &[5, 6, 7],
                    &[40, 37, 3],
                    &[70, 75],
                ] {
                    let fire = Fire {
                        device: &device,
                        pipelines: &pipelines,
                        form,
                        head,
                        page,
                        window,
                        rows,
                    };
                    let own = rows.len() / 2;
                    let (alone, fired) = fire.answers(false, false, own);
                    reached |= fired.contains(form.3);
                    for (keys, values) in [(true, false), (false, true)] {
                        let (beside, _) = fire.answers(keys, values, own);
                        for (at, (got, want)) in beside.iter().zip(&alone).enumerate() {
                            assert!(
                                at == own || got != want,
                                "{}: request {at} is as before",
                                form.0
                            );
                        }
                        if beside[own] != alone[own] {
                            follows.push(format!(
                                "{fired:?}, heads of {head}, pages of {page}, window {window:?}, \
                                 requests of {rows:?} rows: the others' {}",
                                if keys { "keys" } else { "values" }
                            ));
                        }
                    }
                }
            }
        }
        assert!(reached, "{} is not fired", form.3);
    }
    assert!(
        follows.is_empty(),
        "{} answers follow another's:\n{}",
        follows.len(),
        follows.join("\n")
    );
}
